"""Native-unit control students and schema-v1 row-major float32 exports."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class _Student(nn.Module):
    def __init__(self, d_in, d_out, hidden, task):
        super().__init__()
        if task not in ("regression", "classification") or min(d_in, d_out, hidden) < 1:
            raise ValueError("Invalid student dimensions or task")
        self.d_in, self.d_out, self.hidden, self.task = d_in, d_out, hidden, task
        self.register_buffer("x_mean", torch.zeros(d_in))
        self.register_buffer("x_std", torch.ones(d_in))
        if task == "regression":
            self.register_buffer("y_mean", torch.zeros(d_out))
            self.register_buffer("y_std", torch.ones(d_out))

    def normalize(self, x):
        # A missing sensor reads as its training mean. This also defines the Rust ABI.
        return torch.where(torch.isfinite(x), (x - self.x_mean) / self.x_std, 0.).clamp(-10, 10)

    def decode(self, raw):
        if self.task == "classification":
            return raw
        lo, mid, hi = raw.unflatten(-1, (self.d_out, 3)).unbind(-1)
        ordered = torch.stack((mid - F.softplus(lo), mid, mid + F.softplus(hi)), -1)
        return ordered * self.y_std[:, None] + self.y_mean[:, None]


class ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.up = nn.Linear(hidden, hidden)
        self.down = nn.Linear(hidden, hidden)

    def forward(self, h, modulation=None):
        u = self.norm(h)
        if modulation is not None:
            gamma, beta = modulation
            u = (1 + gamma) * u + beta
        return h + self.down(F.silu(self.up(u)))


class MicroResMLPQuantile(_Student):
    arch = "micro_resmlp"

    def __init__(self, d_in, d_out, hidden=64, n_blocks=2, task="regression"):
        super().__init__(d_in, d_out, hidden, task)
        self.n_blocks = n_blocks
        self.input = nn.Linear(d_in, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList(ResidualBlock(hidden) for _ in range(n_blocks))
        self.final_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 3 * d_out if task == "regression" else d_out)

    def features(self, x, modulation=None):
        h = F.silu(self.input_norm(self.input(self.normalize(x))))
        for i, block in enumerate(self.blocks):
            h = block(h, None if modulation is None else modulation[i])
        return self.final_norm(h)

    def forward(self, x):
        return self.decode(self.head(self.features(x)))


class BatchEnsembleLinear(nn.Module):
    def __init__(self, width, out, k):
        super().__init__()
        self.linear = nn.Linear(width, out, bias=False)
        # Random signs break ensemble symmetry before the first gradient step.
        self.r = nn.Parameter(torch.empty(k, width).bernoulli_(.5).mul_(2).sub_(1))
        self.s = nn.Parameter(torch.empty(k, out).bernoulli_(.5).mul_(2).sub_(1))
        self.b = nn.Parameter(torch.zeros(k, out))

    def forward(self, x):
        return self.linear(x * self.r) * self.s + self.b


class TabMTiny(_Student):
    arch = "tabm_tiny"

    def __init__(self, d_in, d_out, hidden=64, k_ensemble=4, n_layers=2, task="regression"):
        super().__init__(d_in, d_out, hidden, task)
        if min(n_layers, k_ensemble) < 1:
            raise ValueError("Expected positive ensemble size and depth")
        self.n_layers, self.k_ensemble = n_layers, k_ensemble
        self.layers = nn.ModuleList(BatchEnsembleLinear(width, hidden, k_ensemble)
                                    for width in [d_in] + [hidden] * (n_layers - 1))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in self.layers)
        self.head = BatchEnsembleLinear(hidden, 3 * d_out if task == "regression" else d_out, k_ensemble)

    def forward(self, x):
        h = self.normalize(x)[:, None]
        for layer, norm in zip(self.layers, self.norms):
            h = F.silu(norm(layer(h)))
        return self.decode(self.head(h)).mean(dim=1)


class FiLMMicroMLP(MicroResMLPQuantile):
    arch = "film_micro_mlp"

    def __init__(self, d_in, d_out, hidden=64, latent_dim=16, n_blocks=2):
        super().__init__(d_in, d_out, hidden, n_blocks)
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(d_in + d_out, 64), nn.LayerNorm(64), nn.SiLU(),
                                     nn.Linear(64, 64), nn.SiLU())
        self.gate = nn.Linear(64, 1)
        self.project = nn.Linear(128, latent_dim)
        self.modulators = nn.ModuleList(nn.Linear(latent_dim, 2 * hidden, bias=False) for _ in self.blocks)
        for modulator in self.modulators:
            nn.init.zeros_(modulator.weight)

    def encode_context(self, ctx_x, ctx_y):
        xy = torch.cat((self.normalize(ctx_x), (ctx_y - self.y_mean) / self.y_std), -1)
        # A padded row keeps all reductions defined in ONNX, even for K=0.
        pad = xy.new_zeros((xy.shape[0], 1, xy.shape[-1]))
        rows = self.encoder(torch.cat((xy, pad), 1))
        values = torch.cat((rows[:, :-1], torch.zeros_like(rows[:, -1:])), 1)
        scores = self.gate(rows)
        count = torch.ones_like(scores[:, :-1]).sum(1)
        last = torch.where(count[:, None] > 0, -torch.inf, torch.zeros_like(scores[:, -1:]))
        scores = torch.cat((scores[:, :-1], last), 1)
        pooled = torch.cat((values.sum(1) / count.clamp_min(1), (values * scores.softmax(1)).sum(1)), -1)
        return self.project(pooled) * (count > 0)

    def film_params(self, z_cal):
        return [layer(z_cal).chunk(2, dim=-1) for layer in self.modulators]

    def forward_fast(self, x, film_params):
        return self.decode(self.head(self.features(x, film_params)))

    def forward(self, ctx_x, ctx_y, x):
        return self.forward_fast(x, self.film_params(self.encode_context(ctx_x, ctx_y)))


class OnlineRidgeStudent(nn.Module):
    """The solve returns a new calibration. The caller latches it between ticks."""
    def __init__(self, backbone: MicroResMLPQuantile, ridge_alpha=1.0):
        super().__init__()
        if backbone.task != "regression" or not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
            raise ValueError("Ridge needs a regression backbone and positive finite alpha")
        self.backbone = copy.deepcopy(backbone).eval().requires_grad_(False)
        self.width = min(16, backbone.hidden)
        self.ridge_alpha = ridge_alpha

    def _basis(self, h):
        return torch.cat((h[..., :self.width], torch.ones_like(h[..., :1])), -1)

    def solve(self, basis, residual):
        """Closed-form update, including the regularized intercept."""
        a = basis.double()
        gram = a.mT @ a + self.ridge_alpha * torch.eye(self.width + 1, device=a.device, dtype=a.dtype)
        return torch.linalg.solve(gram, a.mT @ residual.double()).to(basis.dtype)

    @torch.no_grad()
    def adapt(self, ctx_x, ctx_y):
        h = self.backbone.features(ctx_x)
        # Accumulate the small Gram matrix in double precision.
        base = self.backbone.decode(self.backbone.head(h))[..., 1]
        return self.solve(self._basis(h), ctx_y - base)

    @torch.no_grad()
    def forward_fast(self, x, weights):
        h = self.backbone.features(x)
        base = self.backbone.decode(self.backbone.head(h))
        return base + (self._basis(h) @ weights).unsqueeze(-1)

    forward = forward_fast


def quantile_pinball_loss(pred_q, y_true):
    error = y_true.unsqueeze(-1) - pred_q
    levels = pred_q.new_tensor([.1, .5, .9])
    return torch.maximum(levels * error, (levels - 1) * error).mean()


def kl_distill_loss(logits, teacher_proba_T, T=2.0):
    """KL(teacher || student). The caller supplies probabilities at temperature T."""
    return F.kl_div((logits / T).log_softmax(-1), teacher_proba_T, reduction="batchmean")


def pack_film(params):
    """Portable layout [tasks, blocks, gamma/beta, hidden]."""
    return torch.stack([torch.stack(pair, dim=1) for pair in params], dim=1)


class FiLMFast(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, film):
        return self.model.forward_fast(x, [(film[:, i, 0], film[:, i, 1]) for i in range(self.model.n_blocks)])


class FiLMContext(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ctx_x, ctx_y):
        z = self.model.encode_context(ctx_x, ctx_y)
        return z, pack_film(self.model.film_params(z))


@torch.inference_mode()
def export_student_json(model, path, sample_input=None, *, feature_names=None, classes=None,
                        conformal_radius=None, gravity_scale=None):
    scale = np.empty(0)
    if gravity_scale is not None:
        scale = np.asarray(gravity_scale)
        if (scale.shape != (7,) or scale.dtype.kind not in "fiu"
                or not np.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError("gravity_scale must contain seven finite positive floats")
        scale = scale.astype(float)
    if model.task == "regression":
        if np.iscomplexobj(conformal_radius):
            raise ValueError("conformal_radius must be real")
        radius = (np.zeros(model.d_out) if conformal_radius is None
                  else np.asarray(conformal_radius, dtype=float))
        if radius.shape != (model.d_out,) or not np.isfinite(radius).all() or (radius < 0).any():
            raise ValueError("conformal_radius must contain one finite non-negative radius per output")
    else:
        if conformal_radius is not None and np.size(conformal_radius):
            raise ValueError("Classification requires an empty conformal_radius")
        radius = np.empty(0)
    model = copy.deepcopy(model).cpu().eval()
    rng = torch.Generator().manual_seed(406)
    x = torch.randn(64, model.d_in, generator=rng) * model.x_std + model.x_mean
    if sample_input is not None:
        sample = torch.as_tensor(sample_input).detach().cpu().float()
        x = sample[torch.arange(64) % len(sample)]
        x = torch.where(torch.isfinite(x), x, model.x_mean)
    schema = dict(schema_version=1, arch=model.arch, task=model.task, d_in=model.d_in,
                  d_out=model.d_out, hidden=model.hidden, n_blocks=getattr(model, "n_blocks", 0),
                  n_layers=getattr(model, "n_layers", 0), k_ensemble=getattr(model, "k_ensemble", 1),
                  latent_dim=getattr(model, "latent_dim", 0), layer_norm_eps=1e-5,
                  quantiles=[.1, .5, .9] if model.task == "regression" else [], x_clip=[-10., 10.],
                  layout="row-major; linear.weight[out,in]; nonfinite x replaced by x_mean",
                  conformal_radius=radius.tolist(), gravity_scale=scale.tolist(),
                  feature_names=list(feature_names) if feature_names is not None else [],
                  classes=list(classes) if classes is not None else [], layers=[], golden_inputs=x.tolist())
    for name in ("x_mean", "x_std", "y_mean", "y_std"):
        schema[name] = getattr(model, name, torch.empty(0)).tolist()
    for name, param in model.named_parameters():
        schema["layers"].append(dict(name=name, shape=list(param.shape), values=param.flatten().tolist()))
    if isinstance(model, FiLMMicroMLP):
        cx = x[:16].unsqueeze(0)
        cy = torch.randn(1, 16, model.d_out, generator=rng) * model.y_std + model.y_mean
        z, film = FiLMContext(model)(cx, cy)
        pred = model.forward_fast(x, model.film_params(torch.zeros_like(z)))
        schema.update(golden_outputs_context="zero latent", film_layout="tasks,blocks,gamma_beta,hidden",
                      golden_context_x=cx.tolist(), golden_context_y=cy.tolist(), golden_z_cal=z.tolist(),
                      golden_film_params=film.tolist(), golden_film_outputs=FiLMFast(model)(x, film).tolist())
    else:
        pred = model(x)
    schema["golden_outputs"] = pred.tolist()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, allow_nan=False, separators=(",", ":")) + "\n")
    return schema


def ort_session(path, threads=1):
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    import onnxruntime as ort
    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


@torch.no_grad()
def export_student_onnx(model, path, sample_input):
    """Export and check every output. A FiLM student defaults to its fast graph."""
    model = copy.deepcopy(model).cpu().eval()
    samples = sample_input if isinstance(sample_input, tuple) else (sample_input,)
    if isinstance(model, (FiLMMicroMLP, FiLMFast)) and len(samples) == 2 and isinstance(samples[1], (list, tuple)):
        samples = (samples[0], pack_film(samples[1]))
    args = tuple(torch.as_tensor(v).detach().cpu().float() for v in samples)
    if isinstance(model, FiLMMicroMLP):
        if len(args) == 1:
            args += (torch.zeros(1, model.n_blocks, 2, model.hidden),)
        model = FiLMFast(model)
    if isinstance(model, FiLMContext):
        names, outputs = ["ctx_x", "ctx_y"], ["z_cal", "film"]
        axes = {name: {0: "tasks", 1: "K"} for name in names}
        axes.update({name: {0: "tasks"} for name in outputs})
    elif isinstance(model, FiLMFast):
        names, outputs = ["x", "film"], ["y"]
        axes = {"x": {0: "batch"}, "film": {0: "tasks"}, "y": {0: "batch"}}
    else:
        names, outputs = ["x"], ["y"]
        axes = {name: {0: "batch"} for name in names + outputs}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, args, str(path), input_names=names, output_names=outputs,
                      dynamic_axes=axes, opset_version=17, dynamo=False)
    reference = model(*args)
    reference = reference if isinstance(reference, tuple) else (reference,)
    actual = ort_session(path).run(None, {name: v.numpy() for name, v in zip(names, args)})
    error = float(np.max([np.abs(a - b.numpy()).max() for a, b in zip(actual, reference, strict=True)]))
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"{path.name} FP32 parity failed: max absolute error {error}")
    return error
