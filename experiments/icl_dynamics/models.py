"""Offline context-to-query regressors for the arm dynamics experiments."""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# SDM chunks attention and cell-embedding workspaces as a fraction of device RAM.
# Its default (5% of unified RAM) can exceed the entire Orin experiment budget.
os.environ["SDM_CHUNK_MEMORY_FRACTION"] = "0.002"

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
import warnings

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    pred: np.ndarray
    q10: np.ndarray | None = None
    q50: np.ndarray | None = None
    q90: np.ndarray | None = None
    fit_ms: float = 0.
    predict_ms: float = 0.


def _matrix(x):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2:
        raise ValueError("Expected a matrix of rows by columns")
    return a


def _impute(context, query):
    """Replace nonfinite values with context medians. Empty columns map to zero."""
    c, q = _matrix(context), _matrix(query)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Entirely missing sensors
        med = np.nanmedian(np.where(np.isfinite(c), c, np.nan), axis=0)
    med = np.nan_to_num(med)
    return np.where(np.isfinite(c), c, med), np.where(np.isfinite(q), q, med)


def select_context_indices(context, n_ctx, method="uniform", *, seed=0, query=None,
                           strata=None, target_mask=None, k_target=None):
    """Return positional indices. Pose distances use q_0..6 and context scales only.

    Uniform sampling without replacement is nested for a fixed pool and seed.
    Optional strata use equal round-robin allocation until a stratum is exhausted.
    Optional domain budgets are exact, including at K=0.
    """
    if n_ctx < 0 or method not in ("uniform", "pose_knn", "recency"):
        raise ValueError("Invalid context size or method")
    rng = np.random.default_rng(seed)
    rows = np.arange(len(context))
    if (target_mask is None) != (k_target is None):
        raise ValueError("Supply both target_mask and k_target")
    pools = [(rows, min(n_ctx, len(rows)))]
    if k_target is not None:
        mask = np.asarray(target_mask, dtype=bool)
        if mask.shape != rows.shape or not 0 <= k_target <= n_ctx:
            raise ValueError("Invalid target-domain budget")
        pools = [(rows[~mask], n_ctx - k_target), (rows[mask], k_target)]
    if method == "pose_knn":
        from scipy.spatial import cKDTree

        if query is None or len(query) == 0:
            raise ValueError("pose_knn requires query poses")
        pose = [f"q_{j}" for j in range(7)]
        c, q = _impute(context[pose], query[pose])
        scale = c.std(axis=0)
        scale = np.where(scale > 1e-6, scale, 1.)
        anchors = q[np.linspace(0, len(q)-1, min(len(q), 256), dtype=int)] / scale
    selected = []
    for pool, count in pools:
        if count > len(pool):
            raise ValueError("Too few eligible rows for the domain budget")
        if count == 0:
            selected.append(pool[:0])
        elif method == "recency":
            order = pool[np.argsort(np.asarray(context["stamp_s"])[pool], kind="stable")]
            selected.append(order[len(order) - count:])
        elif method == "pose_knn":
            tree = cKDTree(c[pool] / scale)
            _, neighbors = tree.query(anchors, k=np.arange(1, count + 1))
            # Visit one neighbor per query pose before taking a second neighbor.
            # A centroid can fall between the two physical hold positions.
            ranked = neighbors.T.ravel()
            _, first = np.unique(ranked, return_index=True)
            selected.append(pool[ranked[np.sort(first)[:count]]])
        elif strata is None:
            selected.append(rng.permutation(pool)[:count])
        else:
            shuffled = rng.permutation(pool)
            # Within-stratum ranks preserve random order while balancing the draw.
            groups = pd.Series(np.asarray(strata)[shuffled])
            rank = groups.groupby(groups, dropna=False).cumcount().to_numpy()
            selected.append(shuffled[np.argsort(rank, kind="stable")[:count]])
    return np.concatenate(selected)


def _labels(y, n, dtype=np.float32):
    a = np.asarray(y, dtype=dtype)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or len(a) != n or n == 0 or not np.isfinite(a).all():
        raise ValueError("Context labels must be a nonempty finite (N, T) matrix")
    return a


def _elapsed(start):
    return (perf_counter() - start) * 1000.


class CalibratedPhysicsAdapter:
    def __init__(self, mode="per_joint", alpha=1., temperature_basis=False):
        if mode not in ("per_joint", "full_ridge"):
            raise ValueError("Unknown Ridge mode")
        self.mode, self.alpha, self.temperature_basis = mode, alpha, temperature_basis

    def _basis(self, frame, j):
        dq = frame[f"dq_{j}"]
        cols = [frame[f"tau_g_{j}"], dq, np.tanh(dq / .002)]
        optional = ["ddq", "approach_sign"]
        if self.temperature_basis:
            optional += ["t_rotor", "t_mos"]
        cols.extend(frame[f"{p}_{j}"] for p in optional if f"{p}_{j}" in frame)
        return np.column_stack(cols)

    def fit_predict(self, context, y, query):
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        y = _labels(y, len(context))
        start = perf_counter()
        fits = []
        full = self.mode == "full_ridge"
        for j in range(1 if full else y.shape[1]):
            xc, xq = _impute(context if full else self._basis(context, j),
                             query if full else self._basis(query, j))
            # Keep physical coefficients in their native units. A nearly stationary
            # joint otherwise gives encoder noise the same weight as real motion.
            scale = StandardScaler(with_mean=full, with_std=full).fit(xc)
            model = Ridge(alpha=self.alpha).fit(scale.transform(xc), y if full else y[:, j])
            fits.append((model, scale, xq))
        fit_ms = _elapsed(start)
        start = perf_counter()
        pred = np.column_stack([model.predict(scale.transform(q)) for model, scale, q in fits])
        return PredictionResult(pred, fit_ms=fit_ms, predict_ms=_elapsed(start))


class LightGBMAdapter:
    def __init__(self, seed=0):
        self.seed = seed

    def fit_predict(self, context, y, query):
        from lightgbm import LGBMRegressor

        y = _labels(y, len(context))
        start = perf_counter()
        xc, xq = _impute(context, query)
        models = [LGBMRegressor(n_estimators=100, max_depth=5, num_leaves=24, n_jobs=2,
                                verbosity=-1, random_state=self.seed).fit(xc, target)
                  for target in y.T]
        fit_ms = _elapsed(start)
        start = perf_counter()
        pred = np.column_stack([m.booster_.predict(xq, num_threads=2) for m in models])
        return PredictionResult(pred, fit_ms=fit_ms, predict_ms=_elapsed(start))


class MLPAdapter:
    def __init__(self, seed=0, epochs=120):
        self.seed, self.epochs = seed, epochs

    def fit_predict(self, context, y, query):
        import torch
        from sklearn.preprocessing import StandardScaler
        from experiments.icl_dynamics.benchmark_icl_orin import _MicroResMLP

        start = perf_counter()
        xc, xq = _impute(context, query)
        y = _labels(y, len(xc))
        xs, ys = StandardScaler().fit(xc), StandardScaler().fit(y)
        x, t = torch.from_numpy(xs.transform(xc)), torch.from_numpy(ys.transform(y))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = _MicroResMLP(x.shape[1], 64, y.shape[1])
            optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
            for _ in range(self.epochs):
                optimizer.zero_grad(set_to_none=True)
                torch.nn.functional.mse_loss(model(x), t).backward()
                optimizer.step()
        fit_ms = _elapsed(start)
        start = perf_counter()
        with torch.inference_mode():
            pred = ys.inverse_transform(model.eval()(torch.from_numpy(xs.transform(xq))).numpy())
        return PredictionResult(pred, fit_ms=fit_ms, predict_ms=_elapsed(start))


def _varying_inputs(context, query):
    xc, xq = _impute(context, query)
    varying = np.ptp(xc, axis=0) > 0
    return xc[:, varying], xq[:, varying]


def _unconditional_result(y, n_query):
    """With no varying observed features, use the empirical context distribution."""
    quantiles = np.quantile(y, [.1, .5, .9], axis=0)
    lo, mid, hi = [np.broadcast_to(v, (n_query, len(v))).copy() for v in quantiles]
    return PredictionResult(mid, lo, mid, hi)


def _seldon_preprocess(xc, xq):
    xc, xq = _varying_inputs(xc, xq)
    xc = xc[:, :500].astype(np.float64)
    mean, scale = xc.mean(axis=0), xc.std(axis=0) + 1e-6

    def transform(x):
        z = np.clip((x - mean) / scale, -100., 100.)
        tail = np.abs(z) > 4.
        z[tail] = np.sign(z[tail]) * (4. + np.log1p(np.abs(z[tail]) - 4.))
        return z.astype(np.float32)

    return transform(xc), transform(xq[:, :500])


class _SeldonMini:
    def __init__(self, device="cuda", chunk_size=256, seed=0, cache_model=True):
        if chunk_size < 1:
            raise ValueError("Seldon query chunk size must be positive")
        self.device, self.chunk_size = device, chunk_size
        self.seed, self.cache_model = seed, cache_model
        self._model = None

    @contextmanager
    def _on_device(self):
        import torch
        from neuralk_oss.model.seldon import Seldon

        dev = torch.device(self.device)
        model = self._model
        if model is None:
            model = Seldon.from_pretrained(self.checkpoint, device="cpu")
            if self.cache_model:
                self._model = model
        try:
            model.eval().to(dev)
            with torch.inference_mode(), torch.amp.autocast(
                    dev.type, enabled=dev.type == "cuda", dtype=torch.float16):
                yield model, dev
        finally:
            model.cpu()

    @contextmanager
    def _encoded(self, model, xc, yc):
        import torch

        dev = xc.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        start = perf_counter()
        ctx = model.encode_context(xc, yc)
        try:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            yield ctx, _elapsed(start)
        finally:
            ctx.clear()

    def _query_blocks(self, xq, batch, dev):
        import torch

        # predict_query embeds every cell of a query chunk at once, including
        # its fp32 Fourier features. Bound that workspace on wide tables.
        step = self.chunk_size
        if dev.type == "cuda":
            step = min(step, max(1, 3 * 72 * 128 // (batch * xq.shape[1])))
        for lo in range(0, len(xq), step):
            block = slice(lo, lo + step)
            yield block, torch.as_tensor(xq[block], device=dev).expand(batch, -1, -1)

    def _predict_query(self, model, q, ctx):
        import torch

        if q.is_cuda:
            torch.cuda.synchronize(q.device)
        start = perf_counter()
        out = model.predict_query(q, ctx, chunk_size=self.chunk_size)
        if q.is_cuda:
            torch.cuda.synchronize(q.device)
        return out, _elapsed(start)


class SeldonMiniAdapter(_SeldonMini):
    checkpoint = "seldon-mini-regressor"

    def __init__(self, device="cuda", batch_targets=3, chunk_size=256, seed=0, cache_model=True):
        super().__init__(device, chunk_size, seed, cache_model)
        if batch_targets < 1:
            raise ValueError("Seldon target batch size must be positive")
        self.batch_targets = batch_targets

    def fit_predict(self, context, y, query):
        import torch

        y = _labels(y, len(context), dtype=np.float64)
        xc, xq = _seldon_preprocess(context, query)
        if xc.shape[1] == 0:
            return _unconditional_result(y, len(query))
        center, scale = y.mean(axis=0), y.std(axis=0)
        varying = np.flatnonzero((scale > 0) & np.any(y != y[0], axis=0))
        quantiles = np.broadcast_to(y[0, :, None], (len(xq), y.shape[1], 3)).copy()
        fit_ms = predict_ms = 0.
        if len(varying) and len(xq):
            with self._on_device() as (model, dev):
                x = torch.as_tensor(xc, device=dev)
                batch = self.batch_targets
                if dev.type == "cuda":
                    # Bound the persistent context state as rows and columns grow.
                    capacity = 3 * 512 * 72 // (max(512, len(x)) * x.shape[1])
                    batch = min(batch, 4, max(1, capacity))
                for lo in range(0, len(varying), batch):
                    cols = varying[lo:lo + batch]
                    targets = ((y[:, cols] - center[cols]) / scale[cols]).T
                    yc = torch.as_tensor(targets, dtype=torch.float32, device=dev)
                    with self._encoded(model, x.expand(len(cols), -1, -1), yc) as (ctx, elapsed):
                        fit_ms += elapsed
                        for block, q in self._query_blocks(xq, len(cols), dev):
                            out, elapsed = self._predict_query(model, q, ctx)
                            predict_ms += elapsed
                            picks = out.float().sort(dim=-1).values[..., [99, 499, 899]]
                            quantiles[block, cols] = (picks.cpu().numpy().transpose(1, 0, 2)
                                                      * scale[cols, None] + center[cols, None])
                            del out, picks
        low, mid, high = np.moveaxis(quantiles, -1, 0)
        return PredictionResult(mid, low, mid, high, fit_ms, predict_ms)


class KumoTabularAdapter:
    """Cache checkpoint weights on CPU between calls. Clear each fitted context."""
    def __init__(self, size="small", device="cuda", recipe_mode="fast", seed=0,
                 chunk_size=256, cache_model=True):
        if recipe_mode not in ("fast", "default") or chunk_size < 1:
            raise ValueError("Invalid Kumo recipe or chunk size")
        self.size, self.device, self.recipe_mode = size, device, recipe_mode
        self.seed, self.chunk_size, self.cache_model = seed, chunk_size, cache_model
        self._model = None

    def _batch_plan(self, model, n, width, targets, cuda):
        """Budget the row buffer and the SDM 0.3 per-column attention caches.

        For a wide batched fit the KV cache alone can exceed 600 MiB. In that
        case run joint-batched forward on each query chunk without storing KV.
        Both paths reuse the same checkpoint and the same preprocessing recipe.
        """
        if not cuda or self.recipe_mode == "default":
            return True, self.chunk_size
        from sdm.models.kumo.tabular.model import MODEL_KWARGS

        cfg = MODEL_KWARGS[self.size]
        d = cfg["cell_channels"]
        weight_bytes = sum(v.numel() * v.element_size() for v in model.parameters())
        row_bytes = 2 * targets * (width + cfg["num_readout_tokens"]) * d
        induced = 2 * targets * width * cfg["num_inducing_points"] * d
        kv_heads = cfg["num_icl_key_value_heads_for_query"] or cfg["num_icl_heads"]
        kv_width = cfg["icl_channels"] * kv_heads // cfg["num_icl_heads"]
        kv = (2 * induced * cfg["num_embedding_layers"]
              + 4 * n * targets * kv_width * cfg["num_icl_layers"])
        available = 600 * 1024**2 - weight_bytes - 64 * 1024**2 - induced
        use_cache = kv + n * row_bytes < available
        remaining = available - (kv if use_cache else n * row_bytes)
        return use_cache, max(1, min(self.chunk_size, remaining // row_bytes))

    def fit_predict(self, context, y, query):
        xc, xq = _varying_inputs(context, query)
        y = _labels(y, len(xc))
        if xc.shape[1] == 0:
            return _unconditional_result(y, len(query))
        import torch
        from sdm.models import KumoTabular
        from experiments.icl_dynamics.benchmark_icl_orin import _make_fast_controls_recipe

        dev = torch.device(self.device)
        fast = self.recipe_mode == "fast"
        dtype = torch.float16 if fast and dev.type == "cuda" else torch.float32
        model = self._model
        if model is None:
            model = KumoTabular(task="regression", size=self.size, pretrained=True, device="cpu")
            if self.cache_model:
                self._model = model
        try:
            model.eval().to(device=dev, dtype=dtype)
            recipe = _make_fast_controls_recipe(dtype, average_estimators=False) if fast else None
            x = torch.as_tensor(xc, device=dev)
            # Normalize in fp32 first. Very small deflections can underflow fp16 target variance.
            center = y.mean(axis=0, dtype=np.float64)
            scale = y.std(axis=0, dtype=np.float64)
            targets = torch.as_tensor(((y - center) / np.where(scale > 0, scale, 1.)).T,
                                      device=dev, dtype=dtype).unsqueeze(-1)
            count = y.shape[1]
            use_kv, chunk_size = self._batch_plan(model, len(x), x.shape[1], count, dev.type == "cuda")
            quantiles = np.empty((len(query), count, 3), dtype=np.float32)
            fit_ms = predict_ms = 0.
            with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda" and not fast,
                                                        dtype=torch.float16):
                # The default recipe averages its estimator dimension. Give it one real
                # target at a time. The fast recipe preserves the entire joint batch.
                for joint in range(1 if fast else count):
                    start = perf_counter()
                    xc_run = x.expand(count, -1, -1) if fast else x
                    yc_run = targets if fast else targets[joint]
                    options = dict(recipe=recipe, num_estimators=None if fast else 1,
                                   estimator_batch_size=None)
                    generator = torch.Generator(device=dev)
                    if use_kv:
                        model.fit(xc_run, yc_run, generator=generator.manual_seed(self.seed), **options)
                        if dev.type == "cuda":
                            torch.cuda.synchronize(dev)
                    fit_ms += _elapsed(start)
                    start = perf_counter()
                    for lo in range(0, len(query), chunk_size):
                        block = slice(lo, lo + chunk_size)
                        q = torch.as_tensor(xq[block], device=dev)
                        xq_run = q.expand(count, -1, -1) if fast else q
                        if use_kv:
                            out = model.predict(xq_run).numerical
                        else:
                            out = model(xc_run, yc_run, xq_run, generator=generator.manual_seed(self.seed),
                                        **options).numerical
                        picks = out[..., [99, 499, 899]].float().cpu().numpy()
                        if fast:
                            quantiles[block] = picks.transpose(1, 0, 2)
                        else:
                            quantiles[block, joint] = picks
                        del out
                    predict_ms += _elapsed(start)
        finally:
            model.clear()
            model.cpu()
        quantiles = quantiles * scale[None, :, None] + center[None, :, None]
        low, mid, high = np.moveaxis(quantiles, -1, 0)
        return PredictionResult(mid, low, mid, high, fit_ms, predict_ms)


class TabICLv2Adapter:
    def __init__(self, n_est=1, device="cuda", seed=0, chunk_size=256):
        self.n_est, self.device, self.seed, self.chunk_size = n_est, device, seed, chunk_size
        self._estimator = None

    def fit_predict(self, context, y, query):
        xc, xq = _varying_inputs(context, query)
        y = _labels(y, len(xc))
        if xc.shape[1] == 0:
            return _unconditional_result(y, len(query))
        from huggingface_hub import hf_hub_download
        from tabicl import TabICLRegressor

        # TabICL 2.2 reloads the immutable checkpoint in every fit. Keep one handle.
        # fit() still replaces the encoder, target scaler, ensemble, and KV cache.
        class CachedRegressor(TabICLRegressor):
            def _load_model(self):
                if not hasattr(self, "model_"):
                    super()._load_model()

        if self._estimator is None:
            ckpt = hf_hub_download("jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt",
                                   local_files_only=True)
            self._estimator = CachedRegressor(n_estimators=self.n_est, kv_cache=True,
                                              model_path=ckpt, allow_auto_download=False,
                                              device=self.device, use_amp=True, random_state=self.seed,
                                              batch_size=self.n_est, verbose=False)
        est = self._estimator
        fit_ms = predict_ms = 0.
        quantiles = np.empty((len(query), y.shape[1], 3), np.float32)
        try:
            for j, target in enumerate(y.T):
                if np.ptp(target) == 0:
                    quantiles[:, j] = target[0]
                    continue
                start = perf_counter()
                est.fit(xc, target)
                if str(self.device).startswith("cuda"):
                    import torch
                    torch.cuda.synchronize(self.device)
                fit_ms += _elapsed(start)
                start = perf_counter()
                for lo in range(0, len(query), self.chunk_size):
                    block = slice(lo, lo + self.chunk_size)
                    quantiles[block, j] = est.predict(xq[block], output_type="quantiles",
                                                      alphas=[.1, .5, .9])
                predict_ms += _elapsed(start)
        finally:
            est.model_kv_cache_ = None
            if hasattr(est, "model_"):
                est.model_.clear_cache()
                est.model_.cpu()
        low, mid, high = np.moveaxis(quantiles, -1, 0)
        return PredictionResult(mid, low, mid, high, fit_ms, predict_ms)


def regression_metrics(y_true, y_pred, q10=None, q90=None):
    """Equal row weighting. Constant targets have undefined per-target R²."""
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y.shape != p.shape or y.ndim != 2 or not np.isfinite([y, p]).all():
        raise ValueError("Expected matching finite target and prediction matrices")
    err = p - y
    sse = (err**2).sum(axis=0)
    sst = ((y - y.mean(axis=0))**2).sum(axis=0)
    r2 = 1. - np.divide(sse, sst, out=np.full_like(sst, np.nan), where=sst > 0)
    metrics = dict(mae=np.mean(abs(err), axis=0).tolist(), rmse=np.sqrt(np.mean(err**2, axis=0)).tolist(),
                   overall_rmse=float(np.sqrt(np.mean(err**2))),
                   r2_per_joint=[float(v) if np.isfinite(v) else None for v in r2],
                   r2=float(np.nanmean(r2)) if np.isfinite(r2).any() else None)
    if (q10 is None) != (q90 is None):
        raise ValueError("Supply both interval endpoints")
    if q10 is not None:
        lo, hi = np.asarray(q10), np.asarray(q90)
        if lo.shape != y.shape or hi.shape != y.shape or not np.isfinite([lo, hi]).all() or (lo > hi).any():
            raise ValueError("Invalid prediction interval")
        covered, width = (y >= lo) & (y <= hi), hi - lo
        metrics.update(coverage_80=float(covered.mean()), mean_interval_width=float(width.mean()),
                       coverage_80_per_joint=covered.mean(axis=0).tolist(),
                       interval_width_per_joint=width.mean(axis=0).tolist())
    return metrics


def wrench_projection_matrix(J, damping=1e-2):
    j = np.asarray(J, dtype=np.float64)
    if j.shape[-2:] != (6, 7) or not np.isfinite(damping) or damping < 0:
        raise ValueError("Expected a 6x7 Jacobian and nonnegative finite damping")
    jt = j.swapaxes(-1, -2)
    if damping == 0:
        return np.linalg.pinv(jt)
    return np.linalg.solve(j @ jt + damping**2 * np.eye(6), j)


def project_torque_to_wrench(J, tau_residual, damping=1e-2):
    return (wrench_projection_matrix(J, damping) @ np.asarray(tau_residual)[..., None])[..., 0]


class ResidualOverPhysicsAdapter:
    """Fit plain in-context residuals of the low-dimensional per-joint Ridge.

    The physics fit uses only the support labels. A single evaluation supplies
    both offsets, with identical scaling for the support and query rows.
    """
    def __init__(self, base_adapter=None, residual_adapter=None):
        self.base_adapter = base_adapter if base_adapter is not None else CalibratedPhysicsAdapter()
        self.residual_adapter = residual_adapter if residual_adapter is not None else KumoTabularAdapter()

    def fit_predict(self, context, y, query):
        all_x = (pd.concat([context, query]) if isinstance(context, pd.DataFrame)
                 else np.concatenate([context, query]))
        n = len(context)
        y = _labels(y, n)
        base = self.base_adapter.fit_predict(context, y, all_x)
        res = self.residual_adapter.fit_predict(context, y - base.pred[:n], query)
        offset = base.pred[n:]
        return PredictionResult(*(None if v is None else offset + v
                                  for v in (res.pred, res.q10, res.q50, res.q90)),
                                fit_ms=base.fit_ms + res.fit_ms,
                                predict_ms=base.predict_ms + res.predict_ms)


@dataclass
class ClassificationResult:
    pred_idx: np.ndarray
    proba: np.ndarray
    classes: tuple
    fit_ms: float = 0.
    predict_ms: float = 0.


def _class_indices(y, classes):
    labels = np.asarray(y)
    if labels.ndim != 1 or not len(labels) or pd.isna(labels).any():
        raise ValueError("Expected a nonempty vector of class labels")
    classes = tuple(np.unique(labels)) if classes is None else tuple(classes)
    mapping = {label: i for i, label in enumerate(classes)}
    if len(mapping) != len(classes) or any(label not in mapping for label in labels):
        raise ValueError("Classes must be unique and cover every observed label")
    return classes, np.array([mapping[label] for label in labels], dtype=int)


def _probabilities(p):
    p = np.asarray(p, np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid class probabilities")
    total = p.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("Probability row has zero mass")
    return (p / total).astype(np.float32)


class _ClassifierAdapter:
    _preprocess = staticmethod(_varying_inputs)
    max_classes = None

    def fit_predict_proba(self, context_x, y_cls, query_x, *, classes=None):
        classes, idx = _class_indices(y_cls, classes)
        if len(idx) != len(context_x):
            raise ValueError("Context feature and label counts differ")
        seen, local = np.unique(idx, return_inverse=True)
        if self.max_classes is not None and len(seen) > self.max_classes:
            raise ValueError(f"Expected at most {self.max_classes} observed classes, got {len(seen)}")
        xc, xq = self._preprocess(context_x, query_x)
        proba = np.zeros((len(xq), len(classes)), np.float32)
        fit_ms = predict_ms = 0.
        if len(seen) == 1 or xc.shape[1] == 0 or not len(xq):
            proba[:, seen] = np.bincount(local) / len(local)
        else:
            p, fit_ms, predict_ms = self._predict_seen(xc, local, xq)
            proba[:, seen] = _probabilities(p)
        return ClassificationResult(proba.argmax(axis=1), proba, classes, fit_ms, predict_ms)


class SeldonMiniClassifierAdapter(_ClassifierAdapter, _SeldonMini):
    checkpoint = "seldon-mini-classifier"
    max_classes = 10
    _preprocess = staticmethod(_seldon_preprocess)

    def fit_predict_proba(self, context, y_cls, query, *, classes=None) -> ClassificationResult:
        return super().fit_predict_proba(context, y_cls, query, classes=classes)

    def _predict_seen(self, xc, y, xq):
        import torch

        count = int(y.max()) + 1
        proba = np.empty((len(xq), count), np.float32)
        with self._on_device() as (model, dev):
            x = torch.as_tensor(xc, device=dev).unsqueeze(0)
            t = torch.as_tensor(y, dtype=torch.long, device=dev).unsqueeze(0)
            with self._encoded(model, x, t) as (ctx, fit_ms):
                predict_ms = 0.
                for block, q in self._query_blocks(xq, 1, dev):
                    logits, elapsed = self._predict_query(model, q, ctx)
                    predict_ms += elapsed
                    proba[block] = torch.softmax(logits[0, :, :count].float(), dim=-1).cpu().numpy()
                return proba, fit_ms, predict_ms


class _SklearnClassifierAdapter(_ClassifierAdapter):
    def _predict_seen(self, xc, y, xq):
        start = perf_counter()
        est = self._estimator().fit(xc, y)
        fit_ms = _elapsed(start)
        start = perf_counter()
        p = est.predict_proba(xq)[:, np.argsort(est.classes_)]
        return p, fit_ms, _elapsed(start)


class LogisticClassifierAdapter(_SklearnClassifierAdapter):
    def __init__(self, seed=0, C=1.0):
        self.seed, self.C = seed, C

    def _estimator(self):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=self.C, random_state=self.seed, class_weight="balanced", max_iter=500))



class LightGBMClassifierAdapter(_SklearnClassifierAdapter):
    def __init__(self, seed=0):
        self.seed = seed

    def _estimator(self):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=100, max_depth=4, num_leaves=15,
                              class_weight="balanced", n_jobs=2, verbosity=-1,
                              random_state=self.seed)


class MLPClassifierAdapter(_ClassifierAdapter):
    def __init__(self, seed=0, epochs=120):
        self.seed, self.epochs = seed, epochs

    def _predict_seen(self, xc, y, xq):
        import torch
        from sklearn.preprocessing import StandardScaler
        from .benchmark_icl_orin import _MicroResMLP
        start = perf_counter()
        xs = StandardScaler().fit(xc)
        x, t = torch.from_numpy(xs.transform(xc)), torch.from_numpy(y).long()
        weights = 1. / torch.bincount(t).float()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            model = _MicroResMLP(x.shape[1], 64, len(weights))
            opt = torch.optim.AdamW(model.parameters(), lr=.003)
            for _ in range(self.epochs):
                opt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(model(x), t, weight=weights).backward()
                opt.step()
        fit_ms = _elapsed(start)
        start = perf_counter()
        with torch.inference_mode():
            p = model.eval()(torch.from_numpy(xs.transform(xq))).softmax(-1).numpy()
        return p, fit_ms, _elapsed(start)


class KumoClassifierAdapter(_ClassifierAdapter, KumoTabularAdapter):
    def __init__(self, size="small", device="cuda", recipe_mode="fast", num_estimators=1,
                 seed=0, chunk_size=256, cache_model=True):
        super().__init__(size, device, recipe_mode, seed, chunk_size, cache_model)
        if num_estimators < 1:
            raise ValueError("Expected at least one estimator")
        self.num_estimators = num_estimators

    @staticmethod
    def _ordered(out, count):
        key = next(k for k in out.columns if str(k).endswith("numerical"))
        slots = [int(name) for name in out.columns[key]]
        if sorted(slots) != list(range(count)):
            raise ValueError(f"Unexpected Kumo class columns {slots}")
        return out.numerical.detach().float().cpu().numpy()[:, np.argsort(slots)]

    def _predict_seen(self, xc, y, xq):
        import torch
        from sdm.models import KumoTabular
        from .benchmark_icl_orin import _make_fast_controls_recipe
        dev = torch.device(self.device)
        fast = self.recipe_mode == "fast"
        dtype = torch.float16 if fast and dev.type == "cuda" else torch.float32
        model = self._model
        if model is None:
            model = KumoTabular(task="classification", size=self.size, pretrained=True, device="cpu")
            if self.cache_model:
                self._model = model
        count = int(max(y)) + 1
        p = np.empty((len(xq), count), np.float32)
        try:
            model.eval().to(device=dev, dtype=dtype)
            x = torch.as_tensor(xc, device=dev)
            t = torch.as_tensor(y[:, None], dtype=torch.long, device=dev)
            recipe = _make_fast_controls_recipe(dtype, average_estimators=True) if fast else None
            options = dict(recipe=recipe, num_estimators=self.num_estimators, estimator_batch_size=1)
            cache, chunk = self._batch_plan(model, len(x), x.shape[1], self.num_estimators,
                                            dev.type == "cuda")
            gen = torch.Generator(device=dev)
            with torch.inference_mode(), torch.autocast(dev.type, enabled=dev.type == "cuda" and not fast,
                                                        dtype=torch.float16):
                start = perf_counter()
                if cache:
                    model.fit(x, t, generator=gen.manual_seed(self.seed), **options)
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                fit_ms = _elapsed(start)
                start = perf_counter()
                for lo in range(0, len(xq), chunk):
                    q = torch.as_tensor(xq[lo:lo+chunk], device=dev)
                    out = (model.predict(q) if cache else
                           model(x, t, q, generator=gen.manual_seed(self.seed), **options))
                    p[lo:lo+chunk] = self._ordered(out, count)
                return p, fit_ms, _elapsed(start)
        finally:
            model.clear()
            model.cpu()


class TabICLClassifierAdapter(_ClassifierAdapter):
    def __init__(self, n_est=1, device="cuda", seed=0, chunk_size=256):
        self.n_est, self.device, self.seed, self.chunk_size = n_est, device, seed, chunk_size
        self._estimator = None

    def _predict_seen(self, xc, y, xq):
        from huggingface_hub import hf_hub_download
        from tabicl import TabICLClassifier

        class CachedClassifier(TabICLClassifier):
            def _load_model(self):
                if not hasattr(self, "model_"):
                    super()._load_model()

        if self._estimator is None:
            ckpt = hf_hub_download("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt",
                                   local_files_only=True)
            self._estimator = CachedClassifier(n_estimators=self.n_est, kv_cache=True,
                                               model_path=ckpt, allow_auto_download=False,
                                               device=self.device, use_amp=True, random_state=self.seed,
                                               batch_size=self.n_est, verbose=False)
        est = self._estimator
        try:
            start = perf_counter()
            est.fit(xc, y)
            if str(self.device).startswith("cuda"):
                import torch
                torch.cuda.synchronize(self.device)
            fit_ms = _elapsed(start)
            start = perf_counter()
            p = np.concatenate([est.predict_proba(xq[i:i+self.chunk_size])
                                for i in range(0, len(xq), self.chunk_size)])
            return p[:, np.argsort(est.classes_)], fit_ms, _elapsed(start)
        finally:
            est.model_kv_cache_ = None
            if hasattr(est, "model_"):
                est.model_.clear_cache()
                est.model_.cpu()


def classification_metrics(y_true, proba, classes, *, positive_class=None):
    """Multiclass Brier is the sum of class errors. Binary Brier uses P(positive).
    Macro scores average over classes present in truth or predictions (F1), or truth (recall).
    PR area is non-interpolated average precision. Undefined rankings return None.
    """
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
    classes, y = _class_indices(y_true, classes)
    p = np.asarray(proba, dtype=float)
    if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-6):
        raise ValueError("Expected normalized, nonnegative probabilities")
    if p.shape != (len(y), len(classes)):
        raise ValueError("Probability matrix does not match targets and classes")
    cm = confusion_matrix(y, p.argmax(axis=1), labels=np.arange(len(classes)))
    tp = cm.diagonal()
    present = cm.sum(axis=1) > 0
    total = cm.sum(axis=1) + cm.sum(axis=0)
    f1 = 2 * tp / np.maximum(total, 1)
    brier = np.sum((np.eye(len(classes))[y] - p)**2, axis=1).mean()
    m = dict(accuracy=float(tp.sum()/len(y)), balanced_accuracy=float(np.mean(tp[present]/cm.sum(1)[present])),
             macro_f1=float(f1[total > 0].mean()), confusion_matrix=cm.tolist(),
             per_class_f1={str(label): float(f) for label, f in zip(classes, f1)},
             log_loss=float(-np.log(np.maximum(p[np.arange(len(y)), y], np.finfo(float).eps)).mean()),
             brier_score=float(brier / (2 if len(classes) == 2 else 1)))
    if positive_class is not None or len(classes) == 2:
        j = classes.index(classes[-1] if positive_class is None else positive_class)
        target = y == j
        m["auroc"] = float(roc_auc_score(target, p[:, j])) if np.ptp(target.astype(int)) else None
        m["pr_auc"] = float(average_precision_score(target, p[:, j])) if m["auroc"] is not None else None
    return m
