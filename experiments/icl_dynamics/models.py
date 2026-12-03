"""Offline context-to-query regressors for the arm dynamics experiments."""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
# SDM chunks attention and cell-embedding workspaces as a fraction of device RAM.
# Its default (5% of unified RAM) can exceed the entire Orin experiment budget.
os.environ.setdefault("SDM_CHUNK_MEMORY_FRACTION", "0.002")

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


def _labels(y, n):
    a = np.asarray(y, dtype=np.float32)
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
            model = KumoTabular(task="regression", size=self.size, pretrained=True, device=dev)
            if self.cache_model:
                self._model = model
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
        try:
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
            if self.cache_model:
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
