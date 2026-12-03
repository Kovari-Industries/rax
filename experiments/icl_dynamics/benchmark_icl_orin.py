"""E1: Strictly offline Jetson Orin latency, KV-cache, and memory benchmark for ICL & student models.

Enforces `HF_HUB_OFFLINE=1` and benchmarks:
  - Tier 1 ICL Teachers: NVIDIA Kumo Tabular-S (~28M), Kumo Tabular-M (~62M), TabICLv2 and Seldon-Mini
    comparing uncached forward() vs. cached fit()/predict() across context budgets, query batches,
    estimator counts, and dtypes.
  - Tier 0 / Tier 2A Controls Baselines: Ridge, LightGBM, Micro-ResMLP (PyTorch CPU/GPU + ONNX CPU),
    and TabM-tiny (PyTorch CPU/GPU + ONNX CPU) on the exact same 48-feature proprioceptive input.
"""
from __future__ import annotations

import os

# Enforce strict offline mode before importing huggingface / sdm / tabicl
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import argparse
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


PROPRIO_FEATURE_COLS = (
    [f"q_{i}" for i in range(7)]
    + [f"dq_{i}" for i in range(7)]
    + [f"ddq_{i}" for i in range(7)]
    + [f"tau_{i}" for i in range(7)]
    + [f"tau_g_{i}" for i in range(7)]
    + [f"approach_sign_{i}" for i in range(7)]
    + ["palm_x", "palm_y", "palm_z", "palm_vx", "palm_vy", "palm_vz"]
)  # 48 features


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _gpu_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_gpu_stats(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def _peak_vram_mb(device: torch.device) -> Optional[float]:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def _summarize_ms(times_s: List[float]) -> Dict[str, float]:
    arr = np.asarray(times_s, dtype=np.float64) * 1000.0
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "n_iters": int(len(arr)),
    }


def _load_real_or_synthetic_data(
    parquet_path: Optional[Path], max_rows: int = 2048, *, joint_targets: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return features, joint error(s), proxy classes and the data source."""
    if parquet_path is not None and parquet_path.exists():
        import pyarrow.parquet as pq
        columns = pq.read_schema(parquet_path).names
        joints = [f"q_err_{j}" for j in range(7)]
        present = [c for c in PROPRIO_FEATURE_COLS if c in columns]
        if len(present) == len(PROPRIO_FEATURE_COLS) and "q_err_3" in columns:
            multi = joint_targets and all(c in columns for c in joints)
            df = pd.read_parquet(parquet_path, columns=present + (joints if multi else ["q_err_3"]))
            sub = df.dropna(subset=present + ["q_err_3"]).iloc[:: max(1, len(df) // max_rows)][:max_rows]
            if len(sub) >= 1200:
                X = sub[present].to_numpy(dtype=np.float32)
                y_reg = sub["q_err_3"].to_numpy(dtype=np.float32)
                # 4-class proxy target (binned normal force / low-speed regime) for clf latency
                qs = np.quantile(y_reg, [0.25, 0.5, 0.75])
                y_clf = np.digitize(y_reg, qs).astype(np.int64)
                if multi and np.isfinite(sub[joints]).all().all():
                    y_reg = sub[joints].to_numpy(dtype=np.float32)
                return X, y_reg, y_clf, f"real_parquet:{parquet_path.name} ({len(X)} rows)"

    rng = np.random.default_rng(0)
    X = rng.normal(0.0, 1.0, size=(max_rows, len(PROPRIO_FEATURE_COLS))).astype(np.float32)
    y_reg = (0.4 * X[:, 3] - 0.2 * X[:, 10] + 0.1 * X[:, 24] + rng.normal(0, 0.05, max_rows)).astype(np.float32)
    y_clf = np.digitize(y_reg, np.quantile(y_reg, [0.25, 0.5, 0.75])).astype(np.int64)
    if joint_targets:
        targets = .4 * X[:, :7] - .2 * X[:, 7:14] + .1 * X[:, 21:28]
        targets[:, 3] = y_reg
        y_reg = targets
    return X, y_reg, y_clf, f"synthetic_fallback ({max_rows} rows)"


def _autocast_ctx(device: torch.device, dtype_str: str):
    if device.type != "cuda" or dtype_str in ("fp32", "fp16-cast"):
        return torch.amp.autocast(device.type, enabled=False)
    dt = torch.float16 if dtype_str == "fp16" else torch.bfloat16
    return torch.amp.autocast(device.type, dtype=dt, enabled=True)


def _make_fast_controls_recipe(cast_dtype: torch.dtype, average_estimators: bool = True):
    import sdm.processing as sp

    reg_out = [sp.SortQuantiles()]
    if average_estimators:
        reg_out.append(sp.AverageEstimators(trim_fraction=0.2))
    clf_out = [sp.AverageEstimators(), sp.Softmax()] if average_estimators else [sp.Softmax()]
    return sp.Recipe(
        features=[
            sp.StypeDispatch(
                numerical=[
                    sp.Standardize(eps=1e-6),
                    sp.Clip(-10.0, 10.0),
                ]
            ),
            sp.Cast(cast_dtype),
        ],
        target=[
            sp.StypeDispatch(
                categorical=[sp.AlignCategories(sort_by="value")],
                numerical=[sp.Standardize(eps=1e-6)],
            )
        ],
        output=sp.TaskDispatch(classification=clf_out, regression=reg_out),
    )


def benchmark_kumo(
    X: np.ndarray,
    y_reg: np.ndarray,
    y_clf: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    import sdm

    results: List[Dict[str, Any]] = []

    configs = [
        # (size, task, n_ctx, batch_q, num_est, dtype, recipe_mode, measure_uncached)
        ("small", "regression", 64, 1, 1, "fp16", "default", True),
        ("small", "regression", 128, 1, 1, "fp16", "default", True),
        ("small", "regression", 256, 1, 1, "fp16", "default", True),
        ("small", "regression", 512, 1, 1, "fp16", "default", False),
        ("small", "regression", 1024, 1, 1, "fp16", "default", False),
        ("small", "regression", 256, 8, 1, "fp16", "default", False),
        ("small", "regression", 256, 32, 1, "fp16", "default", False),
        ("small", "regression", 256, 1, 2, "fp16", "default", False),
        ("small", "regression", 256, 1, 4, "fp16", "default", False),
        ("small", "regression", 256, 1, 1, "bf16", "default", False),
        ("small", "regression", 256, 1, 1, "fp32", "default", False),
        # Fast controls recipes (no float64/PowerTransform/RankGaussian overhead + native fp16 weights)
        ("small", "regression", 128, 1, 1, "fp16-cast", "fast", True),
        ("small", "regression", 256, 1, 1, "fp16-cast", "fast", True),
        # 7-DOF simultaneous batched target inference: [7, N_ctx, D] -> [7, 1, 999] in ONE pass!
        ("small", "regression", 128, 1, 7, "fp16-cast", "fast-7dof", False),
        ("small", "regression", 256, 1, 7, "fp16-cast", "fast-7dof", False),
        ("small", "classification", 256, 1, 1, "fp16", "default", True),
        ("small", "classification", 256, 1, 4, "fp16", "default", False),
        ("small", "classification", 256, 1, 1, "fp16-cast", "fast", False),
        ("medium", "regression", 128, 1, 1, "fp16", "default", False),
        ("medium", "regression", 256, 1, 1, "fp16", "default", True),
        ("medium", "regression", 512, 1, 1, "fp16", "default", False),
        ("medium", "regression", 256, 1, 1, "fp16-cast", "fast", False),
        ("medium", "classification", 256, 1, 1, "fp16", "default", False),
    ]

    # Group by (size, task) so we load each checkpoint once
    by_model: Dict[Tuple[str, str], List[Tuple]] = {}
    for cfg in configs:
        by_model.setdefault((cfg[0], cfg[1]), []).append(cfg)

    for (size, task), group in by_model.items():
        _reset_gpu_stats(device)
        t_load0 = time.perf_counter()
        model = sdm.models.KumoTabular(task=task, size=size, pretrained=True, device=device)
        model.eval()
        _gpu_sync(device)
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n[KumoTabular {size}/{task}] params={n_params/1e6:.2f}M load={load_ms:.0f}ms", flush=True)

        y_all = y_reg if task == "regression" else y_clf
        for (_, _, n_ctx, b_q, n_est, dtype_str, recipe_mode, do_uncached) in group:
            _reset_gpu_stats(device)
            xc = torch.from_numpy(X[:n_ctx]).to(device=device)
            yc = torch.from_numpy(y_all[:n_ctx]).unsqueeze(-1).to(device=device)
            xq = torch.from_numpy(X[n_ctx : n_ctx + b_q]).to(device=device)
            if task == "classification":
                yc = yc.long()

            rec: Dict[str, Any] = {
                "family": f"KumoTabular-{size}",
                "task": task,
                "params_m": round(n_params / 1e6, 2),
                "device": str(device),
                "dtype": dtype_str,
                "recipe": recipe_mode,
                "n_ctx": n_ctx,
                "batch_q": b_q,
                "num_estimators": n_est,
                "load_ms": round(load_ms, 1),
            }
            try:
                recipe = None
                fit_num_est: Optional[int] = n_est
                if dtype_str == "fp16-cast" and device.type == "cuda":
                    model.half()
                    recipe = _make_fast_controls_recipe(
                        torch.float16, average_estimators=(recipe_mode != "fast-7dof")
                    )
                    yc_cast = yc.half() if task == "regression" else yc
                    if recipe_mode == "fast-7dof":
                        # Leading dim 7 = 7 independent joint targets evaluated simultaneously
                        xc_run = xc.unsqueeze(0).expand(7, -1, -1).contiguous()
                        yc_run = yc_cast.unsqueeze(0).expand(7, -1, -1).contiguous()
                        xq_run = xq.unsqueeze(0).expand(7, -1, -1).contiguous()
                        fit_num_est = None
                    else:
                        xc_run, yc_run, xq_run = xc, yc_cast, xq
                else:
                    model.float()
                    xc_run, yc_run, xq_run = xc, yc, xq

                # Warmup + measure cached fit()
                with _autocast_ctx(device, dtype_str):
                    model.fit(
                        xc_run,
                        yc_run,
                        recipe=recipe,
                        num_estimators=fit_num_est,
                        estimator_batch_size=None,
                    )
                _gpu_sync(device)

                fit_times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    with _autocast_ctx(device, dtype_str):
                        model.fit(
                            xc_run,
                            yc_run,
                            recipe=recipe,
                            num_estimators=fit_num_est,
                            estimator_batch_size=None,
                        )
                    _gpu_sync(device)
                    fit_times.append(time.perf_counter() - t0)
                rec["fit_cache_ms"] = round(float(np.median(fit_times)) * 1000.0, 3)

                # Warmup cached predict()
                with _autocast_ctx(device, dtype_str):
                    out_sample = model.predict(xq_run)
                _gpu_sync(device)
                rec["output_shape"] = list(out_sample.numerical.shape) if hasattr(out_sample, "numerical") else None

                # Timed cached predict()
                pred_times = []
                n_iters = 20 if size == "small" else 12
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    with _autocast_ctx(device, dtype_str):
                        _ = model.predict(xq_run)
                    _gpu_sync(device)
                    pred_times.append(time.perf_counter() - t0)
                rec["cached_predict"] = _summarize_ms(pred_times)

                if do_uncached:
                    unc_times = []
                    for _ in range(6):
                        t0 = time.perf_counter()
                        with _autocast_ctx(device, dtype_str):
                            _ = model(
                                xc_run,
                                yc_run,
                                xq_run,
                                recipe=recipe,
                                num_estimators=fit_num_est,
                                estimator_batch_size=None,
                            )
                        _gpu_sync(device)
                        unc_times.append(time.perf_counter() - t0)
                    rec["uncached_forward"] = _summarize_ms(unc_times)

                if dtype_str == "fp16-cast":
                    model.float()

                rec["peak_vram_mb"] = round(_peak_vram_mb(device) or 0.0, 1)
                rec["rss_mb"] = round(_rss_mb(), 1)
                rec["status"] = "ok"
                print(
                    f"  N={n_ctx:4d} B={b_q:2d} E={n_est} {dtype_str:9s} [{recipe_mode:9s}] | "
                    f"fit={rec['fit_cache_ms']:6.1f}ms  pred_p50={rec['cached_predict']['p50_ms']:6.2f}ms  "
                    f"pred_p99={rec['cached_predict']['p99_ms']:6.2f}ms  vram={rec['peak_vram_mb']:6.1f}MB  "
                    f"out={rec['output_shape']}"
                    + (f"  uncached_p50={rec['uncached_forward']['p50_ms']:6.1f}ms" if do_uncached else ""),
                    flush=True,
                )
            except Exception as exc:
                rec["status"] = f"error: {type(exc).__name__}: {exc}"
                print(f"  ERROR N={n_ctx} B={b_q} E={n_est} {dtype_str} [{recipe_mode}]: {rec['status']}", flush=True)
                try:
                    model.float()
                except Exception:
                    pass
            results.append(rec)

        del model
        _reset_gpu_stats(device)
    return results


def benchmark_seldon_mini(X, y_reg, y_clf, device):
    """Time context encoding and complete cached query batches separately."""
    from experiments.icl_dynamics.models import _seldon_preprocess
    from neuralk_oss.model.seldon import Seldon

    device = torch.device(device)
    # (context rows, query rows, target count, targets per encode/predict)
    configs = {
        "seldon-mini-regressor": [(n, 1, 1, 1) for n in (64, 128, 256, 512)]
                                 + [(256, 8, 1, 1), (256, 1, 7, 3), (256, 1, 4, 4)],
        "seldon-mini-classifier": [(128, 1, 1, 1), (256, 1, 1, 1)],
    }
    results = []
    print(f"{'Checkpoint':<23} {'Context':>7} {'Queries':>7} {'Targets':>7} {'Per batch':>9} "
          f"{'Fit ms':>10} {'P50 ms':>10} {'P95 ms':>10} {'P99 ms':>10} {'Peak MiB':>9}", flush=True)
    for checkpoint, cases in configs.items():
        regression = checkpoint.endswith("regressor")
        model = Seldon.from_pretrained(checkpoint, device="cpu")
        try:
            model.to(device).eval()
            for n, batch_q, count, batch_targets in cases:
                _reset_gpu_stats(device)
                xc, xq = _seldon_preprocess(X[:n], X[n:n + batch_q])
                x = torch.as_tensor(xc, device=device)
                q = torch.as_tensor(xq, device=device)
                if regression:
                    # Single-target corpora can still measure a replicated-target workload.
                    if y_reg.ndim == 1:
                        labels = np.tile(y_reg[:n, None], (1, count))
                    else:
                        labels = y_reg[:n, 3:4] if count == 1 else y_reg[:n, :count]
                    labels = labels.astype(np.float64)
                    scale = labels.std(axis=0)
                    labels = ((labels - labels.mean(axis=0)) / np.where(scale > 0, scale, 1.)).astype(np.float32)
                else:
                    _, labels = np.unique(y_clf[:n], return_inverse=True)
                    labels = labels[:, None]
                targets = torch.as_tensor(labels.T, device=device)
                groups = [(x.expand(len(t), -1, -1), t, q.expand(len(t), -1, -1))
                          for t in targets.split(batch_targets)]
                with torch.inference_mode(), _autocast_ctx(device, "fp16"):
                    # Warm both stages without retaining a second copy of any context.
                    for c, t, query in groups:
                        ctx = model.encode_context(c, t)
                        model.predict_query(query, ctx, chunk_size=256)
                        del ctx
                    _gpu_sync(device)
                    start = time.perf_counter()
                    contexts = [model.encode_context(c, t) for c, t, _ in groups]
                    _gpu_sync(device)
                    fit_ms = (time.perf_counter() - start) * 1000
                    times = []
                    for _ in range(20):
                        start = time.perf_counter()
                        for (_, _, query), ctx in zip(groups, contexts):
                            model.predict_query(query, ctx, chunk_size=256)
                        _gpu_sync(device)
                        times.append(time.perf_counter() - start)
                    del contexts, ctx
                stats = _summarize_ms(times)
                peak = _peak_vram_mb(device)
                if peak is not None and peak > 600:
                    raise RuntimeError(f"Seldon exceeded the CUDA memory budget: {peak:.1f} MiB")
                recipe = "1-target" if count == 1 else f"{count}-dof-batched"
                results.append(dict(family=checkpoint, task="regression" if regression else "classification",
                                    recipe=recipe, device=str(device), n_ctx=n, n_features=x.shape[1],
                                    batch_q=batch_q, n_targets=count, batch_targets=batch_targets,
                                    replicated_targets=count > 1 and y_reg.ndim == 1,
                                    fit_ms=fit_ms, fit_cache_ms=fit_ms, cached_predict=stats,
                                    predict_p50_ms=stats["p50_ms"], predict_p95_ms=stats["p95_ms"],
                                    predict_p99_ms=stats["p99_ms"], peak_vram_mb=peak, status="ok"))
                memory = f"{peak:.1f}" if peak is not None else "n/a"
                print(f"{checkpoint:<23} {n:7} {batch_q:7} {count:7} {batch_targets:9} "
                      f"{fit_ms:10.2f} {stats['p50_ms']:10.2f} {stats['p95_ms']:10.2f} "
                      f"{stats['p99_ms']:10.2f} {memory:>9}", flush=True)
        finally:
            model.cpu()
    return results


def benchmark_tabicl(
    X: np.ndarray,
    y_reg: np.ndarray,
    y_clf: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    from huggingface_hub import hf_hub_download
    from tabicl import TabICLClassifier, TabICLRegressor

    results: List[Dict[str, Any]] = []
    ckpt_reg = hf_hub_download("jingang/TabICL", "tabicl-regressor-v2-20260212.ckpt", local_files_only=True)
    ckpt_clf = hf_hub_download("jingang/TabICL", "tabicl-classifier-v2-20260212.ckpt", local_files_only=True)

    configs = [
        ("regression", 64, 1, 1, True),
        ("regression", 128, 1, 1, True),
        ("regression", 256, 1, 1, True),
        ("regression", 512, 1, 1, True),
        ("regression", 256, 8, 1, True),
        ("regression", 256, 1, 2, True),
        ("regression", 256, 1, 4, True),
        ("regression", 256, 1, 1, False),  # uncached comparison
        ("classification", 256, 1, 1, True),
        ("classification", 256, 1, 4, True),
    ]

    for task, n_ctx, b_q, n_est, kv_cache in configs:
        _reset_gpu_stats(device)
        xc = X[:n_ctx]
        yc = y_reg[:n_ctx] if task == "regression" else y_clf[:n_ctx]
        xq = X[n_ctx : n_ctx + b_q]

        rec: Dict[str, Any] = {
            "family": "TabICLv2",
            "task": task,
            "device": str(device),
            "dtype": "amp",
            "n_ctx": n_ctx,
            "batch_q": b_q,
            "num_estimators": n_est,
            "kv_cache": kv_cache,
        }
        try:
            cls = TabICLRegressor if task == "regression" else TabICLClassifier
            ckpt = ckpt_reg if task == "regression" else ckpt_clf
            est = cls(
                n_estimators=n_est,
                kv_cache=kv_cache,
                model_path=ckpt,
                allow_auto_download=False,
                device=device,
                use_amp=True,
                batch_size=n_est,
                verbose=False,
            )
            t0 = time.perf_counter()
            est.fit(xc, yc)
            _gpu_sync(device)
            rec["fit_cache_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)

            # Warmup predict
            _ = est.predict(xq)
            _gpu_sync(device)

            pred_times = []
            for _ in range(12):
                t0 = time.perf_counter()
                _ = est.predict(xq)
                _gpu_sync(device)
                pred_times.append(time.perf_counter() - t0)
            rec["cached_predict"] = _summarize_ms(pred_times)
            rec["peak_vram_mb"] = round(_peak_vram_mb(device) or 0.0, 1)
            rec["rss_mb"] = round(_rss_mb(), 1)
            rec["status"] = "ok"
            print(
                f"[TabICLv2/{task:14s}] N={n_ctx:4d} B={b_q:2d} E={n_est} kv={str(kv_cache):5s} | "
                f"fit={rec['fit_cache_ms']:6.1f}ms  pred_p50={rec['cached_predict']['p50_ms']:6.2f}ms  "
                f"pred_p99={rec['cached_predict']['p99_ms']:6.2f}ms  vram={rec['peak_vram_mb']:6.1f}MB",
                flush=True,
            )
            del est
        except Exception as exc:
            rec["status"] = f"error: {type(exc).__name__}: {exc}"
            print(f"[TabICLv2/{task}] ERROR: {rec['status']}", flush=True)
        results.append(rec)
        _reset_gpu_stats(device)
    return results


class _MicroResMLP(nn.Module):
    """~10K-param student MLP outputting 3 quantiles (q10, q50, q90) for 100-240 Hz controls."""

    def __init__(self, in_dim: int = 48, hidden: int = 64, out_dim: int = 3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.inp(x))
        h = h + self.act(self.fc2(self.act(self.fc1(h))))
        return self.head(h)


class _TabMTiny(nn.Module):
    """~50K-param BatchEnsemble k=4 TabM-style student with built-in ensemble uncertainty."""

    def __init__(self, in_dim: int = 48, hidden: int = 96, out_dim: int = 3, k: int = 4):
        super().__init__()
        self.k = k
        self.r1 = nn.Parameter(torch.ones(k, in_dim))
        self.s1 = nn.Parameter(torch.ones(k, hidden))
        self.fc1 = nn.Linear(in_dim, hidden)
        self.r2 = nn.Parameter(torch.ones(k, hidden))
        self.s2 = nn.Parameter(torch.ones(k, hidden))
        self.fc2 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, out_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> (B, K, D)
        h = x[:, None, :] * self.r1[None, :, :]
        h = self.act(self.fc1(h) * self.s1[None, :, :])
        h = h * self.r2[None, :, :]
        h = self.act(self.fc2(h) * self.s2[None, :, :])
        return self.head(h).mean(dim=1)


def benchmark_tier0_and_students(
    X: np.ndarray,
    y_reg: np.ndarray,
    device: torch.device,
) -> List[Dict[str, Any]]:
    import lightgbm as lgb
    import onnxruntime as ort
    from sklearn.linear_model import Ridge

    results: List[Dict[str, Any]] = []
    n_fit = 512
    X_tr, y_tr = X[:n_fit], y_reg[:n_fit]
    X_q1 = X[n_fit : n_fit + 1]
    X_q8 = X[n_fit : n_fit + 8]

    # 1. Ridge (CPU)
    ridge = Ridge(alpha=1.0).fit(X_tr, y_tr)
    for b_q, xq in ((1, X_q1), (8, X_q8)):
        _ = ridge.predict(xq)
        ts = []
        for _ in range(500):
            t0 = time.perf_counter()
            _ = ridge.predict(xq)
            ts.append(time.perf_counter() - t0)
        results.append(
            {
                "family": "Ridge (Tier-0)",
                "task": "regression",
                "device": "cpu",
                "batch_q": b_q,
                "params_m": round(X.shape[1] / 1e6, 5),
                "cached_predict": _summarize_ms(ts),
                "status": "ok",
            }
        )

    # 2. Compact LightGBM (depth 5, 100 trees, single-thread deterministic CPU)
    gbm = lgb.LGBMRegressor(
        n_estimators=100, max_depth=5, num_leaves=24, n_jobs=1, verbosity=-1, random_state=0
    )
    gbm.fit(X_tr, y_tr)
    for b_q, xq in ((1, X_q1), (8, X_q8)):
        _ = gbm.predict(xq)
        ts = []
        for _ in range(300):
            t0 = time.perf_counter()
            _ = gbm.predict(xq)
            ts.append(time.perf_counter() - t0)
        results.append(
            {
                "family": "LightGBM-100x5 (Tier-0/2A)",
                "task": "regression",
                "device": "cpu-1t",
                "batch_q": b_q,
                "params_m": 0.0,
                "cached_predict": _summarize_ms(ts),
                "status": "ok",
            }
        )

    # 3. Micro-ResMLP & TabM-tiny (PyTorch CPU, PyTorch CUDA, ONNX Runtime CPU)
    with tempfile.TemporaryDirectory() as td:
        for name, net in (
            ("Micro-ResMLP (Tier-2A)", _MicroResMLP(X.shape[1], 64, 3)),
            ("TabM-tiny-k4 (Tier-2A)", _TabMTiny(X.shape[1], 96, 3, k=4)),
        ):
            net.eval()
            n_params = sum(p.numel() for p in net.parameters())

            # Export ONNX for ORT CPU timing
            onnx_path = Path(td) / f"{name.split()[0]}.onnx"
            dummy = torch.from_numpy(X_q1)
            torch.onnx.export(
                net,
                dummy,
                str(onnx_path),
                input_names=["x"],
                output_names=["y"],
                dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}},
                opset_version=17,
                dynamo=False,
            )
            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            ort_sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

            for b_q, xq in ((1, X_q1), (8, X_q8)):
                # PyTorch CPU
                xt_cpu = torch.from_numpy(xq)
                with torch.inference_mode():
                    _ = net(xt_cpu)
                    ts = []
                    for _ in range(500):
                        t0 = time.perf_counter()
                        _ = net(xt_cpu)
                        ts.append(time.perf_counter() - t0)
                results.append(
                    {
                        "family": f"{name} [Torch CPU]",
                        "task": "regression",
                        "device": "cpu",
                        "batch_q": b_q,
                        "params_m": round(n_params / 1e6, 4),
                        "cached_predict": _summarize_ms(ts),
                        "status": "ok",
                    }
                )

                # ONNX Runtime CPU (1 thread)
                _ = ort_sess.run(None, {"x": xq})
                ts = []
                for _ in range(500):
                    t0 = time.perf_counter()
                    _ = ort_sess.run(None, {"x": xq})
                    ts.append(time.perf_counter() - t0)
                results.append(
                    {
                        "family": f"{name} [ORT CPU-1t]",
                        "task": "regression",
                        "device": "cpu-1t",
                        "batch_q": b_q,
                        "params_m": round(n_params / 1e6, 4),
                        "cached_predict": _summarize_ms(ts),
                        "status": "ok",
                    }
                )

                # PyTorch CUDA
                if device.type == "cuda":
                    net_gpu = net.to(device)
                    xt_gpu = torch.from_numpy(xq).to(device)
                    with torch.inference_mode():
                        _ = net_gpu(xt_gpu)
                        _gpu_sync(device)
                        ts = []
                        for _ in range(500):
                            t0 = time.perf_counter()
                            _ = net_gpu(xt_gpu)
                            _gpu_sync(device)
                            ts.append(time.perf_counter() - t0)
                    results.append(
                        {
                            "family": f"{name} [Torch CUDA]",
                            "task": "regression",
                            "device": str(device),
                            "batch_q": b_q,
                            "params_m": round(n_params / 1e6, 4),
                            "cached_predict": _summarize_ms(ts),
                            "status": "ok",
                        }
                    )
                    net.to("cpu")

    print("\n[Tier-0 & Tier-2A Control Student Latency (B=1)]", flush=True)
    for r in results:
        if r["batch_q"] == 1:
            cp = r["cached_predict"]
            print(f"  {r['family']:40s} p50={cp['p50_ms']:6.3f}ms  p99={cp['p99_ms']:6.3f}ms", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm-parquet",
        type=Path,
        default=REPO_ROOT / ".local-data/phase1/arm_samples.parquet",
    )
    parser.add_argument(
        "--output-json", "--output",
        type=Path,
    )
    parser.add_argument("--only-seldon", action="store_true", help="Run only the Seldon-Mini benchmarks")
    args = parser.parse_args()
    if args.output_json is None:
        filename = "e1_seldon_mini.json" if args.only_seldon else "e1_benchmark.json"
        args.output_json = REPO_ROOT / ".local-data/phase1" / filename

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y_reg, y_clf, data_src = _load_real_or_synthetic_data(args.arm_parquet, joint_targets=True)
    print(f"=== E1 Jetson Orin Offline Benchmark (HF_HUB_OFFLINE={os.environ['HF_HUB_OFFLINE']}) ===")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}) | Data: {data_src}")

    report = {
        "created_at_unix": time.time(),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "data_source": data_src,
        "n_features": int(X.shape[1]),
    }
    if not args.only_seldon:
        single = y_reg[:, 3] if y_reg.ndim == 2 else y_reg
        report["kumo"] = benchmark_kumo(X, single, y_clf, device)
        report["tabicl"] = benchmark_tabicl(X, single, y_clf, device)
        report["baselines_and_students"] = benchmark_tier0_and_students(X, single, device)
    report["seldon_mini"] = benchmark_seldon_mini(X, y_reg, y_clf, device)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved E1 benchmark report to {args.output_json}")


if __name__ == "__main__":
    main()
