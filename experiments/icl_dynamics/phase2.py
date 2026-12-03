"""Shared corpus reader, split planner, and model evaluation for E2 and E3."""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse
from collections import defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .extract_proprio_tables import DEFAULT_LOADED_URDF, DEFAULT_PROD_URDF, REPO_ROOT
from .models import (CalibratedPhysicsAdapter, KumoTabularAdapter, LightGBMAdapter, MLPAdapter,
                     PredictionResult, SeldonMiniAdapter, TabICLv2Adapter, select_context_indices)
from .urdf_dynamics import URDFArmDynamics


PHASE1 = REPO_ROOT / ".local-data/phase1"
DEFAULT_URDF = Path("/home/benson/evo_ws/src/evo/packages/evo_description/urdf/evo_v3/production.urdf")
DIRECT = ("analytical_raw", "calibrated_physics", "ridge_full", "lgbm", "mlp_direct",
          "kumo_s_fast", "kumo_m_fast", "tabicl_v2", "seldon_mini")
ABLATION = ("calibrated_physics", "lgbm", "kumo_s_fast", "tabicl_v2", "seldon_mini")
TRANSFER = ("calibrated_physics", "lgbm", "mlp_direct", "kumo_s_fast", "kumo_m_fast", "tabicl_v2", "seldon_mini")
PALM = ("palm_x", "palm_y", "palm_z")
HISTORY = ("approach_sign", "dq_hist_20ms", "dq_hist_100ms", "dq_hist_300ms", "vel_rms_100ms")


def joints(*prefixes):
    return [f"{prefix}_{j}" for prefix in prefixes for j in range(7)]


def read_index(path, target, eras, low_speed=False):
    """Keep the Parquet row number through all filters. Load wide features in a second pass."""
    labels = joints(target)
    meta = ["episode_id", "side", "era", "stamp_s", "is_low_speed", "is_known_freespace",
            "jaw_q", "jaw_dq", "palm_z", "t_rotor_0", *joints("q")]
    parts = []
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=meta + labels, batch_size=65536):
        d = batch.to_pandas()
        d.index += offset
        offset += len(d)
        ok = d.era.isin(eras) & np.isfinite(d[labels + joints("q") + ["stamp_s"]]).all(axis=1)
        if low_speed:
            ok &= d.is_low_speed
        parts.append(d.loc[ok, meta])
    frame = pd.concat(parts)
    for col in ("era", "side", "episode_id"):
        frame[col] = frame[col].astype("category")
    return frame


def read_selected(path, ids, columns):
    ids = np.unique(ids)
    parts = []
    offset = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=sorted(set(columns)), batch_size=32768):
        lo, hi = np.searchsorted(ids, [offset, offset + len(batch)])
        if hi > lo:
            ix = ids[lo:hi]
            d = batch.take(ix - offset).to_pandas()
            d.index = ix
            parts.append(d)
        offset += len(batch)
    return pd.concat(parts)


def diverse_episodes(frame, n):
    # Chronological order also orders numbered MCAP segments 9, 10, 11 correctly.
    first = frame.groupby("episode_id", observed=True).stamp_s.min().sort_values(kind="stable")
    positions = np.linspace(0, len(first) - 1, min(n, len(first)), dtype=int)
    return first.index[positions].tolist()


def episode_split(pool, held):
    """Exclude held episodes and overlapping recording windows (e.g. duplicate October bags)."""
    query = pool[pool.episode_id.isin(held)]
    context = pool[~pool.episode_id.isin(held)]
    for _, block in query.groupby("episode_id", observed=True):
        context = context[~context.stamp_s.between(block.stamp_s.min(), block.stamp_s.max())]
    if context.empty or query.empty:
        raise ValueError(f"Empty episode split for {held}")
    return context, query


def query_sample(frame, limit):
    """Systematic time sample after splitting, with at least one row per episode if possible."""
    if frame.empty:
        raise ValueError("Empty query split")
    ordered = frame.sort_values(["episode_id", "stamp_s"])
    if len(ordered) <= limit:
        return ordered
    groups = [g for _, g in ordered.groupby("episode_id", observed=True, sort=False)]
    sizes = np.array([len(g) for g in groups])
    # Allocate the cap equally across recordings, redistributing unused slots.
    quota = np.zeros(len(groups), int)
    while quota.sum() < limit:
        eligible = np.flatnonzero(quota < sizes)
        remaining = limit - quota.sum()
        take = eligible[:remaining]
        quota[take] = np.minimum(sizes[take], quota[take] + max(1, remaining // len(eligible)))
    return pd.concat([g.iloc[np.linspace(0, len(g)-1, n, dtype=int)]
                      for n, g in zip(quota, groups) if n])


def context_ids(pool, count, seed, method="uniform", query=None, strata=None):
    if len(pool) < count:
        raise ValueError(f"Need {count} context rows, found {len(pool)}")
    idx = select_context_indices(pool, count, method, seed=seed, query=query, strata=strata)
    return pool.index.to_numpy()[idx]


@dataclass
class Trial:
    suite: str
    split: str
    context: np.ndarray
    query: np.ndarray
    models: tuple
    features: tuple
    variant: str = "state"
    selection: str = "uniform"
    residual: bool = False
    details: dict = field(default_factory=dict)


@lru_cache(maxsize=4)
def _dynamics(path, side):
    # Phase 1 used the serial chain for parity with the production KDL baseline.
    return URDFArmDynamics(path, side, include_subtree_masses=False)


def kinematics(frame, path):
    sides = frame.side.unique()
    if len(sides) != 1:
        raise ValueError("A query block must contain exactly one arm")
    return _dynamics(path, sides[0]).compute(frame[joints("q")].to_numpy(),
                                             carriage_m=frame.carriage_m.fillna(.3).to_numpy(),
                                             finger_rad=frame.jaw_q.fillna(0.).to_numpy())


def parser_for(name):
    p = argparse.ArgumentParser(description=name.replace("_", " "))
    p.add_argument("--arm-parquet", type=Path, default=PHASE1 / "arm_samples.parquet")
    p.add_argument("--output-json", type=Path, default=PHASE1 / f"{name}_results.json")
    p.add_argument("--urdf", type=Path, default=DEFAULT_PROD_URDF)
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--seed", default=42, type=int)
    p.add_argument("--query-rows", type=int, help="Systematic query sample per split (default 256, quick 24)")
    p.add_argument("--quick", action="store_true", help="Exercise all suites with raw physics and Ridge")
    p.add_argument("--models", type=model_names, help="Comma-separated model names to run on eligible splits")
    return p


def model_names(value):
    names = tuple(dict.fromkeys(name.strip() for name in value.split(",")))
    if "" in names:
        raise argparse.ArgumentTypeError("Expected comma-separated model names")
    return names


def _adapters(seed, device):
    return {
        "calibrated_physics": CalibratedPhysicsAdapter(),
        "ridge_full": CalibratedPhysicsAdapter("full_ridge"),
        "lgbm": LightGBMAdapter(seed),
        "mlp_direct": MLPAdapter(seed),
        "kumo_s_fast": KumoTabularAdapter(seed=seed, device=device),
        "kumo_s_default": KumoTabularAdapter(recipe_mode="default", seed=seed, device=device),
        "kumo_m_fast": KumoTabularAdapter(size="medium", seed=seed, device=device),
        "tabicl_v2": TabICLv2Adapter(seed=seed, device=device),
        "seldon_mini": SeldonMiniAdapter(device=device, seed=seed),
    }


def _population(rows):
    counts = rows.groupby(["era", "side", "episode_id"], observed=True).size()
    return dict(n=len(rows), episodes={"/".join(key): int(n) for key, n in counts.items()},
                stamp_s=[float(rows.stamp_s.min()), float(rows.stamp_s.max())],
                row_id_sha256=hashlib.sha256(rows.index.to_numpy(dtype="<i8").tobytes()).hexdigest())


def evaluate(args, trials, target, scoring_columns, raw_predict, score):
    """Fit once per identical context, model and feature set. Only score() receives query labels."""
    import torch
    from threadpoolctl import threadpool_limits

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    adapters = _adapters(args.seed, device)
    selected = getattr(args, "models", None)
    if selected:
        unknown = set(selected).difference(name for t in trials for name in t.models)
        if unknown:
            raise ValueError(f"Unavailable model(s) for this experiment: {', '.join(sorted(unknown))}")
        trials = [replace(t, models=tuple(name for name in t.models if name in selected))
                  for t in trials if any(name in selected for name in t.models)]
    ids = np.unique(np.concatenate([ids for t in trials for ids in (t.context, t.query)]))
    labels = joints(target)
    columns = set(labels + ["side", "era", "episode_id", "stamp_s", "jaw_q", "carriage_m"])
    columns.update(scoring_columns)
    for t in trials:
        columns.update(t.features)
    data = read_selected(args.arm_parquet, ids, columns)
    groups = defaultdict(list)
    report = dict(dataset=str(args.arm_parquet), production_urdf=str(args.urdf),
                  loaded_urdf=str(args.loaded_urdf) if hasattr(args, "loaded_urdf") else None,
                  offline=True, quick=args.quick, seed=args.seed, device=device,
                  query_limit=args.query_rows, features={}, splits=[], results=[])
    for i, t in enumerate(trials):
        if len(np.intersect1d(t.context, t.query)):
            raise ValueError(f"Context and query share rows in {t.split}")
        if t.features not in report["features"].values():
            report["features"][str(len(report["features"]))] = t.features
        feature_id = next(k for k, v in report["features"].items() if v == t.features)
        report["splits"].append(dict(suite=t.suite, split=t.split, variant=t.variant,
                                     selection=t.selection, formulation="residual" if t.residual else "direct",
                                     features=feature_id, context=_population(data.loc[t.context]),
                                     query=_population(data.loc[t.query]), **t.details))
        models = t.models
        if args.quick and not selected:
            # The smoke run uses Ridge for residual and context-selection paths as well.
            models = tuple(m for m in models if m in ("analytical_raw", "calibrated_physics")) or ("ridge_full",)
        for name in models:
            temp_basis = name == "calibrated_physics" and t.suite == "3.3" and "t_rotor_0" in t.features
            groups[name, t.features, t.context.tobytes(), t.residual, temp_basis].append(i)

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for (name, features, _, residual, temp_basis), members in groups.items():
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            first = trials[members[0]]
            c = data.loc[first.context]
            query_ids = np.unique(np.concatenate([trials[i].query for i in members]))
            q = data.loc[query_ids]
            xc, xq, y = c[list(features)], q[list(features)], c[labels].to_numpy()
            offset = 0.
            base_ms = 0.
            if residual:
                base = adapters["calibrated_physics"].fit_predict(xc, y, pd.concat([xc, xq]))
                y = y - base.pred[:len(c)]
                offset = base.pred[len(c):]
                base_ms = base.fit_ms + base.predict_ms
            if name == "analytical_raw":
                result = PredictionResult(raw_predict(q[["side", *features]]))
            else:
                adapter = CalibratedPhysicsAdapter(temperature_basis=True) if temp_basis else adapters[name]
                result = adapter.fit_predict(xc, y, xq)
            peak = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None
            for i in members:
                t = trials[i]
                ix = np.searchsorted(query_ids, t.query)
                def rebased(values):
                    return None if values is None else (values + offset)[ix]
                pred = PredictionResult(*(rebased(v) for v in (result.pred, result.q10, result.q50, result.q90)))
                metrics = score(t, data.loc[t.query], pred, name)
                report["results"].append(dict(split_id=i, model=name, metrics=metrics,
                                              fit_ms=result.fit_ms, predict_ms=result.predict_ms,
                                              peak_cuda_mib=peak, base_calibration_ms=base_ms,
                                              timed_query_rows=len(q)))
            if device == "cuda":
                torch.cuda.empty_cache()
    return report


def write_report(report, path, metric):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    summary = defaultdict(list)
    for r in report["results"]:
        suite = report["splits"][r["split_id"]]["suite"]
        summary[suite, r["model"]].append(r["metrics"][metric])
    print(f"{'Suite':<6} {'Model':<20} {'Cases':>6}  Mean {metric}")
    for (suite, model), vals in sorted(summary.items()):
        print(f"{suite:<6} {model:<20} {len(vals):>6}  {np.mean(vals):.6g}")
    print(f"Results saved to {path}")
