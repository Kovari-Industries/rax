"""Offline distillation and verification of the unified arm dynamics student.

Outputs 0:7 predict q_cmd - q_actual. Add the median to the target command.
Outputs 7:14 predict tau_meas - gravity_scale * tau_g in free space.
Add the median residual to gravity_scale * tau_g to get the free-space torque.
Subtract that torque from the measured torque before projecting the external wrench.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from scipy.sparse.csgraph import connected_components

from . import models, phase2 as p
from . import run_e2_gravity_sag as sag
from . import run_e3_external_wrench as wrench
from .run_e4_contact_onset import quantile_z
from .e6_data import manifold, recording_ids
from .e6_students import (MicroResMLPQuantile, OnlineRidgeStudent, export_student_json,
                          quantile_pinball_loss)
from .e6_training import tensor


UNIFIED_FEATURES = tuple(p.joints("q", "dq", "ddq", "tau_g", "kp", "kd", "ff", "sag_ana", "temp_max")
                         + ["side_sign"] + p.joints(*p.HISTORY))
UNIFIED_TARGETS = tuple(p.joints("q_err", "tau_free_res"))
SAG, TORQUE = slice(0, 7), slice(7, 14)
GENERAL_ERAS = ("sysid_unloaded", "oct_damiao", "dec_towel")


def fit_gravity_scale(free_df):
    """Fit each joint with zero intercept. Supply only free rows from this training split."""
    gravity = free_df[p.joints("tau_g")].to_numpy(dtype=np.float64)
    torque = free_df[p.joints("tau")].to_numpy(dtype=np.float64)
    if not len(gravity):
        raise ValueError("Gravity fitting needs free-space training rows")
    valid = np.isfinite(gravity) & np.isfinite(torque)
    gravity = np.where(valid, gravity, 0.)
    torque = np.where(valid, torque, 0.)
    energy = (gravity * gravity).sum(axis=0)
    # Keep unit scale for a joint with no gravity excitation.
    scale = np.divide((gravity * torque).sum(axis=0), energy, out=np.ones(7), where=energy > 0)
    return scale.clip(.1, 2.)


def build_unified_frame(df, gravity_scale):
    """Return a new frame. Phase 1 supplies q_err in the telemetry convention."""
    side = df.side.map({"left": 1., "right": -1.})
    if side.isna().any():
        raise ValueError("Expected left or right arm")
    result = df.copy()
    result["side_sign"] = side.astype(np.float32)
    result[p.joints("temp_max")] = np.fmax(df[p.joints("t_rotor")].to_numpy(),
                                           df[p.joints("t_mos")].to_numpy())
    result[p.joints("tau_free_res")] = (df[p.joints("tau")].to_numpy()
                                        - gravity_scale * df[p.joints("tau_g")].to_numpy())
    return result


def compute_conformal_radius(pred_q, y_true, alpha=0.20, mask=None):
    """Return the one-based ceil((n+1)(1-alpha)) order statistic per channel."""
    pred, y = np.asarray(pred_q, dtype=float), np.asarray(y_true, dtype=float)
    if y.ndim != 2 or pred.shape != (*y.shape, 3) or not 0 < alpha < 1:
        raise ValueError("Expected (rows, channels, 3) quantiles, matching labels and 0 < alpha < 1")
    valid = np.isfinite(y)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape == (len(y),):
            mask = mask[:, None]
        if mask.shape not in ((len(y), 1), y.shape):
            raise ValueError("Expected a row mask or a row-by-channel mask")
        valid &= mask
    radii = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        obs = y[valid[:, j], j]
        lo, _, hi = pred[valid[:, j], j].T
        rank = math.ceil((len(obs) + 1) * (1 - alpha))
        if rank > len(obs):
            raise ValueError(f"Too few calibration labels for a finite radius on channel {j}")
        if not np.isfinite([lo, hi]).all() or (lo > hi).any():
            raise ValueError(f"Invalid calibration interval on channel {j}")
        scores = np.maximum(lo - obs, obs - hi)
        radii[j] = max(0., np.partition(scores, rank - 1)[rank - 1])
    return radii


class KumoAdapter(models.KumoTabularAdapter):
    """Use the installed SDM architecture and only its cached Kumo-S weights."""
    def __init__(self, *, device, seed, mode="fast", allow_auto_download=False):
        if allow_auto_download or mode != "fast":
            raise ValueError("Unified distillation requires offline Kumo-S fast")
        from huggingface_hub import hf_hub_download
        from sdm.models import KumoTabular

        super().__init__(size="small", device=device, recipe_mode=mode, seed=seed,
                         chunk_size=256 if device == "cuda" else 32)
        # SDM's pretrained constructor can try the Hub even for config.json.
        path = hf_hub_download("nvidia/Kumo-Tabular", "small/regressor.pt", revision="v1.0.1",
                               local_files_only=True)
        self._model = KumoTabular(task="regression", size="small", pretrained=False, device="cpu")
        (regressor,) = self._model.models.values()
        regressor.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), assign=True)


def _recording_groups(index):
    """Keep paired arms, split trial sessions and duplicate time windows together."""
    registry = index.groupby("episode_id", observed=True).agg(
        era=("era", "first"), start=("stamp_s", "min"), end=("stamp_s", "max"),
        sessions=("trial_session", lambda s: set(s.dropna()) - {""})).reset_index()
    recording = recording_ids(registry).to_numpy()
    rows = list(registry.itertuples())
    edges = [[recording[i] == recording[j] or bool(a.sessions & b.sessions)
              or (a.era == b.era and a.start <= b.end and b.start <= a.end)
              for j, b in enumerate(rows)] for i, a in enumerate(rows)]
    _, groups = connected_components(np.asarray(edges), directed=False)
    return index.episode_id.map(dict(zip(registry.episode_id, groups))).astype(int)


def _read_index(path):
    """Assign splits before loading the wide table or drawing teacher supports."""
    meta = ["era", "side", "episode_id", "trial_session", "stamp_s", "is_low_speed",
            "is_known_freespace", "palm_z", "jaw_q", "jaw_dq", "t_rotor_0"]
    parts, offset = [], 0
    for batch in pq.ParquetFile(path).iter_batches(columns=meta + p.joints("q", "q_err", "tau", "tau_g")):
        df = batch.to_pandas()
        df.index += offset
        offset += len(df)
        df = df[df.era.isin((*GENERAL_ERAS, "sysid_305g"))]
        part = df[meta].copy()
        pose_ok = np.isfinite(df[p.joints("q") + ["stamp_s"]]).all(axis=1)
        part["pose_ok"] = pose_ok
        part["low_sag"] = pose_ok & df.is_low_speed & np.isfinite(df[p.joints("q_err")]).all(axis=1)
        part["torque_ok"] = pose_ok & np.isfinite(df[p.joints("tau", "tau_g")]).all(axis=1)
        parts.append(part)
    index = pd.concat(parts)
    for col in ("era", "side", "episode_id", "trial_session"):
        index[col] = index[col].astype("category")
    index["group"] = _recording_groups(index)
    proxy = wrench.october_proxy(index)
    index["cool"] = False
    index["hot"] = False
    thresholds = {}
    for side, arm in proxy.groupby("side", observed=True):
        cool, hot = arm.t_rotor_0.quantile([.4, .7])
        hot = max(30., hot)
        index.loc[arm.index, "cool"] = (arm.t_rotor_0 <= cool) & (arm.t_rotor_0 < hot)
        index.loc[arm.index, "hot"] = arm.t_rotor_0 >= hot
        thresholds[side] = dict(cool_max_c=float(cool), hot_min_c=float(hot))
    staging = index.episode_id.astype(str).str.contains(r"__(?:staging|startup)")
    unloaded_free = index.era.eq("sysid_unloaded") & index.is_known_freespace & staging
    index["free"] = index.torque_ok & (index.cool | unloaded_free)
    index["clean"] = index.pose_ok & (index.cool | index.era.isin(("dec_towel", "sysid_unloaded")))
    index["sag"] = index.low_sag & index.clean
    return index, thresholds


def _balanced(rows, limit, seed, *, total=None):
    """Select a bounded, reproducible sample from each era and arm."""
    sample = pd.concat([g.sample(min(limit, len(g)), random_state=seed)
                        for _, g in rows.groupby(["era", "side"], observed=True)])
    if total is not None and len(sample) > total:
        sample = sample.sample(total, random_state=seed)
    return sample


def _thermal_blocks(index, quick):
    """Use the hottest eligible contiguous proxy block per side and recording day."""
    blocks = []
    for side, arm in wrench.october_proxy(index[index.torque_ok]).groupby("side", observed=True):
        candidates = wrench._temperature_blocks(arm, arm[arm.hot], 16 if quick else 128, recent_n=128)
        if not candidates:
            raise ValueError(f"No hot {side} proxy block with 128 past observations")
        by_day = {}
        for query in candidates:
            day = int(query.stamp_s.min() // 86400)
            if day not in by_day or query.t_rotor_0.mean() > by_day[day].t_rotor_0.mean():
                by_day[day] = query
        selected = [max(by_day.values(), key=lambda q: q.t_rotor_0.mean())] if quick else by_day.values()
        for query in selected:
            history = arm[arm.episode_id.eq(query.episode_id.iloc[0]) & (arm.stamp_s < query.stamp_s.min())]
            blocks.append((history.sort_values("stamp_s").tail(128), query))
    if not blocks:
        raise ValueError("Missing October thermal proxy data")
    return blocks


def _calibration_split(pool, seed):
    rng = np.random.default_rng(seed)
    groups = set()
    for era in GENERAL_ERAS:
        available = pool.loc[pool.era.eq(era), "group"].unique()
        # Keep two groups for LOSO, and at least one cool group for distillation.
        keep = 1 if era == "oct_damiao" else 2
        count = min(max(0, len(available) - keep), max(1, len(available) // 5))
        groups.update(rng.permutation(available)[:count])
    is_cal = pool.group.isin(groups)
    if not is_cal.any():
        raise ValueError("No independent calibration group remains after reserving the LOSO folds")
    return pool[~is_cal], pool[is_cal]


def _inputs(df):
    return df.loc[:, UNIFIED_FEATURES].to_numpy(dtype=np.float32)


def _hard_labels(frame, direct):
    """NaN marks an unobserved task. Exclude it from both scaling and pinball."""
    y = frame.loc[:, UNIFIED_TARGETS].to_numpy(dtype=np.float32, copy=True)
    if direct:
        y[:, TORQUE] = frame[p.joints("tau")].to_numpy()
    y[~frame.sag, SAG] = np.nan
    y[~frame.free, TORQUE] = np.nan
    return y


def masked_distillation_loss(pred_q, teacher_q, hard_y, scale):
    """Dense quantile imitation and pinball on observed clean channels only."""
    errors = ((pred_q - teacher_q) / scale[:, None]).abs()
    soft = errors[..., 1].mean() + .5 * errors[..., ::2].mean()
    observed = torch.isfinite(hard_y)
    if not observed.any():
        return soft
    pred = pred_q / scale[:, None]
    hard = quantile_pinball_loss(pred[observed], (hard_y / scale)[observed])
    return soft + hard


def _training_inputs(train, urdf, rng):
    """Keep the two perturbations with their source arm. Bound URDF working RAM."""
    n = len(train)
    x = np.empty((3 * n, len(UNIFIED_FEATURES)), dtype=np.float32)
    x[:n] = _inputs(train)
    offset = n
    for _, arm in train.groupby("side", observed=True):
        for i in range(0, len(arm), 2048):
            perturbed = manifold(arm.iloc[i:i+2048], UNIFIED_FEATURES, rng, urdf, repeats=2)
            x[offset:offset+len(perturbed)] = perturbed.to_numpy(np.float32)
            offset += len(perturbed)
    return x


def _teacher_pass(adapter, support, target, x):
    result = adapter.fit_predict(_inputs(support), support[p.joints(target)].to_numpy(), x)
    quantiles = np.stack((result.q10, result.q50, result.q90), axis=-1)
    if not np.isfinite(quantiles).all():
        raise ValueError("Kumo returned nonfinite quantiles")
    return quantiles


def _fit_student(x, soft, y, device, seed, quick):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MicroResMLPQuantile(99, 14, hidden=64, n_blocks=2)
    # Compute scalers from clean observations only, one column at a time.
    for j, col in enumerate(x[:len(y)].T):
        finite = col[np.isfinite(col)]
        if len(finite):
            net.x_mean[j] = float(finite.mean(dtype=np.float64))
            sd = float(finite.std(dtype=np.float64))
            net.x_std[j] = sd if sd > 1e-6 else 1.
    net.y_mean.copy_(tensor(np.nanmean(y, axis=0, dtype=np.float64)))
    net.y_std.copy_(tensor(np.nanstd(y, axis=0, dtype=np.float64).clip(1e-5)))
    net.to(device)
    epochs = 12 if quick else 60
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(order), 256):
            ids = order[start:start+256]
            clean = ids < len(y)
            hard = np.full((len(ids), 14), np.nan, dtype=np.float32)
            hard[clean] = y[ids[clean]]
            pred = net(tensor(x[ids], device))
            loss = masked_distillation_loss(pred, tensor(soft[ids], device), tensor(hard, device), net.y_std)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        scheduler.step()
    return net.eval().cpu()


def _fit(train, adapter, args, *, compare_raw=False):
    rng = np.random.default_rng(args.seed)
    x = _training_inputs(train, args.urdf, rng)
    targets = ("tau_free_res", "tau") if compare_raw else ("tau_free_res",)
    soft = {target: np.empty((len(x), 14, 3), np.float32) for target in targets}
    per_era, per_arm = (16, 16) if args.quick else (128, 256)
    signs = x[:, UNIFIED_FEATURES.index("side_sign")]
    for _, arm in train.groupby("side", observed=True):
        same_arm = signs == arm.side_sign.iloc[0]
        query = x[same_arm]
        sag_support = _balanced(arm[arm.sag], per_era, args.seed, total=per_arm)
        free_support = _balanced(arm[arm.free], per_era, args.seed, total=per_arm)
        sag_q = _teacher_pass(adapter, sag_support, "q_err", query)
        for target in targets:
            soft[target][same_arm, SAG] = sag_q
            soft[target][same_arm, TORQUE] = _teacher_pass(adapter, free_support, target, query)
    return {target: _fit_student(x, soft[target], _hard_labels(train, target == "tau"),
                                 args.device, args.seed, args.quick) for target in targets}


@torch.inference_mode()
def _predict(model, rows, weights=None):
    chunks = []
    for start in range(0, len(rows), 2048):
        x = tensor(_inputs(rows.iloc[start:start+2048]))
        chunks.append((model(x) if weights is None else model(x, weights)).numpy())
    return np.concatenate(chunks)


def _calibrate(model, cal_df, direct=False):
    return compute_conformal_radius(_predict(model, cal_df), _hard_labels(cal_df, direct))


def _metrics(query, pred, task, jacobian, *, bands=None, radius=None):
    # pred and bands are in absolute units (joint error or total free torque).
    y = query[p.joints("q_err" if task == "sag" else "tau")].to_numpy()
    metrics = models.regression_metrics(y, pred)
    if bands is not None:
        lo, hi = bands[..., 0], bands[..., 2]
        for key, r in (("raw", 0.), ("conformal", radius)):
            covered = (lo - r <= y) & (y <= hi + r)
            metrics[f"{key}_coverage_80"] = float(covered.mean())
            metrics[f"{key}_coverage_80_per_joint"] = covered.mean(axis=0).tolist()
    if task == "sag":
        palm = (jacobian[:, :3] @ (y - pred)[..., None]).squeeze(-1)
        metrics.update(rmse_rad=metrics["overall_rmse"],
                       palm_3d_rmse_mm=float(1000 * np.sqrt(np.mean(np.sum(palm**2, axis=1)))))
    else:
        projection = models.wrench_projection_matrix(jacobian)
        force = (projection[:, :3] @ (y - pred)[..., None]).squeeze(-1)
        metrics.update(torque_rmse_nm=metrics["overall_rmse"],
                       false_force_rms_n=float(np.sqrt(np.mean(np.sum(force**2, axis=1)))))
        if bands is not None and query.free.any():
            calibrated = models.PredictionResult(pred, lo - radius, pred, hi + radius)
            z_n = quantile_z(y, projection[:, 2], calibrated)
            metrics["conformal_contact_false_alarm_rate"] = float((np.abs(z_n[query.free]) >= 3.).mean())
    return metrics


def _score_quantiles(query, quantiles, radius, task, jacobian, gravity_scale, direct=False):
    channels = SAG if task == "sag" else TORQUE
    bands = quantiles[:, channels]
    if task == "wrench" and not direct:
        bands = bands + (gravity_scale * query[p.joints("tau_g")].to_numpy())[..., None]
    return _metrics(query, bands[..., 1], task, jacobian, bands=bands, radius=radius[channels])


def _loso(train, query, nets, radii, task, urdf, gravity_scale):
    by_arm = []
    for side, arm in query.groupby("side", observed=True):
        jac = p.kinematics(arm, urdf)["jacobian_6x7"]
        sag_task = task == "sag"
        support = train[train.side.eq(side) & (train.sag if sag_task else train.free)]
        y = support[p.joints("q_err" if sag_task else "tau")].to_numpy()
        physics = models.CalibratedPhysicsAdapter().fit_predict(support, y, arm).pred
        analytical = arm[p.joints("sag_ana")].to_numpy() if sag_task else wrench.analytical_torque(arm)
        scores = {key: _metrics(arm, pred, task, jac) for key, pred in
                  (("analytical", analytical), ("calibrated_physics", physics))}
        for target, model in nets.items():
            name = "direct_raw_tau" if target == "tau" else "unified"
            scores[name] = _score_quantiles(arm, _predict(model, arm), radii[target], task, jac,
                                             gravity_scale, direct=target == "tau")
        by_arm.append(dict(side=side, query=p._population(arm), models=scores))
    return by_arm


@torch.inference_mode()
def _adaptation(net, radius, context, query, budgets, task, urdf, gravity_scale):
    if len(context) < max(budgets) or not context.index.intersection(query.index).empty:
        raise ValueError("Insufficient or overlapping adaptation context")
    ridge = OnlineRidgeStudent(net)
    jac = p.kinematics(query, urdf)["jacobian_6x7"]
    channels = SAG if task == "sag" else TORQUE
    curve = []
    for k in budgets:
        ctx = context.tail(k)
        x = tensor(_inputs(ctx))
        # Zero innovation for the other task. A payload torque is never a free label.
        y = net(x)[..., 1].clone()
        y[:, channels] = tensor(ctx.loc[:, UNIFIED_TARGETS[channels]])
        weights = ridge.adapt(x, y)
        metrics = _score_quantiles(query, _predict(ridge, query, weights), radius, task, jac, gravity_scale)
        curve.append(dict(k=k, metrics=metrics))
    return dict(context=p._population(context), query=p._population(query), curve=curve)


def _training_sample(frame, limit, seed):
    """Apply the row limit per era, arm, and label mask. Keep shared rows once."""
    # Moving contact rows have no hard targets. Keep their clean inputs for both teachers.
    masks = (frame.sag, frame.free, ~(frame.sag | frame.free))
    ids = [_balanced(frame[mask], limit, seed).index for mask in masks if mask.any()]
    return frame.loc[np.unique(np.concatenate(ids))]


def _plan(index, args):
    thermal = _thermal_blocks(index, args.quick)
    ood_groups = {q.group.iloc[0] for _, q in thermal}
    ood_groups.update(index.loc[index.era.eq("sysid_305g"), "group"].unique())
    pool = index[index.clean & ~index.group.isin(ood_groups)]
    train, cal = _calibration_split(pool, args.seed)
    cal = cal[cal.sag | cal.free]
    cal = _training_sample(cal, 32 if args.quick else 512, args.seed)

    folds = []
    for task, era, label in (("sag", "dec_towel", "sag"), ("wrench", "sysid_unloaded", "free")):
        eligible = train[train.era.eq(era) & train[label]]
        groups = eligible.group.unique()
        if len(groups) < 2:
            raise ValueError(f"LOSO requires at least two training groups in {era}")
        for group in groups[:1 if args.quick else 4]:
            held = eligible[eligible.group.eq(group)]
            query = pd.concat([p.query_sample(arm, 16 if args.quick else 256)
                               for _, arm in held.groupby("side", observed=True)])
            fit = _training_sample(train[~train.group.eq(group)], 8 if args.quick else 256, args.seed)
            folds.append((task, fit.index, query.index))
    train = _training_sample(train, 16 if args.quick else 512, args.seed)
    loaded = index[index.era.eq("sysid_305g") & index.side.eq("left") & index.low_sag]
    context = sag.hold_group(loaded, sag.TRAIN_HOLDS)
    query = sag.hold_group(loaded, sag.TEST_HOLDS)
    if set(context.group) & set(query.group):
        raise ValueError("Payload calibration holds overlap test holds")
    payload = (context.sample(64, random_state=args.seed), p.query_sample(query, 48 if args.quick else 768))
    return train.index, cal.index, folds, payload, thermal


def run(args):
    torch.set_num_threads(4 if args.device == "cpu" else 1)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    path = args.phase1_dir / "arm_samples.parquet"
    index, thresholds = _read_index(path)
    train_ids, cal_ids, folds, payload, thermal = _plan(index, args)
    ids = [train_ids, cal_ids] + [part for _, fit, query in folds for part in (fit, query)]
    ids.extend(rows.index for pair in [payload, *thermal] for rows in pair)
    ids = np.unique(np.concatenate(ids))
    columns = (set(UNIFIED_FEATURES) - {"side_sign", *p.joints("temp_max")}
               | set(p.joints("q_err", "tau", "t_rotor", "t_mos", "mit")) | {"carriage_m"})
    data = p.read_selected(path, ids, columns).join(index.loc[ids, [
        "side", "era", "episode_id", "group", "stamp_s", "jaw_q", "sag", "free"]])
    del index
    adapter = KumoAdapter(device=args.device, seed=args.seed, mode="fast", allow_auto_download=False)
    cal_df = data.loc[cal_ids]
    report = dict(offline=True, quick=args.quick, seed=args.seed, device=args.device,
                  dataset=str(path), urdf=str(args.urdf), teacher="kumo_s_fast",
                  feature_names=UNIFIED_FEATURES, target_names=UNIFIED_TARGETS,
                  october_proxy=wrench.OCT_PROXY, temperature_thresholds=thresholds,
                  training=p._population(data.loc[train_ids]), calibration=p._population(cal_df),
                  calibration_sag_rows=int(cal_df.sag.sum()), calibration_free_rows=int(cal_df.free.sum()),
                  loso=[], thermal=[])
    for i, (task, fit_ids, query_ids) in enumerate(folds, 1):
        print(f"LOSO fold {i}/{len(folds)} ({task})", flush=True)
        train = data.loc[fit_ids]
        gravity_scale = fit_gravity_scale(train[train.free])
        train = build_unified_frame(train, gravity_scale)
        cal = build_unified_frame(cal_df, gravity_scale)
        query = build_unified_frame(data.loc[query_ids], gravity_scale)
        nets = _fit(train, adapter, args, compare_raw=task == "wrench")
        radii = {name: _calibrate(net, cal, direct=name == "tau") for name, net in nets.items()}
        report["loso"].append(dict(task=task, training=p._population(train),
                                   gravity_scale=gravity_scale.tolist(),
                                   conformal_radius={k: r.tolist() for k, r in radii.items()},
                                   arms=_loso(train, query, nets, radii, task, args.urdf, gravity_scale)))

    # Compare paired out-of-fold scores, giving each held group and side equal weight.
    scores = [arm["models"] for fold in report["loso"] if fold["task"] == "wrench" for arm in fold["arms"]]
    comparison = {}
    for metric in ("false_force_rms_n", "torque_rmse_nm"):
        residual, raw = [float(np.mean([s[name][metric] for s in scores]))
                         for name in ("unified", "direct_raw_tau")]
        comparison[metric] = dict(residual=residual, direct_raw_tau=raw, raw_minus_residual=raw - residual,
                                  residual_beats_direct=residual < raw)
    report["wrench_comparison"] = comparison

    print(f"Final fit on {len(train_ids)} clean rows", flush=True)
    final_train = data.loc[train_ids]
    gravity_scale = fit_gravity_scale(final_train[final_train.free])
    data = build_unified_frame(data, gravity_scale)
    train = data.loc[train_ids]
    final = _fit(train, adapter, args)["tau_free_res"]
    radius = _calibrate(final, data.loc[cal_ids])
    report["conformal_radius"] = radius.tolist()
    report["gravity_scale"] = gravity_scale.tolist()
    context, query = payload
    report["payload"] = _adaptation(final, radius, data.loc[context.index], data.loc[query.index],
                                    (0, 16, 64), "sag", args.urdf, gravity_scale)
    for history, query in thermal:
        report["thermal"].append(_adaptation(final, radius, data.loc[history.index], data.loc[query.index],
                                             (0, 64, 128), "wrench", args.urdf, gravity_scale))
    cuda = args.device == "cuda"
    report["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2 if cuda else 0.
    report["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2 if cuda else 0.
    export_student_json(final, args.output_dir / "micro_dynamics_v1.json", _inputs(train.iloc[:64]),
                        feature_names=UNIFIED_FEATURES, conformal_radius=radius, gravity_scale=gravity_scale)
    (args.output_dir / "unified_small_model_results.json").write_text(json.dumps(report, indent=2,
                                                                                 allow_nan=False) + "\n")
    print("Peak CUDA memory (MiB)\nAllocated   Reserved")
    print(f"{report['peak_cuda_allocated_mib']:9.1f}  {report['peak_cuda_reserved_mib']:9.1f}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=p.PHASE1)
    parser.add_argument("--urdf", type=Path, default=p.DEFAULT_PROD_URDF)
    parser.add_argument("--output-dir", type=Path, default=p.PHASE1.parent / "unified")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Use smaller splits and fewer training epochs")
    args = parser.parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    run(args)


if __name__ == "__main__":
    main()
