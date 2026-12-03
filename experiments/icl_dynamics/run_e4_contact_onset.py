"""Offline E4. Frozen free-space support -> torque residual -> contact alarm."""
from __future__ import annotations

from collections import defaultdict
from itertools import cycle

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from . import models as m
from .phase2 import joints, kinematics
from .phase3_data import TRIAL5
from .phase3_eval import arguments, classifiers, curves_svg, finish, folds
from .run_e3_external_wrench import e3_features

REGIMES = ("free_space", "soft_cloth", "rigid_table", "slip")
PROFILES = [(REGIMES[1], f) for f in (1.5, 2., 3.5, 5.)] + [(REGIMES[2], 5.), (REGIMES[2], 10.), ("slip", 4.)]
ANALYTICAL = "analytical_identify_contact"
PHYSICS = "calibrated_physics_cusum"
RESIDUAL = "residual_kumo_s_quantile_cusum"
SELDON_RESIDUAL = "residual_seldon_mini_quantile_cusum"
TORQUE = joints("tau")
FEATURES = list(e3_features())
COLS = sorted(set(FEATURES + TORQUE + ["era", "episode_id", "side", "stamp_s", "trial_session", "jaw_q",
                   "sag_obs_mm_z", "sag_ana_mm_z", "is_known_freespace"] +
                  ["wrench_ana_" + c for c in ("fx", "fy", "fz")]))
TRIAL_AUDIT = ("t5-l-hover", "t5-pinch-pre", "t5-pinch-seat", "t5-pinch-on-cloth",
               "t5-p3-down1", "t5-p3-down2", "t5-p3-highlift2")


def _quantile_force_residual(tau, projection_z, result, epsilon):
    half_width = (result.q90 - result.q10) / 2
    scale = np.maximum(np.linalg.norm(projection_z * half_width, axis=-1), epsilon)
    residual = np.sum(projection_z * (tau - result.q50), axis=-1)
    return residual / scale, scale


def quantile_z(tau, projection_z, result, epsilon=.25):
    return _quantile_force_residual(tau, projection_z, result, epsilon)[0]


def cusum(z, initial=(0., 0.), drift=.75):
    """Two-sided Page CUSUM. Return the state for the next block in this stream."""
    pos, neg = initial
    score = np.empty(len(z))
    for i, value in enumerate(z):
        pos = max(0., pos + value - drift)
        neg = max(0., neg - value - drift)
        score[i] = max(pos, neg)
    return score, (pos, neg)


def alarms(t, score, threshold, previous=-np.inf):
    hits = np.flatnonzero(score >= threshold)
    times = t[hits]
    i = times.searchsorted(previous + 1.)
    selected = []
    while i < len(times):
        stamp = times[i]
        selected.append(stamp)
        i = times.searchsorted(stamp + 1.)
    return np.asarray(selected)


def contact_profile(t, kind, amplitude):
    """Virtual indentation and wrench on the measured arm configuration.

    The injection models the applied load and the compliance observation. It
    does not simulate closed-loop joint motion. Onset is the start of the ramp.
    """
    w = np.zeros((len(t), 6))
    if kind == "free_space":
        return w, np.zeros(len(t)), 0.
    ramp, hold, stiffness = (.30, .8, 150.) if kind == "soft_cloth" else (.08, .6, 1500.)
    f = amplitude * np.minimum(np.clip(t / ramp, 0, 1), np.clip((2 * ramp + hold - t)/ramp, 0, 1))
    w[:, 2] = f
    if kind == "slip":
        peak = np.searchsorted(t, .14)
        w[:, 0] = 3 * np.clip(t / .14, 0, 1)
        w[peak + 1:, 0] = 1.5 * f[peak + 1:] / amplitude
    return w, -f / stiffness, 2 * ramp + hold


def detectors(device, quick, include_seldon=False):
    models = {PHYSICS: m.CalibratedPhysicsAdapter()}
    if not quick:
        models.update(kumo_s_quantile_cusum=m.KumoTabularAdapter(device=device),
                      residual_kumo_s_quantile_cusum=m.ResidualOverPhysicsAdapter(
                          residual_adapter=m.KumoTabularAdapter(device=device)),
                      tabicl_v2_quantile_cusum=m.TabICLv2Adapter(device=device))
    if not quick or include_seldon:
        models["seldon_mini_quantile_cusum"] = m.SeldonMiniAdapter(device=device)
        models[SELDON_RESIDUAL] = m.ResidualOverPhysicsAdapter(
            m.CalibratedPhysicsAdapter(), m.SeldonMiniAdapter(device=device))
    return models


def free_prediction(c, q, jac, context_jac, models):
    """All predictors see state only. Context effort is the sole training target."""
    proj = m.wrench_projection_matrix(jac)
    measured = q[TORQUE].to_numpy()
    xc, xq = c[FEATURES], q[FEATURES]
    yc = c[TORQUE].to_numpy()
    out = {}
    for name, model in models.items():
        if name == PHYSICS:
            r = model.fit_predict(xc, yc, pd.concat([xc, xq]))
            e = np.einsum("ni,ni->n", context_jac, yc - r.pred[:len(c)])
            center = np.median(e)
            scale = max(.25, 1.4826 * np.median(abs(e - center)))
            mid = r.pred[len(c):]
        else:
            r = model.fit_predict(xc, yc, xq)
            z, scale = _quantile_force_residual(measured, proj[:, 2], r, .25)
            mid = r.q50
        res = measured - mid
        force = np.einsum("nij,nj->ni", proj[:, :3], res)
        if name == PHYSICS:
            z = (force[:, 2] - center)/scale
        out[name] = (force, z, scale, res)
    return proj, out


def tick_features(q, force, z, torques, palm_z, baseline):
    """Every feature ends at the current stamp. Baseline is a preceding free tick."""
    t = q.stamp_s.to_numpy()
    fz = force[:, 2]
    xy = np.linalg.norm(force[:, :2], axis=1)
    def lag(seconds):
        return np.maximum(0, t.searchsorted(t - seconds, side="right") - 1)
    a, b, h = lag(.1), lag(.25), lag(.2)
    dz = palm_z - palm_z[h]
    # The signed floor keeps the apparent slope finite at rest.
    slope = (fz - fz[h])/np.where(abs(dz) > .0005, dz, np.where(dz < 0, -.0005, .0005))
    peak_xy = pd.Series(xy, index=pd.to_timedelta(t - t[0], unit="s")).rolling("200ms").max().to_numpy()
    def rate(idx):
        dt = t - t[idx]
        return np.divide(fz - fz[idx], dt, out=np.zeros_like(fz), where=dt > 0)
    data = dict(fz=fz, fxy=xy, fnorm=np.linalg.norm(force, axis=1), dfz100=rate(a),
                dfz250=rate(b), j1_delta=q.tau_0.to_numpy() - baseline[0],
                j4_delta=q.tau_3.to_numpy() - baseline[3], z_contact=z, palm_vz=q.palm_vz.to_numpy(),
                vel_rms=np.sqrt((q[joints("vel_rms_100ms")].to_numpy()**2).mean(axis=1)),
                q_err_z=(q.sag_obs_mm_z - q.sag_ana_mm_z).to_numpy() / 1000,
                stiffness_slope=slope, fxy_drop=(peak_xy - xy)/np.maximum(.25, peak_xy))
    data.update({f"tau_res_{i}": torques[:, i] for i in range(7)})
    return pd.DataFrame(data)


def recording_blocks(phase1, phase3, events):
    """Read Dec telemetry only for the audited action intervals."""
    arm = phase1 / "arm_samples.parquet"
    sysid = pd.read_parquet(arm, columns=COLS, filters=[("era", "=", "sysid_unloaded"),
                                                        ("is_known_freespace", "=", True)])
    for ep, g in sysid.groupby("episode_id"):
        yield ep, "", g.sort_values("stamp_s")
    # A Dec hover can be shorter than 256 ticks. Carry earlier audited free
    # rows across actions in the same session. Mark the join so alarms reset.
    for session, items in events.groupby("session_id"):
        history = sysid.iloc[:0]
        for event, g in sorted(recording_blocks_dec_paths(phase1, phase3, items), key=lambda item:item[0].t_start):
            for _, s in g.groupby(g.stamp_s.diff().gt(.15).cumsum()):
                prior = history[history.stamp_s < s.stamp_s.iloc[0]].tail(256)
                combined = pd.concat([prior, s], ignore_index=True)
                combined.attrs["frozen_support"] = True
                combined.attrs["history_rows"] = len(prior)
                yield event.episode_id, session, combined
                history = pd.concat([history, s]).drop_duplicates("stamp_s").sort_values("stamp_s").tail(256)


def block_size(context_stamps):
    """Set the refresh period from past timestamps on this recording clock."""
    steps = np.diff(context_stamps)
    steps = steps[(steps > 0) & (steps <= .15)]
    dt = np.median(steps) if len(steps) else .02
    return int(np.clip(round(2.5 / dt), 100, 250))


def frozen_blocks(stamps):
    start = 256
    while start < len(stamps):
        stop = min(len(stamps), start + block_size(stamps[start-256:start]))
        yield start, stop
        start = stop


def source_only_blocks(recordings):
    """Strict LOSO control. Use one held block per episode or Dec session.

    Require a completed, earlier episode (or session) of the same arm. The
    first recording on a clock has no such source and is explicitly ineligible.
    """
    grouped = defaultdict(list)
    for ep, session, g in recordings:
        g = g.iloc[g.attrs.get("history_rows", 0):]
        if len(g):
            grouped[(session or ep, g.side.iloc[0], bool(session))].append(g)
    for (key, side, dec), held in grouped.items():
        start = min(g.stamp_s.min() for g in held)
        held_eps = {g.episode_id.iloc[0] for g in held}
        sources = [g for (other, arm, is_dec), groups in grouped.items()
                   if other != key and arm == side and is_dec == dec and max(x.stamp_s.max() for x in groups) < start
                   for g in groups if g.episode_id.iloc[0] not in held_eps]
        if not sources:
            continue
        support = pd.concat(sources).drop_duplicates("stamp_s").sort_values("stamp_s").tail(256)
        if len(support) < 256:
            continue
        for g in held:
            eligible = [q for _, q in g.groupby(g.stamp_s.diff().gt(.15).cumsum())
                        if len(q) > 1 and q.stamp_s.iloc[min(249, len(q) - 1)] - q.stamp_s.iloc[0] >= 2.]
            if eligible:
                q = eligible[0].iloc[:block_size(support.stamp_s.to_numpy())]
                stream = pd.concat([support, q], ignore_index=True)
                stream.attrs["frozen_support"] = True
                yield q.episode_id.iloc[0], key if dec else "", stream
                break


def _geometry(g, path):
    j = kinematics(g, path)["jacobian_6x7"]
    return j, m.wrench_projection_matrix(j)[:, 2]


def synthetic_streams(args, recordings, models):
    # Each injected block is a separate counterfactual. The next frozen support
    # is drawn from the untouched recording, never from a counterfactual.
    clean, injections, regimes, audit = defaultdict(list), defaultdict(list), [], []
    profiles = cycle(PROFILES)
    geometry = args.urdf.is_file()
    for ep, session, g in recordings:
        segments = [g] if g.attrs.get("frozen_support") else (s for _, s in g.groupby(g.stamp_s.diff().gt(.15).cumsum()))
        for s in segments:
            if len(s) < 258:
                continue
            if args.quick:
                s = s.iloc[:506]
            j, pz = _geometry(s, args.urdf) if geometry else (None, None)
            state, streamed = {}, defaultdict(list)
            t_all = s.stamp_s.to_numpy()
            ref = s.wrench_ana_fz.iloc[256]
            for i, stop in frozen_blocks(t_all):
                c, q = s.iloc[i - 256:i], s.iloc[i:stop]
                tq = q.stamp_s.to_numpy()
                raw = q.wrench_ana_fz.to_numpy() - ref
                streamed[ANALYTICAL].extend(abs(raw))
                if not geometry:
                    continue
                jac = j[i:i + len(q)]
                proj, predicted = free_prediction(c, q, jac, pz[i - 256:i], models)
                prior = state.copy()
                for name, (_, z, _, _) in predicted.items():
                    score, state[name] = cusum(z, state.get(name, (0., 0.)))
                    streamed[name].extend(score)
                if tq[-1] - tq[0] < 2.:
                    continue
                onset = tq[tq.searchsorted(tq[0] + .4)]
                kind, amp = next(profiles)
                episode = dict(episode_id=ep, session_id=session, era=q.era.iloc[0], side=q.side.iloc[0],
                               start_s=t_all[i - 256], end_s=tq[-1])
                audit.append(dict(**episode, context_end_s=t_all[i - 1], query_start_s=tq[0], kind=kind, amplitude_n=amp,
                                  context_episodes=sorted(c.episode_id.unique()), query_episode=ep,
                                  context_sessions=sorted(set(c.trial_session) - {""})))
                base = c[TORQUE].iloc[-1].to_numpy()
                offset = i - 256
                # Regime features have the same decision time and nuisance trajectory in all four classes.
                # Evaluate 200 ms from onset, including the one-tick slip drop at 160 ms.
                ix = tq.searchsorted(onset + .2, side="right") - 1
                preferred = RESIDUAL if RESIDUAL in predicted else PHYSICS
                free_force, z0, sigma, res = predicted[preferred]
                for regime in REGIMES:
                    peak = amp if regime == kind else (3.5 if regime == "soft_cloth" else 4. if regime == "slip" else 5.)
                    w, indent, _ = contact_profile(tq - onset, regime, peak)
                    dtau = np.einsum("nji,nj->ni", jac, w)
                    df = np.einsum("nij,nj->ni", proj[:, :3], dtau)
                    f = tick_features(q, free_force + df, z0 + df[:, 2] / sigma, res + dtau,
                                      q.palm_z.to_numpy() + indent, base)
                    row = f.iloc[ix].to_dict()
                    row["j1_delta"] += dtau[ix, 0]
                    row["j4_delta"] += dtau[ix, 3]
                    regimes.append(dict(**episode, regime=regime, **row))
                w, _, duration = contact_profile(tq - onset, kind, amp)
                delta = np.einsum("ni,ni->n", proj[:, 2], np.einsum("nji,nj->ni", jac, w))
                end = onset + duration
                active = (tq >= onset)&(tq <= end)
                scores = {ANALYTICAL: abs(raw + delta)}
                for name, (_, z, scale, _) in predicted.items():
                    scores[name] = cusum(z + delta / scale, prior.get(name, (0., 0.)))[0]
                for name, score in scores.items():
                    injections[name].append((len(clean[name]), offset, tq, score, active, kind, amp, onset))
            for name, score in streamed.items():
                clean[name].append((t_all[256:], np.asarray(score)))
            if args.quick:
                break
    return clean, injections, pd.DataFrame(regimes), audit


def latency_stats(values):
    return dict(median_latency_ms=float(np.median(values)) if values else None,
                p90_latency_ms=float(np.quantile(values, .9)) if values else None, n_detected=len(values))


def onset_report(clean, injected):
    report = {}
    for name, streams in clean.items():
        cases = injected[name]
        default = .5 if name == ANALYTICAL else 5.
        pos, neg = [], []
        for sid, off, t, s, active, kind, amp, onset in cases:
            pos.append(s[active].max())
            neg.append(streams[sid][1][off:off + len(s)][active].max())
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        measures = np.r_[pos, neg]
        sweep = np.unique(np.r_[0., default, np.geomspace(.1, 256, 22),
                                 np.quantile(measures, np.linspace(0, 1, 31)) if len(y) else []])
        minutes = sum(t[-1] - t[0] for t, _ in streams) / 60
        curve = []
        for threshold in sweep:
            hits = [alarms(t, s, threshold) for t, s in streams]
            delays = defaultdict(list)
            for sid, offset, t, s, active, kind, amp, onset in cases:
                idx = hits[sid].searchsorted(t[0])
                previous = hits[sid][idx - 1] if idx else -np.inf
                detected = alarms(t, s, threshold, previous)
                end = t[active][-1]
                valid = detected[(detected >= onset)&(detected <= end)]
                if len(valid):
                    ms = (valid[0] - onset)*1000
                    delays["overall"].append(ms)
                    delays[kind].append(ms)
                    delays[f"{kind}_{amp:g}N"].append(ms)
            curve.append(dict(threshold=float(threshold), fp_per_min=sum(map(len, hits)) / minutes,
                              recall=len(delays["overall"]) / len(cases) if cases else None,
                              **latency_stats(delays["overall"]),
                              by_amplitude={f"{k}_{a:g}N": latency_stats(delays[f"{k}_{a:g}N"]) for k, a in PROFILES},
                              by_regime={k: latency_stats(delays[k]) for k in REGIMES[1:]}))
        matched = [r for r in curve if r["recall"] is not None and r["recall"] >= .90]
        report[name] = dict(free_minutes=minutes, streams=len(streams), events=len(cases),
                            event_pr_auc=float(average_precision_score(y, measures)) if cases else None,
                            event_auroc=float(roc_auc_score(y, measures)) if cases else None,
                            default=next(r for r in curve if r["threshold"] == default),
                            matched_recall=min(matched, key=lambda r:(r["fp_per_min"], r["median_latency_ms"]))
                            if matched else None, curve=curve)
    ref = report.get(ANALYTICAL, {}).get("matched_recall")
    for r in report.values():
        op = r["matched_recall"]
        ratio = ref["fp_per_min"] / op["fp_per_min"] if ref and op and op["fp_per_min"] else None
        zero = bool(ref and op and ref["fp_per_min"] > 0 and op["fp_per_min"] == 0)
        r["gate"] = dict(fp_reduction_ratio=ratio, zero_fp_with_positive_reference=zero,
                         passed=bool((zero or (ratio is not None and ratio >= 2)) and op["median_latency_ms"] <= 50)
                         if op and ref else None)
    return report


def regime_suite(rows, adapters):
    if rows.empty:
        return []
    meta = ["episode_id", "session_id", "era", "side", "start_s", "end_s", "regime"]
    features = rows.columns.difference(meta + ["dfz250"])
    results = []
    for k in (8, 16, 32, 64):
        held = defaultdict(list)
        for ep, c, q in folds(rows, "episode_id"):
            # The opposite arm from the same actuator run shares a trajectory clock.
            c = c[~c.episode_id.str.removesuffix("__left_arm").str.removesuffix("__right_arm")
                  .eq(ep.removesuffix("__left_arm").removesuffix("__right_arm"))]
            if any((c.regime == label).sum() < k // 4 for label in REGIMES):
                continue
            support = c.sample(frac=1, random_state=0).groupby("regime").head(k // 4)
            for name, adapter in adapters.items():
                p = adapter.fit_predict_proba(support[features], support.regime, q[features], classes=REGIMES).proba
                held[name].append((q.regime.to_numpy(), p))
        for name, parts in held.items():
            y, p = (np.concatenate(v) for v in zip(*parts))
            stats = m.classification_metrics(y, p, REGIMES)
            pair = np.isin(y, REGIMES[1:3])
            # Binary forced choice, including ties when both classes have zero mass.
            pred = np.eye(2)[p[pair, 1:3].argmax(axis=1)]
            binary = m.classification_metrics(y[pair], pred, REGIMES[1:3])
            results.append(dict(k=k, model=name, n=len(y), folds=len(parts), **stats,
                                soft_rigid_f1=binary["macro_f1"], soft_rigid_accuracy=binary["accuracy"]))
    return results


def real_suite(args, events, models, adapters):
    classes = ("free_space", "contact")
    audit, ticks, summaries = [], {}, []
    scores = defaultdict(dict)
    for session, items in events.groupby("session_id"):
        cached = list(recording_blocks_dec_paths(args.phase1_dir, args.phase3_dir, items))
        for r, q in cached:
            ep = r.episode_id
            if len(q) < 2:
                continue
            prior = [g for e, g in cached if e.label == "free_space" and e.t_end < r.t_start and len(g)]
            t = q.stamp_s.to_numpy()
            raw = q[["wrench_ana_fx", "wrench_ana_fy", "wrench_ana_fz"]].to_numpy()
            raw = raw - raw[0]
            scores["analytical_delta_fz"][r.Index] = abs(raw[:, 2])
            force, z, res = raw, np.full(len(q), np.nan), np.full((len(q), 7), np.nan)
            base = q[TORQUE].iloc[0].to_numpy()
            n = 0
            if prior:
                c = pd.concat(prior).drop_duplicates("stamp_s").sort_values("stamp_s").tail(256)
                base = c[TORQUE].iloc[-1].to_numpy()
                n = len(c)
                if n >= 16 and args.urdf.is_file():
                    jac, _ = _geometry(q, args.urdf)
                    _, pz = _geometry(c, args.urdf)
                    labels = {PHYSICS: "calibrated_physics_z", RESIDUAL: "residual_kumo_s_z",
                              SELDON_RESIDUAL: "residual_seldon_mini_z"}
                    selected = {k: v for k, v in models.items() if k in labels}
                    _, p = free_prediction(c, q, jac, pz, selected)
                    for name, (_, detector_z, _, _) in p.items():
                        scores[labels[name]][r.Index] = abs(detector_z)
                    # Keep the supervised features comparable to previous runs.
                    force, z, _, res = p[RESIDUAL if RESIDUAL in p else PHYSICS]
            f = tick_features(q, force, z, res, q.palm_z.to_numpy(), base)
            # Fit one endpoint per labeled window, then score running maxima online.
            # Taking the signed value at the largest magnitude preserves direction.
            f = pd.DataFrame({col: _running_extreme(f[col].to_numpy()) for col in f})
            ticks[r.Index] = (t, f)
            summaries.append(dict(**f.iloc[-1].to_dict(), event_id=r.Index, episode_id=ep, session_id=session,
                                  era=q.era.iloc[0], start_s=r.t_start, end_s=r.t_end, label=r.label))
            audit.append(dict(event_id=r.Index, session_id=session, episode_id=ep, action_name=r.action_name,
                              label=r.label, context_rows=n, estimated_onset_s=None if pd.isna(r.onset_est_s)
                              else r.onset_est_s, models={}))
    rows = pd.DataFrame(summaries)
    split_info = []
    if not rows.empty:
        features = ticks[rows.iloc[0].event_id][1].columns
        for session, c, q in folds(rows, "session_id"):
            split_info.append(dict(held=session, training_sessions=sorted(set(c.session_id)), n_train=len(c)))
            if c.empty:
                continue
            for name, adapter in adapters.items():
                xs = [ticks[i][1] for i in q.event_id]
                p = adapter.fit_predict_proba(c[features], c.label, pd.concat(xs), classes=classes).proba[:, 1]
                for i, v in zip(q.event_id, np.split(p, np.cumsum([len(x) for x in xs])[:-1])):
                    scores[name][i] = v
    report = {}
    by_id = {r["event_id"]: r for r in audit}
    for name, series in scores.items():
        threshold = 2. if name.endswith("_z") else .5
        summary = []
        for i, s in series.items():
            t, _ = ticks[i]
            hit = alarms(t, s, threshold)
            score = float(max(s))
            row = by_id[i]
            row["models"][name] = dict(score=score, alarm=bool(len(hit)),
                                       first_alarm_s=float(hit[0]) if len(hit) else None)
            summary.append(dict(session_id=row["session_id"], label=row["label"], score=score,
                                detected=int(len(hit) > 0), alarms=len(hit), minutes=(t[-1] - t[0])/60))
        summary = pd.DataFrame(summary)
        report[name] = _real_metrics(summary)
        report[name]["by_session"] = {session: _real_metrics(group)
                                      for session, group in summary.groupby("session_id")}
    trial = [next((r for r in audit if r["session_id"] == TRIAL5 and r["action_name"] == name), dict(action_name=name, status="unavailable"))
             for name in TRIAL_AUDIT]
    return dict(models=report, folds=split_info, events=audit, trial5_audit=trial)


def _real_metrics(summary):
    binary = summary.label.eq("contact")
    both = binary.nunique() == 2
    metrics = m.classification_metrics(summary.label, np.eye(2)[summary.detected], ("free_space", "contact"))
    free = summary[~binary]
    minutes = float(free.minutes.sum())
    return dict(n=len(summary), event_auroc=float(roc_auc_score(binary, summary.score)) if both else None,
                event_pr_auc=float(average_precision_score(binary, summary.score)) if both else None,
                balanced_accuracy=metrics["balanced_accuracy"], macro_f1=metrics["macro_f1"],
                free_space_fp_per_min=float(free.alarms.sum() / minutes) if minutes else None, free_minutes=minutes)


def _running_extreme(v):
    peak = pd.Series(abs(v)).cummax().to_numpy()
    idx = np.maximum.accumulate(np.where(abs(v) == peak, np.arange(len(v)), 0))
    return v[idx]


def recording_blocks_dec_paths(phase1, phase3, items, *, columns=COLS):
    for ep, group in items.groupby("episode_id"):
        path = (phase3 / "trial5_arm_samples.parquet" if ep.endswith(("_103", "_104", "_105"))
                else phase1 / "arm_samples.parquet")
        filters = [[("episode_id", "=", ep), ("side", "=", "left"), ("stamp_s", ">=", r.t_start),
                    ("stamp_s", "<=", r.t_end)] for r in group.itertuples()]
        data = pd.read_parquet(path, columns=columns, filters=filters)
        for r in group.itertuples():
            yield r, data[data.stamp_s.between(r.t_start, r.t_end)].sort_values("stamp_s")


def run(args):
    events = pd.read_parquet(args.phase3_dir / "contact_events.parquet")
    include_seldon = getattr(args, "include_seldon", False)
    models = detectors(args.device, args.quick, include_seldon)
    adapters = classifiers(args.device, args.quick, include_seldon)
    recordings = list(recording_blocks(args.phase1_dir, args.phase3_dir, events[events.label.eq("free_space")]))
    clean, injected, rows, audit = synthetic_streams(args, recordings, models)
    independent = list(source_only_blocks(recordings))
    source_clean, source_injected, _, source_audit = synthetic_streams(args, independent, models)
    onset = onset_report(clean, injected)
    real = real_suite(args, events, models, adapters)
    regime = regime_suite(rows, adapters)
    return dict(suite_4_1=onset, suite_4_2=real, suite_4_3=regime, synthetic_blocks=audit,
                suite_4_1_source_only=onset_report(source_clean, source_injected), source_only_blocks=source_audit,
                source_only_folds=[dict(held_session=s, held_episode=ep, arm=g.side.iloc[-1],
                                        source_episodes=sorted(g.episode_id.iloc[:256].unique()),
                                        source_end_s=g.stamp_s.iloc[255], query_start_s=g.stamp_s.iloc[256])
                                   for ep, s, g in independent],
                free_space_episodes=sorted({ep for ep, _, _ in recordings}),
                urdf=str(args.urdf), geometry_available=args.urdf.is_file(),
                protocol="256 earlier free ticks; frozen 100–250-tick query sized from past timestamps; reset at gaps >150 ms. "
                         "Paired event AP uses matched clean intervals. Matched-recall thresholds are "
                         "descriptive test-set operating curves. Defaults are fixed in advance.",
                regimes=list(REGIMES), profiles=PROFILES)


def main():
    args = arguments("e4_contact_onset")
    with threadpool_limits(limits=2):
        report = run(args)
    finish(report, args)
    pareto = {k: [(v["fp_per_min"], v["median_latency_ms"]) for v in r["curve"]]
              for k, r in report["suite_4_1"].items()}
    few = defaultdict(list)
    for r in report["suite_4_3"]:
        few[r["model"]].append((r["k"], r["macro_f1"]))
    curves_svg(args.out.parent / "e4_contact_onset_pareto.svg", [
        ("Contact onset", "Free-space false alarms per minute", "Median latency (ms)", pareto, None),
        ("Contact regime", "Labeled context windows", "Macro F1", few, (8, 16, 32, 64))])


if __name__ == "__main__":
    main()
