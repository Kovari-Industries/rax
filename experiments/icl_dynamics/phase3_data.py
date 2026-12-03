"""Build Phase 3 tables from the Phase 1 cache and read-only offline recordings.

Use staged files in .local-data/phase3-inputs when available, or the host inputs.
Only the three named, finalized segments are eligible.
Fractional prefixes use elapsed time on an offline, segmented stroke. Use the
fixed-time prefixes for an online stopping rule independent of the stroke end.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from auto_research_agent.api.dynamics_impedance import identify_jaw_impedance
from .extract_proprio_tables import DEFAULT_DEC_BAGS_DIR, REPO_ROOT, extract_mcap_episode
from .phase2 import DEFAULT_URDF
from .urdf_dynamics import URDFArmDynamics

PHASE1 = REPO_ROOT / ".local-data/phase1"
PHASE3 = REPO_ROOT / ".local-data/phase3"
INPUTS = REPO_ROOT / ".local-data/phase3-inputs"
HOST_SESSIONS = Path("/home/benson/.local/share/rax/sessions")
RUN = "2026-12-02T03-29Z_run-0000"
TRIAL5 = "20261202T233423Z_fold_towel_884fdf"
PREFIXES = ("p25", "p50", "p75", "p100", "t100ms", "t250ms", "t500ms", "t1000ms")
ARM_CONTEXT_COLS = ("palm_z_mean", "palm_vz_mean", "arm_j1_tau_mean",
                    "arm_j1_tau_vs_session_med", "arm_fz_delta", "arm_fnorm_peak")
JAW_COLS = ("dur_s", "q_start", "q_end", "cmd_end", "delta_q", "delta_cmd", "cmd_minus_q_end",
            "cmd_minus_q_max", "gap_to_empty_end", "peak_tau", "mean_tau", "end_tau", "std_tau",
            "tau_p90", "max_dq", "min_dq", "mean_dq", "end_dq", "tau_slope_q", "tau_slope_t",
            "tau_energy", "max_drop_ratio", "settled_flag")
RAW = ["stamp_s", "jaw_q", "jaw_dq", "jaw_cmd", "jaw_tau"]
ARM = ["palm_z", "palm_vz", "tau_0", "tau_3", "wrench_ana_fz", "wrench_ana_f_norm"]
META = ["episode_id", "era", "side", "trial_session"]
CONTACT = set("""v7s2-preload-2 v7s2-a1-contact v7s2-a2-contact v7s3-l-touch1 v7s3-a2-seat
v7s4-seat1 v7s4-plow-seat v7s4-straddle-down1 v7s4c-down1 v7s4c-down2 t5-pinch-seat
t5-pinch-on-cloth t5-p3-down2""".split())
FREE = set("v7s2-descent1 v7s2-descent2 t5-pinch-touch t5-p3-down1".split())
SEATED = set("""v7s2-a1-closed v7s2-a2-closed v7s3-a1-closed v7s3-a2-closed
v7s3-a3-closed t5-pinch-close t5-close2""".split())
AIR = {"s2-hover-empty-close", "s2-sweep0"}
EVENT_COLS = ["session_id", "episode_id", "action_name", "t_start", "t_end", "onset_est_s",
              "context_start_s", "context_end_s", "dj1_eff", "dj4_eff", "palm_z_start",
              "palm_z_end", "label", "n_ticks", "source"]


def workspace_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(REPO_ROOT):
        raise ValueError(f"Output must be inside {REPO_ROOT}")
    return path


def input_path(input_dir, name, host_path):
    if input_dir is not None:
        return Path(input_dir) / name
    staged = INPUTS / name
    return staged if staged.exists() else host_path


def segment_active_jaw_strokes(stamps, q, dq, cmd, tau, *, anchors=(), closing_windows=(), max_duration=8.):
    """Return disjoint half-open index pairs. Anchors are timestamp windows.

    Command and motion can arrive on different ticks. Resolve both cues to one
    transient and split at opening, missing telemetry, or a new closing edge
    after settling. Never bridge recording gaps.
    """
    t, q, v, c, f = (np.asarray(x, float) for x in (stamps, q, dq, cmd, tau))
    if any(x.shape != t.shape for x in (q, v, c, f)) or t.ndim != 1 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected aligned samples with strictly increasing stamps")
    if len(t) < 2:
        return []
    valid = np.isfinite(np.stack([t, q, v, c, f])).all(axis=0)
    edges = np.diff(c, prepend=c[0]) >= .03
    motion = (v > .015) & (c >= q - .02)
    # Slow or stale velocity channels can still show a real encoder excursion.
    motion |= (np.diff(q, prepend=q[0]) > .0003) & (c >= q - .02)
    candidates = set(np.flatnonzero(edges | (motion & ~np.r_[False, motion[:-1]])))
    documented = set()
    for a, b in closing_windows:
        i = t.searchsorted(a)
        j = t.searchsorted(b, side="right")
        active = np.flatnonzero(edges[i:j] | ((v[i:j] > .015) & (c[i:j] >= q[i:j] - .02)))
        if active.size:
            documented.add(i + int(active[0]))
    candidates.update(documented)
    for a, b in anchors:
        i, j = np.searchsorted(t, [a, b], side="left")
        active = np.flatnonzero((edges | motion)[i:j])
        if active.size:
            candidates.add(i + int(active[0]))
        # A native closing window can contain a ramp of several small command
        # increments. Accept a 0.03 rad cumulative rise within two seconds.
        end = min(j + 1, len(t))
        if end - i >= 2:
            steps = np.flatnonzero(np.diff(c[i:end]) > 1e-5)
            if steps.size:
                k = i + int(steps[0])
                boundary = min(end, t.searchsorted(t[k] + 2., side="right"))
                if np.max(c[k:boundary]) - c[k] >= .03:
                    edges[k + 1] = True
                    candidates.add(k + 1)
    cuts = np.flatnonzero((np.diff(t) > .15) | ~valid[1:] | ~valid[:-1]) + 1
    opening = np.flatnonzero(np.diff(c, prepend=c[0]) < -.015)
    spans = []
    last = 0
    for i in sorted(candidates):
        if i < last or not valid[i]:
            continue
        stop = int(np.searchsorted(t, t[i] + max_duration, side="right"))
        for boundaries in (cuts, opening):
            j = boundaries.searchsorted(i, side="right")
            if j < len(boundaries):
                stop = min(stop, boundaries[j])
        # A subsequent motion after a quiet hold is a separate close.
        local = q[i:stop]
        if len(local) < 2:
            continue
        retreat = np.flatnonzero((np.maximum.accumulate(local) - local > .02) & (v[i:stop] < -.015))
        if retreat.size:
            # End at the last peak before sustained opening.
            before_open = local[:int(retreat[0]) + 1]
            stop = i + np.flatnonzero(before_open == before_open.max())[-1] + 1
        short = min(stop, np.searchsorted(t, t[i] + 2., side="right"))
        if short <= i + 1 or (i not in documented and not edges[i] and q[i:short].max() - q[i] < .025):
            continue
        for j in np.flatnonzero(edges[i + 1:stop]) + i + 1:
            a = max(i, np.searchsorted(t, t[j] - .3))
            if j > a and np.max(abs(v[a:j])) < .01:
                stop = j
                break
        peak = q[i:stop].max()
        quiet = (q[i:stop] >= q[i] + .95*(peak - q[i])) & (abs(v[i:stop]) < .01)
        starts = np.flatnonzero(quiet & ~np.r_[False, quiet[:-1]])
        ends = np.flatnonzero(quiet & ~np.r_[quiet[1:], False])
        settled = starts[t[i + ends] - t[i + starts] >= .3]
        if len(settled):
            stop = min(stop, np.searchsorted(t, np.nextafter(t[i + settled[0]] + .6, np.inf), side="right"))
        if stop > i + 1 and t[stop - 1] - t[i] >= .38:
            spans.append((int(i), int(stop)))
            last = stop
    return spans


def jaw_analytical(raw, baseline=-.043):
    samples = [dict(stamp_s=t, position_rad=q, command_rad=c, effort_nm=f) for t, q, _, c, f in raw]
    return identify_jaw_impedance(samples, empty_baseline_rad=baseline)


def prefix_stats(raw):
    t, q, v, c, tau = np.asarray(raw, float).T
    f = abs(tau)
    t = t - t[0]
    ana = jaw_analytical(raw)
    def slope(x):
        return float(np.polyfit(x, f, 1)[0]) if np.ptp(x) > 1e-6 else np.nan
    tail = np.searchsorted(t, t[-1] - .3)
    drop = -np.diff(f) / np.maximum(f[:-1], .15)
    return dict(dur_s=t[-1], q_start=q[0], q_end=q[-1], cmd_end=c[-1], delta_q=q[-1] - q[0],
                delta_cmd=c[-1] - c[0], cmd_minus_q_end=c[-1] - q[-1], cmd_minus_q_max=max(c - q),
                gap_to_empty_end=-.043 - q[-1], peak_tau=max(f), mean_tau=f.mean(), end_tau=f[-1],
                std_tau=f.std(), tau_p90=np.quantile(f, .9), max_dq=max(v), min_dq=min(v),
                mean_dq=v.mean(), end_dq=v[-1], tau_slope_q=slope(q), tau_slope_t=slope(t),
                tau_energy=np.sum(.5*(f[:-1] + f[1:]) * np.diff(q)),
                max_drop_ratio=np.max(drop, initial=0.), settled_flag=float(t[-1] >= .3 and max(abs(v[tail:])) < .01),
                ana_prefix_label=ana["classification"], ana_prefix_stiffness=ana["jaw_stiffness_nm_rad"],
                ana_prefix_gap=ana["gap_at_peak_rad"])


def stroke_features(raw, arm=None, prior_j1=np.nan):
    t = raw[:, 0]
    row = dict(q_start=raw[0, 1], cmd_start=raw[0, 3], start_s=t[0], end_s=t[-1], n_ticks=len(t))
    for prefix in PREFIXES:
        elapsed = ((t[-1] - t[0])*int(prefix[1:]) / 100 if prefix.startswith("p")
                   else int(prefix[1:-2]) / 1000.)
        n = np.searchsorted(t, t[0] + elapsed, side="right")
        stats = prefix_stats(raw[:n])
        if arm is not None:
            a = arm.iloc[:n]
            context = (a.palm_z.mean(), a.palm_vz.mean(), a.tau_0.mean(), a.tau_0.mean() - prior_j1,
                       a.wrench_ana_fz.iloc[-1] - a.wrench_ana_fz.iloc[0], a.wrench_ana_f_norm.max())
            stats.update(zip(ARM_CONTEXT_COLS, context))
            if prefix == "p100":
                row.update(zip(ARM_CONTEXT_COLS, context))
        row.update({f"{prefix}_{k}": v for k, v in stats.items()})
    row.update(ana_label=row["p100_ana_prefix_label"], ana_stiffness_nm_rad=row["p100_ana_prefix_stiffness"])
    # Raw ticks permit exact re-evaluation of analytical thresholds under gain and zero shifts.
    row.update({f"raw_{name}": raw[:, i].tolist() for i, name in enumerate(RAW)})
    return row


def _state_time(state):
    if not isinstance(state, dict):
        return None
    us = state.get("source_us")
    if us is None:
        return _state_time(state.get("state"))
    return float(us) / 1e6


def action_window(doc, name, session, source):
    request = doc.get("request") or doc.get("action") or {}
    if not isinstance(request, dict):
        request = {}
    args = doc.get("arguments") or doc.get("args") or request.get("arguments") or request
    result = doc.get("result") or {}
    if not isinstance(result, dict) or not isinstance(args, dict):
        return None
    start = _state_time(doc.get("start") or doc.get("before"))
    end = _state_time(doc.get("after") or result.get("final_state") or doc.get("final_state"))
    if start is None or end is None or not np.isfinite([start, end]).all() or end <= start:
        return None
    if result.get("state") in ("failed", "cancelled") or args.get("dry_run"):
        return None
    tool = str(doc.get("tool") or request.get("tool") or request.get("kind") or doc.get("kind", ""))
    name = str(name).lower().replace("_", "-")
    grip = ("grip" in tool or name in SEATED | AIR | {"t5-p3-close"} or
            bool(re.search(r"(?:^|-)(?:close|closed|pinch-close)\d*$", name)))
    inferred_side = "right" if re.search(r"(?:^|-)(?:r|right)(?:-|$)", name) else "left"
    side = args.get("side") or doc.get("side") or inferred_side
    target = args.get("position_rad")
    return dict(action_name=name, session_id=session, t_start=start, t_end=end, source=str(source),
                side=side, grip=grip, target_rad=target, retain=args.get("retain", False))


def _mcp_windows(path, session, rejected):
    """Join tool calls, accepted action IDs, and terminal states when stored separately."""
    calls, actions, rows = {}, {}, []
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            try:
                d = json.loads(line)
                if not isinstance(d, dict):
                    continue
                key = d.get("call_id", d.get("id"))
                event = d.get("event", d.get("kind"))
                if event in ("mcp_request", "request"):
                    if d.get("tool") in ("set_grip", "evo_set_grip", "evo_gripper"):
                        calls[key] = d
                    continue
                value = d.get("value") or d.get("result") or {}
                if isinstance(value, str):
                    value = json.loads(value)
                if not isinstance(value, dict):
                    continue
                aid = value.get("action_id")
                if key in calls and aid:
                    actions[aid] = calls[key]
                cmd = actions.get(aid, calls.get(key))
                if cmd and value.get("state") == "succeeded":
                    args = cmd.get("arguments") or {}
                    name = args.get("action_name") or cmd.get("action_name") or aid or key
                    # The controller records the dispatch wall clock in seconds.
                    # The terminal source stamp is on the same epoch as MCAP.
                    start = cmd.get("start") or cmd.get("before")
                    if start is None:
                        sec = cmd.get("time", cmd.get("time_ns", 0) * 1e-9)
                        start = {"source_us": sec * 1e6} if sec else None
                    row = action_window({**cmd, "start": start, "result": value}, name, session, f"{path}:{i}")
                    if row:
                        rows.append(row)
            except (ValueError, AttributeError, TypeError) as exc:
                rejected.append(dict(source=str(path), line=i, reason=str(exc)))
    return rows


def read_actions(root):
    rows, rejected = [], []
    for session in sorted(root.glob("20261202T*")):
        for path in sorted(session.glob("agent-workspace/output/*actions*/*.json")):
            try:
                doc = json.loads(path.read_text())
                row = action_window(doc, path.stem, session.name, path)
                if row:
                    rows.append(row)
                else:
                    rejected.append(dict(source=str(path), reason="missing or invalid action interval"))
            except (ValueError, TypeError, AttributeError) as exc:
                rejected.append(dict(source=str(path), reason=str(exc)))
        for path in session.rglob("mcp.jsonl"):
            rows.extend(_mcp_windows(path, session.name, rejected))
    return rows, rejected


def _physical_label(action):
    name = action["action_name"]
    if name.startswith("t5-") and action["session_id"] != TRIAL5:
        return ""
    if name == "t5-p3-close":
        return "cloth_retained"
    if name in SEATED:
        return "seated_empty"
    if name in AIR or ("v4_p1" in action["session_id"] and "close" in name and
                       ("air" in name or "hover" in name)):
        return "empty_air"
    return ""


def contact_events(arms, actions, clear_palm_z=None):
    """Label only named actions with complete, contiguous telemetry.

    For free-space clearance use the measured seated palm height in the session
    plus 2 mm, or an explicit surveyed palm-height cutoff in the same frame.
    """
    left = arms[arms.side.eq("left") & arms.era.str.startswith("dec")]
    events, rejected = [], []
    groups = [(ep, g.sort_values("stamp_s")) for ep, g in left.groupby("episode_id", sort=False)]
    for a in actions:
        if a["side"] != "left" or a["grip"]:
            continue
        name = a["action_name"]
        contact = name in CONTACT or bool(re.search(r"seat|contact|preload|descent-|probe-stop-hold", name))
        free = name in FREE or bool(re.search(r"hover|clear|retract|highlift|-pre$|pre-approach", name))
        if not (contact or free):
            continue
        start, end = a["t_start"], a["t_end"]
        candidates = []
        for ep, g in groups:
            t = g.stamp_s.to_numpy()
            i = t.searchsorted(start, side="left")
            j = t.searchsorted(end, side="right")
            if j - i < 2 or t[i] - start > .12 or end - t[j - 1] > .12 or max(np.diff(t[i:j])) > .15:
                continue
            b = g.iloc[i:j]
            known = set(b.trial_session) - {""}
            if known and known != {a["session_id"]}:
                continue
            prior = g.iloc[t.searchsorted(start - .5):i]
            prior = prior[prior.trial_session.isin(("", a["session_id"]))]
            if len(prior) and t[i] - prior.stamp_s.iloc[-1] > .15:
                prior = prior.iloc[:0]
            delta = b[["tau_0", "tau_3"]].iloc[-1] - b[["tau_0", "tau_3"]].iloc[0]
            drop = (prior.tau_0.median() - b.tau_0).to_numpy()
            onset = np.flatnonzero(drop >= .35 * drop.max()) if np.isfinite(drop).all() and drop.max() > 0 else []
            label = ("contact" if contact and (name in CONTACT or delta.tau_0 <= -.35)
                     else "free_space" if free and delta.tau_0 > -.35 else "")
            if label:
                candidates.append(dict(session_id=a["session_id"], episode_id=ep, action_name=name,
                                       t_start=start, t_end=end, dj1_eff=delta.tau_0, dj4_eff=delta.tau_3,
                                       onset_est_s=t[i + onset[0]] if label == "contact" and len(onset) else np.nan,
                                       palm_z_start=b.palm_z.iloc[0], palm_z_end=b.palm_z.iloc[-1],
                                       palm_z_min=b.palm_z.min(), label=label, n_ticks=j - i, source=a["source"]))
        if len(candidates) == 1:
            events.append(candidates[0])
        else:
            rejected.append(dict(source=a["source"], reason="ambiguous, missing telemetry, or failed effort criterion"))
    result = []
    if events:
        for _, g in pd.DataFrame(events).drop_duplicates(["session_id", "t_start", "t_end"]).groupby("session_id"):
            seated = g.loc[g.label.eq("contact"), "palm_z_end"]
            floor = clear_palm_z if clear_palm_z is not None else seated.median() + .002
            for row in g.sort_values("t_start").to_dict("records"):
                if row["label"] == "free_space" and not row["palm_z_min"] > floor:
                    rejected.append(dict(source=row["source"], reason="palm clearance unverified"))
                    continue
                result.append(row)
    events = pd.DataFrame(result, columns=EVENT_COLS)
    # Two concurrent actions cannot independently label the same telemetry.
    remove = set()
    for _, group in events.groupby("episode_id"):
        for idx, row in group.iterrows():
            others = group.drop(idx)
            if ((others.t_start < row.t_end) & (others.t_end > row.t_start)).any():
                remove.add(idx)
                rejected.append(dict(source=row.source, reason="overlapping action windows"))
    events = events.drop(index=list(remove)).sort_values(["session_id", "t_start"]).reset_index(drop=True)
    # Recompute support after removing ambiguous windows.
    for _, group in events.groupby("session_id"):
        prior = None
        for row in group.itertuples():
            bounds = (np.nan, np.nan) if prior is None else (prior.t_start, prior.t_end)
            events.loc[row.Index, ["context_start_s", "context_end_s"]] = bounds
            if row.label == "free_space":
                prior = row
    return events, rejected


def build_jaws(arms, actions, native):
    strokes = []
    session_history = {
        key: group[["stamp_s", "tau_0"]].drop_duplicates("stamp_s").sort_values("stamp_s")
        for key, group in arms.loc[arms.trial_session.ne("")].groupby(["trial_session", "side"])
    }
    for (ep, era, side, session), group in arms.groupby(META, sort=False, dropna=False):
        g = group.sort_values("stamp_s").drop_duplicates("stamp_s")
        history = session_history.get((session, side), g)
        raw = g[RAW].to_numpy(dtype=float, copy=True)
        t = raw[:, 0]
        nearby = [a for a in actions if a["grip"] and a["side"] == side and
                  (not session or a["session_id"] == session) and a["t_end"] >= t[0] and a["t_start"] <= t[-1]]
        # Native intervals are candidates only. Re-segment and trim using synchronized ticks.
        hints = native[(native.episode_id == ep) & (native.side == side)]
        anchors = [(a["t_start"], a["t_end"]) for a in nearby]
        if era == "oct_damiao":
            anchors.extend(hints[["start_s", "end_s"]].itertuples(index=False, name=None))
        closing = []
        for a in nearby:
            i = t.searchsorted(a["t_start"])
            j = t.searchsorted(a["t_end"], side="right")
            target = a.get("target_rad")
            if j <= i:
                continue
            has_target = isinstance(target, (int, float)) and np.isfinite(target)
            if has_target:
                missing = ~np.isfinite(raw[i:j, 3])
                raw[i:j, 3] = np.where(missing, target, raw[i:j, 3])
            if (_physical_label(a) or "close" in a["action_name"] or a.get("retain")
                    or (has_target and target - raw[i, 1] >= .03)):
                closing.append((a["t_start"], a["t_end"]))
        for i, j in segment_active_jaw_strokes(*raw.T, anchors=anchors, closing_windows=closing):
            match = [a for a in nearby if a["t_start"] - .04 <= t[i] <= a["t_end"] and a["t_start"] <= t[j - 1]]
            # Prefer the named action file over its duplicate tool log.
            named = [a for a in match if ".jsonl" not in a["source"]]
            match = named or match
            action = match[0] if len(match) == 1 else None
            physical = _physical_label(action) if action else ""
            h = history.stamp_s.searchsorted(t[i])
            row = stroke_features(raw[i:j], g.iloc[i:j], history.tau_0.iloc[:h].median())
            row.update(episode_id=ep, recording_run=ep.partition("__")[0], era=era, side=side,
                       session_id=action["session_id"] if action else session,
                       action_name=action["action_name"] if action else "", dec_physical_label=physical,
                       action_source=action["source"] if action else "",
                       native_stroke_overlap=bool(((hints.end_s >= t[i]) & (hints.start_s <= t[j - 1])).any()),
                       is_loaded_bite=(row["ana_label"] != "empty" if era == "oct_damiao" else
                                       physical == "cloth_retained" if physical else None))
            strokes.append(row)
    return pd.DataFrame(strokes)


def build(phase1_dir=PHASE1, out_dir=PHASE3, input_dir=None, clear_palm_z=None, *,
          urdf=None, sessions_dir=None, bags_dir=None):
    phase1_dir, out_dir = Path(phase1_dir), workspace_path(out_dir)
    urdf = Path(urdf) if urdf is not None else input_path(input_dir, "production.urdf", DEFAULT_URDF)
    sessions_dir = Path(sessions_dir) if sessions_dir is not None else input_path(input_dir, "sessions", HOST_SESSIONS)
    bags_dir = Path(bags_dir) if bags_dir is not None else input_path(input_dir, "bags", DEFAULT_DEC_BAGS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    phase1 = phase1_dir / "arm_samples.parquet"
    schema = pq.read_schema(phase1)
    parts, segments = [], []
    actions, rejected = read_actions(sessions_dir)
    trial_actions = [a for a in actions if a["session_id"] == TRIAL5]
    paths = [bags_dir / RUN / f"{RUN}_{i}.mcap" for i in (103, 104, 105)]
    dyn = {}
    if urdf.is_file() and any(path.is_file() for path in paths):
        dyn = {s: URDFArmDynamics(urdf, s, include_subtree_masses=False) for s in ("left", "right")}
    for path in paths:
        if not path.is_file() or not dyn:
            segments.append(dict(path=str(path), status="missing_segment" if not path.is_file() else "missing_urdf"))
            continue
        frames, _, meta = extract_mcap_episode(path, era="dec_towel_trial5", urdf_by_side=dyn)
        for frame in frames:
            # Phase 1 adds these seven nullable SysID-only fields at concatenation.
            for j in range(7):
                frame[f"tau_g_loaded_{j}"] = np.nan
            if trial_actions:
                inside = frame.stamp_s.between(min(a["t_start"] for a in trial_actions),
                                               max(a["t_end"] for a in trial_actions))
                frame.loc[inside, "trial_session"] = TRIAL5
            parts.append(frame)
        segments.append({"path": str(path), **meta})
    table = pa.Table.from_batches([], schema=schema)
    if parts:
        table = pa.Table.from_pandas(pd.concat(parts), schema=schema, preserve_index=False)
    cols = META + RAW + ARM
    arms = pd.read_parquet(phase1, columns=cols, filters=[("era", "in", ["oct_damiao", "dec_towel"])])
    arms = pd.concat([arms, table.select(cols).to_pandas()], ignore_index=True)
    events, skipped = contact_events(arms, actions, clear_palm_z)
    jaws = build_jaws(arms, actions, pd.read_parquet(phase1_dir / "jaw_strokes.parquet"))
    manifest = dict(segments=segments, trial5_arm_rows=len(table), actions=len(actions),
                    action_input=str(sessions_dir), urdf=str(urdf), contact_events=len(events),
                    onset_rule="35% of peak unloading relative to the preceding 0.5 s median; annotation only",
                    clearance_rule="surveyed palm limit or session median seated palm end height plus 0.002 m",
                    verified_label_source="Named actions and outcomes in Phase 3 brief, aligned to recorded windows",
                    unavailable_contact_onsets=int(events.loc[events.label.eq("contact"), "onset_est_s"].isna().sum()),
                    session_counts=events.session_id.value_counts().to_dict(),
                    clear_palm_z_m=clear_palm_z, rejected=rejected + skipped,
                    jaw_counts=jaws.era.value_counts().to_dict() if len(jaws) else {},
                    physical_labels=jaws.dec_physical_label.value_counts().to_dict() if len(jaws) else {})
    # Finish all four files before replacing any existing cache.
    with TemporaryDirectory(dir=out_dir) as tmp:
        stage = Path(tmp)
        pq.write_table(table, stage / "trial5_arm_samples.parquet")
        events.to_parquet(stage / "contact_events.parquet", index=False)
        jaws.to_parquet(stage / "jaw_strokes_clean.parquet", index=False)
        (stage / "contact_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        for name in ("trial5_arm_samples.parquet", "contact_events.parquet", "jaw_strokes_clean.parquet",
                     "contact_manifest.json"):
            (stage / name).replace(out_dir / name)
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=PHASE3)
    p.add_argument("--phase1-dir", type=Path, default=PHASE1)
    p.add_argument("--input-dir", type=Path, help="Root containing production.urdf, sessions and bags")
    p.add_argument("--urdf", type=Path)
    p.add_argument("--sessions-dir", type=Path)
    p.add_argument("--bags-dir", type=Path)
    p.add_argument("--clear-palm-z", type=float, help="Surveyed lower limit for free-space palm height (m)")
    print(json.dumps(build(**vars(p.parse_args())), indent=2))
