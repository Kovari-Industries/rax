"""E3. Estimate unloaded torque, then recover the external wrench in the base frame."""
from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from auto_research_agent.api.dynamics_impedance import jetson105_default
from experiments.icl_dynamics import phase2 as p
from experiments.icl_dynamics.models import project_torque_to_wrench, regression_metrics, wrench_projection_matrix


# Supporting force exerted by the arm (+Z upward in base_link) to hold +162.71 g wrist load
# under estimate_external_wrench's sign convention: w = (J^T)^+ (tau_meas - tau_free).
PAYLOAD_FZ = .16271 * 9.81
WRENCH = ["wrench_ana_" + axis for axis in ("fx", "fy", "fz", "tx", "ty", "tz")]
OCT_PROXY = "palm_z >= 0.80 m, jaw_q < -0.10 rad, abs(jaw_dq) < 0.05 rad/s"


def e3_features(with_temp=False):
    columns = p.joints("q", "dq", "ddq", "tau_g", "kp", "kd", "ff", *p.HISTORY)
    columns += [*p.PALM, "palm_vx", "palm_vy", "palm_vz", "carriage_m"]
    if with_temp:
        columns += p.joints("t_rotor", "t_mos")
    return tuple(columns)


def october_proxy(frame):
    return frame[(frame.era == "oct_damiao") & (frame.palm_z >= .8)
                 & (frame.jaw_q < -.10) & (frame.jaw_dq.abs() < .05)]


def causal_pool(frame, block):
    """Only logged frames available before the first query timestamp are eligible."""
    return frame[frame.stamp_s < block.stamp_s.min()]


def _temperature_blocks(arm, subset, limit, recent_n=0):
    """Candidate contiguous query blocks, optionally after a local context window."""
    candidates = []
    for ep, rows in subset.groupby("episode_id", observed=True):
        rows = rows.sort_values("stamp_s")
        local = arm[arm.episode_id == ep].sort_values("stamp_s")
        if recent_n:
            if len(local) <= recent_n:
                continue
            rows = rows[rows.stamp_s > local.stamp_s.iloc[recent_n - 1]]
        for _, segment in rows.groupby(rows.stamp_s.diff().gt(.15).cumsum()):
            for start in range(0, len(segment), limit):
                block = segment.iloc[start:start+limit]
                if len(block) >= min(limit, 16):
                    candidates.append(block)
    return candidates


def thermal_trials(arm, args):
    side = arm.side.iloc[0]
    context_n = 32 if args.quick else 256
    cool_max, hot_min = arm.t_rotor_0.quantile([.4, .7])
    hot_min = max(30., hot_min)
    cool = arm[(arm.t_rotor_0 <= cool_max) & (arm.t_rotor_0 < hot_min)]
    hot = arm[arm.t_rotor_0 >= hot_min]
    if len(cool) <= context_n:
        raise ValueError(f"Too few cool free-space rows for {side}")
    # Early cool recordings can each contain fewer than 256 eligible frames.
    # Keep a forward cool control once enough earlier cool frames exist across recordings.
    cutoff = cool.stamp_s.nsmallest(context_n).max()
    refs = _temperature_blocks(arm, cool[cool.stamp_s > cutoff], args.query_rows)
    if not refs:
        raise ValueError(f"No causal cool reference block for {side}")
    first_ref_end = min(b.stamp_s.max() for b in refs)
    candidates = _temperature_blocks(arm, hot[hot.stamp_s > first_ref_end], args.query_rows, context_n)
    if not candidates:
        raise ValueError(f"No eligible hot blocks for {side}")
    # Test the hottest eligible block on each recording day, including the peak-temperature run.
    by_day = {}
    for block in candidates:
        day = int(block.stamp_s.iloc[0] // 86400)
        if day not in by_day or block.t_rotor_0.mean() > by_day[day].t_rotor_0.mean():
            by_day[day] = block
    # Keep the longest available cool training history while keeping *every*
    # static-context row earlier than the cool control and all hot queries.
    hot_blocks = list(by_day.values())
    if not args.quick:
        # Refresh the recent window within the hottest recording as well as across days.
        peak = max(hot_blocks, key=lambda b: b.t_rotor_0.mean())
        same_recording = [b for b in candidates if b is not peak and b.episode_id.iloc[0] == peak.episode_id.iloc[0]
                          and b.stamp_s.min() > first_ref_end]
        if same_recording:
            hot_blocks.append(min(same_recording, key=lambda b: abs(b.stamp_s.mean() - peak.stamp_s.mean())))
    hot_blocks.sort(key=lambda b: b.stamp_s.min())
    first_hot = hot_blocks[0].stamp_s.min()
    reference = max((b for b in refs if b.stamp_s.max() < first_hot), key=lambda b: b.stamp_s.max())
    static = causal_pool(cool, reference)
    trials = []
    blocks = [("cool_reference", reference), *(("hot", b) for b in hot_blocks)]
    for regime, block in blocks:
        ep = block.episode_id.iloc[0]
        recent = causal_pool(arm[arm.episode_id == ep], block)
        if len(recent) < context_n:
            recent = causal_pool(arm, block)
        for strategy, method, with_temp in (("static_cool", "uniform", False),
                                            ("static_cool", "uniform", True),
                                            ("recent", "recency", True),
                                            ("pose_knn", "pose_knn", True)):
            pool = recent if method == "recency" else static
            ids = p.context_ids(pool, context_n, args.seed, method, query=block)
            trials.append(p.Trial("3.3", f"{side}/{regime}/{ep}", ids, block.index.to_numpy(),
                                  p.ABLATION, e3_features(with_temp), selection=method, variant=strategy,
                                  details=dict(side=side, regime=regime, with_temp=with_temp,
                                               cool_max_c=float(cool_max), hot_min_c=float(hot_min),
                                               query_temp_range_c=[float(block.t_rotor_0.min()),
                                                                   float(block.t_rotor_0.max())])))
    return trials


def plan_trials(frame, args):
    n = 48 if args.quick else 512
    free = frame[(frame.era == "sysid_unloaded") & frame.is_known_freespace]
    free = free[free.episode_id.astype(str).str.contains(r"__(?:staging|startup)")]
    oct_free = october_proxy(frame)
    loaded = frame[(frame.era == "sysid_305g") & (frame.side == "left") & frame.is_low_speed]
    features = e3_features()
    trials = []
    def trial(suite, name, pool, query, models, method="uniform", strata=None, **details):
        c = p.context_ids(pool, n, args.seed, method, query=query, strata=strata)
        trials.append(p.Trial(suite, name, c, query.index.to_numpy(), models, features,
                              selection=method, details=details))

    for side in ("left", "right"):
        arm = free[free.side == side]
        oct_arm = oct_free[oct_free.side == side]
        episodes = p.diverse_episodes(arm, 2 if args.quick else arm.episode_id.nunique())
        for ep in episodes:
            pool, held = p.episode_split(arm, [ep])
            q = p.query_sample(held, args.query_rows)
            split = f"sysid_unloaded/{side}/{ep}"
            trial("3.1", split, pool, q, p.DIRECT)
            trial("3.1", split, pool, q, ("kumo_s_fast", "seldon_mini"), "pose_knn")
            if ep in (episodes[0], episodes[-1]):
                trial("3.4", split, pool, q, p.DIRECT, trajectory="confirmed_unloaded")
        motion = oct_arm[~oct_arm.is_low_speed]
        held_ids = p.diverse_episodes(motion, 1 if args.quick else 2)
        # Purge overlapping recording windows against the entire original held episode.
        pool, held = p.episode_split(oct_arm, held_ids)
        q = p.query_sample(held[~held.is_low_speed], args.query_rows)
        trial("3.4", f"oct_damiao/{side}/motion", pool, q, p.DIRECT, trajectory="october_motion_proxy")
        trials.extend(thermal_trials(oct_arm, args))

    left = free[free.side == "left"]
    combined = pd.concat([left, oct_free[oct_free.side == "left"]])
    for name, pool, held in (("combined", combined, loaded),
                             ("overlap_only", left, loaded[loaded.q_3 <= .52])):
        q = p.query_sample(held, args.query_rows)
        # Equal allocation by era and J4 bins gives rare intermediate poses room in 512 rows.
        strata = pool.era.astype(str) + "/" + np.floor(pool.q_3 * 10).astype(int).astype(str)
        models = ("analytical_raw", "calibrated_physics", "lgbm", "kumo_s_fast", "kumo_m_fast", "tabicl_v2", "seldon_mini")
        for method, family in (("uniform", models), ("pose_knn", ("kumo_s_fast", "seldon_mini"))):
            trial("3.2", f"sysid_305g/left/{name}", pool, q, family, method, strata,
                  context_pool=name, eligible_query_rows=len(held))
            poses = pool.loc[trials[-1].context, "q_3"]
            trials[-1].details.update(context_j4_range_rad=[float(poses.min()), float(poses.max())],
                                      context_j4_bin_edges_rad=np.linspace(0, 1.5, 16).tolist(),
                                      context_j4_bin_counts=np.histogram(poses, np.linspace(0, 1.5, 16))[0].tolist())
    return trials


def analytical_torque(frame):
    friction = np.stack([jetson105_default(side).coulomb_friction_nm for side in ("left", "right")])
    f = friction[(frame.side == "right").to_numpy(dtype=int)]
    return frame[p.joints("tau_g")].to_numpy() + f * np.tanh(frame[p.joints("dq")].to_numpy() / .002)


def injection(J, tau_free, seed):
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1, 1, size=(len(J), 6)) * [10., 10., 10., 1.5, 1.5, 1.5]
    return w, tau_free + np.einsum("nij,ni->nj", J, w)


def force_interval(J, observed, q10, q90):
    """Coordinate extrema of the projected joint-quantile box. No joint independence assumption."""
    projection = wrench_projection_matrix(J)[:, :3]
    center = np.einsum("nij,nj->ni", projection, observed - (q10 + q90)*.5)
    half = np.einsum("nij,nj->ni", abs(projection), (q90 - q10)*.5)
    return center - half, center + half


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def wrench_metrics(trial, frame, pred, model, J, payload_delta, seed):
    measured = frame[p.joints("tau")].to_numpy()
    if trial.suite == "3.4":
        true, obs = injection(J, measured, seed)
    else:
        obs = measured
    w = project_torque_to_wrench(J, obs - pred.pred)
    if model == "analytical_raw":
        # Phase 1 stored the raw estimator at each timestamp. Superpose only the injected increment.
        w = frame[WRENCH].to_numpy().astype(float)
        if trial.suite == "3.4":
            w += project_torque_to_wrench(J, obs - measured)
    force = w[:, :3]
    norm = np.linalg.norm(force, axis=1)
    out = dict(force_rms_n=rms(norm), mean_fz_n=float(force[:, 2].mean()))
    if trial.suite == "3.2":
        delta_w = project_torque_to_wrench(J, payload_delta)
        return dict(**out, payload_fz_true_n=PAYLOAD_FZ, fz_mae_n=float(abs(w[:, 2] - PAYLOAD_FZ).mean()),
                    fz_mean_abs_error_n=abs(out["mean_fz_n"] - PAYLOAD_FZ),
                    fz_rmse_n=rms(w[:, 2] - PAYLOAD_FZ), sensitivity_ratio=out["mean_fz_n"]/PAYLOAD_FZ,
                    urdf_delta_holding_torque_mean_nm=payload_delta.mean(axis=0).tolist(),
                    urdf_delta_projected_wrench_mean=delta_w.mean(axis=0).tolist(),
                    fz_mae_to_projected_holding_delta_n=float(abs(w[:, 2] - delta_w[:, 2]).mean()))
    torque = regression_metrics(measured, pred.pred, pred.q10, pred.q90)
    out.update(torque=torque, torque_rmse_nm=torque["overall_rmse"])
    if trial.suite != "3.4":
        return dict(**out, false_force_rms_n=rms(norm), fz_mae_n=float(abs(w[:, 2]).mean()),
                    fz_rms_n=rms(w[:, 2]), false_force_p95_n=float(np.percentile(norm, 95)))
    err = w - true
    out.update(wrench_rmse=np.sqrt(np.mean(err**2, axis=0)).tolist(),
               force_vector_rmse_n=rms(np.linalg.norm(err[:, :3], axis=1)),
               force_norm_rmse_n=rms(norm - np.linalg.norm(true[:, :3], axis=1)))
    if pred.q10 is not None:
        low, high = force_interval(J, obs, pred.q10, pred.q90)
        inside = (low <= true[:, :3]) & (true[:, :3] <= high)
        out["force_box"] = dict(method="linear extrema of marginal q10-q90 torque box",
                                axis_coverage=inside.mean(axis=0).tolist(),
                                joint_xyz_coverage=float(inside.all(axis=1).mean()),
                                mean_axis_width_n=(high - low).mean(axis=0).tolist())
    return out


def add_drift(report):
    refs = {}
    for row in report["results"]:
        s = report["splits"][row["split_id"]]
        if s.get("regime") == "cool_reference":
            refs[s["side"], s["variant"], s["with_temp"], row["model"]] = row["metrics"]
    for row in report["results"]:
        s = report["splits"][row["split_id"]]
        if s.get("regime") == "hot":
            ref = refs[s["side"], s["variant"], s["with_temp"], row["model"]]
            for metric in ("torque_rmse_nm", "false_force_rms_n"):
                row["metrics"][metric + "_hot_minus_cool"] = row["metrics"][metric] - ref[metric]


def main():
    parser = p.parser_for("e3_external_wrench")
    parser.add_argument("--loaded-urdf", type=Path, default=p.DEFAULT_LOADED_URDF)
    args = parser.parse_args()
    args.query_rows = (24 if args.quick else 256) if args.query_rows is None else args.query_rows
    if args.query_rows < 1:
        raise ValueError("--query-rows must be positive")
    index = p.read_index(args.arm_parquet, "tau", ["oct_damiao", "sysid_305g", "sysid_unloaded"])
    trials = plan_trials(index, args)
    del index
    geometry = {}
    def score(trial, query, result, model):
        key = (query.index.to_numpy().tobytes(), trial.suite == "3.2")
        if key not in geometry:
            nominal = p.kinematics(query, args.urdf)
            delta = None
            if trial.suite == "3.2":
                delta = p.kinematics(query, args.loaded_urdf)["tau_gravity_nm"] - nominal["tau_gravity_nm"]
            geometry[key] = nominal["jacobian_6x7"], delta
        return wrench_metrics(trial, query, result, model, *geometry[key], args.seed)

    report = p.evaluate(args, trials, "tau", WRENCH, analytical_torque, score)
    report.update(october_free_space_proxy=OCT_PROXY, damping=.01, torque_joint_order=[f"J{j}" for j in range(1, 8)],
                  wrench_axis_units=["Fx (N)", "Fy (N)", "Fz (N)", "Tx (Nm)", "Ty (Nm)", "Tz (Nm)"],
                  urdf_convention="The URDF delta is loaded minus nominal actuator holding torque (+Z supporting force at the palm for a downward hanging weight).")
    add_drift(report)
    p.write_report(report, args.output_json, "force_rms_n")


if __name__ == "__main__":
    main()
