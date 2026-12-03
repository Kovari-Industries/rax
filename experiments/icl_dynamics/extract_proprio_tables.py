"""Read-only offline extractor producing canonical Parquet tables for ICL dynamics experiments.

Extracts time-aligned arm proprioception (`arm_samples.parquet`), jaw closing strokes
(`jaw_strokes.parquet`), and a provenance/baseline audit (`dataset_manifest.json`) across
all four host recording eras without loading camera frames or touching live robot state:
  - Era A (`dec_towel`): Dec 1-2 physical towel-folding closed MCAPs + RAX campaign ledgers
  - Era B (`nov30_retention`): Nov 30 towel-retention MCAPs
  - Era C (`oct_damiao`): Oct 19-20 MCAPs with 100 Hz DaMiao wire telemetry & config
  - Era D (`sysid_305g`, `sysid_unloaded`): Controlled bidirectional holds (+162.71 g wrist load)
    and unloaded free-space actuator-learning JSONL traces.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import glob
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from auto_research_agent.api.dynamics_impedance import (
    ActuatorImpedanceConfig,
    identify_jaw_impedance,
    jetson105_default,
)
from experiments.icl_dynamics.urdf_dynamics import URDFArmDynamics


SIDES = ("left", "right")
DEFAULT_PROD_URDF = Path("/home/benson/rax/.local-runtime/towel-fold/physical/production.urdf")
DEFAULT_LOADED_URDF = Path(
    "/home/benson/evo_ws/src/evo/profile-runs/jetson-105/left-wrist-305g/loaded-robot.urdf"
)
DEFAULT_DEC_BAGS_DIR = Path("/home/benson/rax/.local-runtime/towel-fold/physical/bags")
DEFAULT_NOV30_BAGS_DIR = Path(
    "/home/benson/evo_ws/src/evo/profile-runs/jetson-105/towel-retention-20261130/bags"
)
DEFAULT_OCT_BAGS_DIR = Path("/home/benson/evo_bags")
DEFAULT_CAMPAIGNS_DIR = Path.home() / ".local/share/rax/campaigns"
DEFAULT_SYSID_305G_DIR = Path("/home/benson/evo_ws/src/evo/profile-runs/jetson-105/left-wrist-305g")
DEFAULT_ACTUATOR_DIR = Path("/home/benson/evo_ws/src/evo/profile-runs/actuator-learning-20261021")


def _stamp_s(stamp) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def _load_campaign_trials(campaigns_dir: Path) -> List[Dict[str, Any]]:
    trials: List[Dict[str, Any]] = []
    if not campaigns_dir.exists():
        return trials
    for p in sorted(campaigns_dir.glob("jetson105-towel-dec01*/ledger.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        camp = p.parent.name
        for t in d.get("trials", []):
            start, end = t.get("start"), t.get("end")
            if start is None or end is None:
                continue
            ev = t.get("evidence") or {}
            trials.append(
                dict(
                    campaign=camp,
                    trial_id=int(t.get("id", -1)),
                    session=str(t.get("session") or ""),
                    phase=str(t.get("phase") or ""),
                    outcome=str(t.get("outcome") or ""),
                    start_s=float(start),
                    end_s=float(end),
                    left_lift_retained=ev.get("left_lift_retained"),
                    left_pull_retained=ev.get("left_pull_retained"),
                    measured_closed_jaw_rad=ev.get("measured_closed_jaw_rad"),
                    corrected_fk_lift_mm=ev.get("corrected_fk_lift_mm"),
                    first_divergence=ev.get("first_divergence"),
                )
            )
    return trials


def _match_trial(stamp_s: float, trials: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for t in trials:
        if t["start_s"] <= stamp_s <= t["end_s"]:
            return t
    return None


def _compute_causal_features(
    t: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Strictly causal acceleration and multi-horizon hysteresis descriptors (no future leakage)."""
    n = len(t)
    # Evo identifies source samples in integer microseconds. Compare on the
    # same clock, including samples exactly on a window boundary.
    if not np.isfinite(t).all():
        raise ValueError("Expected finite source timestamps")
    us = np.rint(t * 1_000_000).astype(np.int64)
    if np.any(np.diff(us) <= 0):
        raise ValueError("Expected strictly increasing source timestamps")
    ddq = np.zeros_like(dq)
    alpha_ema = 0.35
    for i in range(1, n):
        dt_us = us[i] - us[i - 1]
        if 100 < dt_us <= 150_000:
            raw_acc = (dq[i] - dq[i - 1]) / (dt_us / 1_000_000)
            ddq[i] = alpha_ema * raw_acc + (1.0 - alpha_ema) * ddq[i - 1]
        else:
            ddq[i] = 0.0

    # Approach sign: remember last non-trivial motion direction across static holds
    approach_sign = np.zeros_like(dq)
    last_dir = np.zeros(7, dtype=np.float64)
    for i in range(n):
        if i > 0 and us[i] - us[i - 1] > 500_000:
            last_dir[:] = 0.0
        moving = np.abs(dq[i]) > 0.015
        last_dir = np.where(moving, np.sign(dq[i]), last_dir)
        approach_sign[i] = last_dir

    out: Dict[str, np.ndarray] = {
        "ddq": ddq,
        "approach_sign": approach_sign,
    }
    for lag_ms in (20, 100, 300):
        lag_us = lag_ms * 1000
        prior = us.searchsorted(us - lag_us, side="right") - 1
        # The runtime keeps 400 ms of samples and also limits the age of
        # the sample used for each lag.
        max_age = min(400_000, lag_us * 5 // 2 + 50_000)
        valid = (prior >= 0) & (us - us[prior] <= max_age)
        for name, values in (("dq", q), ("dtau", tau)):
            delta = np.zeros_like(values)
            delta[valid] = values[valid] - values[prior[valid]]
            out[f"{name}_hist_{lag_ms}ms"] = delta

    # Include both endpoints. A gap cannot carry velocity into a new window.
    csum = np.vstack([np.zeros((1, 7)), np.cumsum(dq * dq, axis=0)])
    end = np.arange(1, n + 1)
    lo = us.searchsorted(us - 100_000, side="left")
    out["vel_rms_100ms"] = np.sqrt((csum[end] - csum[lo]) / (end - lo)[:, None])
    return out


def compute_episode_arm_dataframe(
    *,
    episode_id: str,
    era: str,
    side: str,
    stamps_s: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    tau: np.ndarray,
    q_cmd: np.ndarray,
    dq_cmd: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    ff: np.ndarray,
    t_rotor: np.ndarray,
    t_mos: np.ndarray,
    carriage_m: np.ndarray,
    jaw_q: np.ndarray,
    jaw_dq: np.ndarray,
    jaw_tau: np.ndarray,
    jaw_cmd: np.ndarray,
    has_damiao_telemetry: np.ndarray,
    config: ActuatorImpedanceConfig,
    urdf_dyn: URDFArmDynamics,
    payload_mass_kg: float = 0.0,
    is_known_freespace: bool = False,
    target_hz: float = 50.0,
    trials: Sequence[Dict[str, Any]] = (),
    damping_wrench: float = 1e-2,
    mit_modes: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Build a table for one time-ordered arm episode.

    History uses stamps_s. target_hz is accepted for compatibility with callers
    that also pass the rate at which they sampled the episode.
    """
    n = len(stamps_s)
    if n == 0:
        return pd.DataFrame()

    # Vectorized URDF FK, Jacobian, and KDL-parity gravity torque
    finger_clean = np.where(np.isfinite(jaw_q), jaw_q, 0.0)
    carriage_clean = np.where(np.isfinite(carriage_m), carriage_m, 0.3)
    kin = urdf_dyn.compute(q, carriage_m=carriage_clean, finger_rad=finger_clean)
    J = kin["jacobian_6x7"]  # (N, 6, 7)
    tau_g = kin["tau_gravity_nm"]  # (N, 7)
    palm_pos = kin["palm_pos_m"]  # (N, 3)
    palm_vel = np.einsum("nij,nj->ni", J[:, :3, :], dq)  # (N, 3)

    # Analytical gravity sag: (1 - ff) * tau_g / kq on MIT joints, 0 on POS_FORCE
    mit_mask = np.broadcast_to(config.mit if mit_modes is None else mit_modes, (n, 7))
    # POS_FORCE stiffness is a calibrated equivalent, independent of the MIT gain.
    kq_eff = np.where(mit_mask, np.where(np.isfinite(kp) & (kp > 0), kp, config.kq),
                      config.pos_force_equiv_kp)
    ff_eff = np.where(mit_mask & np.isfinite(ff), ff, np.asarray(config.tau_ff_scale)[None, :])
    sag_ana = np.where(mit_mask, (1.0 - ff_eff) * tau_g / kq_eff, 0.0)
    sag_ana_mm = 1000.0 * np.einsum("nij,nj->ni", J[:, :3, :], sag_ana)

    q_err = q_cmd - q
    dq_err = dq_cmd - dq
    sag_obs_mm = 1000.0 * np.einsum(
        "nij,nj->ni", J[:, :3, :], np.where(np.isfinite(q_err), q_err, 0.0)
    )
    sag_obs_mm = np.where(np.all(np.isfinite(q_err), axis=1)[:, None], sag_obs_mm, np.nan)

    # Analytical external wrench matching dynamics_impedance.estimate_external_wrench
    # Solve (J J^T + d^2 I) w = J ext  <=>  min_w ||J^T w - ext||^2 + d^2 ||w||^2
    coulomb = np.asarray(config.coulomb_friction_nm, dtype=np.float64)[None, :]
    tau_ext = tau - tau_g - coulomb * np.tanh(dq / 0.002)
    gram = np.einsum("nik,njk->nij", J, J) + (damping_wrench**2) * np.eye(6)[None, :, :]
    rhs = np.einsum("nij,nj->ni", J, tau_ext)
    wrench_ana = np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]  # (N, 6)
    jtw = np.einsum("nji,nj->ni", J, wrench_ana)  # (N, 7)
    wrench_res = np.linalg.norm(tau_ext - jtw, axis=1)
    wrench_fnorm = np.linalg.norm(wrench_ana[:, :3], axis=1)

    # Translational stiffness diagonal K_trans_diag (N, 3) & condition number of J
    J3 = J[:, :3, :]
    cx3 = np.einsum("nik,nk,njk->nij", J3, 1.0 / kq_eff, J3) + 1e-5 * np.eye(3)[None, :, :]
    k_trans_inv = np.linalg.solve(cx3, np.broadcast_to(np.eye(3), (n, 3, 3)))
    k_trans_diag = np.diagonal(k_trans_inv, axis1=1, axis2=2)
    cond_j = np.linalg.cond(J)

    causal = _compute_causal_features(stamps_s, q, dq, tau)
    has_temp = np.any(np.isfinite(t_rotor) | np.isfinite(t_mos), axis=1)
    is_low_speed = np.max(np.abs(dq), axis=1) <= 0.025

    # Trial tags (for Dec towel sessions)
    trial_session = [""] * n
    trial_phase = [""] * n
    ledger_retained = np.full(n, np.nan, dtype=np.float64)
    if trials:
        for i in range(n):
            m = _match_trial(stamps_s[i], trials)
            if m is not None:
                trial_session[i] = m["session"]
                trial_phase[i] = m["phase"]
                if m["left_lift_retained"] is not None:
                    ledger_retained[i] = float(bool(m["left_lift_retained"]))

    cols: Dict[str, Any] = {
        "episode_id": [episode_id] * n,
        "era": [era] * n,
        "side": [side] * n,
        "stamp_s": stamps_s.astype(np.float64),
        "t_rel_s": (stamps_s - stamps_s[0]).astype(np.float32),
        "payload_mass_kg": np.full(n, payload_mass_kg, dtype=np.float32),
        "is_known_freespace": np.full(n, is_known_freespace, dtype=bool),
        "has_damiao_telemetry": has_damiao_telemetry.astype(bool),
        "has_temp": has_temp.astype(bool),
        "is_low_speed": is_low_speed.astype(bool),
        "trial_session": trial_session,
        "trial_phase": trial_phase,
        "ledger_lift_retained": ledger_retained.astype(np.float32),
        "carriage_m": carriage_m.astype(np.float32),
        "jaw_q": jaw_q.astype(np.float32),
        "jaw_dq": jaw_dq.astype(np.float32),
        "jaw_tau": jaw_tau.astype(np.float32),
        "jaw_cmd": jaw_cmd.astype(np.float32),
        "palm_x": palm_pos[:, 0].astype(np.float32),
        "palm_y": palm_pos[:, 1].astype(np.float32),
        "palm_z": palm_pos[:, 2].astype(np.float32),
        "palm_vx": palm_vel[:, 0].astype(np.float32),
        "palm_vy": palm_vel[:, 1].astype(np.float32),
        "palm_vz": palm_vel[:, 2].astype(np.float32),
        "cond_J": cond_j.astype(np.float32),
        "k_trans_x": k_trans_diag[:, 0].astype(np.float32),
        "k_trans_y": k_trans_diag[:, 1].astype(np.float32),
        "k_trans_z": k_trans_diag[:, 2].astype(np.float32),
        "sag_ana_mm_x": sag_ana_mm[:, 0].astype(np.float32),
        "sag_ana_mm_y": sag_ana_mm[:, 1].astype(np.float32),
        "sag_ana_mm_z": sag_ana_mm[:, 2].astype(np.float32),
        "sag_obs_mm_x": sag_obs_mm[:, 0].astype(np.float32),
        "sag_obs_mm_y": sag_obs_mm[:, 1].astype(np.float32),
        "sag_obs_mm_z": sag_obs_mm[:, 2].astype(np.float32),
        "wrench_ana_fx": wrench_ana[:, 0].astype(np.float32),
        "wrench_ana_fy": wrench_ana[:, 1].astype(np.float32),
        "wrench_ana_fz": wrench_ana[:, 2].astype(np.float32),
        "wrench_ana_tx": wrench_ana[:, 3].astype(np.float32),
        "wrench_ana_ty": wrench_ana[:, 4].astype(np.float32),
        "wrench_ana_tz": wrench_ana[:, 5].astype(np.float32),
        "wrench_ana_f_norm": wrench_fnorm.astype(np.float32),
        "wrench_ana_res_nm": wrench_res.astype(np.float32),
    }

    for j in range(7):
        cols[f"q_{j}"] = q[:, j].astype(np.float32)
        cols[f"dq_{j}"] = dq[:, j].astype(np.float32)
        cols[f"ddq_{j}"] = causal["ddq"][:, j].astype(np.float32)
        cols[f"tau_{j}"] = tau[:, j].astype(np.float32)
        cols[f"q_cmd_{j}"] = q_cmd[:, j].astype(np.float32)
        cols[f"dq_cmd_{j}"] = dq_cmd[:, j].astype(np.float32)
        cols[f"q_err_{j}"] = q_err[:, j].astype(np.float32)
        cols[f"dq_err_{j}"] = dq_err[:, j].astype(np.float32)
        cols[f"tau_g_{j}"] = tau_g[:, j].astype(np.float32)
        cols[f"tau_ext_{j}"] = tau_ext[:, j].astype(np.float32)
        cols[f"sag_ana_{j}"] = sag_ana[:, j].astype(np.float32)
        cols[f"mit_{j}"] = mit_mask[:, j]
        # Match Evo's Gains input. Equivalent POS_FORCE stiffness is used
        # only in the analytical compliance calculation above.
        for name, values in (("kp", kp), ("kd", kd), ("ff", ff)):
            cols[f"{name}_{j}"] = np.where(mit_mask[:, j], values[:, j], 0.).astype(np.float32)
        cols[f"t_rotor_{j}"] = t_rotor[:, j].astype(np.float32)
        cols[f"t_mos_{j}"] = t_mos[:, j].astype(np.float32)
        cols[f"approach_sign_{j}"] = causal["approach_sign"][:, j].astype(np.float32)
        cols[f"vel_rms_100ms_{j}"] = causal["vel_rms_100ms"][:, j].astype(np.float32)
        for lag_ms in (20, 100, 300):
            cols[f"dq_hist_{lag_ms}ms_{j}"] = causal[f"dq_hist_{lag_ms}ms"][:, j].astype(np.float32)
            cols[f"dtau_hist_{lag_ms}ms_{j}"] = causal[f"dtau_hist_{lag_ms}ms"][:, j].astype(np.float32)

    return pd.DataFrame(cols)


def _extract_jaw_strokes_for_episode(
    episode_id: str,
    era: str,
    side: str,
    jaw_rows: List[Tuple[float, float, float, float, float]],
    arm_df: Optional[pd.DataFrame],
    trials: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Split native-rate jaw closure/hold strokes and compute prefix + analytical baseline features.

    Each jaw_row is `(stamp_s, pos_rad, vel_rad_s, cmd_rad, effort_nm)`.
    """
    if not jaw_rows:
        return []
    a = np.asarray(jaw_rows, dtype=np.float64)
    out: List[Dict[str, Any]] = []
    start = peak = 0

    def _prefix_stats(sub: np.ndarray) -> Dict[str, float]:
        t_s, q_s, v_s, cmd_s, eff_s = sub[:, 0], sub[:, 1], sub[:, 2], sub[:, 3], sub[:, 4]
        f_s = np.abs(eff_s)
        dur = float(max(t_s[-1] - t_s[0], 1e-6))
        dq_span = float(q_s[-1] - q_s[0])
        slope_q = float(np.polyfit(q_s, f_s, 1)[0]) if len(q_s) >= 2 and np.ptp(q_s) > 1e-4 else np.nan
        slope_t = float(np.polyfit(t_s - t_s[0], f_s, 1)[0]) if len(t_s) >= 2 and dur > 1e-3 else np.nan
        drops = (f_s[:-1] - f_s[1:]) / np.maximum(f_s[:-1], 0.15) if len(f_s) >= 2 else np.array([0.0])
        max_drop = float(np.max(drops)) if len(drops) else 0.0
        return {
            "dur_s": dur,
            "q_end": float(q_s[-1]),
            "cmd_end": float(cmd_s[-1]),
            "delta_q": dq_span,
            "delta_cmd": float(cmd_s[-1] - cmd_s[0]),
            "cmd_minus_q_end": float(cmd_s[-1] - q_s[-1]),
            "gap_to_empty_end": float(-0.043 - q_s[-1]),
            "peak_tau": float(np.max(f_s)),
            "mean_tau": float(np.mean(f_s)),
            "end_tau": float(f_s[-1]),
            "min_dq": float(np.min(v_s)),
            "mean_dq": float(np.mean(v_s)),
            "tau_slope_q": slope_q,
            "tau_slope_t": slope_t,
            "max_drop_ratio": max_drop,
        }

    def finish(stop: int, stroke_idx: int) -> None:
        stroke = a[start:stop]
        if len(stroke) < 5 or (stroke[:, 3].max() - stroke[0, 3]) < 0.02:
            return
        samples = [
            dict(stamp_s=r[0], position_rad=r[1], command_rad=r[3], effort_nm=r[4])
            for r in stroke
        ]
        ana = identify_jaw_impedance(samples)
        row: Dict[str, Any] = {
            "episode_id": episode_id,
            "era": era,
            "side": side,
            "stroke_idx": stroke_idx,
            "start_s": float(stroke[0, 0]),
            "end_s": float(stroke[-1, 0]),
            "n_ticks": int(len(stroke)),
            "q_start": float(stroke[0, 1]),
            "cmd_start": float(stroke[0, 3]),
            "ana_label": str(ana["classification"]),
            "ana_stiffness_nm_rad": (
                np.nan if ana["jaw_stiffness_nm_rad"] is None else float(ana["jaw_stiffness_nm_rad"])
            ),
            "ana_onset_angle_rad": (
                np.nan if ana["onset_angle_rad"] is None else float(ana["onset_angle_rad"])
            ),
            "ana_peak_effort_nm": float(ana["peak_effort_nm"]),
            "ana_gap_at_peak_rad": float(ana["gap_at_peak_rad"]),
            "ana_slip_detected": bool(ana["slip_detected"]),
            "ana_drop_ratio": float(ana["drop_ratio"]),
        }
        # Prefix features at 25%, 50%, 75%, 100% of closing stroke
        for pct in (25, 50, 75, 100):
            k = max(2, int(math.ceil(len(stroke) * (pct / 100.0))))
            pstats = _prefix_stats(stroke[:k])
            for pk, pv in pstats.items():
                row[f"p{pct}_{pk}"] = pv

        # Arm context during stroke (palm height & vertical force shift)
        if arm_df is not None and len(arm_df) > 0:
            mask = (arm_df["stamp_s"] >= row["start_s"]) & (arm_df["stamp_s"] <= row["end_s"])
            sub_arm = arm_df.loc[mask]
            if len(sub_arm) > 0:
                row["palm_z_mean"] = float(sub_arm["palm_z"].mean())
                row["palm_vz_mean"] = float(sub_arm["palm_vz"].mean())
                row["arm_fz_delta"] = float(sub_arm["wrench_ana_fz"].iloc[-1] - sub_arm["wrench_ana_fz"].iloc[0])
                row["arm_fnorm_peak"] = float(sub_arm["wrench_ana_f_norm"].max())
            else:
                row["palm_z_mean"] = np.nan
                row["palm_vz_mean"] = np.nan
                row["arm_fz_delta"] = np.nan
                row["arm_fnorm_peak"] = np.nan
        else:
            row["palm_z_mean"] = np.nan
            row["palm_vz_mean"] = np.nan
            row["arm_fz_delta"] = np.nan
            row["arm_fnorm_peak"] = np.nan

        m = _match_trial(0.5 * (row["start_s"] + row["end_s"]), trials)
        row["ledger_session"] = m["session"] if m else ""
        row["ledger_outcome"] = m["outcome"] if m else ""
        row["ledger_lift_retained"] = (
            np.nan if (m is None or m["left_lift_retained"] is None) else float(bool(m["left_lift_retained"]))
        )
        row["ledger_pull_retained"] = (
            np.nan if (m is None or m["left_pull_retained"] is None) else float(bool(m["left_pull_retained"]))
        )
        out.append(row)

    stroke_counter = 0
    for i, command in enumerate(a[:, 3]):
        if command < a[peak, 3] - 0.015:
            finish(peak + 1, stroke_counter)
            stroke_counter += 1
            start = peak = i
        elif command >= a[peak, 3]:
            peak = i
        elif a[peak, 3] - a[start, 3] < 0.02 and command < a[start, 3]:
            start = peak = i
    finish(len(a), stroke_counter)
    return out


def extract_mcap_episode(
    mcap_path: Path,
    *,
    era: str,
    urdf_by_side: Dict[str, URDFArmDynamics],
    target_hz: float = 50.0,
    trials: Sequence[Dict[str, Any]] = (),
    is_known_freespace: bool = False,
) -> Tuple[List[pd.DataFrame], List[Dict[str, Any]], Dict[str, Any]]:
    """Decode one closed, indexed MCAP into arm DataFrames and jaw strokes."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    requested = ["/joint_states"]
    for side in SIDES:
        requested.extend(
            [
                f"/{side}_arm/damiao/config",
                f"/{side}_arm/damiao/telemetry",
                f"/{side}_arm/controller_state",
                f"/{side}_gripper_controller/commands",
            ]
        )

    episode_id = f"{mcap_path.parent.name}__{mcap_path.stem}"
    min_dt = 1.0 / target_hz

    # Each change takes effect on the next emitted arm sample. A single
    # interval is sufficient for a recording with constant gains.
    config_changes = {s: [(0, jetson105_default(s))] for s in SIDES}
    has_config_msg = {s: False for s in SIDES}

    # Latest state caches per side
    ctrl_ref_q = {s: np.full(7, np.nan) for s in SIDES}
    ctrl_ref_dq = {s: np.full(7, np.nan) for s in SIDES}
    damiao_cmd_q = {s: np.full(7, np.nan) for s in SIDES}
    damiao_cmd_dq = {s: np.full(7, np.nan) for s in SIDES}
    damiao_t_rotor = {s: np.full(7, np.nan) for s in SIDES}
    damiao_t_mos = {s: np.full(7, np.nan) for s in SIDES}
    damiao_seen = {s: False for s in SIDES}
    jaw_cmd_latest = {s: np.nan for s in SIDES}

    # Accumulated downsampled rows per side
    buf: Dict[str, Dict[str, List[Any]]] = {
        s: defaultdict(list) for s in SIDES
    }
    last_emit = {s: -np.inf for s in SIDES}
    jaw_native: Dict[str, List[Tuple[float, float, float, float, float]]] = {s: [] for s in SIDES}

    joint_index_map = {s: {f"{s}_joint{i}": i - 1 for i in range(1, 8)} for s in SIDES}
    topic_counts: Dict[str, int] = defaultdict(int)
    last_ctrl_dec = {s: -np.inf for s in SIDES}
    last_telem_dec = {s: -np.inf for s in SIDES}
    last_js_dec = -np.inf

    try:
        with mcap_path.open("rb") as stream:
            reader = make_reader(stream)
            summary = reader.get_summary()
            if summary is None or summary.statistics is None:
                return [], [], {"episode_id": episode_id, "status": "skipped_unindexed"}
            duration_s = (
                summary.statistics.message_end_time - summary.statistics.message_start_time
            ) * 1e-9

            dec_factory = DecoderFactory()
            decoders: Dict[int, Any] = {}

            def decode_msg(schema, channel, message):
                dec = decoders.get(channel.id)
                if dec is None:
                    dec = dec_factory.decoder_for(channel.message_encoding, schema)
                    decoders[channel.id] = dec
                return dec(message.data)

            for schema, channel, message in reader.iter_messages(topics=requested):
                topic = channel.topic
                topic_counts[topic] += 1
                log_s = float(message.log_time) * 1e-9

                if topic == "/joint_states":
                    # Decode at 100 Hz when gripper commands are active (high-res jaw strokes), else 50 Hz
                    jaw_active = np.isfinite(jaw_cmd_latest["left"]) or np.isfinite(jaw_cmd_latest["right"])
                    js_step = min(min_dt, 0.01) if jaw_active else min_dt
                    if log_s - last_js_dec < js_step - 1e-4:
                        continue
                    last_js_dec = log_s
                    msg = decode_msg(schema, channel, message)
                    ts = _stamp_s(msg.header.stamp)
                    if ts <= 0.0:
                        ts = log_s
                    pos_list = msg.position
                    vel_list = msg.velocity
                    eff_list = msg.effort
                    name_to_idx = {n: idx for idx, n in enumerate(msg.name)}

                    c_idx = name_to_idx.get("carriage_joint")
                    carriage_val = (
                        float(pos_list[c_idx])
                        if (c_idx is not None and c_idx < len(pos_list) and np.isfinite(pos_list[c_idx]))
                        else 0.3
                    )

                    for side in SIDES:
                        f_idx = name_to_idx.get(f"{side}_finger_joint1")
                        j_q = j_dq = j_tau = np.nan
                        if f_idx is not None:
                            if f_idx < len(pos_list):
                                j_q = float(pos_list[f_idx])
                            if f_idx < len(vel_list):
                                j_dq = float(vel_list[f_idx])
                            if f_idx < len(eff_list):
                                j_tau = float(eff_list[f_idx])
                            j_c = jaw_cmd_latest[side]
                            if np.isfinite(j_c) and np.isfinite(j_q) and np.isfinite(j_tau):
                                jaw_native[side].append(
                                    (ts, j_q, j_dq if np.isfinite(j_dq) else 0.0, j_c, j_tau)
                                )

                        if ts - last_emit[side] < min_dt - 1e-4:
                            continue

                        q_arr = np.full(7, np.nan)
                        dq_arr = np.full(7, np.nan)
                        tau_arr = np.full(7, np.nan)
                        ok = True
                        for jn, jpos in joint_index_map[side].items():
                            idx = name_to_idx.get(jn)
                            if idx is None or idx >= len(pos_list) or idx >= len(eff_list):
                                ok = False
                                break
                            q_arr[jpos] = float(pos_list[idx])
                            dq_arr[jpos] = float(vel_list[idx]) if idx < len(vel_list) else 0.0
                            tau_arr[jpos] = float(eff_list[idx])
                        if not ok or not (np.isfinite(q_arr).all() and np.isfinite(tau_arr).all()):
                            continue

                        dq_arr = np.where(np.isfinite(dq_arr), dq_arr, 0.0)
                        q_cmd_use = np.where(
                            np.isfinite(damiao_cmd_q[side]), damiao_cmd_q[side], ctrl_ref_q[side]
                        )
                        dq_cmd_use = np.where(
                            np.isfinite(damiao_cmd_dq[side]), damiao_cmd_dq[side], ctrl_ref_dq[side]
                        )
                        b = buf[side]
                        b["stamp_s"].append(ts)
                        b["q"].append(q_arr)
                        b["dq"].append(dq_arr)
                        b["tau"].append(tau_arr)
                        b["q_cmd"].append(q_cmd_use.copy())
                        b["dq_cmd"].append(dq_cmd_use.copy())
                        b["t_rotor"].append(damiao_t_rotor[side].copy())
                        b["t_mos"].append(damiao_t_mos[side].copy())
                        b["carriage_m"].append(carriage_val)
                        b["jaw_q"].append(j_q)
                        b["jaw_dq"].append(j_dq)
                        b["jaw_tau"].append(j_tau)
                        b["jaw_cmd"].append(jaw_cmd_latest[side])
                        b["has_damiao"].append(damiao_seen[side])
                        last_emit[side] = ts
                    continue

                side = topic[1:].split("_", 1)[0]
                if side not in SIDES:
                    continue
                if topic.endswith("/commands"):
                    msg = decode_msg(schema, channel, message)
                    if len(msg.data) == 1 and np.isfinite(msg.data[0]):
                        jaw_cmd_latest[side] = float(msg.data[0])
                elif topic.endswith("/config"):
                    msg = decode_msg(schema, channel, message)
                    try:
                        cfg = ActuatorImpedanceConfig.from_damiao_config(
                            dict(
                                actuators=[
                                    {
                                        key: getattr(a, key)
                                        for key in (
                                            "joint_name",
                                            "configured_control_mode",
                                            "verified_control_mode",
                                            "control_mode_verified",
                                            "mit_kp",
                                            "mit_kd",
                                            "mit_torque_feedforward_scale",
                                        )
                                    }
                                    for a in msg.actuators
                                ]
                            )
                        )
                        nom = jetson105_default(side)
                        active = ActuatorImpedanceConfig(
                            cfg.joint_names,
                            cfg.control_mode,
                            cfg.mit_kp,
                            cfg.mit_kd,
                            cfg.tau_ff_scale,
                            nom.coulomb_friction_nm,
                            source="damiao_config",
                        )
                        config_changes[side].append((len(buf[side]["stamp_s"]), active))
                        has_config_msg[side] = True
                    except Exception:
                        pass
                elif topic.endswith("/controller_state"):
                    if log_s - last_ctrl_dec[side] < min_dt * 0.85:
                        continue
                    last_ctrl_dec[side] = log_s
                    msg = decode_msg(schema, channel, message)
                    jmap = joint_index_map[side]
                    for i, jn in enumerate(msg.joint_names):
                        jpos = jmap.get(jn)
                        if jpos is None:
                            continue
                        if i < len(msg.reference.positions) and np.isfinite(msg.reference.positions[i]):
                            ctrl_ref_q[side][jpos] = float(msg.reference.positions[i])
                        if i < len(msg.reference.velocities) and np.isfinite(msg.reference.velocities[i]):
                            ctrl_ref_dq[side][jpos] = float(msg.reference.velocities[i])
                elif topic.endswith("/telemetry"):
                    if log_s - last_telem_dec[side] < min_dt * 0.85:
                        continue
                    last_telem_dec[side] = log_s
                    msg = decode_msg(schema, channel, message)
                    jmap = joint_index_map[side]
                    for a in msg.actuators:
                        jpos = jmap.get(a.joint_name)
                        if jpos is None:
                            continue
                        if (
                            not a.feedback_valid
                            or a.feedback_missing
                            or a.feedback_stale
                            or a.feedback_faulted
                        ):
                            continue
                        damiao_seen[side] = True
                        if a.command_valid and np.isfinite(a.command_position):
                            damiao_cmd_q[side][jpos] = float(a.command_position)
                        if a.command_valid and np.isfinite(a.command_velocity):
                            damiao_cmd_dq[side][jpos] = float(a.command_velocity)
                        if np.isfinite(a.rotor_temperature_c):
                            damiao_t_rotor[side][jpos] = float(a.rotor_temperature_c)
                        if np.isfinite(a.mos_temperature_c):
                            damiao_t_mos[side][jpos] = float(a.mos_temperature_c)
    except Exception as exc:
        return [], [], {"episode_id": episode_id, "status": f"error: {type(exc).__name__}: {exc}"}

    arm_dfs: List[pd.DataFrame] = []
    jaw_strokes: List[Dict[str, Any]] = []
    for side in SIDES:
        b = buf[side]
        n = len(b["stamp_s"])
        df_side = None
        if n >= 5:
            changes = config_changes[side]
            kp_arr, kd_arr, ff_arr = (np.empty((n, 7)) for _ in range(3))
            modes = np.empty((n, 7), dtype=bool)
            for i, (start, cfg) in enumerate(changes):
                stop = changes[i + 1][0] if i + 1 < len(changes) else n
                kp_arr[start:stop], kd_arr[start:stop] = cfg.mit_kp, cfg.mit_kd
                ff_arr[start:stop], modes[start:stop] = cfg.tau_ff_scale, cfg.mit
            df_side = compute_episode_arm_dataframe(
                episode_id=episode_id,
                era=era,
                side=side,
                stamps_s=np.asarray(b["stamp_s"], dtype=np.float64),
                q=np.asarray(b["q"], dtype=np.float64),
                dq=np.asarray(b["dq"], dtype=np.float64),
                tau=np.asarray(b["tau"], dtype=np.float64),
                q_cmd=np.asarray(b["q_cmd"], dtype=np.float64),
                dq_cmd=np.asarray(b["dq_cmd"], dtype=np.float64),
                kp=kp_arr,
                kd=kd_arr,
                ff=ff_arr,
                t_rotor=np.asarray(b["t_rotor"], dtype=np.float64),
                t_mos=np.asarray(b["t_mos"], dtype=np.float64),
                carriage_m=np.asarray(b["carriage_m"], dtype=np.float64),
                jaw_q=np.asarray(b["jaw_q"], dtype=np.float64),
                jaw_dq=np.asarray(b["jaw_dq"], dtype=np.float64),
                jaw_tau=np.asarray(b["jaw_tau"], dtype=np.float64),
                jaw_cmd=np.asarray(b["jaw_cmd"], dtype=np.float64),
                has_damiao_telemetry=np.asarray(b["has_damiao"], dtype=bool),
                config=changes[0][1],
                mit_modes=modes,
                urdf_dyn=urdf_by_side[side],
                payload_mass_kg=0.0,
                is_known_freespace=is_known_freespace,
                target_hz=target_hz,
                trials=trials,
            )
            arm_dfs.append(df_side)
        jaw_strokes.extend(
            _extract_jaw_strokes_for_episode(
                episode_id=episode_id,
                era=era,
                side=side,
                jaw_rows=jaw_native[side],
                arm_df=df_side,
                trials=trials,
            )
        )

    meta = {
        "episode_id": episode_id,
        "path": str(mcap_path),
        "era": era,
        "status": "ok",
        "duration_s": round(duration_s, 2),
        "rows": sum(len(df) for df in arm_dfs),
        "jaw_strokes": len(jaw_strokes),
        "has_damiao_config": has_config_msg,
        "topic_counts": dict(topic_counts),
    }
    return arm_dfs, jaw_strokes, meta


def extract_sysid_jsonl_episode(
    jsonl_path: Path,
    *,
    era: str,
    side: str,
    urdf_dyn: URDFArmDynamics,
    payload_mass_kg: float,
    is_known_freespace: bool,
    target_hz: float = 50.0,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Extract a 240 Hz Evo sysid/collection JSONL trace (e.g. left-wrist-305g or actuator-learning)."""
    episode_id = f"{jsonl_path.parent.parent.name}__{jsonl_path.parent.name}__{jsonl_path.stem}"
    min_dt = 1.0 / target_hz
    cfg = jetson105_default(side)

    stamps: List[float] = []
    q_l, dq_l, tau_l, qcmd_l, dqcmd_l = [], [], [], [], []
    kp_l, kd_l, ff_l, rotor_l, mos_l = [], [], [], [], []
    last_t = -np.inf

    try:
        line_stride = max(1, int(round(240.0 / target_hz)) - 1) if target_hz <= 60.0 else 1
        with jsonl_path.open("r") as f:
            for line_idx, line in enumerate(f):
                if (line_idx % line_stride) != 0 or not line.strip():
                    continue
                r = json.loads(line)
                t_ns = r.get("time_ns")
                if t_ns is None:
                    continue
                ts = float(t_ns) * 1e-9
                if ts - last_t < min_dt - 1e-4:
                    continue
                pos = r.get("position")
                vel = r.get("velocity")
                eff = r.get("effort")
                tgt = r.get("target")
                if not (pos and vel and eff and tgt and len(pos) == 7 and len(eff) == 7):
                    continue
                q_arr = np.asarray(pos, dtype=np.float64)
                dq_arr = np.asarray(vel, dtype=np.float64)
                tau_arr = np.asarray(eff, dtype=np.float64)
                if not (np.isfinite(q_arr).all() and np.isfinite(tau_arr).all()):
                    continue
                stamps.append(ts)
                q_l.append(q_arr)
                dq_l.append(np.where(np.isfinite(dq_arr), dq_arr, 0.0))
                tau_l.append(tau_arr)
                qcmd_l.append(np.asarray(tgt, dtype=np.float64))
                tvel = r.get("target_velocity")
                dqcmd_l.append(
                    np.asarray(tvel, dtype=np.float64) if (tvel and len(tvel) == 7) else np.zeros(7)
                )
                kp_v = r.get("kp")
                kd_v = r.get("kd")
                kp_l.append(np.asarray(kp_v, dtype=np.float64) if (kp_v and len(kp_v) == 7) else np.asarray(cfg.kq))
                kd_l.append(np.asarray(kd_v, dtype=np.float64) if (kd_v and len(kd_v) == 7) else np.asarray(cfg.dq))
                ff_l.append(np.asarray(cfg.tau_ff_scale, dtype=np.float64))
                rot = r.get("rotor")
                mos = r.get("mos")
                rotor_l.append(np.asarray(rot, dtype=np.float64) if (rot and len(rot) == 7) else np.full(7, np.nan))
                mos_l.append(np.asarray(mos, dtype=np.float64) if (mos and len(mos) == 7) else np.full(7, np.nan))
                last_t = ts
    except Exception as exc:
        return None, {"episode_id": episode_id, "status": f"error: {type(exc).__name__}: {exc}"}

    n = len(stamps)
    if n < 5:
        return None, {"episode_id": episode_id, "status": "empty"}

    df = compute_episode_arm_dataframe(
        episode_id=episode_id,
        era=era,
        side=side,
        stamps_s=np.asarray(stamps, dtype=np.float64),
        q=np.asarray(q_l, dtype=np.float64),
        dq=np.asarray(dq_l, dtype=np.float64),
        tau=np.asarray(tau_l, dtype=np.float64),
        q_cmd=np.asarray(qcmd_l, dtype=np.float64),
        dq_cmd=np.asarray(dqcmd_l, dtype=np.float64),
        kp=np.asarray(kp_l, dtype=np.float64),
        kd=np.asarray(kd_l, dtype=np.float64),
        ff=np.asarray(ff_l, dtype=np.float64),
        t_rotor=np.asarray(rotor_l, dtype=np.float64),
        t_mos=np.asarray(mos_l, dtype=np.float64),
        carriage_m=np.full(n, 0.3, dtype=np.float64),
        jaw_q=np.full(n, np.nan, dtype=np.float64),
        jaw_dq=np.full(n, np.nan, dtype=np.float64),
        jaw_tau=np.full(n, np.nan, dtype=np.float64),
        jaw_cmd=np.full(n, np.nan, dtype=np.float64),
        has_damiao_telemetry=np.ones(n, dtype=bool),
        config=cfg,
        urdf_dyn=urdf_dyn,
        payload_mass_kg=payload_mass_kg,
        is_known_freespace=is_known_freespace,
        target_hz=target_hz,
    )
    meta = {
        "episode_id": episode_id,
        "path": str(jsonl_path),
        "era": era,
        "side": side,
        "status": "ok",
        "duration_s": round(float(stamps[-1] - stamps[0]), 2),
        "rows": int(len(df)),
        "payload_mass_kg": payload_mass_kg,
    }
    return df, meta


def _select_dec_active_mcaps(dec_dir: Path, trials: Sequence[Dict[str, Any]]) -> List[Path]:
    """Select closed Dec 1-2 MCAP segments overlapping active towel trials/resets (plus 01-34Z, 03-20Z)."""
    from mcap.reader import make_reader

    selected: List[Path] = []
    if not dec_dir.exists():
        return selected
    t_min = min((t["start_s"] for t in trials), default=0.0) - 600.0
    t_max = max((t["end_s"] for t in trials), default=0.0) + 600.0

    for p in sorted(dec_dir.glob("*/*.mcap")):
        try:
            with p.open("rb") as s:
                summ = make_reader(s).get_summary()
            if summ is None or summ.statistics is None:
                continue
            t0 = summ.statistics.message_start_time * 1e-9
            t1 = summ.statistics.message_end_time * 1e-9
            is_short_run = p.parent.name in ("2026-12-02T01-34Z_run-0000", "2026-12-02T03-20Z_run-0000")
            overlaps = (t1 >= t_min) and (t0 <= t_max)
            if is_short_run or overlaps:
                selected.append(p)
        except Exception:
            continue
    return selected


def _worker_extract_mcap(args_tuple):
    mp, era, target_hz, trials = args_tuple
    urdf_prod = {s: URDFArmDynamics(DEFAULT_PROD_URDF, s, include_subtree_masses=False) for s in SIDES}
    return extract_mcap_episode(mp, era=era, urdf_by_side=urdf_prod, target_hz=target_hz, trials=trials)


def _worker_extract_sysid(args_tuple):
    jp, era, side, payload_mass_kg, is_freespace, target_hz = args_tuple
    urdf_prod = URDFArmDynamics(DEFAULT_PROD_URDF, side, include_subtree_masses=False)
    df, meta = extract_sysid_jsonl_episode(
        jp,
        era=era,
        side=side,
        urdf_dyn=urdf_prod,
        payload_mass_kg=payload_mass_kg,
        is_known_freespace=is_freespace,
        target_hz=target_hz,
    )
    if df is not None and payload_mass_kg > 0.0 and DEFAULT_LOADED_URDF.exists():
        urdf_loaded = URDFArmDynamics(DEFAULT_LOADED_URDF, side, include_subtree_masses=False)
        q_mat = df[[f"q_{j}" for j in range(7)]].to_numpy(dtype=np.float64)
        tg_loaded = urdf_loaded.compute(q_mat, carriage_m=0.3)["tau_gravity_nm"]
        for j in range(7):
            df[f"tau_g_loaded_{j}"] = tg_loaded[:, j].astype(np.float32)
    return df, meta


def _corpus_tables(arm_frames, jaw_rows):
    # Each worker returns one time-ordered frame per arm and recording.
    # Order these small blocks before concatenation to avoid copying the wide table.
    frames = sorted(arm_frames, key=lambda f: (f.era.iat[0], f.episode_id.iat[0], f.side.iat[0]))
    arms = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    jaws = pd.DataFrame(sorted(jaw_rows, key=lambda r: (
        r["era"], r["episode_id"], r["side"], r["start_s"], r["stroke_idx"])))
    return arms, jaws


def build_phase1_corpus(
    output_dir: Path,
    *,
    target_hz: float = 50.0,
    max_dec_mcaps: Optional[int] = None,
    max_oct_mcaps: Optional[int] = None,
    workers: int = 4,
) -> Dict[str, Any]:
    t0_wall = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = _load_campaign_trials(DEFAULT_CAMPAIGNS_DIR)

    arm_frames: List[pd.DataFrame] = []
    jaw_rows_all: List[Dict[str, Any]] = []
    episode_logs: List[Dict[str, Any]] = []

    dec_mcaps = _select_dec_active_mcaps(DEFAULT_DEC_BAGS_DIR, trials)
    if max_dec_mcaps is not None:
        dec_mcaps = dec_mcaps[:max_dec_mcaps]
    nov_mcaps = sorted(DEFAULT_NOV30_BAGS_DIR.glob("*/*.mcap")) if DEFAULT_NOV30_BAGS_DIR.exists() else []
    oct_mcaps: List[Path] = []
    if DEFAULT_OCT_BAGS_DIR.exists():
        for mp in sorted(DEFAULT_OCT_BAGS_DIR.glob("*/*.mcap")):
            if "pr1268" not in str(mp):
                oct_mcaps.append(mp)
    if max_oct_mcaps is not None:
        oct_mcaps = oct_mcaps[:max_oct_mcaps]

    mcap_jobs = (
        [(mp, "dec_towel", target_hz, trials) for mp in dec_mcaps]
        + [(mp, "nov30_retention", target_hz, ()) for mp in nov_mcaps]
        + [(mp, "oct_damiao", target_hz, ()) for mp in oct_mcaps]
    )

    sysid_jobs = []
    for rel in (
        "gravity-hold-attended/snapshot.jsonl",
        "j7-holding-torque-20261115/train_a_holds/snapshot.jsonl",
        "j7-holding-torque-20261115/train_c_holds_retry/snapshot.jsonl",
        "j7-holding-torque-20261115/train_c_zero/snapshot.jsonl",
        "j7-holding-torque-20261115/test_b_minus/snapshot.jsonl",
        "j7-holding-torque-20261115/test_b_plus/snapshot.jsonl",
        "j7-holding-torque-20261115/test_b_zero/snapshot.jsonl",
    ):
        p = DEFAULT_SYSID_305G_DIR / rel
        if p.exists():
            sysid_jobs.append((p, "sysid_305g", "left", 0.16271, False, target_hz))

    for sub in ("startup5", "startup6b", "startup7", "startup8", "staging6", "staging8", "staging9", "staging9b"):
        for side in SIDES:
            p = DEFAULT_ACTUATOR_DIR / sub / f"{side}_arm.jsonl"
            if p.exists():
                sysid_jobs.append((p, "sysid_unloaded", side, 0.0, True, target_hz))

    print(
        f"Phase 1 extraction: {len(dec_mcaps)} Dec MCAPs + {len(nov_mcaps)} Nov30 MCAPs + "
        f"{len(oct_mcaps)} Oct MCAPs + {len(sysid_jobs)} sysid JSONLs (workers={workers})",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        mcap_futs = {pool.submit(_worker_extract_mcap, job): job for job in mcap_jobs}
        done_mcap = 0
        for fut in as_completed(mcap_futs):
            done_mcap += 1
            dfs, jaws, meta = fut.result()
            arm_frames.extend(dfs)
            jaw_rows_all.extend(jaws)
            episode_logs.append(meta)
            if meta.get("rows", 0) > 0 or meta.get("status") != "ok":
                print(
                    f"  [MCAP {done_mcap}/{len(mcap_jobs)}] {meta.get('era', '?'):15s} "
                    f"{meta['episode_id'][:42]:42s} rows={meta.get('rows', 0):6d} jaws={meta.get('jaw_strokes', 0):2d} ({meta.get('status')})",
                    flush=True,
                )

        sysid_futs = {pool.submit(_worker_extract_sysid, job): job for job in sysid_jobs}
        done_sys = 0
        for fut in as_completed(sysid_futs):
            done_sys += 1
            df, meta = fut.result()
            if df is not None:
                arm_frames.append(df)
            episode_logs.append(meta)
            print(
                f"  [SYSID {done_sys}/{len(sysid_jobs)}] {meta.get('era', '?'):15s} "
                f"{meta['episode_id'][:42]:42s} rows={meta.get('rows', 0):6d}",
                flush=True,
            )

    arm_all, jaw_all = _corpus_tables(arm_frames, jaw_rows_all)
    episode_logs.sort(key=lambda e: (e.get("era", ""), e["episode_id"], e.get("side", "")))

    arm_out = output_dir / "arm_samples.parquet"
    jaw_out = output_dir / "jaw_strokes.parquet"
    arm_all.to_parquet(arm_out, index=False)
    jaw_all.to_parquet(jaw_out, index=False)

    # Analytical baseline summary per era (Phase 1 audit)
    era_summary: Dict[str, Any] = {}
    if len(arm_all) > 0:
        for era_name, g in arm_all.groupby("era"):
            low = g[g["is_low_speed"] & np.isfinite(g["q_err_3"])]
            sag_rmse_j4 = (
                float(np.sqrt(np.mean((low["q_err_3"] - low["sag_ana_3"]) ** 2)))
                if len(low) > 0
                else None
            )
            sag_rmse_j7 = (
                float(np.sqrt(np.mean((low["q_err_6"] - low["sag_ana_6"]) ** 2)))
                if len(low) > 0
                else None
            )
            era_summary[str(era_name)] = {
                "rows": int(len(g)),
                "episodes": int(g["episode_id"].nunique()),
                "sides": sorted(g["side"].unique().tolist()),
                "has_damiao_frac": round(float(g["has_damiao_telemetry"].mean()), 3),
                "has_temp_frac": round(float(g["has_temp"].mean()), 3),
                "low_speed_rows": int(len(low)),
                "wrench_ana_fnorm_rms_n": round(float(np.sqrt(np.mean(g["wrench_ana_f_norm"] ** 2))), 3),
                "wrench_ana_fz_mean_n": round(float(g["wrench_ana_fz"].mean()), 3),
                "sag_ana_vs_obs_rmse_j4_rad": None if sag_rmse_j4 is None else round(sag_rmse_j4, 5),
                "sag_ana_vs_obs_rmse_j7_rad": None if sag_rmse_j7 is None else round(sag_rmse_j7, 5),
            }

    jaw_summary: Dict[str, Any] = {}
    if len(jaw_all) > 0:
        jaw_summary = {
            "total_strokes": int(len(jaw_all)),
            "by_era": jaw_all["era"].value_counts().to_dict(),
            "by_ana_label": jaw_all["ana_label"].value_counts().to_dict(),
            "ledger_matched_strokes": int((jaw_all["ledger_session"] != "").sum()),
        }

    manifest = {
        "created_at_unix": time.time(),
        "elapsed_s": round(time.perf_counter() - t0_wall, 2),
        "target_hz": target_hz,
        "arm_parquet": str(arm_out),
        "jaw_parquet": str(jaw_out),
        "total_arm_rows": int(len(arm_all)),
        "total_arm_cols": int(len(arm_all.columns)) if len(arm_all) else 0,
        "total_jaw_strokes": int(len(jaw_all)),
        "era_summary": era_summary,
        "jaw_summary": jaw_summary,
        "episodes": episode_logs,
    }
    manifest_out = output_dir / "dataset_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2))
    print(f"\nDone in {manifest['elapsed_s']:.1f}s -> {arm_out} ({len(arm_all)} rows), {jaw_out} ({len(jaw_all)} strokes)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / ".local-data/phase1",
        help="Directory for output Parquet tables and dataset_manifest.json",
    )
    parser.add_argument("--hz", type=float, default=50.0, help="Target arm sample rate (Hz)")
    parser.add_argument("--max-dec-mcaps", type=int, default=None)
    parser.add_argument("--max-oct-mcaps", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build_phase1_corpus(
        args.output_dir,
        target_hz=args.hz,
        max_dec_mcaps=args.max_dec_mcaps,
        max_oct_mcaps=args.max_oct_mcaps,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
