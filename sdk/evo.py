"""Evo action helpers and arm kinematics. All calls use the same MCP tools as interactive control."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .geometry import is_finite_number, palm_target_for_camera_aim, quat_to_rotation_matrix
from .runtime import Context

DEFAULT_BUSY_BACKOFF_S: tuple[float, ...] = (0.05, 0.08, 0.12, 0.15)
DEFAULT_IK_ORIENTATION_TOL_RAD: tuple[float, float, float] = (0.12, 0.12, 0.20)


def extract_workspace_xy(caps: Mapping[str, Any]) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return ``((min_x, max_x), (min_y, max_y))`` from ``evo_capabilities`` when in ``base_link``."""
    ws = caps.get("workspace")
    if not isinstance(ws, Mapping) or ws.get("frame", "base_link") != "base_link":
        return None
    lo, hi = ws.get("min"), ws.get("max")
    if isinstance(lo, list) and isinstance(hi, list) and len(lo) == 3 and len(hi) == 3:
        return (float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))
    return None


def station_supports_tool(caps: Mapping[str, Any], tool_name: str) -> bool:
    """Return True if ``tool_name`` is advertised in ``evo_capabilities['tools']``."""
    for entry in caps.get("tools", ()):
        if entry == tool_name:
            return True
        if isinstance(entry, Mapping) and entry.get("name") == tool_name:
            return True
    return False


def check_station_ready(status: Mapping[str, Any]) -> str | None:
    """Return an error tag if ``evo_status`` is not fresh, armed, idle, and fault-free."""
    if status.get("feedback_fresh") is not True:
        return "robot_feedback_not_fresh"
    if status.get("armed") is not True:
        return "robot_not_armed"
    if status.get("motion_blocked") is not False:
        return "robot_motion_blocked"
    state = status.get("state")
    if isinstance(state, Mapping) and state.get("fault") is not None:
        return f"robot_active_fault:{state.get('fault')}"
    if status.get("active_action") is not None:
        return f"robot_busy:{status.get('active_action')}"
    return None


def filter_observe_waypoints(
    observe_cfg: Mapping[str, Any] | None,
    fixed_sim_joints: set[str] | Sequence[str] = (),
) -> tuple[list[dict[str, float]], float, float]:
    """Read configured table-viewing joint waypoints, omitting any fixed/simulated joints."""
    if isinstance(observe_cfg, Mapping) and "tracking_references" in observe_cfg:
        raise ValueError("tracking_references are unsupported. Specify unmodified joint waypoints.")
    if not isinstance(observe_cfg, Mapping) or not bool(observe_cfg.get("enabled", False)):
        return [], 0.75, 0.25
    raw_wps = observe_cfg.get("waypoints")
    if not isinstance(raw_wps, list):
        return [], 0.75, 0.25
    fixed = set(fixed_sim_joints)
    waypoints: list[dict[str, float]] = []
    for raw in raw_wps:
        if not isinstance(raw, Mapping):
            continue
        filtered = {str(k): float(v) for k, v in raw.items() if str(k) not in fixed}
        if filtered:
            waypoints.append(filtered)
    speed_scale = float(observe_cfg.get("speed_scale", 0.75))
    settle_s = float(observe_cfg.get("settle_s", 0.25))
    return waypoints, speed_scale, settle_s


def at_observe_pose(
    status: Mapping[str, Any],
    observe_cfg: Mapping[str, Any] | None,
    fixed_sim_joints: set[str] | Sequence[str] = (),
) -> bool:
    """Return True when measured joints are within tolerance of the final observe waypoint."""
    waypoints, _, _ = filter_observe_waypoints(observe_cfg, fixed_sim_joints)
    if not waypoints:
        return False
    positions = (status.get("state") or {}).get("positions")
    if not isinstance(positions, Mapping):
        return False
    target = waypoints[-1]
    tol = float(observe_cfg.get("pose_tolerance_rad", 0.15)) if isinstance(observe_cfg, Mapping) else 0.15
    for joint, goal in target.items():
        cur = positions.get(joint)
        if not isinstance(cur, (int, float)) or not math.isfinite(float(cur)):
            return False
        if abs(float(cur) - goal) > tol:
            return False
    return True


def _quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError("Invalid quaternion norm")
    qx, qy, qz, qw = (arr / n).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def extract_joint_velocity_limits(caps: Mapping[str, Any]) -> dict[str, float]:
    """Read live per-joint velocity caps (rad/s) from an ``evo_capabilities`` payload."""
    raw = caps.get("joint_limits")
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, float] = {}
    for name, spec in raw.items():
        if isinstance(spec, Mapping):
            vel = spec.get("velocity")
            if isinstance(vel, (int, float)) and math.isfinite(float(vel)) and float(vel) > 0.0:
                out[str(name)] = float(vel)
    return out


def effective_speed_scale(
    requested_scale: float,
    joint_vel_limits: Mapping[str, float] | None = None,
) -> float:
    """Return a valid ``speed_scale`` bounded above by ``requested_scale``.

    Station velocity limits are enforced by Evo; RAX never raises a caller's
    requested speed ceiling to compensate for slower station caps.
    """
    _ = joint_vel_limits
    scale = float(requested_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("requested_scale must be finite and > 0")
    return min(1.0, scale)


def scale_pair_waypoints(
    waypoints: Sequence[Mapping[str, Any]],
    joint_vel_limits: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Normalize waypoint ``speed_scale`` entries without exceeding requested speeds."""
    scaled: list[dict[str, Any]] = []
    for wp in waypoints:
        item = dict(wp)
        if "speed_scale" in item and item["speed_scale"] is not None:
            item["speed_scale"] = round(
                effective_speed_scale(float(item["speed_scale"]), joint_vel_limits),
                3,
            )
        scaled.append(item)
    return scaled


def slow_down_pair_waypoints(
    waypoints: Sequence[Mapping[str, Any]],
    *,
    speed_factor: float = 0.65,
    min_speed_scale: float = 0.15,
    max_duration_s: float = 22.0,
) -> list[dict[str, Any]]:
    """Reduce ``speed_scale`` (or lengthen explicit ``duration_s``) after a rate-limit refusal."""
    factor = float(np.clip(speed_factor, 0.25, 0.9))
    min_scale = float(np.clip(min_speed_scale, 0.05, 0.5))
    max_dur = float(np.clip(max_duration_s, 5.0, 29.0))
    slower: list[dict[str, Any]] = []
    for wp in waypoints:
        item = dict(wp)
        if "duration_s" in item and isinstance(item["duration_s"], (int, float)):
            item["duration_s"] = round(min(max_dur, float(item["duration_s"]) / factor), 3)
        else:
            cur_s = float(item.get("speed_scale", 1.0))
            item["speed_scale"] = round(min(cur_s, max(min_scale, cur_s * factor)), 3)
        slower.append(item)
    return slower


def grip_wait_timeout_s(joint_vel_limits: Mapping[str, float]) -> float:
    """Compute a stop-verification wait timeout compatible with supervised finger speeds."""
    finger_vels = [v for k, v in joint_vel_limits.items() if "finger" in k and v > 0.0]
    if not finger_vels:
        return 25.0
    return float(np.clip(1.2 / min(finger_vels) + 15.0, 25.0, 60.0))


def split_body_move_segments(
    cur_positions: Mapping[str, Any],
    targets: Mapping[str, float],
    joint_vel_limits: Mapping[str, float],
    speed_scale: float,
    max_horizon_s: float,
) -> list[dict[str, float]]:
    """Subdivide a large joint-space move so each segment fits inside Evo's preparation horizon."""
    max_dur = 0.0
    for joint, goal in targets.items():
        cur = cur_positions.get(joint)
        vel = joint_vel_limits.get(joint, 0.0)
        if isinstance(cur, (int, float)) and math.isfinite(float(cur)) and vel > 0.0:
            max_dur = max(max_dur, abs(float(goal) - float(cur)) / (vel * max(speed_scale, 1e-3)))
    ramp_margin_s = 1.5
    if max_dur + ramp_margin_s <= max_horizon_s:
        return [dict(targets)]
    n_segs = max(2, int(math.ceil((max_dur + ramp_margin_s) / max(max_horizon_s - ramp_margin_s, 5.0))))
    segments: list[dict[str, float]] = []
    for step_idx in range(1, n_segs + 1):
        frac = float(step_idx) / float(n_segs)
        seg: dict[str, float] = {}
        for joint, goal in targets.items():
            cur = cur_positions.get(joint)
            if isinstance(cur, (int, float)) and math.isfinite(float(cur)):
                seg[joint] = round(float(cur) + frac * (float(goal) - float(cur)), 5)
            else:
                seg[joint] = float(goal)
        segments.append(seg)
    return segments


def is_horizon_refusal(reason: str) -> bool:
    low = reason.lower()
    return "preparation horizon" in low or "exceeded time budget" in low


def is_model_timeout(reason: str, operation: str) -> bool:
    _, marker, detail = reason.partition("MCP tool failed: ")
    if not marker:
        return False
    try:
        payload = json.loads(detail)
    except ValueError:
        return False
    error = payload.get("error") if isinstance(payload, Mapping) else None
    return isinstance(error, Mapping) and error.get("type") == "TimeoutError" and error.get("operation") == operation


def is_model_busy_refusal(reason: str) -> bool:
    low = reason.lower()
    if "model busy during control tick" not in low:
        return False
    # Only retry explicit pre-dispatch refusals — never retry ambiguous/dispatched outcomes.
    if any(tok in low for tok in ("accepted", "timeout", "cancelled", "action_id")):
        return False
    return True


def is_rate_limit_refusal(reason: str) -> bool:
    low = reason.lower()
    return "path acceleration limit" in low or "path velocity limit" in low


def is_sag_rate_limit_refusal(reason: str) -> bool:
    """Return True when a rate-limit refusal stems from ``sag_compensation`` rather than nominal timing."""
    if not is_rate_limit_refusal(reason):
        return False
    low = reason.lower()
    if "sag_compensation" in low:
        return True
    # Older Evo backends before sag_compensation annotation omit ``min_duration_s`` on sag rate errors.
    return "min_duration_s" not in low


def is_ik_refusal(reason: str) -> bool:
    return "ik target unreachable" in reason.lower()


def is_self_collision_refusal(reason: str) -> bool:
    return "self collision" in reason.lower().replace("-", " ")


def is_stationary_refusal(reason: str) -> bool:
    return "requires stationary robot" in reason.lower()


def is_joint_bound_refusal(reason: str) -> bool:
    low = reason.lower().replace("-", " ")
    return "joint_bound" in low or "joint bound" in low


def is_approach_geometry_refusal(reason: str) -> bool:
    return (is_ik_refusal(reason) or is_self_collision_refusal(reason) or is_joint_bound_refusal(reason)
            or "ik branch discontinuity" in reason.lower())


def call_with_busy_retry(
    fn: Callable[[], Any],
    *,
    backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
    label: str = "",
    trace: list[dict[str, Any]] | None = None,
) -> Any:
    """Retry transient pre-dispatch ``model busy during control tick`` refusals with bounded backoff.

    Never retries already-dispatched ``EvoActionFailed`` errors (objects carrying ``.result``)
    or ambiguous/timed-out responses.
    """
    delays = [float(d) for d in backoff_s if isinstance(d, (int, float)) and float(d) >= 0.0]
    attempt = 0
    while True:
        try:
            return fn()
        except RuntimeError as exc:
            if hasattr(exc, "result") or not is_model_busy_refusal(str(exc)) or attempt >= len(delays):
                raise
            delay = delays[attempt]
            attempt += 1
            if trace is not None:
                trace.append(
                    {"event": "model_busy_retry", "label": label, "attempt": attempt, "delay_s": round(delay, 4)}
                )
            if delay > 0.0:
                time.sleep(delay)


def _slerp_xyzw(q0: Any, q1: Any, t: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    a = a / na if na > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    b = b / nb if nb > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    cos_theta = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cos_theta > 0.9995:
        out = (1.0 - t) * a + t * b
    else:
        theta = math.acos(cos_theta)
        sin_t = math.sin(theta)
        out = (math.sin((1.0 - t) * theta) * a + math.sin(t * theta) * b) / sin_t
    n = float(np.linalg.norm(out))
    return out / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _validate_timeout(timeout_s):
    if not is_finite_number(timeout_s) or float(timeout_s) <= 0:
        raise ValueError("timeout_s must be finite and positive")


def _timing(duration_s=None, speed_scale=None):
    args = {}
    if duration_s is not None:
        if not is_finite_number(duration_s) or not 0.1 <= float(duration_s) <= 29.9:
            raise ValueError("duration_s must be between 0.1 and 29.9 seconds")
        args["duration_s"] = duration_s
    if speed_scale is not None:
        if not is_finite_number(speed_scale) or not 0 < float(speed_scale) <= 1:
            raise ValueError("speed_scale must be in (0, 1]")
        args["speed_scale"] = speed_scale
    return args


def arm_joints(side: str) -> tuple[str, ...]:
    """Return the ordered 7-DOF arm joint names for ``left`` or ``right``."""
    if side not in ("left", "right"):
        raise ValueError("Expected left or right arm")
    return tuple(f"{side}_joint{i}" for i in range(1, 8))


def finite_difference_jacobian(
    fk_fn,
    positions: dict[str, float],
    side: str,
    link: str | None = None,
    eps: float = 1e-4,
) -> np.ndarray:
    """Differentiate FK about measured joints. Twists use linear then angular base-frame axes."""
    from scipy.spatial.transform import Rotation

    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a positive FK increment")
    target_link = link or f"{side}_palm"

    def pose(joint: str, increment: float):
        q = {**positions, joint: positions[joint] + increment}
        p = fk_fn(q)[target_link]
        return np.asarray(p["position"], dtype=np.float64), Rotation.from_quat(p["quaternion_xyzw"])

    columns = []
    for joint in arm_joints(side):
        plus, rp = pose(joint, eps)
        minus, rm = pose(joint, -eps)
        columns.append(np.r_[plus - minus, (rp * rm.inv()).as_rotvec()] / (2.0 * eps))
    jac = np.column_stack(columns)
    if jac.shape != (6, 7) or not np.isfinite(jac).all():
        raise ValueError("Invalid FK pose for Jacobian")
    return jac


def _vector(value, length):
    return isinstance(value, (list, tuple)) and len(value) == length and all(map(is_finite_number, value))


def _validate_contact_stop(stop):
    fields = {"side", "normal_base", "max_normal_n", "min_z_score", "debounce_ticks"}
    if not isinstance(stop, dict) or stop.keys() != fields:
        raise ValueError("contact_stop requires side, normal_base, max_normal_n, min_z_score and debounce_ticks")
    if stop["side"] not in ("left", "right"):
        raise ValueError("contact_stop side must be left or right")
    if not _vector(stop["normal_base"], 3) or not any(stop["normal_base"]):
        raise ValueError("contact_stop normal_base must be a finite nonzero 3-vector")
    if not is_finite_number(stop["max_normal_n"]) or not 0.5 <= stop["max_normal_n"] <= 25:
        raise ValueError("contact_stop max_normal_n must be in [0.5, 25]")
    if not is_finite_number(stop["min_z_score"]) or not 1 <= stop["min_z_score"] <= 20:
        raise ValueError("contact_stop min_z_score must be in [1, 20]")
    ticks = stop["debounce_ticks"]
    if type(ticks) is not int or not 1 <= ticks <= 10:
        raise ValueError("contact_stop debounce_ticks must be an integer from 1 to 10")


def _validate_force_source(source):
    if not isinstance(source, dict) or source.get("kind") not in ("linear_calibration", "micro_dynamics"):
        raise ValueError("force_source requires kind linear_calibration or micro_dynamics")
    if source["kind"] == "linear_calibration":
        if len(source) != 1:
            raise ValueError("linear_calibration force_source accepts only kind")
        return
    fields = {"kind", "range_n", "max_uncertainty_n", "on_n", "off_n"}
    if source.keys() != fields or not _vector(source["range_n"], 2):
        raise ValueError("micro_dynamics force_source requires range_n [lo, hi], max_uncertainty_n, on_n and off_n")
    if not all(is_finite_number(source[k]) for k in ("max_uncertainty_n", "on_n", "off_n")):
        raise ValueError("force_source thresholds and uncertainty must be finite")
    lo, hi = source["range_n"]
    if source["max_uncertainty_n"] <= 0 or not lo <= source["off_n"] < source["on_n"] <= hi:
        raise ValueError("force_source requires positive uncertainty and lo <= off_n < on_n <= hi")


def _add_sag(params, enabled):
    if enabled is not None and type(enabled) is not bool:
        raise ValueError("sag_compensation must be a boolean or None")
    if enabled:
        params["sag_compensation"] = True


def _extract_embedded_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object embedded in an error string (e.g. EvoRefused / MCP failure)."""
    start = text.find("{")
    while start != -1:
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            start = text.find("{", start + 1)
            continue
        if isinstance(obj, dict):
            return obj
        start = text.find("{", start + 1)
    return None


def parse_ik_failure(error_or_reason: Any) -> dict[str, Any]:
    """Parse an ``evo_ik`` refusal into structured position/orientation/joint-limit diagnostics."""
    raw = str(error_or_reason)
    payload: dict[str, Any] | None = dict(error_or_reason) if isinstance(error_or_reason, Mapping) else _extract_embedded_json_object(raw)
    # Unwrap MCP wrapper {"reason": "Evo refused operation: {...}"} or {"error": {...}} if present.
    for _ in range(3):
        if not isinstance(payload, dict):
            break
        if isinstance(payload.get("details"), Mapping):
            break
        nested_err = payload.get("error")
        if isinstance(nested_err, Mapping):
            payload = dict(nested_err)
            continue
        nested_reason = payload.get("reason")
        if isinstance(nested_reason, str):
            inner = _extract_embedded_json_object(nested_reason)
            if inner is not None:
                payload = inner
                continue
        break

    raw_code = payload.get("code") if isinstance(payload, dict) else None
    code = raw_code if isinstance(raw_code, str) else None
    raw_msg = payload.get("message") if isinstance(payload, dict) else None
    message = raw_msg if isinstance(raw_msg, str) else raw
    raw_details = payload.get("details") if isinstance(payload, dict) else None
    details = dict(raw_details) if isinstance(raw_details, Mapping) else None
    raw_sides = details.get("sides") if isinstance(details, dict) else None
    sides = dict(raw_sides) if isinstance(raw_sides, Mapping) else {}

    kind = str(details.get("kind")) if isinstance(details, dict) and details.get("kind") else "unknown"
    if kind == "unknown":
        low = message.lower()
        if "self collision" in low or "collision" in low:
            kind = "ik_self_collision"
        elif "unreachable" in low:
            kind = "ik_unreachable"

    pos_flags = [bool(s["position_ok"]) for s in sides.values() if isinstance(s, Mapping) and isinstance(s.get("position_ok"), bool)]
    ori_flags = [bool(s["orientation_ok"]) for s in sides.values() if isinstance(s, Mapping) and isinstance(s.get("orientation_ok"), bool)]
    pos_errs = [float(s["position_err_m"]) for s in sides.values() if isinstance(s, Mapping) and is_finite_number(s.get("position_err_m"))]
    ori_ex = [float(s["orientation_excess_rad"]) for s in sides.values() if isinstance(s, Mapping) and is_finite_number(s.get("orientation_excess_rad"))]

    limiting_joint: str | None = None
    limit_side: str | None = None
    tightest_bound = math.inf
    for s in sides.values():
        if not isinstance(s, Mapping):
            continue
        lj = s.get("limiting_joint")
        ls = s.get("limit_side")
        mb = s.get("margin_to_bound_rad")
        if isinstance(lj, str) and lj and isinstance(ls, str):
            score = float(mb) if is_finite_number(mb) else 0.0
            if score < tightest_bound:
                tightest_bound = score
                limiting_joint = lj
                limit_side = ls

    return {
        "ok": False,
        "kind": kind,
        "code": code,
        "message": message,
        "details": details,
        "sides": sides,
        "position_ok": all(pos_flags) if pos_flags else None,
        "orientation_ok": all(ori_flags) if ori_flags else None,
        "max_position_err_m": round(max(pos_errs), 5) if pos_errs else None,
        "max_orientation_excess_rad": round(max(ori_ex), 4) if ori_ex else None,
        "limiting_joint": limiting_joint,
        "limit_side": limit_side,
    }


def _normalize_ik_pose(
    pose: Mapping[str, Any],
    default_ori_tol: Sequence[float] | None,
) -> dict[str, Any]:
    out = dict(pose)
    if out.get("orientation_tolerance_rad") is None and default_ori_tol is not None:
        tol = [float(v) for v in default_ori_tol]
        if len(tol) != 3 or any(not is_finite_number(v) or v < 0.0 or v > math.pi + 1e-6 for v in tol):
            raise ValueError("orientation_tolerance_rad must be 3 finite values in [0, pi]")
        out["orientation_tolerance_rad"] = [min(math.pi, v) for v in tol]
    return out


def select_ik_candidate(
    candidates: Sequence[Mapping[str, Any]],
    *,
    preference: str = "balanced",
    joint_bounds: Mapping[str, Sequence[float]] | None = None,
) -> dict[str, Any] | None:
    """Pick one IK candidate from ``Evo.sample_ik`` results.

    ``preference`` selects the ranking criterion:
    - ``"closest"``: smallest ``distance_from_current_rad``
    - ``"margin"``: largest ``min_limit_margin_rad``
    - ``"low_torque"``: smallest ``gravity_torque_norm_nm``
    - ``"balanced"`` (default): penalizes tight joint margins (< 0.15 rad),
      gravity torque, and large joint jumps together.
    """
    bounds = {
        str(k): (float(v[0]), float(v[1]))
        for k, v in (joint_bounds or {}).items()
        if isinstance(v, Sequence) and len(v) == 2
    }
    feasible: list[dict[str, Any]] = []
    for raw in candidates:
        if not isinstance(raw, Mapping) or not isinstance(raw.get("joints"), Mapping):
            continue
        joints = raw["joints"]
        ok = True
        for jname, (lo, hi) in bounds.items():
            val = joints.get(jname)
            if val is not None and (not is_finite_number(val) or float(val) < lo or float(val) > hi):
                ok = False
                break
        if ok:
            feasible.append(dict(raw))
    if not feasible:
        return None

    def _num(c: Mapping[str, Any], key: str, default: float) -> float:
        v = c.get(key)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(float(v)) else default

    if preference == "closest":
        return min(feasible, key=lambda c: _num(c, "distance_from_current_rad", 0.0))
    if preference == "margin":
        return max(feasible, key=lambda c: _num(c, "min_limit_margin_rad", -1.0))
    if preference == "low_torque":
        return min(feasible, key=lambda c: (_num(c, "gravity_torque_norm_nm", 0.0), _num(c, "distance_from_current_rad", 0.0)))
    # "balanced": avoid tight joint limits, prefer lower gravity torque & moderate travel.
    return min(
        feasible,
        key=lambda c: (
            max(0.0, 0.15 - _num(c, "min_limit_margin_rad", 0.15)) * 10.0
            + 0.08 * _num(c, "gravity_torque_norm_nm", 0.0)
            + 0.35 * _num(c, "distance_from_current_rad", 0.0)
        ),
    )


class Evo:
    def __init__(self, context=None):
        self.context = context or Context()
        self._owns_context = context is None
        raw_wait_flag = getattr(self.context, "supports_wait_action", None)
        if isinstance(raw_wait_flag, bool):
            self._use_wait_action = raw_wait_flag
        else:
            self._use_wait_action = isinstance(Context, type) and isinstance(self.context, Context)

    def wait(self, action, timeout_s=40, cancelled=None, *, poll_s=0.2):
        _validate_timeout(timeout_s)
        _validate_timeout(poll_s)
        action_id = action["action_id"]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                result = self._stop_and_wait(action_id)
                raise EvoActionFailed({**result, "state": "cancelled", "reason": "caller cancelled"})
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._use_wait_action and remaining >= 0.1:
                wait_s = (
                    min(10.0, remaining)
                    if cancelled is None
                    else min(max(0.2, float(poll_s)), 1.0, remaining)
                )
                wait_s = max(0.1, min(10.0, round(wait_s, 3)))
                try:
                    result = self.context.value("rax_wait_action", action_id=action_id, wait_s=wait_s)
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if any(tok in msg for tok in ("unknown tool", "not available", "not permitted", "unsupported")):
                        self._use_wait_action = False
                        continue
                    raise
                if result["state"] in ("succeeded", "cancelled", "failed"):
                    return result
                continue
            result = self.context.value("evo_action_status", action_id=action_id)
            if result["state"] in ("succeeded", "cancelled", "failed"):
                return result
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(poll_s, remaining))
        result = self._stop_and_wait(action_id)
        raise TimeoutError(
            f"Evo action {action_id} timed out; physical_stop_verified="
            f"{result.get('physical_stop_verified', False)}"
        )

    def _stop_and_wait(self, action_id):
        terminal = ("succeeded", "cancelled", "failed")
        result = self.context.value("evo_action_status", action_id=action_id)
        if result.get("state") in terminal:
            if result.get("physical_stop_verified") is not True:
                raise EvoActionFailed(result)
            return result
        try:
            self.context.value("evo_cancel", action_id=action_id)
        except RuntimeError:
            # Completion can race cancellation. Never resend a motion or stop.
            result = self.context.value("evo_action_status", action_id=action_id)
            if result.get("state") in terminal and result.get("physical_stop_verified") is True:
                return result
            raise
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            result = self.context.value("evo_action_status", action_id=action_id)
            if result.get("state") in ("succeeded", "cancelled", "failed"):
                if result.get("physical_stop_verified") is not True:
                    raise EvoActionFailed(result)
                return result
            time.sleep(0.05)
        raise EvoActionFailed({"state": "failed", "reason": "stop verification timeout",
                               "physical_stop_verified": False})

    def move(self, tool, **arguments):
        return self.wait(self.context.value(tool, **arguments))

    def initialize_hold(self, timeout_s=5, *, allow_clear_retained_grips=False):
        """Hold the current encoder pose and return the measured stop from Evo.

        Refuses when a grip is currently retained (since evo_hold clears retained grips)
        unless allow_clear_retained_grips=True.
        """
        _validate_timeout(timeout_s)
        status = self.context.value("evo_status")
        if status.get("active_action") is not None:
            raise RuntimeError("Finish the active action before initializing the hold")
        if not allow_clear_retained_grips and status.get("retained_grips"):
            raise RuntimeError(
                "Refusing initialize_hold while grips are retained (evo_hold clears retained grips); "
                "release first or pass allow_clear_retained_grips=True"
            )
        result = self.wait(self.context.value("evo_hold"), timeout_s)
        if result.get("state") != "succeeded" or result.get("physical_stop_verified") is not True:
            raise EvoActionFailed(result)
        return result

    def execute(self, tool, *, wait_timeout_s=40, cancelled=None, preview=False, **arguments):
        """Execute an Evo action tool and wait for a verified physical stop.

        Evo runs the same robot-model validation on dispatch; set preview=True
        only when you also want an explicit pre-dispatch dry run.
        """
        allowed = {
            "evo_move_joints",
            "evo_move_eef",
            "evo_gripper",
            "evo_set_grip",
            "evo_normal_slide",
            "evo_move_body",
            "evo_follow_path",
            "evo_move_pair",
            "evo_move_carriage",
            "evo_move_neck",
            "evo_drive",
        }
        _validate_timeout(wait_timeout_s)
        if tool not in allowed:
            raise ValueError("not an Evo action tool")
        if cancelled is not None and cancelled():
            raise EvoActionFailed({"state": "cancelled", "reason": "cancelled before motion"})
        if preview:
            check = self.context.value(
                "evo_preview", action={"kind": tool.removeprefix("evo_"), **arguments}
            )
            if check.get("valid") is not True:
                raise ValueError("Evo preview did not validate the path")
            if cancelled is not None and cancelled():
                raise EvoActionFailed({"state": "cancelled", "reason": "cancelled after preview"})
        result = self.wait(self.context.value(tool, **arguments), wait_timeout_s, cancelled)
        if (
            result.get("state") != "succeeded"
            or result.get("physical_stop_verified") is not True
        ):
            raise EvoActionFailed(result)
        return result

    def move_body(self, targets, *, duration_s=None, speed_scale=None, preview=False,
                  wait_timeout_s=40, cancelled=None):
        """Move named joints to one endpoint. Evo selects the duration when omitted."""
        if (not isinstance(targets, dict) or not 1 <= len(targets) <= 64
                or any(not isinstance(k, str) or not is_finite_number(v) for k, v in targets.items())):
            raise ValueError("targets must contain 1 to 64 named finite joint values")
        return self.execute(
            "evo_move_body", targets=targets, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_carriage(self, position_m, *, duration_s=None, speed_scale=None, preview=False,
                      wait_timeout_s=40, cancelled=None):
        return self.execute(
            "evo_move_carriage", position_m=position_m, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_neck(self, yaw_rad, pitch_rad, *, duration_s=None, speed_scale=None, preview=False,
                  wait_timeout_s=40, cancelled=None):
        return self.execute(
            "evo_move_neck", yaw_rad=yaw_rad, pitch_rad=pitch_rad, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_joints(self, targets, *, duration_s=None, speed_scale=None, preview=False,
                    wait_timeout_s=40, cancelled=None):
        return self.execute(
            "evo_move_joints", targets=targets, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def follow_path(self, frame, waypoints, *, sag_compensation=False, contact_stop=None, **kw):
        _add_sag(kw, sag_compensation)
        if contact_stop is not None:
            _validate_contact_stop(contact_stop)
            kw["contact_stop"] = contact_stop
        return self.execute("evo_follow_path", frame=frame, waypoints=waypoints, **kw)

    def move_eef(self, frame, left=None, right=None, *, sag_compensation=False, **kw):
        _add_sag(kw, sag_compensation)
        if left is not None:
            kw["left"] = left
        if right is not None:
            kw["right"] = right
        return self.execute("evo_move_eef", frame=frame, **kw)

    def move_pair(self, frame, waypoints, *, sag_compensation=False, contact_stop=None, **kw):
        _add_sag(kw, sag_compensation)
        if contact_stop is not None:
            _validate_contact_stop(contact_stop)
            kw["contact_stop"] = contact_stop
        return self.execute("evo_move_pair", frame=frame, waypoints=waypoints, **kw)

    def set_grip(self, side, position_rad, *, retain=False, preview=False,
                 wait_timeout_s=20, cancelled=None):
        """Set one or both finger angles (side in {'left', 'right', 'both'})."""
        if side not in ("left", "right", "both"):
            raise ValueError("set_grip side must be 'left', 'right', or 'both'")
        if not is_finite_number(position_rad):
            raise ValueError("set_grip position_rad must be finite")
        if type(retain) is not bool:
            raise ValueError("set_grip retain must be a boolean")
        return self.execute(
            "evo_set_grip",
            side=side,
            position_rad=float(position_rad),
            retain=retain,
            preview=preview,
            wait_timeout_s=wait_timeout_s,
            cancelled=cancelled,
        )

    def normal_slide(self, side, setup, inward_base, travel_m, duration_s, target_n, *,
                     force_source=None, **kw):
        if force_source is not None:
            _validate_force_source(force_source)
            kw["force_source"] = force_source
        return self.execute("evo_normal_slide", side=side, setup=setup, inward_base=inward_base,
                            travel_m=travel_m, duration_s=duration_s, target_n=target_n, **kw)

    def safe_park(self, rest_targets, *, release_grippers=False, gripper_sides=("left", "right"),
                  open_position_rad=-0.52, duration_s=4.0, preview=True, wait_timeout_s=30):
        """Verify preconditions, optionally release grippers, and park arms to rest_targets."""
        if not isinstance(rest_targets, dict) or not rest_targets:
            raise ValueError("rest_targets must be a nonempty mapping")
        if set(rest_targets) <= {"left", "right"} and all(isinstance(v, dict) for v in rest_targets.values()):
            flat = {joint: val for pose in rest_targets.values() for joint, val in pose.items()}
        else:
            flat = dict(rest_targets)
        if not flat or any(not isinstance(k, str) or not is_finite_number(v) for k, v in flat.items()):
            raise ValueError("rest_targets requires finite named joint values")
        status = self.context.value("evo_status")
        if (status.get("feedback_fresh") is not True or status.get("armed") is not True
                or status.get("motion_blocked") is not False
                or (status.get("state") or {}).get("fault") is not None
                or status.get("active_action") is not None):
            raise RuntimeError("Robot is not idle, armed, and fault-free for safe_park")
        released = []
        if release_grippers:
            for side in gripper_sides:
                self.execute("evo_set_grip", side=side, position_rad=float(open_position_rad),
                             retain=False, wait_timeout_s=min(10, wait_timeout_s))
                released.append(side)
        action = self.move_body(flat, duration_s=float(duration_s),
                                preview=preview, wait_timeout_s=max(wait_timeout_s, duration_s + 5))
        return {"ok": True, "parked": True, "released_grippers": released, "action": action, "targets": flat}

    def status_safe(
        self,
        *,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "evo_status",
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Read ``evo_status`` with bounded retry on transient model-busy refusals."""
        return call_with_busy_retry(
            lambda: self.context.value("evo_status"),
            backoff_s=backoff_s,
            label=label,
            trace=trace,
        )

    def fk_safe(
        self,
        links: Sequence[str],
        *,
        joints: Mapping[str, float] | None = None,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "evo_fk",
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Read ``evo_fk`` with bounded retry on transient model-busy refusals."""
        kwargs: dict[str, Any] = {"links": list(links)}
        if joints is not None:
            kwargs["joints"] = dict(joints)
        return call_with_busy_retry(
            lambda: self.context.value("evo_fk", **kwargs),
            backoff_s=backoff_s,
            label=label,
            trace=trace,
        )

    def preview_safe(
        self,
        action: Mapping[str, Any],
        *,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "preview",
        trace: list[dict[str, Any]] | None = None,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
    ) -> tuple[bool, str]:
        """Run ``evo_preview`` with busy retry, checking optional station ``joint_bounds``."""
        duration_s = None
        bounds = {str(k): (float(v[0]), float(v[1])) for k, v in (joint_bounds or {}).items() if isinstance(v, Sequence) and len(v) == 2}
        kw: dict[str, Any] = {"action": dict(action)}
        if bounds:
            kw["include_trajectory"] = True
        try:
            resp = call_with_busy_retry(
                lambda: self.context.value("evo_preview", **kw),
                backoff_s=backoff_s,
                label=f"{label}_preview",
                trace=trace,
            )
            ok = bool(resp.get("valid") is True)
            reason = str(resp.get("reason", ""))
            duration_s = resp.get("duration_s")
            if ok and bounds:
                plan = resp.get("plan") or {}
                points = plan.get("points") or ()
                if plan.get("point_count", len(points)) != len(points) or not all(isinstance(p, Mapping) for p in points):
                    points = ()
                for joint, (lo, hi) in bounds.items():
                    vals = []
                    for pt in points:
                        positions = pt.get("positions")
                        value = positions.get(joint) if isinstance(positions, Mapping) else None
                        if value is None or not is_finite_number(value):
                            break
                        vals.append(float(value))
                    if not vals or len(vals) != len(points):
                        ok, reason = False, f"joint_bounds_unverified:{joint}"
                        break
                    lo_v, hi_v = min(vals), max(vals)
                    if lo_v < lo or hi_v > hi:
                        ok = False
                        reason = f"joint_bounds: {joint} [{lo_v:+.4f}, {hi_v:+.4f}] exceeds [{lo:+.4f}, {hi:+.4f}]"
                        break
        except RuntimeError as exc:
            ok = False
            reason = str(exc)
        if trace is not None:
            trace.append(
                {
                    "event": "preview",
                    "label": label,
                    "kind": action.get("kind"),
                    "valid": ok,
                    "reason": reason,
                    **({"duration_s": duration_s} if duration_s is not None else {}),
                }
            )
        return ok, reason

    def set_grip_safe(
        self,
        side: str,
        position_rad: float,
        *,
        retain: bool = False,
        wait_timeout_s: float | None = None,
        joint_vel_limits: Mapping[str, float] | None = None,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "set_grip",
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Execute ``evo_set_grip`` with velocity-aware timeout and busy retry."""
        timeout = float(wait_timeout_s) if wait_timeout_s is not None else grip_wait_timeout_s(joint_vel_limits or {})
        return call_with_busy_retry(
            lambda: self.set_grip(side, position_rad, retain=retain, preview=False, wait_timeout_s=timeout),
            backoff_s=backoff_s,
            label=label,
            trace=trace,
        )

    def sample_ik(
        self,
        *,
        frame: str = "base_link",
        left: Mapping[str, Any] | None = None,
        right: Mapping[str, Any] | None = None,
        seed_joints: Mapping[str, float] | None = None,
        max_candidates: int = 6,
        joint_margin_rad: float | None = None,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "sample_ik",
        trace: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Sample up to ``max_candidates`` collision-free IK branches via ``evo_ik``."""
        if left is None and right is None:
            raise ValueError("sample_ik requires left and/or right pose target")
        req: dict[str, Any] = {"frame": frame}
        if left is not None:
            req["left"] = dict(left)
        if right is not None:
            req["right"] = dict(right)
        if seed_joints:
            req["seed_joints"] = {str(k): float(v) for k, v in seed_joints.items()}
        if max_candidates is not None and int(max_candidates) > 1:
            req["max_candidates"] = int(max_candidates)
        if joint_margin_rad is not None:
            req["joint_margin_rad"] = float(joint_margin_rad)
        if joint_bounds:
            req["joint_bounds"] = {
                str(k): [float(b[0]), float(b[1])] for k, b in joint_bounds.items()
            }
        resp = call_with_busy_retry(
            lambda: self.context.value("evo_ik", **req),
            backoff_s=backoff_s,
            label=label,
            trace=trace,
        )
        if not isinstance(resp, Mapping):
            return []
        raw_cands = resp.get("candidates")
        if isinstance(raw_cands, list) and raw_cands:
            return [dict(c) for c in raw_cands if isinstance(c, Mapping) and isinstance(c.get("joints"), Mapping)]
        if isinstance(resp.get("joints"), Mapping):
            return [dict(resp)]
        return []

    def solve_ik(
        self,
        *,
        frame: str = "base_link",
        left: Mapping[str, Any] | None = None,
        right: Mapping[str, Any] | None = None,
        orientation_tolerance_rad: Sequence[float] | None = DEFAULT_IK_ORIENTATION_TOL_RAD,
        right_orientation_tolerance_rad: Sequence[float] | None = None,
        seed_joints: Mapping[str, float] | None = None,
        max_candidates: int = 4,
        joint_margin_rad: float | None = 0.04,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        preference: str = "balanced",
        allow_margin_fallback: bool = True,
        fallback_joint_margin_rad: float = 0.025,
        widen_orientation_on_failure: bool = True,
        max_widen_ori_rad: float = 0.60,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "solve_ik",
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve single- or dual-arm IK with orientation relaxation, multi-branch selection, and structured diagnostics.

        Uses ``orientation_tolerance_rad`` (default ``(0.12, 0.12, 0.20)`` rad unless a pose already
        sets its own tolerance or ``orientation_tolerance_rad=None`` is passed for rigid 6-DOF) and
        ``max_candidates`` so callers get a well-margined branch in one RPC instead of rigid loops.
        On refusal, parses Evo's structured IK diagnostics and performs at most one targeted retry
        when position is reachable and only orientation or soft margin blocked convergence.
        """
        if left is None and right is None:
            raise ValueError("solve_ik requires left and/or right pose target")
        r_default_tol = orientation_tolerance_rad if right_orientation_tolerance_rad is None else right_orientation_tolerance_rad
        l_pose = _normalize_ik_pose(left, orientation_tolerance_rad) if left is not None else None
        r_pose = _normalize_ik_pose(right, r_default_tol) if right is not None else None

        def _try(
            lp: dict[str, Any] | None,
            rp: dict[str, Any] | None,
            margin: float | None,
            attempt_idx: int,
        ) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
            try:
                cands = self.sample_ik(
                    frame=frame,
                    left=lp,
                    right=rp,
                    seed_joints=seed_joints,
                    max_candidates=max_candidates,
                    joint_margin_rad=margin,
                    joint_bounds=joint_bounds,
                    backoff_s=backoff_s,
                    label=f"{label}_a{attempt_idx}",
                    trace=trace,
                )
                return cands, None
            except (RuntimeError, ValueError) as exc:
                return None, parse_ik_failure(exc)

        attempts = 1
        cands, failure = _try(l_pose, r_pose, joint_margin_rad, attempts)

        # At most one diagnostic-guided retry: only when position is reachable (or margin-pinned)
        # and caller allowed relaxation. Never blind-loop unreachable positions.
        if failure is not None and failure.get("kind") == "ik_unreachable":
            next_l = dict(l_pose) if l_pose is not None else None
            next_r = dict(r_pose) if r_pose is not None else None
            next_margin = joint_margin_rad
            changed = False

            if (
                widen_orientation_on_failure
                and failure.get("position_ok") is True
                and failure.get("orientation_ok") is False
            ):
                cap = min(math.pi, max(0.0, float(max_widen_ori_rad)))
                for side_name, pose_obj in (("left", next_l), ("right", next_r)):
                    if pose_obj is None:
                        continue
                    sdiag = (failure.get("sides") or {}).get(side_name)
                    if not isinstance(sdiag, Mapping) or sdiag.get("orientation_ok") is True:
                        continue
                    err_vec = sdiag.get("orientation_err_rad")
                    cur_tol = list(pose_obj.get("orientation_tolerance_rad") or (0.0, 0.0, 0.0))
                    if isinstance(err_vec, Sequence) and len(err_vec) == 3 and all(is_finite_number(v) for v in err_vec):
                        new_tol = []
                        for ax in range(3):
                            need = abs(float(err_vec[ax])) + 0.04
                            cur_v = float(cur_tol[ax])
                            widened = max(cur_v, min(max(cap, cur_v), need))
                            new_tol.append(round(widened, 4))
                        if new_tol != cur_tol:
                            pose_obj["orientation_tolerance_rad"] = new_tol
                            changed = True

            if (
                allow_margin_fallback
                and joint_margin_rad is not None
                and float(joint_margin_rad) > float(fallback_joint_margin_rad) + 1e-6
            ):
                at_limit_any = any(
                    isinstance(s, Mapping) and s.get("at_limit") is True
                    for s in (failure.get("sides") or {}).values()
                )
                if at_limit_any or failure.get("position_ok") is True:
                    next_margin = float(fallback_joint_margin_rad)
                    changed = True

            if changed:
                attempts = 2
                cands, retry_failure = _try(next_l, next_r, next_margin, attempts)
                if retry_failure is None:
                    l_pose, r_pose, joint_margin_rad = next_l, next_r, next_margin
                    failure = None
                else:
                    failure = retry_failure

        if failure is not None:
            return {
                "ok": False,
                "reason": failure["message"],
                "failure": failure,
                "attempts": attempts,
            }

        chosen = select_ik_candidate(cands or (), preference=preference, joint_bounds=joint_bounds)
        if chosen is None:
            return {
                "ok": False,
                "reason": "ik_no_feasible_candidate",
                "failure": {"ok": False, "kind": "ik_no_feasible_candidate", "message": "No candidate satisfied joint_bounds"},
                "attempts": attempts,
            }
        return {
            "ok": True,
            "joints": dict(chosen["joints"]),
            "candidate": chosen,
            "candidates_found": len(cands or ()),
            "attempts": attempts,
            "joint_margin_rad": joint_margin_rad,
            "left_pose": l_pose,
            "right_pose": r_pose,
            "min_limit_margin_rad": chosen.get("min_limit_margin_rad"),
            "tightest_joint": chosen.get("tightest_joint"),
            "distance_from_current_rad": chosen.get("distance_from_current_rad"),
            "gravity_torque_norm_nm": chosen.get("gravity_torque_norm_nm"),
        }

    def aim_wrist_camera(
        self,
        side: str,
        camera_pos: Any,
        target_pos: Any,
        camera_in_palm: Mapping[str, Any] | np.ndarray | Sequence[Any],
        *,
        up_hint: Sequence[float] = (0.0, 0.0, 1.0),
        cone_tol_rad: float = 0.20,
        roll_tol_rad: float = 1.20,
        frame: str = "base_link",
        seed_joints: Mapping[str, float] | None = None,
        max_candidates: int = 4,
        joint_margin_rad: float | None = 0.04,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        preference: str = "balanced",
        allow_margin_fallback: bool = True,
        fallback_joint_margin_rad: float = 0.025,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str | None = None,
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve an observation pose that aims ``side`` wrist camera from ``camera_pos`` toward ``target_pos``.

        Converts camera-frame cone + roll freedom into palm-frame ``orientation_tolerance_rad`` and
        solves in one relaxed multi-branch ``evo_ik`` query instead of brute-forcing rigid quaternions.
        """
        if side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        palm_pose = palm_target_for_camera_aim(
            camera_pos,
            target_pos,
            camera_in_palm,
            up_hint=up_hint,
            cone_tol_rad=cone_tol_rad,
            roll_tol_rad=roll_tol_rad,
        )
        res = self.solve_ik(
            frame=frame,
            left=palm_pose if side == "left" else None,
            right=palm_pose if side == "right" else None,
            orientation_tolerance_rad=None,
            seed_joints=seed_joints,
            max_candidates=max_candidates,
            joint_margin_rad=joint_margin_rad,
            joint_bounds=joint_bounds,
            preference=preference,
            allow_margin_fallback=allow_margin_fallback,
            fallback_joint_margin_rad=fallback_joint_margin_rad,
            backoff_s=backoff_s,
            label=label or f"aim_{side}_camera",
            trace=trace,
        )
        res["side"] = side
        res["palm_pose"] = res.get(f"{side}_pose") or palm_pose
        return res

    def transit_eef(
        self,
        *,
        left: Mapping[str, Any] | None = None,
        right: Mapping[str, Any] | None = None,
        frame: str = "base_link",
        orientation_tolerance_rad: Sequence[float] | None = DEFAULT_IK_ORIENTATION_TOL_RAD,
        right_orientation_tolerance_rad: Sequence[float] | None = None,
        seed_joints: Mapping[str, float] | None = None,
        max_candidates: int = 4,
        joint_margin_rad: float | None = 0.04,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        preference: str = "balanced",
        fixed_sim_joints: set[str] | Sequence[str] = (),
        speed_scale: float = 0.5,
        joint_vel_limits: Mapping[str, float] | None = None,
        max_horizon_s: float = 22.0,
        execute: bool = True,
        wait_timeout_s: float = 45.0,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "transit_eef",
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Solve relaxed multi-branch IK and transit in joint space with automatic horizon chunking.

        Prefer over single-segment Cartesian ``evo_follow_path`` for large free-space transits
        (such as leaving compact rest) so elbow swings do not trip Cartesian path velocity/horizon
        limits.
        """
        ik_res = self.solve_ik(
            frame=frame,
            left=left,
            right=right,
            orientation_tolerance_rad=orientation_tolerance_rad,
            right_orientation_tolerance_rad=right_orientation_tolerance_rad,
            seed_joints=seed_joints,
            max_candidates=max_candidates,
            joint_margin_rad=joint_margin_rad,
            joint_bounds=joint_bounds,
            preference=preference,
            backoff_s=backoff_s,
            label=f"{label}_ik",
            trace=trace,
        )
        if not ik_res.get("ok"):
            return {"ok": False, "reason": ik_res.get("reason", "ik_failed"), "ik": ik_res}
        fixed = set(fixed_sim_joints)
        solved_joints = ik_res["joints"]
        active_sides = tuple(s for s, pose in (("left", left), ("right", right)) if pose is not None)
        targets = {
            jname: round(float(solved_joints[jname]), 5)
            for s in active_sides
            for jname in arm_joints(s)
            if jname not in fixed and jname in solved_joints and is_finite_number(solved_joints[jname])
        }
        if not targets:
            return {"ok": False, "reason": "ik_empty_targets", "ik": ik_res}
        if not execute:
            eff_scale = effective_speed_scale(speed_scale, joint_vel_limits or {})
            ok_p, why = self.preview_safe(
                {"kind": "move_body", "targets": targets, "speed_scale": eff_scale},
                backoff_s=backoff_s,
                label=label,
                trace=trace,
                joint_bounds=joint_bounds,
            )
            return {"ok": ok_p, "reason": why, "ik": ik_res, "targets": targets}
        motion = self.move_body_safe(
            targets,
            speed_scale=speed_scale,
            joint_vel_limits=joint_vel_limits,
            max_horizon_s=max_horizon_s,
            backoff_s=backoff_s,
            wait_timeout_s=wait_timeout_s,
            label=label,
            trace=trace,
        )
        return {"ok": True, "ik": ik_res, "targets": targets, "motion": motion}

    def solve_pair_ik(
        self,
        waypoint: Mapping[str, Any],
        *,
        fixed_sim_joints: set[str] | Sequence[str] = (),
        frame: str = "base_link",
        seed_joints: Mapping[str, float] | None = None,
        max_candidates: int = 1,
        joint_margin_rad: float | None = None,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        preference: str = "balanced",
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "pair_ik",
        trace: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, float] | None, str, dict[str, Any]]:
        """Solve dual-arm joint targets for one ``evo_move_pair`` waypoint via read-only ``evo_ik``."""
        fixed = set(fixed_sim_joints)
        mid = np.asarray(waypoint["midpoint"], dtype=np.float64).reshape(3)
        sep = np.asarray(waypoint["separation"], dtype=np.float64).reshape(3)
        left_pose: dict[str, Any] = {
            "position": [round(float(v), 5) for v in (mid + 0.5 * sep)],
            "quaternion_xyzw": [float(v) for v in waypoint["left_quaternion_xyzw"]],
        }
        right_pose: dict[str, Any] = {
            "position": [round(float(v), 5) for v in (mid - 0.5 * sep)],
            "quaternion_xyzw": [float(v) for v in waypoint["right_quaternion_xyzw"]],
        }
        for side, pose in (("left", left_pose), ("right", right_pose)):
            offset = waypoint.get(side + "_contact_in_palm_m")
            if offset is not None:
                pose["contact_in_palm_m"] = [float(v) for v in offset]
        if waypoint.get("left_orientation_tolerance_rad") is not None:
            left_pose["orientation_tolerance_rad"] = [float(v) for v in waypoint["left_orientation_tolerance_rad"]]
        if waypoint.get("right_orientation_tolerance_rad") is not None:
            right_pose["orientation_tolerance_rad"] = [float(v) for v in waypoint["right_orientation_tolerance_rad"]]
        try:
            candidates = self.sample_ik(
                frame=frame,
                left=left_pose,
                right=right_pose,
                seed_joints=seed_joints,
                max_candidates=max_candidates,
                joint_margin_rad=joint_margin_rad,
                joint_bounds=joint_bounds,
                backoff_s=backoff_s,
                label=label,
                trace=trace,
            )
        except RuntimeError as exc:
            return None, str(exc), {}
        resp = select_ik_candidate(candidates, preference=preference, joint_bounds=joint_bounds)
        if resp is None:
            return None, "ik_no_feasible_candidate" if candidates else "ik_missing_joints", {}
        joints = resp.get("joints") if isinstance(resp, Mapping) else None
        if not isinstance(joints, Mapping):
            return None, "ik_missing_joints", {}
        arm_targets: dict[str, float] = {}
        for side in ("left", "right"):
            for idx in range(1, 8):
                jname = f"{side}_joint{idx}"
                if jname in fixed:
                    continue
                val = joints.get(jname)
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    arm_targets[jname] = round(float(val), 5)
        expected = sum(
            1 for side in ("left", "right") for idx in range(1, 8) if f"{side}_joint{idx}" not in fixed
        )
        if len(arm_targets) < expected:
            return None, "ik_incomplete_joints", {}
        meta = {
            "min_limit_margin_rad": resp.get("min_limit_margin_rad"),
            "tightest_joint": resp.get("tightest_joint"),
            "distance_from_current_rad": resp.get("distance_from_current_rad"),
            "gravity_torque_norm_nm": resp.get("gravity_torque_norm_nm"),
            "max_gravity_torque_nm": resp.get("max_gravity_torque_nm"),
            "seed_label": resp.get("seed_label"),
            "candidates_evaluated": len(candidates),
        }
        return arm_targets, "", meta

    def move_body_safe(
        self,
        targets: Mapping[str, float],
        *,
        speed_scale: float = 1.0,
        joint_vel_limits: Mapping[str, float] | None = None,
        max_horizon_s: float = 22.0,
        rate_limit_max_retries: int = 4,
        rate_limit_speed_factor: float = 0.65,
        rate_limit_min_speed_scale: float = 0.15,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        wait_timeout_s: float = 45.0,
        label: str = "move_body",
        trace: list[dict[str, Any]] | None = None,
        _depth: int = 0,
    ) -> dict[str, Any]:
        """Execute ``evo_move_body`` with busy retry, rate-limit slowdown, and horizon chunking.

        Never retries an already-dispatched ``EvoActionFailed`` error.
        """
        vel_limits = joint_vel_limits or {}
        eff_scale = effective_speed_scale(speed_scale, vel_limits)
        max_retries = int(np.clip(rate_limit_max_retries, 1, 6))
        status = self.status_safe(backoff_s=backoff_s, label=f"{label}_status", trace=trace)
        cur_pos = (status.get("state") or {}).get("positions") or {}
        chunks = (
            split_body_move_segments(cur_pos, targets, vel_limits, eff_scale, max_horizon_s)
            if _depth == 0
            else [dict(targets)]
        )
        last_res: dict[str, Any] = {}
        for seg_idx, chunk in enumerate(chunks):
            seg_label = label if len(chunks) == 1 else f"{label}_seg{seg_idx}"
            try:
                last_res = call_with_busy_retry(
                    lambda c=chunk: self.move_body(
                        c, speed_scale=eff_scale, preview=False, wait_timeout_s=wait_timeout_s
                    ),
                    backoff_s=backoff_s,
                    label=seg_label,
                    trace=trace,
                )
                continue
            except RuntimeError as exc:
                if hasattr(exc, "result"):
                    raise
                reason = str(exc)
                if is_rate_limit_refusal(reason) and _depth < max_retries:
                    factor = float(np.clip(rate_limit_speed_factor, 0.25, 0.9))
                    min_scale = float(np.clip(rate_limit_min_speed_scale, 0.05, 0.5))
                    slower_scale = round(min(eff_scale, max(min_scale, eff_scale * factor)), 3)
                    if slower_scale < eff_scale - 1e-4:
                        if trace is not None:
                            trace.append(
                                {
                                    "event": "rate_limit_slowdown",
                                    "kind": "move_body",
                                    "label": seg_label,
                                    "depth": _depth + 1,
                                    "speed_scale": slower_scale,
                                }
                            )
                        last_res = self.move_body_safe(
                            chunk,
                            speed_scale=slower_scale,
                            joint_vel_limits=vel_limits,
                            max_horizon_s=max_horizon_s,
                            rate_limit_max_retries=rate_limit_max_retries,
                            rate_limit_speed_factor=rate_limit_speed_factor,
                            rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                            backoff_s=backoff_s,
                            wait_timeout_s=wait_timeout_s,
                            label=f"{seg_label}_slow",
                            trace=trace,
                            _depth=_depth + 1,
                        )
                        continue
                if is_horizon_refusal(reason) and _depth < 3:
                    cur_now = (
                        (self.status_safe(backoff_s=backoff_s, label=f"{seg_label}_split_status", trace=trace).get("state") or {})
                        .get("positions")
                    ) or {}
                    half = {
                        j: round(0.5 * (float(cur_now[j]) + float(v)), 5)
                        if isinstance(cur_now.get(j), (int, float))
                        else float(v)
                        for j, v in chunk.items()
                    }
                    if trace is not None:
                        trace.append({"event": "horizon_split", "kind": "move_body", "label": seg_label, "depth": _depth + 1})
                    self.move_body_safe(
                        half,
                        speed_scale=eff_scale,
                        joint_vel_limits=vel_limits,
                        max_horizon_s=max_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        label=f"{seg_label}_a",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    last_res = self.move_body_safe(
                        chunk,
                        speed_scale=eff_scale,
                        joint_vel_limits=vel_limits,
                        max_horizon_s=max_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        label=f"{seg_label}_b",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    continue
                raise
        return last_res

    def move_pair_safe(
        self,
        waypoints: Sequence[Mapping[str, Any]],
        *,
        frame: str = "base_link",
        joint_vel_limits: Mapping[str, float] | None = None,
        sag_compensation: bool = False,
        contact_stop: dict[str, Any] | None = None,
        max_action_horizon_s: float = 22.0,
        rate_limit_max_retries: int = 4,
        rate_limit_speed_factor: float = 0.65,
        rate_limit_min_speed_scale: float = 0.15,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        wait_timeout_s: float = 45.0,
        slerp_fn: Callable[[Any, Any, float], Any] | None = None,
        label: str = "move_pair",
        trace: list[dict[str, Any]] | None = None,
        _depth: int = 0,
    ) -> dict[str, Any]:
        """Execute ``evo_move_pair`` with busy retry, sag fallback, rate-limit backoff/splitting, and horizon splitting."""
        vel_limits = joint_vel_limits or {}
        wps = (
            scale_pair_waypoints(waypoints, vel_limits)
            if _depth == 0
            else [dict(wp) for wp in waypoints]
        )
        try:
            return call_with_busy_retry(
                lambda: self.move_pair(
                    frame,
                    wps,
                    sag_compensation=sag_compensation,
                    contact_stop=contact_stop,
                    preview=False,
                    wait_timeout_s=wait_timeout_s,
                ),
                backoff_s=backoff_s,
                label=label,
                trace=trace,
            )
        except RuntimeError as exc:
            if hasattr(exc, "result"):
                raise
            reason = str(exc)
            max_retries = int(np.clip(rate_limit_max_retries, 1, 6))
            # A split introduces a physical stop, which resets impedance and
            # invalidates the preview. Return the refusal for guarded replanning.
            if contact_stop is not None:
                raise
            # If sag_compensation itself trips the joint acceleration/velocity check, disable sag
            # immediately instead of burning retries shrinking speed_scale.
            if sag_compensation and is_sag_rate_limit_refusal(reason):
                if trace is not None:
                    trace.append(
                        {
                            "event": "dynamics_degraded",
                            "disabled": "sag_compensation",
                            "label": label,
                            "reason": reason,
                        }
                    )
                return self.move_pair_safe(
                    wps,
                    frame=frame,
                    joint_vel_limits=vel_limits,
                    sag_compensation=False,
                    contact_stop=contact_stop,
                    max_action_horizon_s=max_action_horizon_s,
                    rate_limit_max_retries=rate_limit_max_retries,
                    rate_limit_speed_factor=rate_limit_speed_factor,
                    rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                    backoff_s=backoff_s,
                    wait_timeout_s=wait_timeout_s,
                    slerp_fn=slerp_fn,
                    label=f"{label}_nosag",
                    trace=trace,
                    _depth=_depth,
                )
            if is_rate_limit_refusal(reason) and _depth < max_retries:
                if len(wps) > 1:
                    mid = len(wps) // 2
                    if trace is not None:
                        trace.append(
                            {
                                "event": "rate_limit_split",
                                "kind": "move_pair",
                                "label": label,
                                "depth": _depth + 1,
                                "split": [mid, len(wps) - mid],
                            }
                        )
                    self.move_pair_safe(
                        wps[:mid],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=None,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_r1",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    return self.move_pair_safe(
                        wps[mid:],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=contact_stop,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_r2",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                slower_wps = slow_down_pair_waypoints(
                    wps,
                    speed_factor=rate_limit_speed_factor,
                    min_speed_scale=rate_limit_min_speed_scale,
                    max_duration_s=max_action_horizon_s,
                )
                if slower_wps != wps:
                    if trace is not None:
                        trace.append(
                            {
                                "event": "rate_limit_slowdown",
                                "kind": "move_pair",
                                "label": label,
                                "depth": _depth + 1,
                                "speed_scale": slower_wps[0].get("speed_scale"),
                                "duration_s": slower_wps[0].get("duration_s"),
                            }
                        )
                    return self.move_pair_safe(
                        slower_wps,
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=contact_stop,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_slow",
                        trace=trace,
                        _depth=_depth + 1,
                    )
            if is_horizon_refusal(reason) and _depth < max_retries:
                if len(wps) > 1:
                    mid = len(wps) // 2
                    if trace is not None:
                        trace.append(
                            {
                                "event": "horizon_split",
                                "kind": "move_pair",
                                "label": label,
                                "depth": _depth + 1,
                                "split": [mid, len(wps) - mid],
                            }
                        )
                    self.move_pair_safe(
                        wps[:mid],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=None,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_p1",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    return self.move_pair_safe(
                        wps[mid:],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=contact_stop,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_p2",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                if _depth < 3:
                    fk_resp = self.fk_safe(
                        ["left_palm", "right_palm"],
                        backoff_s=backoff_s,
                        label=f"{label}_bisect_fk",
                        trace=trace,
                    )
                    poses = fk_resp["poses"]
                    pl = np.asarray(poses["left_palm"]["position"], dtype=np.float64).reshape(3)
                    pr = np.asarray(poses["right_palm"]["position"], dtype=np.float64).reshape(3)
                    ql = np.asarray(poses["left_palm"]["quaternion_xyzw"], dtype=np.float64).reshape(4)
                    qr = np.asarray(poses["right_palm"]["quaternion_xyzw"], dtype=np.float64).reshape(4)
                    slerp = slerp_fn or _slerp_xyzw
                    cur_mid = 0.5 * (pl + pr)
                    cur_sep = pl - pr
                    goal = wps[0]
                    mid_wp = dict(goal)
                    mid_wp["midpoint"] = [
                        round(float(v), 5)
                        for v in (0.5 * (cur_mid + np.asarray(goal["midpoint"], dtype=np.float64)))
                    ]
                    mid_wp["separation"] = [
                        round(float(v), 5)
                        for v in (0.5 * (cur_sep + np.asarray(goal["separation"], dtype=np.float64)))
                    ]
                    mid_wp["left_quaternion_xyzw"] = [
                        round(float(v), 6) for v in slerp(ql, goal["left_quaternion_xyzw"], 0.5)
                    ]
                    mid_wp["right_quaternion_xyzw"] = [
                        round(float(v), 6) for v in slerp(qr, goal["right_quaternion_xyzw"], 0.5)
                    ]
                    if trace is not None:
                        trace.append(
                            {
                                "event": "horizon_bisect_single",
                                "kind": "move_pair",
                                "label": label,
                                "depth": _depth + 1,
                            }
                        )
                    self.move_pair_safe(
                        [mid_wp],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=None,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_h1",
                        trace=trace,
                        _depth=_depth + 1,
                    )
                    return self.move_pair_safe(
                        [goal],
                        frame=frame,
                        joint_vel_limits=vel_limits,
                        sag_compensation=sag_compensation,
                        contact_stop=contact_stop,
                        max_action_horizon_s=max_action_horizon_s,
                        rate_limit_max_retries=rate_limit_max_retries,
                        rate_limit_speed_factor=rate_limit_speed_factor,
                        rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                        backoff_s=backoff_s,
                        wait_timeout_s=wait_timeout_s,
                        slerp_fn=slerp_fn,
                        label=f"{label}_h2",
                        trace=trace,
                        _depth=_depth + 1,
                    )
            raise

    def check_gripper_urdf(
        self,
        profile: Any,
        *,
        tol_m: float = 0.005,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        trace: list[dict[str, Any]] | None = None,
    ) -> str | None:
        """Confirm pad offsets and jaw travel against Evo's assembled URDF via read-only FK."""
        sides = ("left", "right")
        links = [f"{arm}_palm" for arm in sides]
        links.extend(f"{arm}_{jaw}_finger_pad" for arm in sides for jaw in sides)
        atol = max(float(tol_m), 1e-6)
        nip_in_palm = np.asarray(profile.nip_in_palm_m, dtype=np.float64).reshape(3)
        for angle, travel in ((profile.joint_closed_rad, 0.0), (profile.joint_open_rad, profile.slide_travel_m)):
            joints = {f"{arm}_finger_joint1": float(angle) for arm in sides}
            try:
                poses = self.fk_safe(
                    links, joints=joints, backoff_s=backoff_s, label="gripper_model_fk", trace=trace
                )["poses"]
                for arm in sides:
                    palm_pose = poses[f"{arm}_palm"]
                    palm_rot = _quat_xyzw_to_rot(palm_pose["quaternion_xyzw"])
                    palm_pos = np.asarray(palm_pose["position"], dtype=np.float64).reshape(3)
                    for jaw, shift in (("left", travel), ("right", -travel)):
                        pad_pos = np.asarray(poses[f"{arm}_{jaw}_finger_pad"]["position"], dtype=np.float64).reshape(3)
                        actual = palm_rot.T @ (pad_pos - palm_pos)
                        expected = nip_in_palm + np.array([0.0, float(shift), 0.0], dtype=np.float64)
                        if not np.allclose(actual, expected, rtol=0, atol=atol):
                            return f"gripper_geometry_mismatch:{arm}:{jaw}"
            except (RuntimeError, KeyError, TypeError, ValueError) as exc:
                return f"gripper_geometry_unavailable:{exc}"
        return None

    def probe_dynamics(
        self,
        caps: Mapping[str, Any],
        *,
        sag: bool,
        contact: bool,
        strict: bool = False,
        require_calibrated_contact: bool = False,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        trace: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, bool, str | None]:
        """Probe live micro-dynamics; degrade gracefully unless ``strict=True``."""
        if not (sag or contact):
            return False, False, None
        sag_err: str | None = None
        contact_err: str | None = None
        if not station_supports_tool(caps, "evo_dynamics"):
            if sag:
                sag_err = "micro_dynamics_unavailable"
            if contact:
                contact_err = "micro_dynamics_unavailable"
        else:
            for side in ("left", "right") if sag or require_calibrated_contact else ("left",):
                monitor = contact and (side == "left" or require_calibrated_contact)
                max_attempts = 3 if monitor else 1
                side_contact_err: str | None = None
                for attempt in range(max_attempts):
                    try:
                        dyn_reply = call_with_busy_retry(
                            lambda s=side: self.context.value("evo_dynamics", side=s),
                            backoff_s=backoff_s,
                            label=f"evo_dynamics_{side}",
                            trace=trace,
                        )
                    except RuntimeError as exc:
                        err = f"micro_dynamics_query_failed:{side}:{exc}"
                        if sag and sag_err is None:
                            sag_err = err
                        if monitor:
                            side_contact_err = err
                        break
                    estimate = dyn_reply.get("micro_dynamics") if isinstance(dyn_reply, Mapping) else None
                    ext = dyn_reply.get("external_wrench") if isinstance(dyn_reply, Mapping) else None
                    overlay_contact_ok = (
                        isinstance(dyn_reply, Mapping)
                        and "micro_dynamics" not in dyn_reply
                        and isinstance(ext, Mapping)
                        and ext.get("calibrated_force") is True
                        and _vector(ext.get("wrench_base"), 6)
                        and isinstance(ext.get("force_uncertainty_n"), (list, tuple))
                        and len(ext["force_uncertainty_n"]) == 3
                        and is_finite_number(ext["force_uncertainty_n"][2])
                        and ext["force_uncertainty_n"][2] >= 0
                    )
                    has_micro = isinstance(estimate, Mapping) and "error" not in estimate
                    if sag and sag_err is None:
                        if not has_micro:
                            sag_err = f"micro_dynamics_unavailable:{side}"
                        else:
                            pred = estimate.get("sag_q50_rad")
                            if not isinstance(pred, list) or len(pred) != 7 or not all(
                                isinstance(v, (float, int)) and math.isfinite(float(v)) for v in pred
                            ):
                                sag_err = f"sag_prediction_unavailable:{side}"
                    side_contact_err = None
                    if monitor:
                        if has_micro:
                            for key in ("normal_force_n", "normal_force_z"):
                                value = estimate.get(key)
                                if not is_finite_number(value):
                                    side_contact_err = f"contact_estimate_unavailable:{side}"
                                    break
                            if require_calibrated_contact and estimate.get("ridge_calibrated") is not True:
                                side_contact_err = f"force_calibration_unavailable:{side}"
                        elif not overlay_contact_ok:
                            side_contact_err = f"contact_estimate_unavailable:{side}" if ext else f"micro_dynamics_unavailable:{side}"
                    if side_contact_err is None:
                        break
                    if attempt + 1 < max_attempts:
                        time.sleep(0.05)
                if monitor and side_contact_err is not None:
                    contact_err = contact_err or side_contact_err

        eff_sag = sag and (sag_err is None)
        eff_contact = contact and (contact_err is None)
        if trace is not None:
            trace.append(
                {
                    "event": "dynamics_check",
                    "strict": strict,
                    "requested_sag": sag,
                    "requested_contact": contact,
                    "effective_sag": eff_sag,
                    "effective_contact": eff_contact,
                    "sag_error": sag_err or "",
                    "contact_error": contact_err or "",
                }
            )
            if not strict:
                if sag and not eff_sag:
                    trace.append({"event": "dynamics_degraded", "disabled": "sag_compensation", "reason": sag_err or ""})
                if contact and not eff_contact:
                    trace.append({"event": "dynamics_degraded", "disabled": "use_contact_stop", "reason": contact_err or ""})
        if strict:
            return eff_sag, eff_contact, sag_err or contact_err
        return eff_sag, eff_contact, None

    def set_impedance_preset(
        self,
        preset: str | None,
        *,
        enabled: bool = True,
        execute: bool = True,
        required: bool = False,
        sides: Sequence[str] = ("left", "right"),
        valid_for_s: float = 12.0,
        kp_scale: Mapping[str, float] | None = None,
        kd_scale: Mapping[str, float] | None = None,
        target_stiffness_xyz_n_m: Sequence[float] | None = None,
        gripper_kp_scale: float | None = None,
        gripper_kd_scale: float | None = None,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        stationary_backoff_s: Sequence[float] = (0.15, 0.25, 0.35),
        trace: list[dict[str, Any]] | None = None,
    ) -> None:
        """Apply an impedance preset (and optional gain/stiffness overrides) to selected arms."""
        if not execute:
            return
        if not preset or not enabled:
            if required:
                raise RuntimeError("impedance_unavailable")
            return
        settle_delays = tuple(float(d) for d in stationary_backoff_s if is_finite_number(d) and float(d) >= 0.0)
        for side in sides:
            call_kw: dict[str, Any] = {"side": side, "preset": preset, "valid_for_s": float(valid_for_s)}
            if isinstance(kp_scale, Mapping):
                side_kp = {str(k): float(v) for k, v in kp_scale.items() if str(k).startswith(f"{side}_joint")}
                if side_kp:
                    call_kw["kp_scale"] = side_kp
            if isinstance(kd_scale, Mapping):
                side_kd = {str(k): float(v) for k, v in kd_scale.items() if str(k).startswith(f"{side}_joint")}
                if side_kd:
                    call_kw["kd_scale"] = side_kd
            if target_stiffness_xyz_n_m is not None:
                vals = [float(v) for v in target_stiffness_xyz_n_m]
                if len(vals) == 3 and all(math.isfinite(v) and v > 0.0 for v in vals):
                    call_kw["target_stiffness_xyz_n_m"] = vals
            if gripper_kp_scale is not None:
                call_kw["gripper_kp_scale"] = float(gripper_kp_scale)
            if gripper_kd_scale is not None:
                call_kw["gripper_kd_scale"] = float(gripper_kd_scale)
            try:
                settle_attempt = 0
                while True:
                    try:
                        reply = call_with_busy_retry(
                            lambda kw=call_kw: self.context.value("evo_set_impedance", **kw),
                            backoff_s=backoff_s,
                            label=f"set_impedance_{side}",
                            trace=trace,
                        )
                        break
                    except RuntimeError as exc:
                        if not is_stationary_refusal(str(exc)) or settle_attempt >= len(settle_delays):
                            raise
                        delay = settle_delays[settle_attempt]
                        settle_attempt += 1
                        if trace is not None:
                            trace.append(
                                {
                                    "event": "set_impedance_settle_retry",
                                    "side": side,
                                    "attempt": settle_attempt,
                                    "delay_s": round(delay, 4),
                                }
                            )
                        if delay > 0.0:
                            time.sleep(delay)
                if required and (not isinstance(reply, Mapping) or reply.get("ok") is False
                                 or reply.get("side") != side or reply.get("valid_for_s") != valid_for_s):
                    raise RuntimeError(f"impedance_unconfirmed:{side}")
                if trace is not None:
                    ev = {"event": "set_impedance", "side": side, "preset": preset}
                    for opt in ("kp_scale", "kd_scale", "target_stiffness_xyz_n_m"):
                        if opt in call_kw:
                            ev[opt] = call_kw[opt]
                    trace.append(ev)
            except Exception as exc:
                if trace is not None:
                    trace.append({"event": "set_impedance_skipped", "side": side, "preset": preset, "reason": str(exc)})
                if required:
                    raise

    def move_to_observe_pose(
        self,
        observe_cfg: Mapping[str, Any] | None,
        *,
        fixed_sim_joints: set[str] | Sequence[str] = (),
        joint_vel_limits: Mapping[str, float] | None = None,
        max_horizon_s: float = 22.0,
        rate_limit_max_retries: int = 4,
        rate_limit_speed_factor: float = 0.65,
        rate_limit_min_speed_scale: float = 0.15,
        execute: bool = True,
        stage: str = "observe",
        final_only: bool = False,
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        trace: list[dict[str, Any]] | None = None,
    ) -> tuple[bool, bool, str]:
        """Move (or preview) arms to configured overhead wrist-viewing posture(s)."""
        waypoints, speed_scale, settle_s = filter_observe_waypoints(observe_cfg, fixed_sim_joints)
        if not waypoints:
            return False, False, "observe_pose_not_configured"
        vel_limits = joint_vel_limits or {}
        steps = waypoints[-1:] if final_only else waypoints
        eff_scale = effective_speed_scale(speed_scale, vel_limits)
        if execute:
            for idx, targets in enumerate(steps):
                self.move_body_safe(
                    targets,
                    speed_scale=eff_scale,
                    joint_vel_limits=vel_limits,
                    max_horizon_s=max_horizon_s,
                    rate_limit_max_retries=rate_limit_max_retries,
                    rate_limit_speed_factor=rate_limit_speed_factor,
                    rate_limit_min_speed_scale=rate_limit_min_speed_scale,
                    backoff_s=backoff_s,
                    wait_timeout_s=45.0,
                    label=f"{stage}_wp{idx}",
                    trace=trace,
                )
                if trace is not None:
                    trace.append(
                        {"event": "observe_pose_move", "stage": stage, "waypoint": idx, "joint_count": len(targets)}
                    )
            if settle_s > 0.0:
                time.sleep(min(settle_s, 1.0))
            return True, True, ""

        cur_pos = (
            (self.status_safe(backoff_s=backoff_s, label=f"{stage}_status", trace=trace).get("state") or {})
            .get("positions")
        ) or {}
        all_ok = True
        for idx, targets in enumerate(steps):
            chunks = split_body_move_segments(cur_pos, targets, vel_limits, eff_scale, max_horizon_s)
            ok_p, _ = self.preview_safe(
                {"kind": "move_body", "targets": chunks[0], "speed_scale": eff_scale},
                backoff_s=backoff_s,
                label=f"{stage}_wp{idx}",
                trace=trace,
            )
            all_ok &= ok_p
        return True, all_ok, "" if all_ok else "observe_pose_preview_refused"

    def run_sequence(
        self,
        steps: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        preview: bool = False,
        dry_run: bool = False,
        include_trajectory: bool = False,
        observe_at_end: bool = True,
        observe_images: bool = False,
        check_ready: bool = True,
        wait_timeout_s: float = 40.0,
        cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run (or dry-preview) a batched sequence of Evo actions, observes, and short settles.

        Avoids per-action LLM round-trips and redundant ``evo_preview(include_trajectory=True)``
        re-planning before dispatch (Evo runs identical robot-model checks on dispatch).
        """
        action_kinds = frozenset({
            "move_joints",
            "move_eef",
            "gripper",
            "set_grip",
            "normal_slide",
            "move_body",
            "follow_path",
            "move_pair",
            "move_carriage",
            "move_neck",
            "drive",
        })
        previewable_kinds = frozenset({
            "move_joints",
            "move_eef",
            "move_body",
            "follow_path",
            "move_pair",
            "move_carriage",
            "move_neck",
        })
        _validate_timeout(wait_timeout_s)
        raw_steps = [steps] if isinstance(steps, Mapping) else list(steps)
        if not raw_steps:
            raise ValueError("steps must contain at least one action")

        normalized: list[tuple[str, dict[str, Any]]] = []
        for idx, raw in enumerate(raw_steps):
            if not isinstance(raw, Mapping):
                raise ValueError(f"step {idx} must be a mapping")
            kind = str(raw.get("kind") or "").strip().removeprefix("evo_")
            if kind not in action_kinds and kind not in ("observe", "sleep"):
                raise ValueError(f"step {idx} has unsupported kind {raw.get('kind')!r}")
            args = {k: v for k, v in raw.items() if k != "kind"}
            if kind == "sleep":
                sec = args.get("seconds")
                if sec is None or not is_finite_number(sec) or not 0.0 < float(sec) <= 30.0:
                    raise ValueError(f"step {idx} sleep requires finite seconds in (0, 30]")
            normalized.append((kind, args))

        def _compact_obs(obs: Mapping[str, Any], label: str | None = None) -> dict[str, Any]:
            cams = obs.get("cameras") or {}
            paths = {
                k: v.get("path")
                for k, v in cams.items()
                if isinstance(v, Mapping) and v.get("path")
            }
            out: dict[str, Any] = {
                "ok": bool(obs.get("ok")),
                "observation_id": obs.get("observation_id"),
                "cameras": paths,
            }
            if label:
                out["label"] = label
            if obs.get("errors"):
                out["errors"] = obs.get("errors")
            return out

        def _compact_preview(resp: Mapping[str, Any]) -> dict[str, Any]:
            keys = (
                "valid",
                "reason",
                "duration_s",
                "min_duration_s",
                "min_limit_margin_rad",
                "tightest_joint",
                "scene_collision_checked",
            )
            out = {k: resp[k] for k in keys if k in resp}
            if include_trajectory and "plan" in resp:
                out["plan"] = resp["plan"]
            return out

        if dry_run:
            results: list[dict[str, Any]] = []
            all_ok = True
            motion_count = sum(1 for kind, _ in normalized if kind in previewable_kinds)
            for idx, (kind, args) in enumerate(normalized):
                if kind not in previewable_kinds:
                    results.append({"step": idx, "kind": kind, "skipped": True})
                    continue
                action_payload = {"kind": kind, **{k: v for k, v in args.items() if k != "wait_timeout_s"}}
                kw: dict[str, Any] = {"action": action_payload}
                if include_trajectory:
                    kw["include_trajectory"] = True
                resp = self.context.value("evo_preview", **kw)
                entry = {"step": idx, "kind": kind, **_compact_preview(resp)}
                if motion_count > 1 and idx > 0:
                    entry["previewed_from_current_state"] = True
                results.append(entry)
                if resp.get("valid") is not True:
                    all_ok = False
                    break
            return {"ok": all_ok, "dry_run": True, "results": results}

        if check_ready:
            status = self.context.value("evo_status")
            issue = check_station_ready(status)
            if issue:
                return {"ok": False, "completed": 0, "error": f"station_not_ready:{issue}", "results": []}

        results = []
        last_obs: dict[str, Any] | None = None
        for idx, (kind, args) in enumerate(normalized):
            if cancelled is not None and cancelled():
                return {
                    "ok": False,
                    "completed": idx,
                    "failed_step": idx,
                    "failed_kind": kind,
                    "error": "cancelled",
                    "results": results,
                    **({"observation": last_obs} if last_obs is not None else {}),
                }
            if kind == "observe":
                obs = self.context.value("evo_observe", include_images=bool(args.get("include_images", observe_images)))
                last_obs = _compact_obs(obs, label=args.get("label"))
                results.append({"step": idx, "kind": "observe", **last_obs})
                if not obs.get("ok"):
                    return {
                        "ok": False,
                        "completed": idx,
                        "failed_step": idx,
                        "failed_kind": "observe",
                        "error": str(obs.get("errors") or "observe_failed"),
                        "results": results,
                        "observation": last_obs,
                    }
                continue
            if kind == "sleep":
                sec = float(args["seconds"])
                end_t = time.monotonic() + sec
                while time.monotonic() < end_t:
                    if cancelled is not None and cancelled():
                        break
                    time.sleep(min(0.1, max(0.0, end_t - time.monotonic())))
                results.append({"step": idx, "kind": "sleep", "seconds": sec})
                continue

            step_timeout = float(args.get("wait_timeout_s", wait_timeout_s))
            step_args = {k: v for k, v in args.items() if k != "wait_timeout_s"}
            step_preview = bool(preview and kind in previewable_kinds)
            try:
                res = self.execute(
                    f"evo_{kind}",
                    wait_timeout_s=step_timeout,
                    cancelled=cancelled,
                    preview=step_preview,
                    **step_args,
                )
            except (EvoActionFailed, TimeoutError, RuntimeError, ValueError) as exc:
                failure: dict[str, Any] = {
                    "ok": False,
                    "completed": idx,
                    "failed_step": idx,
                    "failed_kind": kind,
                    "error": str(exc),
                    "results": results,
                }
                if isinstance(exc, EvoActionFailed):
                    failure["failure_result"] = {
                        k: exc.result.get(k)
                        for k in ("action_id", "state", "reason", "physical_stop_verified", "stop_error")
                        if k in exc.result
                    }
                if observe_at_end:
                    try:
                        obs = self.context.value("evo_observe", include_images=observe_images)
                        failure["observation"] = _compact_obs(obs, label="post_failure")
                    except Exception:
                        pass
                return failure

            results.append(
                {
                    "step": idx,
                    "kind": kind,
                    "action_id": res.get("action_id"),
                    "state": res.get("state"),
                    "reason": res.get("reason"),
                    "physical_stop_verified": res.get("physical_stop_verified"),
                }
            )

        if observe_at_end and normalized[-1][0] != "observe":
            obs = self.context.value("evo_observe", include_images=observe_images)
            last_obs = _compact_obs(obs, label="final")
        return {
            "ok": True,
            "completed": len(results),
            "results": results,
            **({"observation": last_obs} if last_obs is not None else {}),
        }

    def probe_surface(
        self,
        side: str,
        *,
        max_descent_m: float = 0.06,
        normal_base: Sequence[float] = (0.0, 0.0, -1.0),
        max_normal_n: float = 4.0,
        min_z_score: float = 3.5,
        debounce_ticks: int = 3,
        speed_scale: float = 0.2,
        backoff_m: float = 0.002,
        min_travel_m: float = 0.001,
        contact_in_palm_m: Sequence[float] | None = None,
        impedance_preset: str = "compliant_surface",
        impedance_valid_for_s: float = 15.0,
        wait_timeout_s: float = 30.0,
        preview: bool = False,
        trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Slow guarded touchdown along ``normal_base`` using 50 Hz calibrated ``contact_stop``.

        Supply the actual touching fingertip in palm coordinates for this jaw opening.
        Only a contact trigger with synchronous FK and forward travel >= ``min_travel_m``
        along ``normal_base`` yields a confirmed surface measurement; free-space triggers
        preserve the protective stop without returning a surface height or backing off.
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if not is_finite_number(max_descent_m) or not 0.005 <= float(max_descent_m) <= 0.15:
            raise ValueError("max_descent_m must be in [0.005, 0.15]")
        if not is_finite_number(speed_scale) or not 0.0 < float(speed_scale) <= 0.35:
            raise ValueError("speed_scale for probe_surface must be in (0, 0.35]")
        if not is_finite_number(backoff_m) or not 0.0 <= float(backoff_m) <= 0.05:
            raise ValueError("backoff_m must be in [0, 0.05]")
        if not is_finite_number(min_travel_m) or not 0.0 <= float(min_travel_m) < float(max_descent_m):
            raise ValueError("min_travel_m must be in [0, max_descent_m)")
        if not _vector(normal_base, 3):
            raise ValueError("normal_base must be a finite 3-vector")
        n_vec = np.asarray(normal_base, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm <= 1e-9:
            raise ValueError("normal_base must be nonzero")
        unit_n = n_vec / n_norm
        if not _vector(contact_in_palm_m, 3) or not any(contact_in_palm_m or ()):
            raise ValueError("contact_in_palm_m must identify a nonzero fingertip offset")
        offset_vec = np.asarray(contact_in_palm_m, dtype=np.float64)

        contact_stop: dict[str, Any] = {
            "side": side,
            "normal_base": [round(float(v), 6) for v in unit_n],
            "max_normal_n": float(max_normal_n),
            "min_z_score": float(min_z_score),
            "debounce_ticks": debounce_ticks,
        }
        _validate_contact_stop(contact_stop)

        link = f"{side}_palm"
        fk0 = self.fk_safe([link], trace=trace)
        start_pose = dict(fk0["poses"][link])
        start_pos = np.asarray(start_pose["position"], dtype=np.float64)
        start_quat = [float(v) for v in start_pose["quaternion_xyzw"]]
        target_pos = start_pos + float(max_descent_m) * unit_n
        pose_spec: dict[str, Any] = {
            "position": [round(float(v), 6) for v in target_pos],
            "quaternion_xyzw": start_quat,
        }
        pose_spec["contact_in_palm_m"] = offset_vec.tolist()
        descent_wp = [{side: pose_spec}]
        action_spec = {
            "kind": "follow_path",
            "frame": "base_link",
            "waypoints": descent_wp,
            "speed_scale": float(speed_scale),
            "contact_stop": contact_stop,
        }
        if preview:
            ok, reason = self.preview_safe(action_spec, label=f"probe_surface_{side}", trace=trace)
            return {
                "ok": ok,
                "preview_only": True,
                "why": reason,
                "side": side,
                "start_pose_base": start_pose,
                "target_pose_base": pose_spec,
                "contact_stop": contact_stop,
            }

        self.set_impedance_preset(
            impedance_preset,
            sides=(side,),
            valid_for_s=float(impedance_valid_for_s),
            required=True,
            trace=trace,
        )
        receipt = self.follow_path(
            "base_link",
            descent_wp,
            speed_scale=float(speed_scale),
            contact_stop=contact_stop,
            wait_timeout_s=float(wait_timeout_s),
        )
        sample = receipt.get("contact_stop")
        if receipt.get("reason") == "completed" and sample is None:
            return {
                "ok": False, "contact_detected": False, "confirmed_surface": False,
                "side": side, "reason": "completed",
                "surface_z_m": None, "surface_point_base": None, "contact_pose_base": None,
                "palm_z_m": None, "travel_m": None, "palm_travel_m": None,
                "normal_force_n": None, "uncertainty_n": None, "z_score": None,
                "backed_off_m": 0.0, "action_id": receipt.get("action_id"), "contact_stop": None,
            }
        if (receipt.get("reason") != "contact_detected" or not isinstance(sample, Mapping)
                or sample.get("side") != side
                or not (sample.get("force_source") == "dynamics_overlay"
                        or (sample.get("force_source") in (None, "micro_dynamics")
                            and sample.get("ridge_adapted") is True))
                or not is_finite_number(sample.get("normal_force_n")) or sample["normal_force_n"] < max_normal_n
                or not is_finite_number(sample.get("z_score")) or sample["z_score"] < min_z_score
                or type(sample.get("consecutive_hits")) is not int or sample["consecutive_hits"] < debounce_ticks
                or not is_finite_number(sample.get("uncertainty_n")) or sample["uncertainty_n"] < 0):
            raise RuntimeError("unverified contact sample")
        contact_pose = sample.get("contact_pose_base")
        if (not isinstance(contact_pose, Mapping) or not _vector(contact_pose.get("position"), 3)
                or not _vector(contact_pose.get("quaternion_xyzw"), 4)
                or not math.isclose(float(np.linalg.norm(contact_pose["quaternion_xyzw"])), 1.0, abs_tol=1e-5)):
            raise RuntimeError("trigger-time contact FK unavailable")
        palm_pos = np.asarray(contact_pose["position"], dtype=np.float64)
        palm_quat = [float(v) for v in contact_pose["quaternion_xyzw"]]
        start_surface_pt = start_pos + quat_to_rotation_matrix(start_quat) @ offset_vec
        surface_pt = palm_pos + quat_to_rotation_matrix(palm_quat) @ offset_vec
        travel_m = float((surface_pt - start_surface_pt) @ unit_n)
        palm_travel_m = float((palm_pos - start_pos) @ unit_n)
        if travel_m < float(min_travel_m) or palm_travel_m < float(min_travel_m):
            return {
                "ok": False,
                "contact_detected": True,
                "confirmed_surface": False,
                "side": side,
                "reason": "unconfirmed_free_space_trigger",
                "surface_z_m": None,
                "surface_point_base": None,
                "palm_z_m": float(palm_pos[2]),
                "contact_pose_base": contact_pose,
                "travel_m": travel_m,
                "palm_travel_m": palm_travel_m,
                "normal_force_n": sample.get("normal_force_n"),
                "uncertainty_n": sample.get("uncertainty_n"),
                "z_score": sample.get("z_score"),
                "backed_off_m": 0.0,
                "action_id": receipt.get("action_id"),
                "contact_stop": dict(sample),
            }
        backed_off = 0.0
        if float(backoff_m) > 0.0:
            settled = self.fk_safe([link], trace=trace)["poses"][link]
            settled_pos = np.asarray(settled["position"], dtype=np.float64)
            backoff_pos = settled_pos - float(backoff_m) * unit_n
            backoff_spec: dict[str, Any] = {
                "position": [round(float(v), 6) for v in backoff_pos],
                "quaternion_xyzw": settled["quaternion_xyzw"],
                "contact_in_palm_m": offset_vec.tolist(),
            }
            self.set_impedance_preset(impedance_preset, sides=(side,), valid_for_s=float(impedance_valid_for_s),
                                      required=True, trace=trace)
            self.follow_path(
                "base_link",
                [{side: backoff_spec}],
                speed_scale=min(float(speed_scale), 0.25),
                wait_timeout_s=float(wait_timeout_s),
            )
            final = self.fk_safe([link], trace=trace)["poses"][link]
            backed_off = float((settled_pos - np.asarray(final["position"])) @ unit_n)

        return {
            "ok": True,
            "contact_detected": True,
            "confirmed_surface": True,
            "side": side,
            "reason": receipt.get("reason"),
            "surface_z_m": float(surface_pt[2]),
            "surface_point_base": [float(v) for v in surface_pt],
            "palm_z_m": float(palm_pos[2]),
            "contact_pose_base": contact_pose,
            "travel_m": travel_m,
            "palm_travel_m": palm_travel_m,
            "normal_force_n": sample.get("normal_force_n") if sample else None,
            "uncertainty_n": sample.get("uncertainty_n") if sample else None,
            "z_score": sample.get("z_score") if sample else None,
            "backed_off_m": backed_off,
            "action_id": receipt.get("action_id"),
            "contact_stop": dict(sample) if sample else None,
        }

    def close(self):
        if self._owns_context:
            self.context.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class EvoActionFailed(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(
            f"Evo action did not succeed: {result.get('reason', result.get('state'))}"
        )


def build_cli_parser(prog: str = "python -m api.evo") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run or dry-preview a batched sequence of Evo actions over RAX_MCP_SOCKET.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser(
        "run",
        help="Execute (or --dry-run preview) a single action dict or list of steps from JSON file, inline JSON, or stdin ('-').",
    )
    run_p.add_argument("spec", help="Path to JSON file, inline JSON object/array, or '-' for stdin")
    run_p.add_argument("--dry-run", action="store_true", help="Run lightweight evo_preview without dispatching motion")
    run_p.add_argument("--preview", action="store_true", help="Also run explicit evo_preview before each motion step")
    run_p.add_argument("--include-trajectory", action="store_true", help="Include full plan trajectory in --dry-run output")
    run_p.add_argument("--no-observe", action="store_true", help="Skip the final evo_observe capture")
    run_p.add_argument("--timeout", type=float, default=40.0, help="Per-step action wait timeout in seconds")
    return parser


def _load_step_spec(spec: str) -> Any:
    raw = spec.strip()
    if raw == "-":
        text = sys.stdin.read()
    elif raw.startswith("{") or raw.startswith("["):
        text = raw
    else:
        text = Path(raw).read_text(encoding="utf-8")
    return json.loads(text)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_cli_parser().parse_args(argv)
    if args.command == "run":
        steps = _load_step_spec(args.spec)
        with Context() as ctx:
            result = Evo(ctx).run_sequence(
                steps,
                preview=args.preview,
                dry_run=args.dry_run,
                include_trajectory=args.include_trajectory,
                observe_at_end=not args.no_observe,
                wait_timeout_s=args.timeout,
            )
        print(json.dumps(result, allow_nan=False))
        return 0 if result.get("ok") else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
