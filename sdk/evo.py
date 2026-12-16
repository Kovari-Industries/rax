"""Evo action helpers and arm kinematics. All calls use the same MCP tools as interactive control."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import json
import math
import time
from typing import Any

import numpy as np

from .geometry import is_finite_number
from .runtime import Context

DEFAULT_BUSY_BACKOFF_S: tuple[float, ...] = (0.05, 0.08, 0.12, 0.15)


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


def compensated_arm_targets(
    current: Mapping[str, float],
    nominal: Mapping[str, float],
    reference: Mapping[str, Any],
) -> dict[str, float]:
    """Apply a bounded, approach-specific correction to a calibrated free-space move.

    The reference is a prior verified stop at the same approach and target.
    Use only the residual on the load-bearing impedance joints. Never add
    increments to previous commands or extrapolate to another arm posture.
    """
    arms = {f"{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)}
    if set(nominal) != arms or reference.get("physical_stop_verified") is not True:
        raise ValueError("Expected a verified two-arm tracking reference")
    tolerance = float(reference["match_tolerance_rad"])
    bound = float(reference["max_correction_rad"])
    if not 0 < tolerance <= 0.1 or not 0 < bound <= 0.05:
        raise ValueError("Invalid tracking limits")
    command = dict(nominal)
    for name, target in nominal.items():
        start = current.get(name)
        source = reference["start"].get(name)
        goal = reference["requested"].get(name)
        actual = reference["settled"].get(name)
        sent = reference.get("commanded", reference["requested"]).get(name)
        if start is None or not all(is_finite_number(v) for v in (start, source, goal, actual, target, sent)):
            raise ValueError(f"Missing tracking data for {name}")
        if abs(float(start) - source) > tolerance or abs(target - goal) > tolerance:
            raise ValueError(f"Uncalibrated approach for {name}")
        if max(abs(goal - actual), abs(sent - actual)) > tolerance or abs(goal - sent) > bound + 1e-9:
            raise ValueError(f"Unreliable tracking reference for {name}")
        if name.endswith(("joint3", "joint4")):
            # Measure lag against the actual setpoint, even if the reference
            # move was already compensated. A stationary hold has no approach.
            if abs(target - start) < 1e-6:
                continue
            error = float(sent - actual)
            if (target - float(start)) * (goal - source) < 0 and abs(target - float(start)) > tolerance:
                raise ValueError(f"Reversed approach for {name}")
            command[name] += max(-bound, min(bound, error))
    return command


def filter_observe_waypoints(
    observe_cfg: Mapping[str, Any] | None,
    fixed_sim_joints: set[str] | Sequence[str] = (),
) -> tuple[list[dict[str, float]], float, float]:
    """Read configured table-viewing joint waypoints, omitting any fixed/simulated joints."""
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
    joint_vel_limits: Mapping[str, float],
    *,
    min_effective_arm_velocity_rad_s: float = 0.12,
) -> float:
    """Avoid over-throttling moves on stations already capped in supervised mode."""
    scale = float(np.clip(requested_scale, 0.05, 1.0))
    arm_vels = [
        v for k, v in joint_vel_limits.items()
        if k.startswith(("left_joint", "right_joint")) and v > 0.0
    ]
    if not arm_vels:
        return scale
    min_arm_vel = min(arm_vels)
    if min_effective_arm_velocity_rad_s > 0.0:
        scale = max(scale, min(1.0, float(min_effective_arm_velocity_rad_s) / min_arm_vel))
    return float(np.clip(scale, 0.05, 1.0))


def scale_pair_waypoints(
    waypoints: Sequence[Mapping[str, Any]],
    joint_vel_limits: Mapping[str, float],
    *,
    min_effective_arm_velocity_rad_s: float = 0.12,
) -> list[dict[str, Any]]:
    """Adjust waypoint ``speed_scale`` entries for live station velocity limits."""
    scaled: list[dict[str, Any]] = []
    for wp in waypoints:
        item = dict(wp)
        if "speed_scale" in item and item["speed_scale"] is not None:
            item["speed_scale"] = round(
                effective_speed_scale(
                    float(item["speed_scale"]),
                    joint_vel_limits,
                    min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
                ),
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
            item["speed_scale"] = round(max(min_scale, cur_s * factor), 3)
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
            max_dur = max(max_dur, abs(float(goal) - float(cur)) / (vel * max(speed_scale, 0.05)))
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
    return "preparation horizon" in reason.lower()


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


def is_joint_bound_refusal(reason: str) -> bool:
    low = reason.lower().replace("-", " ")
    return "joint_bound" in low or "joint bound" in low


def is_approach_geometry_refusal(reason: str) -> bool:
    return is_ik_refusal(reason) or is_self_collision_refusal(reason) or is_joint_bound_refusal(reason)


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


def apply_wrist_model_map(positions: dict[str, float], model_map: dict | None) -> dict[str, float]:
    """Convert encoder coordinates to model coordinates without changing the input."""
    result = dict(positions)
    for joint, rule in (model_map or {}).items():
        if joint not in result:
            continue
        scale, offset = float(rule.get("scale", 1)), float(rule.get("offset", 0))
        if not np.isfinite([scale, offset, result[joint]]).all() or scale == 0:
            raise ValueError(f"Invalid model map for {joint}")
        result[joint] = scale * result[joint] + offset
    return result


def finite_difference_jacobian(
    fk_fn,
    positions: dict[str, float],
    side: str,
    link: str | None = None,
    eps: float = 1e-4,
    *,
    wrist_model_map: dict | None = None,
) -> np.ndarray:
    """Differentiate FK about measured joints. Twists use linear then angular base-frame axes."""
    from scipy.spatial.transform import Rotation

    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Expected a positive FK increment")
    target_link = link or f"{side}_palm"

    def pose(joint: str, increment: float):
        q = {**positions, joint: positions[joint] + increment}
        p = fk_fn(apply_wrist_model_map(q, wrist_model_map))[target_link]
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
        raise ValueError(f"contact_stop requires {', '.join(sorted(fields))}")
    if stop["side"] not in ("left", "right"):
        raise ValueError("contact_stop side must be left or right")
    if not _vector(stop["normal_base"], 3) or not any(stop["normal_base"]):
        raise ValueError("contact_stop normal_base must be a finite nonzero 3-vector")
    for field, lo, hi in (("max_normal_n", 0.5, 25), ("min_z_score", 1, 20)):
        if not is_finite_number(stop[field]) or not lo <= stop[field] <= hi:
            raise ValueError(f"contact_stop {field} must be in [{lo}, {hi}]")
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


class Evo:
    def __init__(self, context=None):
        self.context = context or Context()
        self._owns_context = context is None

    def wait(self, action, timeout_s=40, cancelled=None, *, poll_s=0.2):
        _validate_timeout(timeout_s)
        _validate_timeout(poll_s)
        action_id = action["action_id"]
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if cancelled is not None and cancelled():
                result = self._stop_and_wait(action_id)
                raise EvoActionFailed({**result, "state": "cancelled", "reason": "caller cancelled"})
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

    def solve_pair_ik(
        self,
        waypoint: Mapping[str, Any],
        *,
        fixed_sim_joints: set[str] | Sequence[str] = (),
        frame: str = "base_link",
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        label: str = "pair_ik",
        trace: list[dict[str, Any]] | None = None,
    ) -> tuple[dict[str, float] | None, str, dict[str, Any]]:
        """Solve dual-arm joint targets for one ``evo_move_pair`` waypoint via read-only ``evo_ik``."""
        fixed = set(fixed_sim_joints)
        mid = np.asarray(waypoint["midpoint"], dtype=np.float64).reshape(3)
        sep = np.asarray(waypoint["separation"], dtype=np.float64).reshape(3)
        left_pose = {
            "position": [round(float(v), 5) for v in (mid + 0.5 * sep)],
            "quaternion_xyzw": [float(v) for v in waypoint["left_quaternion_xyzw"]],
        }
        right_pose = {
            "position": [round(float(v), 5) for v in (mid - 0.5 * sep)],
            "quaternion_xyzw": [float(v) for v in waypoint["right_quaternion_xyzw"]],
        }
        try:
            resp = call_with_busy_retry(
                lambda: self.context.value("evo_ik", frame=frame, left=left_pose, right=right_pose),
                backoff_s=backoff_s,
                label=label,
                trace=trace,
            )
        except RuntimeError as exc:
            return None, str(exc), {}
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
        }
        return arm_targets, "", meta

    def move_body_safe(
        self,
        targets: Mapping[str, float],
        *,
        speed_scale: float = 1.0,
        joint_vel_limits: Mapping[str, float] | None = None,
        max_horizon_s: float = 22.0,
        min_effective_arm_velocity_rad_s: float = 0.12,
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
        eff_scale = (
            effective_speed_scale(
                speed_scale,
                vel_limits,
                min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
            )
            if _depth == 0
            else float(np.clip(speed_scale, 0.05, 1.0))
        )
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
                    slower_scale = round(max(min_scale, eff_scale * factor), 3)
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
                            min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
        min_effective_arm_velocity_rad_s: float = 0.12,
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
            scale_pair_waypoints(
                waypoints,
                vel_limits,
                min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
            )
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
                    min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
                        estimate = call_with_busy_retry(
                            lambda s=side: self.context.value("evo_dynamics", side=s),
                            backoff_s=backoff_s,
                            label=f"evo_dynamics_{side}",
                            trace=trace,
                        ).get("micro_dynamics")
                    except RuntimeError as exc:
                        err = f"micro_dynamics_query_failed:{side}:{exc}"
                        if sag and sag_err is None:
                            sag_err = err
                        if monitor:
                            side_contact_err = err
                        break
                    if not isinstance(estimate, Mapping) or "error" in estimate:
                        err = f"micro_dynamics_unavailable:{side}"
                        if sag and sag_err is None:
                            sag_err = err
                        if monitor:
                            side_contact_err = err
                        break
                    if sag and sag_err is None:
                        pred = estimate.get("sag_q50_rad")
                        if not isinstance(pred, list) or len(pred) != 7 or not all(
                            isinstance(v, (float, int)) and math.isfinite(float(v)) for v in pred
                        ):
                            sag_err = f"sag_prediction_unavailable:{side}"
                    side_contact_err = None
                    if monitor:
                        for key in ("normal_force_n", "normal_force_z"):
                            value = estimate.get(key)
                            if not is_finite_number(value):
                                side_contact_err = f"contact_estimate_unavailable:{side}"
                                break
                        if require_calibrated_contact and estimate.get("ridge_calibrated") is not True:
                            side_contact_err = f"force_calibration_unavailable:{side}"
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
        backoff_s: Sequence[float] = DEFAULT_BUSY_BACKOFF_S,
        trace: list[dict[str, Any]] | None = None,
    ) -> None:
        """Apply a preset to selected arms and optionally require per-arm acknowledgement."""
        if not execute:
            return
        if not preset or not enabled:
            if required:
                raise RuntimeError("impedance_unavailable")
            return
        for side in sides:
            try:
                reply = call_with_busy_retry(
                    lambda s=side: self.context.value(
                        "evo_set_impedance", side=s, preset=preset, valid_for_s=float(valid_for_s)
                    ),
                    backoff_s=backoff_s,
                    label=f"set_impedance_{side}",
                    trace=trace,
                )
                if required and (not isinstance(reply, Mapping) or reply.get("ok") is False
                                 or reply.get("side") != side or reply.get("valid_for_s") != valid_for_s):
                    raise RuntimeError(f"impedance_unconfirmed:{side}")
                if trace is not None:
                    trace.append({"event": "set_impedance", "side": side, "preset": preset})
            except Exception as exc:
                if trace is not None:
                    trace.append({"event": "set_impedance_skipped", "side": side, "preset": preset, "reason": str(exc)})
                if required:
                    raise

    def move_calibrated_arms(
        self, nominal: Mapping[str, float], reference: Mapping[str, Any], *,
        speed_scale: float, settle_s: float,
    ) -> dict[str, Any]:
        """Preview one corrected free-space move and measure its settled nominal FK error."""
        if not 0 < settle_s <= 1 or speed_scale != reference["speed_scale"]:
            raise ValueError("Uncalibrated timing")

        def positions() -> dict[str, float]:
            status = self.status_safe()
            error = check_station_ready(status)
            if error or status.get("retained_grips") or not status.get("recording"):
                raise RuntimeError(error or "Expected recording and unloaded arms")
            return status["state"]["positions"]

        current = positions()
        command = compensated_arm_targets(current, nominal, reference)
        links = ["left_palm", "right_palm"]
        desired = self.fk_safe(links, joints={**current, **nominal})["poses"]
        receipt = self.move_body(command, speed_scale=speed_scale, preview=True)
        time.sleep(settle_s)
        settled = positions()
        actual = self.fk_safe(links, joints=settled)["poses"]
        errors = {link: math.dist(desired[link]["position"], actual[link]["position"]) for link in links}
        if not all(math.isfinite(error) for error in errors.values()):
            raise RuntimeError("Invalid settled FK")
        return dict(action_id=receipt["action_id"], physical_stop_verified=receipt["physical_stop_verified"],
                    requested=dict(nominal), commanded=command, settled=settled, desired=desired,
                    actual=actual, palm_error_m=errors,
                    peak_endpoint_error_rad=max(abs(settled[k] - v) for k, v in nominal.items()))

    def move_to_observe_pose(
        self,
        observe_cfg: Mapping[str, Any] | None,
        *,
        fixed_sim_joints: set[str] | Sequence[str] = (),
        joint_vel_limits: Mapping[str, float] | None = None,
        max_horizon_s: float = 22.0,
        min_effective_arm_velocity_rad_s: float = 0.12,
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
        eff_scale = effective_speed_scale(
            speed_scale, vel_limits, min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s
        )
        tracking = (observe_cfg or {}).get("tracking_references")
        if tracking is not None:
            if len(tracking) != len(waypoints):
                raise ValueError("Each observe waypoint needs a tracking reference")
            refs = tracking[-1:] if final_only else tracking
            limit = float((observe_cfg or {})["max_palm_error_m"])
            if not 0 < limit <= 0.01:
                raise ValueError("Invalid observe tracking threshold")
            if not execute:
                status = self.status_safe(backoff_s=backoff_s, trace=trace)
                target = compensated_arm_targets(status["state"]["positions"], steps[0], refs[0])
                ok, reason = self.preview_safe({"kind": "move_body", "targets": target, "speed_scale": eff_scale})
                return True, ok, reason
            for idx, (target, ref) in enumerate(zip(steps, refs)):
                row = self.move_calibrated_arms(target, ref, speed_scale=eff_scale, settle_s=settle_s)
                if trace is not None:
                    trace.append({"event": "observe_tracking", "stage": stage, "waypoint": idx, **row})
                if max(row["palm_error_m"].values()) > limit:
                    raise RuntimeError("observe_palm_tracking_out_of_tolerance")
            return True, True, ""
        if execute:
            for idx, targets in enumerate(steps):
                self.move_body_safe(
                    targets,
                    speed_scale=eff_scale,
                    joint_vel_limits=vel_limits,
                    max_horizon_s=max_horizon_s,
                    min_effective_arm_velocity_rad_s=min_effective_arm_velocity_rad_s,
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
