"""Evo action helpers and arm kinematics. All calls use the same MCP tools as interactive control."""
from __future__ import annotations

import math
import time

import numpy as np

from .geometry import is_finite_number
from .runtime import Context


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
