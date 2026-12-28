"""Thin Evo v3 MCP action client. All calls use the same MCP tools as interactive control."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from .geometry import is_finite_number, quat_to_rotation_matrix
from .runtime import Context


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


def is_ik_refusal(reason: str) -> bool:
    msg = (reason or "").lower()
    if "branch discontinuity" in msg:
        return False
    return any(tok in msg for tok in ("ik", "unreachable", "out of reach", "singular", "workspace"))


def is_approach_geometry_refusal(reason: str) -> bool:
    msg = (reason or "").lower()
    return is_ik_refusal(reason) or any(
        tok in msg for tok in ("branch discontinuity", "collision", "joint_bounds", "joint limit", "soft limit")
    )


def _validate_timeout(timeout_s: Any) -> None:
    if not is_finite_number(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")


def _timing(duration_s: float | None = None, speed_scale: float | None = None) -> dict[str, Any]:
    if duration_s is not None and speed_scale is not None:
        raise ValueError("Specify duration_s or speed_scale, not both")
    if duration_s is not None:
        if not is_finite_number(duration_s) or not 0 < duration_s <= 20:
            raise ValueError("duration_s must be in (0, 20]")
        return {"duration_s": float(duration_s)}
    if speed_scale is not None:
        if not is_finite_number(speed_scale) or not 0 < speed_scale <= 1:
            raise ValueError("speed_scale must be in (0, 1]")
        return {"speed_scale": float(speed_scale)}
    return {}


def arm_joints(side: str) -> tuple[str, ...]:
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    return tuple(f"{side}_joint{i}" for i in range(1, 8))


def _vector(value: Any, length: int) -> bool:
    return isinstance(value, (list, tuple, np.ndarray)) and len(value) == length and all(map(is_finite_number, value))


def _validate_contact_stop(stop: Any) -> None:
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


def _validate_force_source(source: Any) -> None:
    if not isinstance(source, dict) or source.get("kind") not in ("linear_calibration", "micro_dynamics"):
        raise ValueError("force_source requires kind linear_calibration or micro_dynamics")
    if source["kind"] == "linear_calibration":
        if len(source) != 1:
            raise ValueError("linear_calibration force_source accepts only kind")
        return
    if source.keys() - {"kind", "min_z_score", "max_uncertainty_n"}:
        raise ValueError("unexpected micro_dynamics force_source fields")
    if "min_z_score" in source and (not is_finite_number(source["min_z_score"]) or not 1 <= source["min_z_score"] <= 20):
        raise ValueError("force_source min_z_score must be in [1, 20]")
    if "max_uncertainty_n" in source and (
        not is_finite_number(source["max_uncertainty_n"]) or not 0.1 <= source["max_uncertainty_n"] <= 25
    ):
        raise ValueError("force_source max_uncertainty_n must be in [0.1, 25]")


def _add_sag(params: dict[str, Any], enabled: bool) -> None:
    if type(enabled) is not bool:
        raise ValueError("sag_compensation must be a boolean")
    if enabled:
        params["sag_compensation"] = True


ACTION_TOOLS = frozenset(
    {
        "evo_move_joints",
        "evo_move_eef",
        "evo_gripper",
        "evo_set_grip",
        "evo_normal_slide",
        "evo_probe_surface",
        "evo_move_body",
        "evo_follow_path",
        "evo_move_pair",
        "evo_move_carriage",
        "evo_move_neck",
        "evo_drive",
    }
)


class Evo:
    """Thin RAX MCP client for Evo v3 motion, probing, and safe parking."""

    def __init__(self, context: Any = None):
        self.context = context or Context()
        self._owns_context = context is None
        self._verified_gripper_profiles: set[str] = set()
        raw_wait_flag = getattr(self.context, "supports_wait_action", None)
        if isinstance(raw_wait_flag, bool):
            self._use_wait_action = raw_wait_flag
        else:
            self._use_wait_action = isinstance(Context, type) and isinstance(self.context, Context)

    def wait(self, action: Mapping[str, Any], timeout_s: float = 40, cancelled: Callable[[], bool] | None = None, *, poll_s: float = 0.2) -> dict[str, Any]:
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
            f"Evo action {action_id} timed out; physical_stop_verified={result.get('physical_stop_verified', False)}"
        )

    def _stop_and_wait(self, action_id: str) -> dict[str, Any]:
        terminal = ("succeeded", "cancelled", "failed")
        result = self.context.value("evo_action_status", action_id=action_id)
        if result.get("state") in terminal:
            if result.get("physical_stop_verified") is not True:
                raise EvoActionFailed(result)
            return result
        try:
            self.context.value("evo_cancel", action_id=action_id)
        except RuntimeError:
            result = self.context.value("evo_action_status", action_id=action_id)
            if result.get("state") in terminal and result.get("physical_stop_verified") is True:
                return result
            raise
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            result = self.context.value("evo_action_status", action_id=action_id)
            if result.get("state") in terminal:
                if result.get("physical_stop_verified") is not True:
                    raise EvoActionFailed(result)
                return result
            time.sleep(0.05)
        raise EvoActionFailed({"state": "failed", "reason": "stop verification timeout", "physical_stop_verified": False})

    def move(self, tool: str, **arguments: Any) -> dict[str, Any]:
        return self.wait(self.context.value(tool, **arguments))

    def initialize_hold(self, timeout_s: float = 5, *, allow_clear_retained_grips: bool = False) -> dict[str, Any]:
        """Hold the current encoder pose and return the measured stop from Evo."""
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

    def execute(
        self,
        tool: str,
        *,
        wait_timeout_s: float = 40,
        cancelled: Callable[[], bool] | None = None,
        preview: bool = False,
        **arguments: Any,
    ) -> dict[str, Any]:
        """Execute an Evo action tool and wait for a verified physical stop."""
        _validate_timeout(wait_timeout_s)
        if tool not in ACTION_TOOLS:
            raise ValueError("not an Evo action tool")
        if cancelled is not None and cancelled():
            raise EvoActionFailed({"state": "cancelled", "reason": "cancelled before motion"})
        if preview:
            check = self.context.value("evo_preview", action={"kind": tool.removeprefix("evo_"), **arguments})
            if check.get("valid") is not True:
                raise ValueError("Evo preview did not validate the path")
            if cancelled is not None and cancelled():
                raise EvoActionFailed({"state": "cancelled", "reason": "cancelled after preview"})
        result = self.wait(self.context.value(tool, **arguments), wait_timeout_s, cancelled)
        if result.get("state") != "succeeded" or result.get("physical_stop_verified") is not True:
            raise EvoActionFailed(result)
        return result

    def move_body(
        self, targets: Mapping[str, float], *, duration_s: float | None = None, speed_scale: float | None = None,
        preview: bool = False, wait_timeout_s: float = 40, cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if (
            not isinstance(targets, dict)
            or not 1 <= len(targets) <= 64
            or any(not isinstance(k, str) or not is_finite_number(v) for k, v in targets.items())
        ):
            raise ValueError("targets must contain 1 to 64 named finite joint values")
        return self.execute(
            "evo_move_body", targets=targets, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_carriage(
        self, position_m: float, *, duration_s: float | None = None, speed_scale: float | None = None,
        preview: bool = False, wait_timeout_s: float = 40, cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        return self.execute(
            "evo_move_carriage", position_m=position_m, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_neck(
        self, yaw_rad: float, pitch_rad: float, *, duration_s: float | None = None, speed_scale: float | None = None,
        preview: bool = False, wait_timeout_s: float = 40, cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        return self.execute(
            "evo_move_neck", yaw_rad=yaw_rad, pitch_rad=pitch_rad, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def move_joints(
        self, targets: Mapping[str, float], *, duration_s: float | None = None, speed_scale: float | None = None,
        preview: bool = False, wait_timeout_s: float = 40, cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        return self.execute(
            "evo_move_joints", targets=targets, **_timing(duration_s, speed_scale),
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def follow_path(
        self, frame: str, waypoints: Sequence[Mapping[str, Any]], *,
        sag_compensation: bool = False, contact_stop: dict[str, Any] | None = None, **kw: Any,
    ) -> dict[str, Any]:
        _add_sag(kw, sag_compensation)
        if contact_stop is not None:
            _validate_contact_stop(contact_stop)
            kw["contact_stop"] = contact_stop
        return self.execute("evo_follow_path", frame=frame, waypoints=waypoints, **kw)

    def move_eef(
        self,
        frame: str,
        left: Mapping[str, Any] | None = None,
        right: Mapping[str, Any] | None = None,
        *,
        sag_compensation: bool = False,
        speed_scale: float | None = None,
        joint_margin_rad: float | None = None,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
        max_candidates: int | None = None,
        preference: str | None = None,
        **kw: Any,
    ) -> dict[str, Any]:
        _add_sag(kw, sag_compensation)
        if left is not None:
            kw["left"] = left
        if right is not None:
            kw["right"] = right
        if speed_scale is not None:
            if not is_finite_number(speed_scale) or not 0.0 < float(speed_scale) <= 1.0:
                raise ValueError("speed_scale must be in (0, 1]")
            kw["speed_scale"] = float(speed_scale)
        if joint_margin_rad is not None:
            if not is_finite_number(joint_margin_rad) or float(joint_margin_rad) < 0.0:
                raise ValueError("joint_margin_rad must be finite and non-negative")
            kw["joint_margin_rad"] = float(joint_margin_rad)
        if joint_bounds is not None:
            checked_bounds: dict[str, list[float]] = {}
            for k, v in joint_bounds.items():
                if not isinstance(k, str) or not _vector(v, 2) or not float(v[0]) < float(v[1]):
                    raise ValueError(f"joint_bounds[{k!r}] must be [lo, hi] with finite lo < hi")
                checked_bounds[k] = [float(v[0]), float(v[1])]
            kw["joint_bounds"] = checked_bounds
        if max_candidates is not None:
            if type(max_candidates) is not int or not 1 <= max_candidates <= 12:
                raise ValueError("max_candidates must be an integer from 1 to 12")
            kw["max_candidates"] = max_candidates
        if preference is not None:
            kw["preference"] = str(preference)
        return self.execute("evo_move_eef", frame=frame, **kw)

    def move_pair(
        self, frame: str, waypoints: Sequence[Mapping[str, Any]], *,
        sag_compensation: bool = False, contact_stop: dict[str, Any] | None = None, **kw: Any,
    ) -> dict[str, Any]:
        _add_sag(kw, sag_compensation)
        if contact_stop is not None:
            _validate_contact_stop(contact_stop)
            kw["contact_stop"] = contact_stop
        return self.execute("evo_move_pair", frame=frame, waypoints=waypoints, **kw)

    def set_grip(
        self, side: str, position_rad: float, *, retain: bool = False, preview: bool = False,
        wait_timeout_s: float = 20, cancelled: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        if side not in ("left", "right", "both"):
            raise ValueError("set_grip side must be 'left', 'right', or 'both'")
        if not is_finite_number(position_rad):
            raise ValueError("set_grip position_rad must be finite")
        if type(retain) is not bool:
            raise ValueError("set_grip retain must be a boolean")
        return self.execute(
            "evo_set_grip", side=side, position_rad=float(position_rad), retain=retain,
            preview=preview, wait_timeout_s=wait_timeout_s, cancelled=cancelled,
        )

    def normal_slide(
        self, side: str, setup: Any, inward_base: Sequence[float], travel_m: float, duration_s: float, target_n: float,
        *, force_source: dict[str, Any] | None = None, **kw: Any,
    ) -> dict[str, Any]:
        if force_source is not None:
            _validate_force_source(force_source)
            kw["force_source"] = force_source
        return self.execute(
            "evo_normal_slide", side=side, setup=setup, inward_base=inward_base,
            travel_m=travel_m, duration_s=duration_s, target_n=target_n, **kw,
        )

    def probe_surface(
        self,
        side: str,
        *,
        contact_in_palm_m: Sequence[float],
        max_descent_m: float = 0.06,
        normal_base: Sequence[float] = (0.0, 0.0, -1.0),
        max_normal_n: float = 4.0,
        min_z_score: float = 3.5,
        debounce_ticks: int = 3,
        speed_scale: float = 0.2,
        min_travel_m: float = 0.001,
        wait_timeout_s: float = 30.0,
        preview: bool = False,
        preview_only: bool = False,
    ) -> dict[str, Any]:
        """Run native single-phase ``evo_probe_surface`` at nominal position gains (zero impedance activation).

        Evo fails closed if the probing arm is not at nominal gains. Pass ``preview=True`` to preview
        before executing (matching all other ``Evo`` action methods), or ``preview_only=True`` to
        preview without dispatching motion. Returns Evo's structured probe summary
        (``contact_qualified``, ``min_travel_met``, ``contact_detected``, ``contact_z_m``,
        ``contact_point_base``, ``palm_z_m``, ``travel_m``, ``reason``) plus ``action_id``.
        """
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', got {side!r}")
        if type(preview) is not bool or type(preview_only) is not bool:
            raise ValueError("preview and preview_only must be booleans")
        _validate_timeout(wait_timeout_s)
        if not is_finite_number(max_descent_m) or not 0.005 <= float(max_descent_m) <= 0.15:
            raise ValueError("max_descent_m must be in [0.005, 0.15]")
        if not is_finite_number(speed_scale) or not 0.0 < float(speed_scale) <= 0.35:
            raise ValueError("speed_scale for probe_surface must be in (0, 0.35]")
        if not is_finite_number(min_travel_m) or not 0.0 <= float(min_travel_m) < float(max_descent_m):
            raise ValueError("min_travel_m must be in [0, max_descent_m)")
        if not is_finite_number(max_normal_n):
            raise ValueError("contact_stop max_normal_n must be in [0.5, 25]")
        if not is_finite_number(min_z_score):
            raise ValueError("contact_stop min_z_score must be in [1, 20]")
        if type(debounce_ticks) is not int:
            raise ValueError("contact_stop debounce_ticks must be an integer from 1 to 10")
        if not _vector(normal_base, 3):
            raise ValueError("normal_base must be a finite 3-vector")
        n_vec = np.asarray(normal_base, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm <= 1e-9:
            raise ValueError("normal_base must be nonzero")
        unit_n = (n_vec / n_norm).tolist()
        if not _vector(contact_in_palm_m, 3) or not any(contact_in_palm_m):
            raise ValueError("contact_in_palm_m must identify a nonzero fingertip offset")
        params: dict[str, Any] = {
            "side": side,
            "max_descent_m": float(max_descent_m),
            "normal_base": [round(float(v), 6) for v in unit_n],
            "max_normal_n": float(max_normal_n),
            "min_z_score": float(min_z_score),
            "debounce_ticks": debounce_ticks,
            "speed_scale": float(speed_scale),
            "min_travel_m": float(min_travel_m),
            "contact_in_palm_m": [float(v) for v in contact_in_palm_m],
        }
        _validate_contact_stop(
            {
                "side": side,
                "normal_base": params["normal_base"],
                "max_normal_n": params["max_normal_n"],
                "min_z_score": params["min_z_score"],
                "debounce_ticks": params["debounce_ticks"],
            }
        )
        if preview_only:
            resp = self.context.value("evo_preview", action={"kind": "probe_surface", **params})
            return {
                "ok": resp.get("valid") is True,
                "preview_only": True,
                "why": str(resp.get("reason", "")),
                "side": side,
                "duration_s": resp.get("duration_s"),
            }
        receipt = self.execute("evo_probe_surface", preview=preview, wait_timeout_s=float(wait_timeout_s), **params)
        probe = dict(receipt.get("probe_surface") or {})
        probe.setdefault("ok", False)
        probe.setdefault("contact_qualified", False)
        probe.setdefault("min_travel_met", False)
        probe.setdefault("contact_detected", receipt.get("reason") == "contact_detected")
        probe.setdefault("side", side)
        probe.setdefault("reason", receipt.get("reason"))
        probe["action_id"] = receipt.get("action_id")
        probe["contact_stop"] = receipt.get("contact_stop")
        return probe

    def safe_park(
        self,
        rest_targets: Mapping[str, Any],
        *,
        release_grippers: bool = False,
        gripper_sides: Sequence[str] = ("left", "right"),
        open_position_rad: float = -0.52,
        duration_s: float = 4.0,
        preview: bool = True,
        wait_timeout_s: float = 30,
    ) -> dict[str, Any]:
        """Verify preconditions, optionally release grippers, and park arms to rest_targets."""
        if not isinstance(rest_targets, dict) or not rest_targets:
            raise ValueError("rest_targets must be a nonempty mapping")
        if set(rest_targets) <= {"left", "right"} and all(isinstance(v, dict) for v in rest_targets.values()):
            flat = {joint: val for pose in rest_targets.values() for joint, val in pose.items()}
        else:
            flat = dict(rest_targets)
        if not flat or any(not isinstance(k, str) or not is_finite_number(v) for k, v in flat.items()):
            raise ValueError("rest_targets requires finite named joint values")
        if check_station_ready(self.context.value("evo_status")) is not None:
            raise RuntimeError("Robot is not idle, armed, and fault-free for safe_park")
        released = []
        if release_grippers:
            for side in gripper_sides:
                self.execute(
                    "evo_set_grip", side=side, position_rad=float(open_position_rad),
                    retain=False, wait_timeout_s=min(10, wait_timeout_s),
                )
                released.append(side)
        action = self.move_body(
            flat, duration_s=float(duration_s), preview=preview, wait_timeout_s=max(wait_timeout_s, duration_s + 5)
        )
        return {"ok": True, "parked": True, "released_grippers": released, "action": action, "targets": flat}

    def preview_safe(
        self,
        action: Mapping[str, Any],
        *,
        label: str = "preview",
        trace: list[dict[str, Any]] | None = None,
        joint_bounds: Mapping[str, Sequence[float]] | None = None,
    ) -> tuple[bool, str]:
        """Run ``evo_preview`` and check optional caller ``joint_bounds`` across trajectory samples."""
        duration_s = None
        bounds = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in (joint_bounds or {}).items()
            if isinstance(v, Sequence) and len(v) == 2
        }
        kw: dict[str, Any] = {"action": dict(action)}
        if bounds:
            kw["include_trajectory"] = True
        try:
            resp = self.context.value("evo_preview", **kw)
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
            ok, reason = False, str(exc)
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

    def check_gripper_urdf(self, profile: Any, *, tol_m: float = 0.005) -> str | None:
        """Confirm pad offsets and jaw travel against Evo's assembled URDF via read-only FK."""
        sides = ("left", "right")
        links = [f"{arm}_palm" for arm in sides] + [f"{arm}_{jaw}_finger_pad" for arm in sides for jaw in sides]
        atol = max(float(tol_m), 1e-6)
        nip_in_palm = np.asarray(profile.nip_in_palm_m, dtype=np.float64).reshape(3)
        for angle, travel in ((profile.joint_closed_rad, 0.0), (profile.joint_open_rad, profile.slide_travel_m)):
            joints = {f"{arm}_finger_joint1": float(angle) for arm in sides}
            try:
                poses = self.context.value("evo_fk", links=links, joints=joints)["poses"]
                for arm in sides:
                    palm_pose = poses[f"{arm}_palm"]
                    palm_rot = quat_to_rotation_matrix(palm_pose["quaternion_xyzw"])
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

    def ensure_gripper_urdf(self, profile: Any, *, tol_m: float = 0.005) -> str | None:
        """Verify ``profile`` against Evo's URDF once per ``Evo`` instance, caching only passing checks."""
        key = str(getattr(profile, "name", "") or id(profile))
        if key in self._verified_gripper_profiles:
            return None
        err = self.check_gripper_urdf(profile, tol_m=tol_m)
        if err is None:
            self._verified_gripper_profiles.add(key)
        return err

    def fk_batch(
        self,
        links: Sequence[str],
        states: Sequence[Mapping[str, float]],
    ) -> list[dict[str, Any]]:
        """Evaluate forward kinematics for a sequence of joint maps in batched RPCs (<=128/call)."""
        link_list = [str(link) for link in links]
        state_list = [{str(k): float(v) for k, v in state.items()} for state in states]
        if not state_list:
            return []
        poses_out: list[dict[str, Any]] = []
        for start in range(0, len(state_list), 128):
            chunk = state_list[start : start + 128]
            resp = self.context.value("evo_fk", links=link_list, states=chunk)
            poses_out.extend(item["poses"] for item in resp["states"])
        return poses_out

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
        """Run (or dry-preview) a batched sequence of Evo actions, observes, and short settles."""
        action_kinds = frozenset(t.removeprefix("evo_") for t in ACTION_TOOLS)
        previewable_kinds = frozenset(
            {"move_joints", "move_eef", "move_body", "follow_path", "move_pair", "move_carriage", "move_neck", "probe_surface"}
        )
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
            paths = {k: v.get("path") for k, v in cams.items() if isinstance(v, Mapping) and v.get("path")}
            out: dict[str, Any] = {"ok": bool(obs.get("ok")), "observation_id": obs.get("observation_id"), "cameras": paths}
            if label:
                out["label"] = label
            if obs.get("errors"):
                out["errors"] = obs.get("errors")
            return out

        def _compact_preview(resp: Mapping[str, Any]) -> dict[str, Any]:
            keys = ("valid", "reason", "duration_s", "min_duration_s", "min_limit_margin_rad", "tightest_joint", "scene_collision_checked")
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
            issue = check_station_ready(self.context.value("evo_status"))
            if issue:
                return {"ok": False, "completed": 0, "error": f"station_not_ready:{issue}", "results": []}

        results = []
        last_obs: dict[str, Any] | None = None
        for idx, (kind, args) in enumerate(normalized):
            if cancelled is not None and cancelled():
                return {
                    "ok": False, "completed": idx, "failed_step": idx, "failed_kind": kind,
                    "error": "cancelled", "results": results,
                    **({"observation": last_obs} if last_obs is not None else {}),
                }
            if kind == "observe":
                obs = self.context.value("evo_observe", include_images=bool(args.get("include_images", observe_images)))
                last_obs = _compact_obs(obs, label=args.get("label"))
                results.append({"step": idx, "kind": "observe", **last_obs})
                if not obs.get("ok"):
                    return {
                        "ok": False, "completed": idx, "failed_step": idx, "failed_kind": "observe",
                        "error": str(obs.get("errors") or "observe_failed"), "results": results, "observation": last_obs,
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
                    f"evo_{kind}", wait_timeout_s=step_timeout, cancelled=cancelled, preview=step_preview, **step_args,
                )
            except (EvoActionFailed, TimeoutError, RuntimeError, ValueError) as exc:
                failure: dict[str, Any] = {
                    "ok": False, "completed": idx, "failed_step": idx, "failed_kind": kind,
                    "error": str(exc), "results": results,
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

            entry: dict[str, Any] = {
                "step": idx, "kind": kind, "action_id": res.get("action_id"), "state": res.get("state"),
                "reason": res.get("reason"), "physical_stop_verified": res.get("physical_stop_verified"),
            }
            if res.get("contact_stop") is not None:
                entry["contact_stop"] = res["contact_stop"]
            if res.get("probe_surface") is not None:
                entry["probe_surface"] = res["probe_surface"]
            if kind == "probe_surface":
                probe_info = res.get("probe_surface")
                if not (isinstance(probe_info, Mapping) and probe_info.get("contact_qualified") is True):
                    probe_reason = (
                        probe_info.get("reason")
                        if isinstance(probe_info, Mapping) and probe_info.get("reason")
                        else res.get("reason") or "contact_not_qualified"
                    )
                    failure = {
                        "ok": False, "completed": idx, "failed_step": idx, "failed_kind": "probe_surface",
                        "error": f"probe_surface contact not qualified: {probe_reason}",
                        "failure_result": entry, "results": results,
                    }
                    if observe_at_end:
                        try:
                            obs = self.context.value("evo_observe", include_images=observe_images)
                            failure["observation"] = _compact_obs(obs, label="post_failure")
                        except Exception:
                            pass
                    return failure
            results.append(entry)

        if observe_at_end and normalized[-1][0] != "observe":
            obs = self.context.value("evo_observe", include_images=observe_images)
            last_obs = _compact_obs(obs, label="final")
        return {
            "ok": True, "completed": len(results), "results": results,
            **({"observation": last_obs} if last_obs is not None else {}),
        }

    def close(self) -> None:
        if self._owns_context:
            self.context.close()

    def __enter__(self) -> Evo:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class EvoActionFailed(RuntimeError):
    def __init__(self, result: Mapping[str, Any]):
        self.result = result
        super().__init__(f"Evo action did not succeed: {result.get('reason', result.get('state'))}")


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
