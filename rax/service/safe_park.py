"""Host-side guarded safe-park helper for Evo v3 backends.

Built strictly on Evo's existing public RPCs (``evo_status``, ``evo_hold``,
``evo_set_grip``, ``evo_preview``, ``evo_move_body``, ``evo_action_status``) so
RAX can safely release grippers and park arms to configured rest poses during
thermal pauses, session timeouts, or error recovery without modifying Evo.
"""
from __future__ import annotations

import math
import time
from typing import Any


def normalize_rest_targets(rest_targets: dict[str, Any]) -> dict[str, float]:
    """Flatten either ``{'left': {...}, 'right': {...}}`` or ``{joint: rad}``."""
    if not isinstance(rest_targets, dict) or not rest_targets:
        raise ValueError("rest_targets must be a nonempty mapping")
    if set(rest_targets) <= {"left", "right"} and all(isinstance(v, dict) for v in rest_targets.values()):
        flat: dict[str, float] = {}
        for side, pose in rest_targets.items():
            if not pose:
                raise ValueError(f"rest_targets.{side} must be nonempty")
            for joint, value in pose.items():
                flat[joint] = value
    else:
        flat = dict(rest_targets)
    validated: dict[str, float] = {}
    for joint, value in flat.items():
        if not isinstance(joint, str) or not joint:
            raise ValueError("Joint names in rest_targets must be nonempty strings")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"rest_targets[{joint!r}] must be a finite number")
        validated[joint] = float(value)
    return validated


def _wait_for_action(backend: Any, action_id: str, timeout_s: float, *, poll_s: float = 0.05) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        result, _ = backend.call("evo_action_status", {"action_id": action_id})
        if result.get("state") in ("succeeded", "cancelled", "failed"):
            return result
        time.sleep(poll_s)
    raise TimeoutError(f"Timed out waiting for Evo action {action_id}")


def safe_park(
    backend: Any,
    rest_targets: dict[str, Any],
    *,
    release_grippers: bool = False,
    gripper_sides: tuple[str, ...] = ("left", "right"),
    open_position_rad: float = -0.52,
    duration_s: float = 4.0,
    preview: bool = True,
    cancel_active: bool = False,
    poll_timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Verify robot safety preconditions, optionally release grippers, and park to ``rest_targets``."""
    targets = normalize_rest_targets(rest_targets)
    if type(duration_s) not in (int, float) or not math.isfinite(duration_s) or not 0.1 <= duration_s <= 29.9:
        raise ValueError("duration_s must be between 0.1 and 29.9 seconds")
    if type(open_position_rad) not in (int, float) or not math.isfinite(open_position_rad):
        raise ValueError("open_position_rad must be finite")

    status, _ = backend.call("evo_status", {})
    if status.get("feedback_fresh") is not True:
        raise RuntimeError("Cannot safe-park: robot feedback is not fresh")
    if status.get("armed") is not True:
        raise RuntimeError("Cannot safe-park: robot is not armed")
    if status.get("motion_blocked") is not False:
        raise RuntimeError("Cannot safe-park: motion is blocked")
    if (status.get("state") or {}).get("fault") is not None:
        raise RuntimeError(f"Cannot safe-park: active fault {(status.get('state') or {}).get('fault')!r}")

    if status.get("active_action") is not None:
        if not cancel_active:
            raise RuntimeError("Cannot safe-park while an action is active (pass cancel_active=True to hold first)")
        hold_ack, _ = backend.call("evo_hold", {})
        hold_res = _wait_for_action(backend, hold_ack["action_id"], timeout_s=min(5.0, poll_timeout_s))
        if hold_res.get("physical_stop_verified") is not True:
            raise RuntimeError(f"Safe-park hold stop unverified: {hold_res}")

    released: list[str] = []
    if release_grippers:
        for side in gripper_sides:
            if side not in ("left", "right"):
                raise ValueError(f"Invalid gripper side: {side!r}")
            ack, _ = backend.call(
                "evo_set_grip",
                {"side": side, "position_rad": float(open_position_rad), "retain": False},
            )
            grip_res = _wait_for_action(backend, ack["action_id"], timeout_s=min(10.0, poll_timeout_s))
            if grip_res.get("state") != "succeeded" or grip_res.get("physical_stop_verified") is not True:
                raise RuntimeError(f"Safe-park gripper release failed for {side}: {grip_res}")
            released.append(side)

    waypoints = [{"targets": targets, "duration_s": float(duration_s)}]
    if preview:
        check, _ = backend.call("evo_preview", {"action": {"kind": "move_body", "waypoints": waypoints}})
        if check.get("valid") is not True:
            raise ValueError(f"Safe-park preview rejected trajectory: {check}")

    ack, _ = backend.call("evo_move_body", {"waypoints": waypoints})
    result = _wait_for_action(backend, ack["action_id"], timeout_s=max(poll_timeout_s, duration_s + 5.0))
    if result.get("state") != "succeeded" or result.get("physical_stop_verified") is not True:
        raise RuntimeError(f"Safe-park move_body did not finish cleanly: {result}")
    return {
        "ok": True,
        "parked": True,
        "released_grippers": released,
        "action": result,
        "targets": targets,
    }
