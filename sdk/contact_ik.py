"""Read-only planning for two contacts specified relative to the palms in base_link."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .evo import Evo, call_with_busy_retry
from .geometry import as_vector, is_finite_number, palm_position_from_contact_target, positive_number, quat_to_rotation_matrix

SIDES = ("left", "right")
Waypoint = dict[str, Any]
Preview = Callable[[list[Waypoint]], tuple[bool, str]]


def _contact(pose: Mapping[str, Any], offset: np.ndarray) -> np.ndarray:
    return as_vector(pose["position"]) + quat_to_rotation_matrix(pose["quaternion_xyzw"]) @ offset


def _pin_pose(pose: Mapping[str, Any], achieved: Mapping[str, Any], goal: np.ndarray, offset: np.ndarray) -> Waypoint:
    # Keep the wrist attitude used for downstream scene checks. Clamp any
    # numerical solver overshoot to the caller's original tolerance box.
    q = pose["quaternion_xyzw"]
    tol = as_vector(pose.get("orientation_tolerance_rad", (0., 0., 0.)))
    if np.any(tol < 0) or np.any(tol > math.pi):
        raise ValueError("Invalid palm orientation tolerance")
    if not tol.any():
        return {"position": list(pose["position"]), "quaternion_xyzw": list(q)}
    nominal = quat_to_rotation_matrix(q)
    relative = Rotation.from_matrix(nominal.T @ quat_to_rotation_matrix(achieved["quaternion_xyzw"]))
    delta = Rotation.from_rotvec(np.clip(relative.as_rotvec(), -tol, tol)).as_matrix()
    q = Rotation.from_matrix(nominal @ delta).as_quat().tolist()
    return {"position": palm_position_from_contact_target(goal, q, offset), "quaternion_xyzw": q}


def resolve_contact_path(
    evo: Evo, waypoints: Sequence[Waypoint], *, contact_in_palm_m: Mapping[str, Sequence[float]],
    max_contact_error_m: float = 0.002, trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Ask Evo for a continuous solution and expose rigid poses for scene checks.

    The returned poses describe pre-blend knots. Preview the resulting action
    with its actual timing, guards, and continuation before dispatch.
    """
    if not waypoints:
        raise ValueError("Expected a nonempty contact path")
    tolerance = positive_number(max_contact_error_m, "max_contact_error_m")
    offsets = {s: as_vector(contact_in_palm_m[s]) for s in SIDES}
    targets = [wp | {s: dict(wp[s], contact_in_palm_m=offsets[s].tolist()) for s in SIDES} for wp in waypoints]
    action = {"kind": "follow_path", "frame": "base_link", "waypoints": targets}
    reply = call_with_busy_retry(lambda: evo.context.value("evo_preview", action=action),
                                 label="contact_path", trace=trace)
    if reply.get("valid") is not True:
        raise RuntimeError(reply.get("reason") or "Contact preview refused")
    poses = (reply.get("plan") or {}).get("ik_waypoints")
    margin = reply.get("min_limit_margin_rad")
    if not isinstance(poses, list) or len(poses) != len(targets) or not is_finite_number(margin):
        raise RuntimeError("Evo contact preview missing waypoint FK or limit margin")
    resolved = []
    errors = []
    for wp, palms in zip(targets, poses):
        pinned = dict(wp)
        residual = {}
        for side, offset in offsets.items():
            if (not isinstance(palms, Mapping) or not isinstance(palms.get(side), Mapping)
                    or not {"position", "quaternion_xyzw"}.issubset(palms[side])):
                raise RuntimeError(f"Missing {side} contact FK")
            goal = _contact(wp[side], offset)
            residual[side] = float(np.linalg.norm(goal - _contact(palms[side], offset)))
            if not residual[side] <= tolerance:
                raise RuntimeError(f"{side} contact error exceeds tolerance")
            pinned[side] = _pin_pose(wp[side], palms[side], goal, offset) | {"contact_in_palm_m": offset.tolist()}
        errors.append(residual)
        resolved.append(pinned)
    return {"waypoints": resolved, "metrics": {"min_limit_margin_rad": margin, "contact_errors_m": errors}}


def plan_contact_path(
    evo: Evo, waypoints: Sequence[Waypoint], *, contact_in_palm_m: Mapping[str, Sequence[float]],
    max_contact_error_m: float = 0.002, joint_bounds: Mapping[str, Sequence[float]] | None = None,
    preview: Preview | None = None, trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve paired contacts and preview the exact scene-checked action, without motion."""
    result = resolve_contact_path(evo, waypoints, contact_in_palm_m=contact_in_palm_m,
                                  max_contact_error_m=max_contact_error_m, trace=trace)
    path = result["waypoints"]
    if preview is None or joint_bounds:
        ok, reason = evo.preview_safe({"kind": "follow_path", "frame": "base_link", "waypoints": path},
                                      joint_bounds=joint_bounds, trace=trace)
        if not ok:
            raise RuntimeError(reason or "Contact path preview refused")
    if preview is not None:
        ok, reason = preview(path)
        if not ok:
            raise RuntimeError(reason or "Contact path preview refused")
    if trace is not None:
        trace.append({"event": "contact_path_selected", **result["metrics"]})
    return result
