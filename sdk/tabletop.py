"""Reusable tabletop plane, CAD-checked seating, and nominal-gain guarded touchdown primitives.

Usable inside agent workspaces (``api.tabletop``) and offline tests (``sdk.tabletop``).
Guarded tabletop descents run strictly under default Evo position control (never calling
``evo_set_impedance`` in free space) with optional read-only ``contact_stop`` guards.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .evo import Evo
from .geometry import (
    as_vector,
    is_finite_number,
    quat_to_rotation_matrix,
    rotation_matrix_to_quat_xyzw,
    slerp_quaternion,
    unit_vector,
)
from .gripper import OpenArmProfile

DEFAULT_LATERAL_LIMIT_M = 0.010
DEFAULT_SEATING_NORMAL_ABOVE_M = 0.025
DEFAULT_CLEARANCE_FLOOR_M = 0.004
DEFAULT_TOUCHDOWN_SPEED_SCALE = 0.20
DEFAULT_PROBE_DESCENT_M = 0.060
DEFAULT_PROBE_MIN_TRAVEL_M = 0.006
DEFAULT_PROBE_SPEED_SCALE = 0.18
DEFAULT_PER_ARM_PLANE_DIVERGENCE_DEG = 1.5


@dataclass(frozen=True)
class TablePlane:
    """Measured tabletop plane in ``base_link`` with outward-upward unit normal."""

    origin: np.ndarray
    normal: np.ndarray

    def __post_init__(self) -> None:
        o = as_vector(self.origin, 3).copy()
        n = unit_vector(self.normal, 3).copy()
        if n[2] < 0.0:
            n = -n
        o.setflags(write=False)
        n.setflags(write=False)
        object.__setattr__(self, "origin", o)
        object.__setattr__(self, "normal", n)

    def height_above(self, points: Any) -> np.ndarray | float:
        arr = np.asarray(points, dtype=np.float64)
        h = (arr - self.origin) @ self.normal
        return float(h) if arr.ndim == 1 else h

    def project_onto_plane(self, points: Any) -> np.ndarray:
        arr = np.asarray(points, dtype=np.float64)
        h = (arr - self.origin) @ self.normal
        if arr.ndim == 1:
            return arr - float(h) * self.normal
        return arr - h[..., None] * self.normal

    def intersect_ray(self, ray_origin: Any, ray_direction: Any, *, height_above_plane_m: float = 0.0) -> np.ndarray:
        """Intersect a calibrated base-frame camera ray with this plane."""
        r0 = as_vector(ray_origin, 3)
        rd = unit_vector(ray_direction, 3)
        denom = float(np.dot(rd, self.normal))
        if abs(denom) < 1e-9:
            raise ValueError("Ray is parallel to tabletop plane")
        plane_origin = self.origin + float(height_above_plane_m) * self.normal
        t = float(np.dot(plane_origin - r0, self.normal)) / denom
        if t <= 0.0:
            raise ValueError("Ray does not intersect tabletop plane in front of camera")
        return r0 + t * rd

    def z_at(self, x: float, y: float, *, height_above_plane_m: float = 0.0) -> float:
        """Return ``base_link`` Z on the plane (plus ``height_above_plane_m`` along normal) at ``(x, y)``."""
        if not (is_finite_number(x) and is_finite_number(y) and is_finite_number(height_above_plane_m)):
            raise ValueError("x, y, and height_above_plane_m must be finite")
        nz = float(self.normal[2])
        if abs(nz) < 1e-6:
            raise ValueError("Plane is vertical; z_at(x, y) is undefined")
        d = float(np.dot(self.origin, self.normal)) + float(height_above_plane_m)
        return float((d - float(self.normal[0]) * float(x) - float(self.normal[1]) * float(y)) / nz)

    def inward_normal(self) -> list[float]:
        """Unit vector pointing into the tabletop (``-self.normal``), for probes and contact stops."""
        return [round(float(-v), 6) for v in self.normal]

    def tilt_rad(self) -> float:
        """Angle in radians between ``base_link`` +Z and ``self.normal``."""
        return float(math.acos(min(1.0, max(-1.0, float(self.normal[2])))))

    def tilt_rotation_matrix(self) -> np.ndarray:
        """Minimal-arc 3x3 SO(3) rotation mapping level ``[0, 0, 1]`` onto ``self.normal``."""
        nx, ny, nz = (float(self.normal[0]), float(self.normal[1]), float(self.normal[2]))
        # Since __post_init__ guarantees nz >= 0, 1 + nz >= 1 (singularity-free Rodrigues form).
        vx = np.array(
            [
                [0.0, 0.0, nx],
                [0.0, 0.0, ny],
                [-nx, -ny, 0.0],
            ],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + vx + (vx @ vx) / (1.0 + nz)

    def align_quaternion(self, level_quaternion_xyzw: Any) -> np.ndarray:
        """Rotate a level-tabletop palm quaternion ``[x, y, z, w]`` into this tilted plane frame."""
        rot = self.tilt_rotation_matrix() @ quat_to_rotation_matrix(level_quaternion_xyzw)
        return np.asarray(rotation_matrix_to_quat_xyzw(rot), dtype=np.float64)

    def anchored_at_contact(self, contact_point_base: Any, *, surface_offset_m: float = 0.0) -> TablePlane:
        """Shift ``origin`` strictly along ``normal`` so ``contact_point_base`` sits at ``surface_offset_m``."""
        if not is_finite_number(surface_offset_m):
            raise ValueError("surface_offset_m must be finite")
        pt = as_vector(contact_point_base, 3)
        delta = float(self.height_above(pt)) - float(surface_offset_m)
        return TablePlane(origin=self.origin + delta * self.normal, normal=self.normal)

    def normal_divergence_deg(self, other: TablePlane) -> float:
        """Angle in degrees between ``self.normal`` and ``other.normal``."""
        if not isinstance(other, TablePlane):
            raise TypeError("other must be a TablePlane")
        return float(math.degrees(math.acos(min(1.0, max(-1.0, float(np.dot(self.normal, other.normal)))))))

    @classmethod
    def from_points(cls, points: Any) -> TablePlane:
        """Fit a least-squares plane from >= 3 non-collinear 3-D points in ``base_link``."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 3 or not np.isfinite(pts).all():
            raise ValueError("TablePlane.from_points requires >= 3 finite 3-D points")
        center = pts.mean(axis=0)
        _, singular, vt = np.linalg.svd(pts - center, full_matrices=False)
        if singular[1] <= max(1e-12, singular[0] * 1e-10):
            raise ValueError("Collinear tabletop samples")
        normal = vt[-1]
        if normal[2] < 0.0:
            normal = -normal
        return cls(origin=center, normal=normal)

    def to_dict(self) -> dict[str, list[float]]:
        return {"origin": self.origin.tolist(), "normal": self.normal.tolist()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TablePlane:
        origin = data["origin_base_m"] if "origin_base_m" in data else data["origin"]
        normal = data["normal_base"] if "normal_base" in data else data["normal"]
        return cls(
            origin=np.asarray(origin, dtype=np.float64),
            normal=np.asarray(normal, dtype=np.float64),
        )


def plane_error_within(
    delta: Any,
    normal: Any,
    limit: float,
    max_normal_above_m: float = DEFAULT_SEATING_NORMAL_ABOVE_M,
) -> tuple[bool, float, float]:
    """Decompose 3-D endpoint error into in-plane lateral magnitude and signed normal offset."""
    if not is_finite_number(limit) or float(limit) < 0.0:
        raise ValueError("limit must be finite and non-negative")
    if not is_finite_number(max_normal_above_m) or float(max_normal_above_m) < 0.0:
        raise ValueError("max_normal_above_m must be finite and non-negative")
    lim = float(limit)
    above_limit = float(max_normal_above_m)
    d = np.asarray(delta, dtype=np.float64).reshape(3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(n))
    if not (math.isfinite(n_norm) and n_norm > 0.0):
        err = float(np.linalg.norm(d))
        return math.isfinite(err) and err <= min(lim, above_limit), err, 0.0
    n = n / n_norm
    normal_offset = float(np.dot(d, n))
    lateral = float(np.linalg.norm(d - normal_offset * n))
    ok = (
        math.isfinite(lateral)
        and math.isfinite(normal_offset)
        and lateral <= lim
        and -lim <= normal_offset <= above_limit
    )
    return ok, lateral, normal_offset


def seating_target(
    palm_position: Any,
    palm_quaternion_xyzw: Any,
    side: str,
    profile: OpenArmProfile,
    origin: Any,
    normal: Any,
    *,
    floor_m: float = DEFAULT_CLEARANCE_FLOOR_M,
    speed_scale: float = DEFAULT_TOUCHDOWN_SPEED_SCALE,
) -> dict[str, Any]:
    """Build a single-hand ``evo_follow_path`` waypoint clamped above the CAD table-clearance floor."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not is_finite_number(floor_m) or float(floor_m) < 0.0:
        raise ValueError("Invalid table clearance floor (must be finite and >= 0)")
    if not is_finite_number(speed_scale) or not 0.0 < float(speed_scale) <= 1.0:
        raise ValueError("speed_scale must be in (0, 1]")
    pos = profile.enforce_pad_clearance_floor(palm_position, palm_quaternion_xyzw, origin, normal, float(floor_m))
    quat = np.asarray(palm_quaternion_xyzw, dtype=np.float64).reshape(4)
    return {
        side: {
            "position": pos.tolist(),
            "quaternion_xyzw": quat.tolist(),
            "contact_in_palm_m": [float(v) for v in profile.nip_in_palm_m],
        },
        "speed_scale": float(speed_scale),
    }


def seating_endpoint(
    target: Mapping[str, Any],
    pos: Any,
    quat: Any,
    profile: OpenArmProfile,
    origin: Any,
    normal: Any,
    limit: float = DEFAULT_LATERAL_LIMIT_M,
    floor: float = DEFAULT_CLEARANCE_FLOOR_M,
    *,
    max_normal_above_m: float | None = None,
    contact_detected: bool = False,
) -> tuple[str, float, float, float]:
    """Validate seated palm/nip accuracy and whole-hand CAD table clearance.

    Relaxed upward tolerance (``DEFAULT_SEATING_NORMAL_ABOVE_M``) applies by default only when
    ``contact_detected=True`` so non-contact tracking lag cannot masquerade as a confirmed seat.
    An explicit ``max_normal_above_m`` is honored verbatim (including limits stricter than ``limit``).
    """
    if type(contact_detected) is not bool:
        raise ValueError("contact_detected must be a boolean")
    if not is_finite_number(limit) or float(limit) < 0.0:
        raise ValueError("limit must be finite and non-negative")
    if not is_finite_number(floor) or float(floor) < 0.0:
        raise ValueError("floor must be finite and non-negative")
    palm_delta = np.asarray(pos, dtype=np.float64).reshape(3) - np.asarray(target["position"], dtype=np.float64).reshape(3)
    nip_delta = (
        np.asarray(profile.nip_position_from_palm(pos, quat), dtype=np.float64)
        - np.asarray(profile.nip_position_from_palm(target["position"], target["quaternion_xyzw"]), dtype=np.float64)
    )
    error = float(np.linalg.norm(palm_delta))
    nip_error = float(np.linalg.norm(nip_delta))
    height = float(profile.hand_min_table_clearance(pos, quat, origin, normal))
    lim = float(limit)
    if max_normal_above_m is None:
        above = DEFAULT_SEATING_NORMAL_ABOVE_M if contact_detected else lim
    else:
        if not is_finite_number(max_normal_above_m) or float(max_normal_above_m) < 0.0:
            raise ValueError("max_normal_above_m must be finite and non-negative")
        above = float(max_normal_above_m)
    palm_ok, _, palm_z = plane_error_within(palm_delta, normal, lim, above)
    nip_ok, _, nip_z = plane_error_within(nip_delta, normal, lim, above)
    tilt_ok = math.isfinite(nip_z - palm_z) and abs(nip_z - palm_z) <= lim
    within_ball = (
        math.isfinite(error)
        and math.isfinite(nip_error)
        and error <= lim
        and nip_error <= lim
        and palm_z <= above
        and nip_z <= above
    )
    why = ""
    if not (within_ball or (palm_ok and nip_ok and tilt_ok)):
        why = "endpoint_missed"
    elif not (math.isfinite(height) and (height >= float(floor) or math.isclose(height, float(floor), rel_tol=1e-12))):
        why = "clearance_lost"
    return why, height, error, nip_error


def gather_pose(
    seat: Mapping[str, Any], shift: Sequence[float] | np.ndarray, plane: TablePlane,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Translate the measured palm tangent to the table, preserving this hand's clearance."""
    height = seat.get("hand_clearance_m")
    if seat.get("ok") is not True or height is None or not is_finite_number(height) or float(height) < DEFAULT_CLEARANCE_FLOOR_M - 1e-12:
        raise ValueError("invalid_seated_clearance")
    palm = seat["actual_palm"]
    delta = as_vector(shift)
    tangent = delta - plane.normal * float(delta @ plane.normal)
    position = as_vector(palm["position"]) + tangent
    return position, as_vector(palm["quaternion_xyzw"], 4), float(height)


def probe_surface_spec(
    side: str,
    plane: TablePlane,
    profile: OpenArmProfile,
    *,
    max_descent_m: float = DEFAULT_PROBE_DESCENT_M,
    min_travel_m: float = DEFAULT_PROBE_MIN_TRAVEL_M,
    max_normal_n: float = 4.0,
    min_z_score: float = 3.5,
    debounce_ticks: int = 3,
    speed_scale: float = DEFAULT_PROBE_SPEED_SCALE,
) -> dict[str, Any]:
    """Build tilt-aware ``evo_probe_surface`` kwargs descending along ``-plane.normal``."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if not isinstance(plane, TablePlane):
        raise TypeError("plane must be a TablePlane")
    if not is_finite_number(max_descent_m) or not 0.005 <= float(max_descent_m) <= 0.15:
        raise ValueError("max_descent_m must be in [0.005, 0.15]")
    if not is_finite_number(min_travel_m) or not 0.0 <= float(min_travel_m) < float(max_descent_m):
        raise ValueError("min_travel_m must be in [0, max_descent_m)")
    if not is_finite_number(speed_scale) or not 0.0 < float(speed_scale) <= 0.35:
        raise ValueError("speed_scale must be in (0, 0.35]")
    guard = contact_stop_spec(
        side,
        plane.normal,
        max_normal_n=max_normal_n,
        min_z_score=min_z_score,
        debounce_ticks=debounce_ticks,
    )
    return {
        **guard,
        "max_descent_m": float(max_descent_m),
        "min_travel_m": float(min_travel_m),
        "speed_scale": float(speed_scale),
        "contact_in_palm_m": [float(v) for v in profile.nip_in_palm_m],
    }


def anchor_plane_from_probe(
    plane: TablePlane,
    probe_or_receipt: Mapping[str, Any],
    *,
    surface_offset_m: float = 0.0,
) -> tuple[TablePlane, float]:
    """Anchor ``plane`` along ``plane.normal`` to a qualified ``evo_probe_surface`` contact.

    Accepts either the raw ``evo_action_status`` receipt (containing ``probe_surface``) or
    the dict returned by ``Evo.probe_surface(...)``. Raises ``ValueError`` if contact was
    not qualified (e.g. premature ``insufficient_travel_before_contact`` or no contact).
    Returns ``(anchored_plane, normal_shift_m)``.
    """
    if not isinstance(plane, TablePlane):
        raise TypeError("plane must be a TablePlane")
    if not isinstance(probe_or_receipt, Mapping):
        raise ValueError("probe_or_receipt must be a mapping")
    if "probe_surface" in probe_or_receipt:
        if (
            probe_or_receipt.get("state") != "succeeded"
            or probe_or_receipt.get("physical_stop_verified") is not True
        ):
            raise ValueError("probe receipt is not a verified physical stop")
        probe = probe_or_receipt.get("probe_surface")
        if not isinstance(probe, Mapping):
            raise ValueError("missing probe_surface payload")
    else:
        probe = probe_or_receipt
    if (
        probe.get("ok") is not True
        or probe.get("contact_qualified") is not True
        or probe.get("min_travel_met") is not True
    ):
        reason = probe.get("reason") or "unqualified_probe"
        raise ValueError(f"probe contact not qualified: {reason}")
    contact_pt = probe.get("contact_point_base")
    if contact_pt is None:
        raise ValueError("qualified probe missing contact_point_base")
    anchored = plane.anchored_at_contact(contact_pt, surface_offset_m=surface_offset_m)
    shift_m = float((anchored.origin - plane.origin) @ plane.normal)
    return anchored, shift_m


def contact_stop_spec(
    side: str,
    table_normal: Any,
    *,
    max_normal_n: float = 4.0,
    min_z_score: float = 3.5,
    debounce_ticks: int = 3,
) -> dict[str, Any]:
    """Build an Evo ``contact_stop`` guard oriented into the tabletop (``-table_normal``)."""
    if side not in ("left", "right"):
        raise ValueError("contact_stop side must be left or right")
    if not is_finite_number(max_normal_n) or not 0.5 <= float(max_normal_n) <= 25.0:
        raise ValueError("contact_stop max_normal_n must be in [0.5, 25]")
    if not is_finite_number(min_z_score) or not 1.0 <= float(min_z_score) <= 20.0:
        raise ValueError("contact_stop min_z_score must be in [1, 20]")
    if type(debounce_ticks) is not int or not 1 <= debounce_ticks <= 10:
        raise ValueError("contact_stop debounce_ticks must be an integer from 1 to 10")
    n = unit_vector(table_normal, 3)
    return {
        "side": side,
        "normal_base": [round(float(-v), 6) for v in n],
        "max_normal_n": float(max_normal_n),
        "min_z_score": float(min_z_score),
        "debounce_ticks": debounce_ticks,
    }


def verify_contact_receipt(receipt: Mapping[str, Any], guard: Mapping[str, Any] | None, *, allow_contact: bool = True) -> str:
    """Validate that a guarded tabletop motion stopped physically and honestly."""
    if receipt.get("state") != "succeeded" or receipt.get("physical_stop_verified") is not True:
        return "unverified_stop"
    sample = receipt.get("contact_stop")
    reason = receipt.get("reason")
    if reason == "completed" and sample is None:
        return ""
    if not allow_contact or guard is None or reason != "contact_detected":
        return f"unexpected_stop:{reason}"
    if not isinstance(sample, Mapping) or sample.get("side") != guard["side"]:
        return "unverified_contact_sample"
    if sample.get("force_source") == "dynamics_overlay":
        sigma = sample.get("uncertainty_n")
        if type(sigma) not in (float, int) or not math.isfinite(sigma) or sigma < 0:
            return "unverified_contact_uncertainty"
    elif sample.get("ridge_adapted") is not True or sample.get("force_source") not in (None, "micro_dynamics"):
        return "unverified_contact_sample"
    for key, lim_key in (("normal_force_n", "max_normal_n"), ("z_score", "min_z_score"), ("consecutive_hits", "debounce_ticks")):
        val = sample.get(key)
        if key == "consecutive_hits" and type(val) is not int:
            return "invalid_contact_sample:consecutive_hits"
        if type(val) not in (float, int) or not math.isfinite(val) or val < guard[lim_key]:
            return f"invalid_contact_sample:{key}"
    return ""


def contact_monitoring(caps: Mapping[str, Any]) -> bool:
    """Select once per pickup. Evo validates live sensor availability on guarded paths."""
    configured = caps.get("calibrated_force")
    if type(configured) is not bool:
        raise ValueError("Missing station contact monitoring capability")
    return configured


def guarded_touchdown(
    evo: Evo,
    side: str,
    palm_position: Sequence[float] | np.ndarray,
    palm_quaternion_xyzw: Sequence[float] | np.ndarray,
    plane: TablePlane,
    profile: OpenArmProfile,
    *,
    floor_m: float = DEFAULT_CLEARANCE_FLOOR_M,
    lateral_limit_m: float = DEFAULT_LATERAL_LIMIT_M,
    max_normal_above_m: float | None = None,
    speed_scale: float = DEFAULT_TOUCHDOWN_SPEED_SCALE,
    use_contact_stop: bool | None = None,
    gather: bool = False,
    max_normal_n: float = 4.0,
    min_z_score: float = 3.5,
    debounce_ticks: int = 3,
    wait_timeout_s: float = 45.0,
    preview_only: bool = False,
    verify_urdf: bool = True,
    sweep_samples: int = 10,
) -> dict[str, Any]:
    """Preview and execute a single-hand tabletop descent at default Evo position gains.

    Never invokes ``evo_set_impedance`` during free-space descent. Verifies the fitted gripper
    CAD profile against Evo's URDF (cached once per ``Evo`` instance), checks whole-hand clearance
    along the Cartesian SLERP sweep from the live start pose, enforces station ``joint_bounds`` in
    preview, and fails closed if ``use_contact_stop is None`` and ``calibrated_force`` is False
    (pass ``use_contact_stop=False`` explicitly for vision-gated positioning).
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if type(gather) is not bool or type(preview_only) is not bool or type(verify_urdf) is not bool:
        raise ValueError("gather, preview_only, and verify_urdf must be booleans")
    if use_contact_stop is not None and type(use_contact_stop) is not bool:
        raise ValueError("Invalid contact monitoring mode")
    if type(sweep_samples) is not int or sweep_samples < 2:
        raise ValueError("sweep_samples must be an integer >= 2")
    if not is_finite_number(lateral_limit_m) or float(lateral_limit_m) <= 0.0:
        raise ValueError("lateral_limit_m must be finite and positive")
    if max_normal_above_m is not None and (not is_finite_number(max_normal_above_m) or float(max_normal_above_m) < 0.0):
        raise ValueError("max_normal_above_m must be finite and non-negative")
    waypoint = seating_target(
        palm_position, palm_quaternion_xyzw, side, profile, plane.origin, plane.normal,
        floor_m=floor_m, speed_scale=speed_scale,
    )
    if verify_urdf:
        if urdf_err := evo.ensure_gripper_urdf(profile):
            return {"ok": False, "reason": urdf_err, "contact_guard": None}

    caps = evo.context.value("evo_capabilities")
    if use_contact_stop is None:
        if not contact_monitoring(caps):
            return {"ok": False, "reason": "calibrated_force_unavailable", "contact_guard": None}
        use_contact_stop = True
    guard = None
    if use_contact_stop:
        guard = contact_stop_spec(
            side, plane.normal, max_normal_n=max_normal_n, min_z_score=min_z_score, debounce_ticks=debounce_ticks,
        )

    # Check intervening hand orientations along the Cartesian SLERP sweep against the measured table plane.
    start_fk = evo.context.value("evo_fk", links=[f"{side}_palm"])
    start_poses = start_fk.get("poses", start_fk) if isinstance(start_fk, Mapping) else {}
    start_palm = start_poses[f"{side}_palm"]
    p0 = as_vector(start_palm["position"], 3)
    q0 = as_vector(start_palm["quaternion_xyzw"], 4)
    p1 = as_vector(waypoint[side]["position"], 3)
    q1 = as_vector(waypoint[side]["quaternion_xyzw"], 4)
    floor_val = float(floor_m)
    min_sweep = math.inf
    worst_frac = 0.0
    nonfinite_frac: float | None = None
    for step in range(1, sweep_samples + 1):
        frac = step / sweep_samples
        pt = (1.0 - frac) * p0 + frac * p1
        qt = slerp_quaternion(q0, q1, frac)
        clr = float(profile.hand_min_table_clearance(pt, qt, plane.origin, plane.normal))
        if not math.isfinite(clr):
            nonfinite_frac = frac
            break
        if clr < min_sweep:
            min_sweep = clr
            worst_frac = frac
    if nonfinite_frac is not None or min_sweep < floor_val - 1e-4:
        bad_frac = nonfinite_frac if nonfinite_frac is not None else worst_frac
        bad_clr = float("nan") if nonfinite_frac is not None else min_sweep
        return {
            "ok": False,
            "reason": f"midpoint_clearance_violation:t={bad_frac:.2f}:clearance_m={bad_clr:.4f}<floor_m={floor_val:.4f}",
            "contact_guard": guard,
            "min_sweep_clearance_m": bad_clr,
        }

    raw_bounds = caps.get("joint_bounds") if isinstance(caps, Mapping) else None
    active_bounds: dict[str, Sequence[float]] | None = None
    if isinstance(raw_bounds, Mapping):
        filtered = {
            str(k): v for k, v in raw_bounds.items()
            if isinstance(k, str) and k.startswith(f"{side}_joint")
        }
        if filtered:
            active_bounds = filtered

    action: dict[str, Any] = {"kind": "follow_path", "frame": "base_link", "waypoints": [waypoint]}
    if guard is not None:
        action["contact_stop"] = guard
    ok_prev, why_prev = evo.preview_safe(action, label=f"{side}_touchdown_preview", joint_bounds=active_bounds)
    if not ok_prev:
        return {"ok": False, "reason": why_prev or "preview_refused", "contact_guard": guard}
    if preview_only:
        return {
            "ok": True,
            "reason": "preview_ok",
            "waypoint": waypoint,
            "contact_guard": guard,
            "min_sweep_clearance_m": min_sweep,
        }

    receipt = evo.follow_path(
        "base_link", [waypoint], contact_stop=guard, wait_timeout_s=wait_timeout_s,
    )
    if err := verify_contact_receipt(receipt, guard, allow_contact=not gather):
        return {"ok": False, "reason": err, "receipt": receipt}

    fk = evo.context.value("evo_fk", links=[f"{side}_palm"])
    poses = fk.get("poses", fk) if isinstance(fk, Mapping) else {}
    palm = poses[f"{side}_palm"]
    contact_hit = receipt.get("reason") == "contact_detected"
    why, height, err_m, nip_err_m = seating_endpoint(
        waypoint[side], palm["position"], palm["quaternion_xyzw"],
        profile, plane.origin, plane.normal,
        limit=lateral_limit_m, floor=floor_val,
        max_normal_above_m=max_normal_above_m, contact_detected=contact_hit,
    )
    delta = np.asarray(palm["position"], dtype=np.float64) - np.asarray(waypoint[side]["position"], dtype=np.float64)
    effective_above = (
        (DEFAULT_SEATING_NORMAL_ABOVE_M if contact_hit else float(lateral_limit_m))
        if max_normal_above_m is None
        else float(max_normal_above_m)
    )
    _, lat_m, norm_m = plane_error_within(delta, plane.normal, lateral_limit_m, effective_above)
    return {
        "ok": not why,
        "reason": why,
        "hand_clearance_m": height,
        "min_sweep_clearance_m": min_sweep,
        "palm_error_m": err_m,
        "nip_error_m": nip_err_m,
        "palm_lateral_error_m": lat_m,
        "palm_normal_offset_m": norm_m,
        "contact_guard": guard,
        "contact_detected": contact_hit,
        "contact_stop": receipt.get("contact_stop"),
        "actual_palm": palm,
        "receipt": receipt,
    }
