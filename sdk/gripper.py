"""CAD-derived OpenArm parallel-jaw end-effector profiles and whole-hand table clearance.

Shared across all manipulation tasks inside agent workspaces (``api.gripper``) and offline
tests (``sdk.gripper``). Immutable CAD bounding boxes live in sibling ``gripper_profiles.json``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .geometry import is_finite_number, quat_to_rotation_matrix, rotation_matrix_to_quat_xyzw, unit_vector

DEFAULT_GRIPPER_PROFILE = "openarm_fine_tip"


@dataclass(frozen=True)
class SelfMaskBox:
    """Axis-aligned box in the ``palm`` frame with linear aperture displacement."""

    name: str
    part_type: str  # "pad" | "metal" | "carriage"
    closed_min_m: np.ndarray
    closed_max_m: np.ndarray
    opening_translation_per_unit_m: np.ndarray

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SelfMaskBox:
        lo = np.asarray(data["closed_min_m"], dtype=np.float64).reshape(3).copy()
        hi = np.asarray(data["closed_max_m"], dtype=np.float64).reshape(3).copy()
        motion = np.asarray(data["opening_translation_per_unit_m"], dtype=np.float64).reshape(3).copy()
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(motion).all()):
            raise ValueError(f"Non-finite self_mask box values for {data.get('name')!r}")
        if np.any(lo >= hi):
            raise ValueError(f"Invalid self_mask box bounds for {data.get('name')!r}")
        part_type = str(data["part_type"])
        if part_type not in ("pad", "metal", "carriage"):
            raise ValueError(f"Unknown self_mask part_type: {part_type!r}")
        for arr in (lo, hi, motion):
            arr.setflags(write=False)
        return cls(
            name=str(data["name"]),
            part_type=part_type,
            closed_min_m=lo,
            closed_max_m=hi,
            opening_translation_per_unit_m=motion,
        )


@dataclass(frozen=True)
class OpenArmProfile:
    """CAD-derived OpenArm parallel-jaw end-effector geometry in Evo v3 ``palm`` frame."""

    name: str
    slide_travel_m: float
    full_aperture_m: float
    joint_open_rad: float
    joint_closed_rad: float
    joint_open_margin_rad: float
    nip_in_palm_m: np.ndarray
    pad_face_vertices_in_palm_m: np.ndarray
    self_mask_boxes_in_palm: tuple[SelfMaskBox, ...]

    @classmethod
    def from_dict(cls, name: str, data: Mapping[str, Any]) -> OpenArmProfile:
        for key in ("slide_travel_m", "full_aperture_m", "joint_open_rad", "joint_closed_rad", "joint_open_margin_rad"):
            if not is_finite_number(data[key]):
                raise ValueError(f"Invalid {key} in OpenArm profile {name!r}")
        travel = float(data["slide_travel_m"])
        full_ap = float(data["full_aperture_m"])
        j_open = float(data["joint_open_rad"])
        j_closed = float(data["joint_closed_rad"])
        j_margin = float(data["joint_open_margin_rad"])
        if travel <= 0.0 or full_ap <= 0.0 or abs(full_ap - 2.0 * travel) > 1e-4:
            raise ValueError(f"Inconsistent travel/aperture in OpenArm profile {name!r}")
        if j_margin < 0.0 or j_open + j_margin >= j_closed:
            raise ValueError(f"Expected joint_open_rad + margin < joint_closed_rad in profile {name!r}")
        nip = np.asarray(data["nip_in_palm_m"], dtype=np.float64).reshape(3).copy()
        verts = np.asarray(data["pad_face_vertices_in_palm_m"], dtype=np.float64).copy()
        if not np.isfinite(nip).all():
            raise ValueError(f"Non-finite nip_in_palm_m in profile {name!r}")
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3 or not np.isfinite(verts).all():
            raise ValueError(f"Invalid pad_face_vertices_in_palm_m in profile {name!r}")
        boxes = tuple(SelfMaskBox.from_dict(b) for b in data["self_mask_boxes_in_palm"])
        if not boxes:
            raise ValueError(f"OpenArm profile {name!r} requires at least one self_mask box")
        nip.setflags(write=False)
        verts.setflags(write=False)
        return cls(
            name=name,
            slide_travel_m=travel,
            full_aperture_m=full_ap,
            joint_open_rad=j_open,
            joint_closed_rad=j_closed,
            joint_open_margin_rad=j_margin,
            nip_in_palm_m=nip,
            pad_face_vertices_in_palm_m=verts,
            self_mask_boxes_in_palm=boxes,
        )

    def opening_fraction_to_joint_rad(self, opening_fraction: float) -> float:
        """Map dimensionless opening fraction in ``[0, 1]`` to Evo v3 ``finger_joint1`` rad."""
        frac = float(np.clip(opening_fraction, 0.0, 1.0))
        raw = self.joint_closed_rad + frac * (self.joint_open_rad - self.joint_closed_rad)
        safe_open = self.joint_open_rad + self.joint_open_margin_rad
        return float(np.clip(raw, safe_open, self.joint_closed_rad))

    def joint_rad_to_opening_fraction(self, joint_rad: float) -> float:
        """Map measured Evo v3 ``finger_joint1`` rad to opening fraction in ``[0, 1]``."""
        span = self.joint_closed_rad - self.joint_open_rad
        if abs(span) < 1e-9:
            return 0.0
        return float(np.clip((self.joint_closed_rad - float(joint_rad)) / span, 0.0, 1.0))

    def aperture_m_to_opening_fraction(self, aperture_m: float) -> float:
        return float(np.clip(float(aperture_m) / self.full_aperture_m, 0.0, 1.0))

    def opening_fraction_to_aperture_m(self, opening_fraction: float) -> float:
        return float(np.clip(opening_fraction, 0.0, 1.0)) * self.full_aperture_m

    def palm_position_from_nip(self, nip_pos_base: Any, palm_quat_xyzw: Any) -> np.ndarray:
        """Solve ``palm`` origin in ``base_link`` that places the OpenArm nip at ``nip_pos_base``."""
        nip = np.asarray(nip_pos_base, dtype=np.float64).reshape(3)
        rot = quat_to_rotation_matrix(palm_quat_xyzw)
        return nip - rot @ self.nip_in_palm_m

    def nip_position_from_palm(self, palm_pos_base: Any, palm_quat_xyzw: Any) -> np.ndarray:
        """Forward map from ``palm`` pose in ``base_link`` to OpenArm nip center."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3)
        rot = quat_to_rotation_matrix(palm_quat_xyzw)
        return palm + rot @ self.nip_in_palm_m

    def pad_min_height_offset(self, palm_quat_xyzw: Any, table_normal: Any) -> float:
        """Lowest pad face offset along the table normal over the entire jaw travel."""
        rot = quat_to_rotation_matrix(palm_quat_xyzw)
        n_palm = rot.T @ unit_vector(table_normal, 3)
        closed = float(np.min(self.pad_face_vertices_in_palm_m @ n_palm))
        return closed - self.slide_travel_m * abs(float(n_palm[1]))

    def hand_min_height_offset(self, palm_quat_xyzw: Any, table_normal: Any) -> float:
        """Lowest point swept by the pads, finger metal and housing as the jaws move."""
        n = quat_to_rotation_matrix(palm_quat_xyzw).T @ unit_vector(table_normal, 3)
        low = self.pad_min_height_offset(palm_quat_xyzw, table_normal)
        for box in self.self_mask_boxes_in_palm:
            closed = float(np.minimum(box.closed_min_m * n, box.closed_max_m * n).sum())
            travel = float(box.opening_translation_per_unit_m @ n)
            low = min(low, closed + min(0.0, travel))
        return low

    def hand_min_table_clearance(
        self, palm_pos_base: Any, palm_quat_xyzw: Any, table_origin: Any, table_normal: Any,
    ) -> float:
        """Lower bound on whole-hand CAD clearance above the table across full jaw travel."""
        n = unit_vector(table_normal, 3)
        height = float((np.asarray(palm_pos_base, dtype=np.float64) - np.asarray(table_origin, dtype=np.float64)) @ n)
        return height + self.hand_min_height_offset(palm_quat_xyzw, n)

    def pad_min_table_clearance(
        self, palm_pos_base: Any, palm_quat_xyzw: Any, table_origin: Any, table_normal: Any,
    ) -> float:
        """Lower bound on pad face clearance over the full range of jaw openings."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3)
        origin = np.asarray(table_origin, dtype=np.float64).reshape(3)
        normal = unit_vector(table_normal, 3)
        return float((palm - origin) @ normal) + self.pad_min_height_offset(palm_quat_xyzw, normal)

    def enforce_pad_clearance_floor(
        self, palm_pos_base: Any, palm_quat_xyzw: Any, table_origin: Any, table_normal: Any, min_clearance_m: float,
    ) -> np.ndarray:
        """Lift ``palm_pos_base`` along ``table_normal`` if any part of the hand dips below the floor."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3).copy()
        normal = unit_vector(table_normal, 3)
        clearance = self.hand_min_table_clearance(palm, palm_quat_xyzw, table_origin, normal)
        if clearance < float(min_clearance_m):
            palm = palm + (float(min_clearance_m) - clearance) * normal
        return palm

    def read_openings(self, status: Mapping[str, Any]) -> tuple[float, float]:
        """Read fresh ``(left, right)`` opening fractions in ``[0, 1]`` from ``evo_status``."""
        if status.get("feedback_fresh") is not True:
            raise ValueError("robot_feedback_not_fresh")
        pos = (status.get("state") or {}).get("positions")
        if not isinstance(pos, Mapping):
            raise ValueError("missing_finger_positions")
        readings: list[float] = []
        for joint in ("left_finger_joint1", "right_finger_joint1"):
            angle = pos.get(joint)
            if not is_finite_number(angle):
                raise ValueError(f"missing_or_invalid_finger_joint:{joint}")
            val = float(angle)
            if not self.joint_open_rad - 1e-3 <= val <= self.joint_closed_rad + 1e-3:
                raise ValueError(f"out_of_range_finger_joint:{joint}")
            readings.append(self.joint_rad_to_opening_fraction(val))
        return readings[0], readings[1]

    def grasp_aperture_error(
        self, status: Mapping[str, Any], max_grasp_aperture_m: float = 0.03, *, sides: tuple[str, ...] = ("left", "right"),
    ) -> str | None:
        """Verify both retained and measured finger targets indicate a closed grasp."""
        if not is_finite_number(max_grasp_aperture_m) or float(max_grasp_aperture_m) < 0.0:
            raise ValueError("max_grasp_aperture_m must be finite and non-negative")
        if status.get("feedback_fresh") is not True:
            return "robot_feedback_not_fresh"
        measured = (status.get("state") or {}).get("positions") or {}
        retained = status.get("retained_grips") or {}
        for side in sides:
            joint = f"{side}_finger_joint1"
            for src, vals in (("retained", retained), ("measured", measured)):
                angle = vals.get(joint)
                if angle is None or not is_finite_number(angle):
                    return f"missing_or_invalid_{src}_grip:{side}"
                val = float(angle)
                if not self.joint_open_rad <= val <= self.joint_closed_rad:
                    return f"missing_or_invalid_{src}_grip:{side}"
                if self.opening_fraction_to_aperture_m(self.joint_rad_to_opening_fraction(val)) > float(max_grasp_aperture_m):
                    return f"open_{src}_grip:{side}"
        return None


def load_gripper_profiles(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Load read-only CAD gripper profile tables from sibling ``gripper_profiles.json``."""
    target = Path(path) if path is not None else Path(__file__).resolve().with_name("gripper_profiles.json")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {target}")
    return raw


def load_gripper_profile(
    name: str = DEFAULT_GRIPPER_PROFILE,
    *,
    path: str | Path | None = None,
) -> OpenArmProfile:
    """Resolve an ``OpenArmProfile`` from sibling ``gripper_profiles.json``."""
    profiles = load_gripper_profiles(path)
    if name not in profiles:
        raise KeyError(f"Unknown gripper_profile {name!r}; available: {sorted(profiles)}")
    return OpenArmProfile.from_dict(name, profiles[name])


def _rodrigues(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-12:
        return vec
    k = unit_vector(axis, 3)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return vec * c + np.cross(k, vec) * s + k * float(np.dot(k, vec)) * (1.0 - c)


def build_grasp_palm_quat(
    approach_dir_base: Any,
    jaw_open_axis_base: Any,
    table_normal_base: Any,
    *,
    pitch_down_rad: float,
    yaw_offset_rad: float = 0.0,
    roll_offset_rad: float = 0.0,
    up_hint_base: Any | None = None,
) -> np.ndarray:
    """Build a right-handed ``palm`` XYZW quaternion for symmetric OpenArm tabletop grasping.

    In Evo v3's ``palm`` frame ``+Z`` points distally toward the fingertips, ``+Y`` is the
    symmetric jaw-opening axis, and ``+X`` aligns with ``up_hint_base`` (table normal by
    default) so the wrist camera stays upright near J5=0 and fine-tip pads sit below.
    """
    n_hat = unit_vector(table_normal_base, 3)
    a_raw = np.asarray(approach_dir_base, dtype=np.float64).reshape(3)
    a_tan = unit_vector(a_raw - float(a_raw @ n_hat) * n_hat, 3)
    if abs(yaw_offset_rad) > 1e-12:
        a_tan = unit_vector(_rodrigues(a_tan, n_hat, float(yaw_offset_rad)), 3)
    pitch = float(np.clip(pitch_down_rad, math.radians(-10.0), math.radians(85.0)))
    z_axis = unit_vector(math.cos(pitch) * a_tan - math.sin(pitch) * n_hat, 3)

    y_raw = np.asarray(jaw_open_axis_base, dtype=np.float64).reshape(3)
    if abs(yaw_offset_rad) > 1e-12:
        y_raw = _rodrigues(y_raw, n_hat, float(yaw_offset_rad))
    y_orth = y_raw - float(y_raw @ z_axis) * z_axis
    if float(np.linalg.norm(y_orth)) < 1e-6:
        y_orth = np.cross(n_hat, z_axis)
    y_axis = unit_vector(y_orth, 3)
    x_axis = unit_vector(np.cross(y_axis, z_axis), 3)
    hint = unit_vector(up_hint_base, 3) if up_hint_base is not None else n_hat
    dot_hint = float(x_axis @ hint)
    if dot_hint < -1e-6 or (abs(dot_hint) <= 1e-6 and float(x_axis @ n_hat) < 0.0):
        y_axis = -y_axis
        x_axis = -x_axis
    if abs(roll_offset_rad) > 1e-12:
        x_axis = unit_vector(_rodrigues(x_axis, z_axis, float(roll_offset_rad)), 3)
    y_axis = unit_vector(np.cross(z_axis, x_axis), 3)
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return np.asarray(rotation_matrix_to_quat_xyzw(rot), dtype=np.float64)
