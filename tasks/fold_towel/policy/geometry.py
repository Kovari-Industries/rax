"""Embodied OpenArm parallel-jaw kinematics, CAD clearance floor, and self-mask geometry.

All coordinates use Evo v3 conventions: ``base_link`` world frame, XYZW unit
quaternions, and ``left_palm`` / ``right_palm`` end-effector frames. Immutable
CAD gripper tables live in sibling ``gripper_profiles.json``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def normalize_quat_xyzw(q: Any) -> np.ndarray:
    """Return a canonical unit XYZW quaternion with nonnegative scalar ``w``."""
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Invalid quaternion norm")
    arr = arr / norm
    if arr[3] < 0.0:
        arr = -arr
    return arr


def quat_xyzw_to_rot(q: Any) -> np.ndarray:
    """Convert unit XYZW quaternion to a 3x3 SO(3) rotation matrix."""
    qx, qy, qz, qw = normalize_quat_xyzw(q).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def rot_to_quat_xyzw(rot: Any) -> np.ndarray:
    """Convert a 3x3 SO(3) rotation matrix to a canonical unit XYZW quaternion."""
    m = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] >= m[1, 1] and m[0, 0] >= m[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12))
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] >= m[2, 2]:
        s = 2.0 * math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12))
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12))
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    return normalize_quat_xyzw([qx, qy, qz, qw])


def slerp_xyzw(q0: Any, q1: Any, u: float) -> np.ndarray:
    """Spherical linear interpolation between two XYZW unit quaternions."""
    a = normalize_quat_xyzw(q0)
    b = normalize_quat_xyzw(q1)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    t = float(np.clip(u, 0.0, 1.0))
    if dot > 0.9995:
        return normalize_quat_xyzw((1.0 - t) * a + t * b)
    theta_0 = math.acos(min(1.0, max(-1.0, dot)))
    sin_0 = math.sin(theta_0)
    w0 = math.sin((1.0 - t) * theta_0) / sin_0
    w1 = math.sin(t * theta_0) / sin_0
    return normalize_quat_xyzw(w0 * a + w1 * b)


def unit_vec3(v: Any) -> np.ndarray:
    """Validate and normalize a 3-D vector."""
    arr = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Zero-length or non-finite 3-vector")
    return arr / norm


def pose_to_se3(pose: Mapping[str, Any] | np.ndarray | Sequence[Any]) -> np.ndarray:
    """Convert ``{position, quaternion_xyzw}`` or a 4x4 array to float64 SE(3)."""
    if isinstance(pose, Mapping):
        pos = np.asarray(pose["position"], dtype=np.float64).reshape(3)
        rot = quat_xyzw_to_rot(pose["quaternion_xyzw"])
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = pos
        return mat
    mat = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(mat).all():
        raise ValueError("Non-finite SE(3) matrix")
    return mat


def se3_to_pose(mat: np.ndarray) -> dict[str, list[float]]:
    """Convert a 4x4 SE(3) matrix to Evo ``{position, quaternion_xyzw}`` dict."""
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    return {
        "position": [float(v) for v in arr[:3, 3]],
        "quaternion_xyzw": [float(v) for v in rot_to_quat_xyzw(arr[:3, :3])],
    }


def invert_se3(mat: np.ndarray) -> np.ndarray:
    """Exact rigid inverse of a 4x4 SE(3) transform."""
    arr = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    rot_t = arr[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ arr[:3, 3])
    return inv


def world_to_local_xy(xy: np.ndarray, mid_xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Transform XY coordinates into the cloth SE(2) local frame.

    Matches ``neon-v4-apex``: ``yaw = atan2(L_x - R_x, L_y - R_y)`` so local
    ``+Y`` points along the ``R -> L`` hem vector ``(sin(yaw), cos(yaw))`` and
    local ``+X`` points forward perpendicular to the hem ``(cos(yaw), -sin(yaw))``.
    """
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    d = np.asarray(xy, dtype=np.float64) - np.asarray(mid_xy, dtype=np.float64)
    xl = d[..., 0] * c - d[..., 1] * s
    yl = d[..., 0] * s + d[..., 1] * c
    return np.stack([xl, yl], axis=-1)


def local_to_world_xy(xy_local: np.ndarray, mid_xy: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Inverse of ``world_to_local_xy``."""
    c = math.cos(float(yaw_rad))
    s = math.sin(float(yaw_rad))
    xyl = np.asarray(xy_local, dtype=np.float64)
    mid = np.asarray(mid_xy, dtype=np.float64)
    xw = xyl[..., 0] * c + xyl[..., 1] * s + mid[..., 0]
    yw = -xyl[..., 0] * s + xyl[..., 1] * c + mid[..., 1]
    return np.stack([xw, yw], axis=-1)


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
        lo = np.asarray(data["closed_min_m"], dtype=np.float64).reshape(3)
        hi = np.asarray(data["closed_max_m"], dtype=np.float64).reshape(3)
        if np.any(lo >= hi):
            raise ValueError(f"Invalid self_mask box bounds for {data.get('name')!r}")
        motion = np.asarray(data["opening_translation_per_unit_m"], dtype=np.float64).reshape(3)
        part_type = str(data["part_type"])
        if part_type not in ("pad", "metal", "carriage"):
            raise ValueError(f"Unknown self_mask part_type: {part_type!r}")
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
        travel = float(data["slide_travel_m"])
        full_ap = float(data["full_aperture_m"])
        j_open = float(data["joint_open_rad"])
        j_closed = float(data["joint_closed_rad"])
        j_margin = float(data["joint_open_margin_rad"])
        if travel <= 0.0 or full_ap <= 0.0 or abs(full_ap - 2.0 * travel) > 1e-4:
            raise ValueError(f"Inconsistent travel/aperture in OpenArm profile {name!r}")
        if j_open >= j_closed:
            raise ValueError(f"Expected joint_open_rad < joint_closed_rad in profile {name!r}")
        nip = np.asarray(data["nip_in_palm_m"], dtype=np.float64).reshape(3)
        verts = np.asarray(data["pad_face_vertices_in_palm_m"], dtype=np.float64)
        if verts.ndim != 2 or verts.shape[1] != 3 or len(verts) < 3:
            raise ValueError(f"Invalid pad_face_vertices_in_palm_m in profile {name!r}")
        boxes = tuple(SelfMaskBox.from_dict(b) for b in data["self_mask_boxes_in_palm"])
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
        rot = quat_xyzw_to_rot(palm_quat_xyzw)
        return nip - rot @ self.nip_in_palm_m

    def nip_position_from_palm(self, palm_pos_base: Any, palm_quat_xyzw: Any) -> np.ndarray:
        """Forward map from ``palm`` pose in ``base_link`` to OpenArm nip center."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3)
        rot = quat_xyzw_to_rot(palm_quat_xyzw)
        return palm + rot @ self.nip_in_palm_m

    def pad_min_height_offset(self, palm_quat_xyzw: Any, table_normal: Any) -> float:
        """Lowest pad face offset along the table normal over the entire jaw travel."""
        rot = quat_xyzw_to_rot(palm_quat_xyzw)
        n_palm = rot.T @ unit_vec3(table_normal)
        # The two pad faces translate in opposite directions along palm Y.
        # Bound the entire opening sweep, including release at a rolled wrist.
        closed = float(np.min(self.pad_face_vertices_in_palm_m @ n_palm))
        return closed - self.slide_travel_m * abs(float(n_palm[1]))

    def hand_min_height_offset(self, palm_quat_xyzw: Any, table_normal: Any) -> float:
        """Lowest point swept by the pads, finger metal and housing as the jaws move."""
        n = quat_xyzw_to_rot(palm_quat_xyzw).T @ unit_vec3(table_normal)
        low = self.pad_min_height_offset(palm_quat_xyzw, table_normal)
        for box in self.self_mask_boxes_in_palm:
            closed = float(np.minimum(box.closed_min_m * n, box.closed_max_m * n).sum())
            travel = float(box.opening_translation_per_unit_m @ n)
            low = min(low, closed + min(0.0, travel))
        return low

    def hand_min_table_clearance(
        self, palm_pos_base: Any, palm_quat_xyzw: Any, table_origin: Any, table_normal: Any,
    ) -> float:
        n = unit_vec3(table_normal)
        height = float((np.asarray(palm_pos_base) - np.asarray(table_origin)) @ n)
        return height + self.hand_min_height_offset(palm_quat_xyzw, n)

    def pad_min_table_clearance(
        self,
        palm_pos_base: Any,
        palm_quat_xyzw: Any,
        table_origin: Any,
        table_normal: Any,
    ) -> float:
        """Lower bound on pad face clearance over the full range of jaw openings."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3)
        origin = np.asarray(table_origin, dtype=np.float64).reshape(3)
        normal = unit_vec3(table_normal)
        return float((palm - origin) @ normal) + self.pad_min_height_offset(palm_quat_xyzw, normal)

    def enforce_pad_clearance_floor(
        self,
        palm_pos_base: Any,
        palm_quat_xyzw: Any,
        table_origin: Any,
        table_normal: Any,
        min_clearance_m: float,
    ) -> np.ndarray:
        """Lift ``palm_pos_base`` along ``table_normal`` if any part of the hand dips below the floor."""
        palm = np.asarray(palm_pos_base, dtype=np.float64).reshape(3).copy()
        normal = unit_vec3(table_normal)
        clearance = self.hand_min_table_clearance(palm, palm_quat_xyzw, table_origin, normal)
        if clearance < float(min_clearance_m):
            palm = palm + (float(min_clearance_m) - clearance) * normal
        return palm

    def read_openings(self, status: Mapping[str, Any]) -> tuple[float, float]:
        """Read ``(left, right)`` opening fractions in ``[0, 1]`` from ``evo_status``."""
        pos = (status.get("state") or {}).get("positions") or {}
        return (
            self.joint_rad_to_opening_fraction(float(pos.get("left_finger_joint1", self.joint_closed_rad))),
            self.joint_rad_to_opening_fraction(float(pos.get("right_finger_joint1", self.joint_closed_rad))),
        )

    def grasp_aperture_error(
        self, status: Mapping[str, Any], max_grasp_aperture_m: float, *, sides: tuple[str, ...] = ("left", "right"),
    ) -> str | None:
        """Verify both retained and measured finger targets indicate a closed grasp."""
        if status.get("feedback_fresh") is not True:
            return "robot_feedback_not_fresh"
        measured = (status.get("state") or {}).get("positions") or {}
        retained = status.get("retained_grips") or {}
        for side in sides:
            joint = f"{side}_finger_joint1"
            for src, vals in (("retained", retained), ("measured", measured)):
                angle = vals.get(joint)
                if not isinstance(angle, (float, int)) or not self.joint_open_rad <= angle <= self.joint_closed_rad:
                    return f"missing_or_invalid_{src}_grip:{side}"
                if self.opening_fraction_to_aperture_m(self.joint_rad_to_opening_fraction(angle)) > max_grasp_aperture_m:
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
    name: str,
    *,
    params: Mapping[str, Any] | None = None,
    path: str | Path | None = None,
) -> OpenArmProfile:
    """Resolve an ``OpenArmProfile`` from ``gripper_profiles.json`` (or an explicit override in ``params``)."""
    profiles = (params or {}).get("gripper_profiles")
    if not isinstance(profiles, Mapping) or name not in profiles:
        profiles = load_gripper_profiles(path)
    if name not in profiles:
        raise KeyError(f"Unknown gripper_profile {name!r}; available: {sorted(profiles)}")
    return OpenArmProfile.from_dict(name, profiles[name])


def _rodrigues(vec: np.ndarray, axis: np.ndarray, angle_rad: float) -> np.ndarray:
    if abs(angle_rad) < 1e-12:
        return vec
    k = unit_vec3(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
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
    """Build a right-handed ``palm`` orientation for symmetric OpenArm parallel-jaw grasping.

    In Evo v3's ``palm`` frame:
    - ``+Z`` points distally toward the fingertips.
    - ``+Y`` is the symmetric jaw-opening axis (left finger opens along ``+Y``,
      right finger along ``-Y``).
    - ``+X`` completes the right-handed triad (``+Y x +Z``).

    ``approach_dir_base`` is projected tangent to ``table_normal_base``, optionally
    rotated by ``yaw_offset_rad`` about ``table_normal_base``, and pitched downward
    by ``pitch_down_rad`` (supporting shallow to steep top-down grasps up to 85 deg)
    toward ``-table_normal_base``. Optional ``roll_offset_rad`` rotates about ``+Z``.
    """
    n_hat = unit_vec3(table_normal_base)
    a_raw = np.asarray(approach_dir_base, dtype=np.float64).reshape(3)
    a_tan = a_raw - float(a_raw @ n_hat) * n_hat
    a_tan = unit_vec3(a_tan)
    if abs(yaw_offset_rad) > 1e-12:
        a_tan = unit_vec3(_rodrigues(a_tan, n_hat, float(yaw_offset_rad)))
    pitch = float(np.clip(pitch_down_rad, math.radians(-10.0), math.radians(85.0)))
    z_axis = unit_vec3(math.cos(pitch) * a_tan - math.sin(pitch) * n_hat)

    y_raw = np.asarray(jaw_open_axis_base, dtype=np.float64).reshape(3)
    if abs(yaw_offset_rad) > 1e-12:
        y_raw = _rodrigues(y_raw, n_hat, float(yaw_offset_rad))
    y_orth = y_raw - float(y_raw @ z_axis) * z_axis
    if float(np.linalg.norm(y_orth)) < 1e-6:
        y_orth = np.cross(n_hat, z_axis)
    y_axis = unit_vec3(y_orth)
    x_axis = unit_vec3(np.cross(y_axis, z_axis))
    # OpenArm jaws are symmetric along +-Y; keep palm +X aligned with up_hint (table normal
    # by default) so the wrist stays right-side up near J5=0, keeping the wrist camera above
    # the hand and fine-tip pads below.
    hint = unit_vec3(up_hint_base) if up_hint_base is not None else n_hat
    dot_hint = float(x_axis @ hint)
    if dot_hint < -1e-6 or (abs(dot_hint) <= 1e-6 and float(x_axis @ n_hat) < 0.0):
        y_axis = -y_axis
        x_axis = -x_axis
    if abs(roll_offset_rad) > 1e-12:
        x_axis = unit_vec3(_rodrigues(x_axis, z_axis, float(roll_offset_rad)))
    # Re-orthogonalize y_axis to guarantee det(R) == +1.
    y_axis = unit_vec3(np.cross(z_axis, x_axis))
    rot = np.column_stack([x_axis, y_axis, z_axis])
    return rot_to_quat_xyzw(rot)


def _box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    xs = (lo[0], hi[0])
    ys = (lo[1], hi[1])
    zs = (lo[2], hi[2])
    return np.array(
        [[x, y, z] for x in xs for y in ys for z in zs],
        dtype=np.float64,
    )


_BOX_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 4),
    (1, 3), (1, 5),
    (2, 3), (2, 6),
    (3, 7),
    (4, 5), (4, 6),
    (5, 7),
    (6, 7),
)


def _clip_box_front(corners_cam: np.ndarray, min_z_m: float) -> np.ndarray:
    """Keep box corners in front of ``min_z_m`` plus edge-plane intersections."""
    pts: list[np.ndarray] = [p for p in corners_cam if p[2] >= min_z_m]
    for i, j in _BOX_EDGES:
        a, b = corners_cam[i], corners_cam[j]
        if (a[2] >= min_z_m) != (b[2] >= min_z_m):
            denom = b[2] - a[2]
            if abs(denom) > 1e-9:
                t = (min_z_m - a[2]) / denom
                hit = a + t * (b - a)
                # Roundoff just below the clipping plane drops a whole edge
                # in the subsequent >= min_z_m projection test.
                hit[2] = min_z_m
                pts.append(hit)
    if not pts:
        return np.empty((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def project_optical_points_distorted(
    points_cam: np.ndarray,
    k_mat: np.ndarray,
    distortion: np.ndarray,
    distortion_model: str | None,
    *,
    min_z_m: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Project optical-frame points using OpenCV pinhole, plumb_bob, rational, or fisheye model."""
    pts = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= float(min_z_m))
    uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
    if not np.any(valid):
        return uv, valid
    k = np.asarray(k_mat, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    zero = np.zeros(3, dtype=np.float64)
    if distortion_model == "equidistant" and dist.size == 4:
        proj, _ = cv2.fisheye.projectPoints(
            pts[valid].reshape(-1, 1, 3), zero, zero, k, dist
        )
        uv[valid] = proj.reshape(-1, 2)
    else:
        d_use = dist if dist.size in (0, 4, 5, 8, 12, 14) else np.zeros(5, dtype=np.float64)
        proj, _ = cv2.projectPoints(pts[valid], zero, zero, k, d_use)
        uv[valid] = proj.reshape(-1, 2)
    valid &= np.isfinite(uv).all(axis=1)
    return uv, valid


def project_self_mask_polygons(
    profile: OpenArmProfile,
    opening_fraction: float,
    *,
    palm_se3_in_base: np.ndarray,
    camera_to_base_se3: np.ndarray,
    k_mat: np.ndarray,
    distortion: np.ndarray,
    distortion_model: str | None,
    image_hw: tuple[int, int],
    margin_px: float = 2.0,
    min_z_m: float = 0.01,
) -> list[dict[str, Any]]:
    """Project dynamic aperture-aware OpenArm CAD boxes into a calibrated camera image."""
    h, w = int(image_hw[0]), int(image_hw[1])
    op = float(np.clip(opening_fraction, 0.0, 1.0))
    t_opt_palm = invert_se3(camera_to_base_se3) @ np.asarray(palm_se3_in_base, dtype=np.float64)
    rot_op = t_opt_palm[:3, :3]
    trans_op = t_opt_palm[:3, 3]

    polygons: list[dict[str, Any]] = []
    for box in profile.self_mask_boxes_in_palm:
        shift = op * box.opening_translation_per_unit_m
        corners_palm = _box_corners(box.closed_min_m + shift, box.closed_max_m + shift)
        corners_cam = corners_palm @ rot_op.T + trans_op
        front = _clip_box_front(corners_cam, min_z_m=min_z_m)
        if len(front) < 3:
            continue
        uv, valid = project_optical_points_distorted(
            front, k_mat, distortion, distortion_model, min_z_m=min_z_m
        )
        pts = uv[valid]
        if len(pts) < 3:
            continue
        hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        if len(hull) < 3:
            continue
        if margin_px > 0.0:
            center = hull.mean(axis=0)
            vec = hull - center
            norms = np.linalg.norm(vec, axis=1, keepdims=True)
            hull = hull + np.where(norms > 1e-6, vec / np.maximum(norms, 1e-6) * float(margin_px), 0.0)
        hull[:, 0] = np.clip(hull[:, 0], 0.0, float(w - 1))
        hull[:, 1] = np.clip(hull[:, 1], 0.0, float(h - 1))
        if (hull[:, 0].max() - hull[:, 0].min()) < 1.0 or (hull[:, 1].max() - hull[:, 1].min()) < 1.0:
            continue
        polygons.append({"name": box.name, "part_type": box.part_type,
                         "polygon_px": hull, "max_depth_m": float(corners_cam[:, 2].max())})
    return polygons
