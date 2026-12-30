"""NumPy-backed metric geometry, rigid-transform helpers, and geometric validators."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import math
from typing import Any

import numpy as np


def is_finite_number(value: Any) -> bool:
    """Return True for non-boolean real ints/floats (including NumPy scalars) that are finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def positive_number(value: Any, name: str) -> float:
    """Validate and return a finite positive float."""
    if not is_finite_number(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _reject_booleans(value: Any) -> None:
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or value.dtype == object:
            for item in value.flat:
                if not is_finite_number(item):
                    raise ValueError("expected finite numbers")
        return
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise ValueError("expected a numeric sequence")


def as_vector(value: Any, size: int = 3) -> np.ndarray:
    """Validate and return a finite 1-D float64 NumPy vector of length ``size``."""
    _reject_booleans(value)
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.shape[0] != size:
            raise ValueError(f"expected {size} finite coordinates")
        if value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"expected {size} finite coordinates")
        arr = value.astype(np.float64, copy=False)
    else:
        if not isinstance(value, Iterable):
            raise ValueError(f"expected {size} finite coordinates")
        items = tuple(value)
        if len(items) != size or not all(is_finite_number(v) for v in items):
            raise ValueError(f"expected {size} finite coordinates")
        arr = np.asarray(items, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"expected {size} finite coordinates")
    return arr


def as_matrix(value: Any, rows: int, cols: int) -> np.ndarray:
    """Validate and return a finite 2-D float64 NumPy matrix of shape ``(rows, cols)``."""
    _reject_booleans(value)
    if isinstance(value, np.ndarray):
        if value.shape != (rows, cols) or value.dtype == np.bool_ or not np.issubdtype(value.dtype, np.number):
            raise ValueError(f"expected a finite {rows}x{cols} matrix")
        arr = value.astype(np.float64, copy=False)
    else:
        if not isinstance(value, (list, tuple)) or len(value) != rows:
            raise ValueError(f"expected a finite {rows}x{cols} matrix")
        parsed_rows = []
        for row in value:
            if not isinstance(row, (list, tuple, np.ndarray)):
                raise ValueError(f"expected a finite {rows}x{cols} matrix")
            parsed_rows.append(as_vector(row, cols))
        arr = np.vstack(parsed_rows) if rows else np.empty((0, cols), dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"expected a finite {rows}x{cols} matrix")
    return arr


def unit_vector(value: Any, size: int = 3, *, tol: float = 1e-8) -> np.ndarray:
    """Validate and normalize a finite vector to unit Euclidean length."""
    arr = as_vector(value, size)
    length = float(np.linalg.norm(arr))
    if length < tol:
        raise ValueError("direction has zero length")
    return arr / length


def validate_unit_vector(value: Any, size: int, *, tol: float = 1e-3, label: str = "vector") -> tuple[bool, str]:
    """Check that ``value`` is a finite vector of length ``size`` with Euclidean norm ~1."""
    try:
        arr = as_vector(value, size)
    except ValueError:
        return False, f"expected {size} finite numbers for {label}"
    norm = float(np.linalg.norm(arr))
    if abs(norm - 1.0) > tol:
        return False, f"{label} is not unit length (norm = {norm:.6f})"
    return True, "ok"


def validate_so3(value: Any, *, tol: float = 1e-3) -> tuple[bool, str]:
    """Check that ``value`` is a proper right-handed 3x3 SO(3) rotation matrix."""
    try:
        rot = as_matrix(value, 3, 3)
    except ValueError:
        return False, "expected a finite 3x3 matrix"
    max_ortho = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    if max_ortho > tol:
        return False, f"not orthogonal (max |R^T R - I| = {max_ortho:.4g} > {tol})"
    det = float(np.linalg.det(rot))
    if abs(det - 1.0) > tol:
        return False, f"not proper right-handed SO(3) (det(R) = {det:+.4f}, expected +1)"
    return True, "ok"


def validate_se3(value: Any, *, tol: float = 1e-3, bottom_tol: float = 1e-6) -> tuple[bool, str]:
    """Check that ``value`` is a valid 4x4 SE(3) homogeneous transform."""
    try:
        mat = as_matrix(value, 4, 4)
    except ValueError:
        return False, "expected a finite 4x4 matrix"
    ok_r, msg_r = validate_so3(mat[:3, :3], tol=tol)
    if not ok_r:
        return False, f"upper-left 3x3 {msg_r}"
    bottom_err = float(np.max(np.abs(mat[3] - np.array([0.0, 0.0, 0.0, 1.0]))))
    if bottom_err > bottom_tol:
        return False, f"bottom row must be [0, 0, 0, 1] (got {mat[3].tolist()})"
    return True, "ok"


def is_rigid_matrix(value: Any, size: int, *, tol: float = 1e-3, bottom_tol: float = 1e-8) -> bool:
    """Return True if ``value`` is a proper 3x3 SO(3) or 4x4 SE(3) matrix (Frobenius orthogonality check)."""
    if size not in (3, 4):
        return False
    try:
        mat = as_matrix(value, size, size)
    except ValueError:
        return False
    if size == 4 and float(np.max(np.abs(mat[3] - np.array([0.0, 0.0, 0.0, 1.0])))) > bottom_tol:
        return False
    rot = mat[:3, :3]
    ortho_err = float(np.linalg.norm(rot.T @ rot - np.eye(3)))
    return float(np.linalg.det(rot)) > 0.99 and ortho_err <= tol


def validate_intrinsics(raw: Any) -> tuple[bool, str] | None:
    """Validate a 3x3 or flat 9-element upper-triangular camera matrix K.

    Returns ``None`` if ``raw`` does not look like a 3x3 or length-9 numeric array.
    """
    mat: np.ndarray | None = None
    try:
        mat = as_matrix(raw, 3, 3)
    except ValueError:
        try:
            mat = as_vector(raw, 9).reshape(3, 3)
        except ValueError:
            return None
    fx, fy = float(mat[0, 0]), float(mat[1, 1])
    if fx <= 0.0 or fy <= 0.0:
        return False, f"focal lengths must be positive (fx={fx}, fy={fy})"
    if (
        abs(float(mat[1, 0])) > 1e-6
        or abs(float(mat[2, 0])) > 1e-6
        or abs(float(mat[2, 1])) > 1e-6
        or abs(float(mat[2, 2]) - 1.0) > 1e-6
    ):
        return False, "expected upper-triangular camera matrix with bottom row [0, 0, 1]"
    return True, "ok"


def as_intrinsics(k: Any) -> np.ndarray:
    """Parse a strict pinhole 3x3 (or flat 9) camera intrinsics matrix."""
    arr = np.asarray(k, dtype=np.float64)
    if arr.shape not in ((9,), (3, 3)):
        raise ValueError("Expected a 3x3 camera matrix")
    arr = arr.reshape(3, 3)
    if arr[0, 1] != 0 or arr[1, 0] != 0 or not np.array_equal(arr[2], [0, 0, 1]):
        raise ValueError("Unsupported pinhole camera matrix")
    if not np.isfinite(arr).all() or min(float(arr[0, 0]), float(arr[1, 1])) <= 0:
        raise ValueError("Invalid camera intrinsics matrix k")
    return arr


def quat_to_rotation_matrix(quaternion_xyzw: Any, *, tol: float = 1e-3) -> np.ndarray:
    """Convert a unit XYZW quaternion into a 3x3 SO(3) rotation matrix."""
    q = as_vector(quaternion_xyzw, 4)
    norm = float(np.linalg.norm(q))
    if abs(norm - 1.0) > tol:
        raise ValueError("Expected a unit quaternion_xyzw")
    qx, qy, qz, qw = (q / norm).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quat_xyzw(rotation: Any, *, tol: float = 1e-3) -> list[float]:
    """Convert a proper 3x3 SO(3) rotation matrix into a canonical unit XYZW quaternion."""
    ok, msg = validate_so3(rotation, tol=tol)
    if not ok:
        raise ValueError(f"Expected a valid 3x3 SO(3) rotation matrix: {msg}")
    r = as_matrix(rotation, 3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        qw = 0.25 * s
        qx = (float(r[2, 1]) - float(r[1, 2])) / s
        qy = (float(r[0, 2]) - float(r[2, 0])) / s
        qz = (float(r[1, 0]) - float(r[0, 1])) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(r[0, 0]) - float(r[1, 1]) - float(r[2, 2])))
        qw = (float(r[2, 1]) - float(r[1, 2])) / s
        qx = 0.25 * s
        qy = (float(r[0, 1]) + float(r[1, 0])) / s
        qz = (float(r[0, 2]) + float(r[2, 0])) / s
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(r[1, 1]) - float(r[0, 0]) - float(r[2, 2])))
        qw = (float(r[0, 2]) - float(r[2, 0])) / s
        qx = (float(r[0, 1]) + float(r[1, 0])) / s
        qy = 0.25 * s
        qz = (float(r[1, 2]) + float(r[2, 1])) / s
    else:
        s = 2.0 * math.sqrt(max(0.0, 1.0 + float(r[2, 2]) - float(r[0, 0]) - float(r[1, 1])))
        qw = (float(r[1, 0]) - float(r[0, 1])) / s
        qx = (float(r[0, 2]) + float(r[2, 0])) / s
        qy = (float(r[1, 2]) + float(r[2, 1])) / s
        qz = 0.25 * s
    q = unit_vector([qx, qy, qz, qw], 4)
    if q[3] < 0.0:
        q = -q
    return [float(v) for v in q.tolist()]


def camera_look_at_pose(
    camera_pos: Any,
    target_pos: Any,
    *,
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build a 4x4 SE(3) ``T_base_from_cam`` with optical +Z pointing from ``camera_pos`` to ``target_pos``.

    Uses the standard OpenCV optical convention (+X right, +Y down, +Z forward) and falls back
    deterministically when looking nearly parallel to ``up_hint`` (e.g., straight down at a table).
    """
    cam = as_vector(camera_pos, 3)
    tgt = as_vector(target_pos, 3)
    z_ax = unit_vector(tgt - cam, 3)
    up = unit_vector(up_hint, 3)
    if abs(float(np.dot(z_ax, up))) > 0.999:
        fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(z_ax[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        up = fallback
    x_ax = unit_vector(np.cross(z_ax, up), 3)
    y_ax = unit_vector(np.cross(z_ax, x_ax), 3)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = x_ax
    mat[:3, 1] = y_ax
    mat[:3, 2] = z_ax
    mat[:3, 3] = cam
    return mat


def palm_target_for_camera_aim(
    camera_pos: Any,
    target_pos: Any,
    camera_in_palm: Mapping[str, Any] | np.ndarray | Sequence[Any],
    *,
    up_hint: Sequence[float] = (0.0, 0.0, 1.0),
    cone_tol_rad: float = 0.20,
    roll_tol_rad: float = 1.20,
) -> dict[str, list[float]]:
    """Compute a palm pose and palm-frame ``orientation_tolerance_rad`` that aims a wrist camera at ``target_pos``.

    Maps camera-frame aiming cone tolerance (``cone_tol_rad`` about optical X/Y) and free camera
    roll (``roll_tol_rad`` about optical Z) into target palm local axes so ``evo_ik`` can solve
    observation poses in one call without brute-forcing rigid quaternions.
    """
    for name, val in (("cone_tol_rad", cone_tol_rad), ("roll_tol_rad", roll_tol_rad)):
        if not is_finite_number(val) or float(val) < 0.0 or float(val) > math.pi + 1e-6:
            raise ValueError(f"{name} must be finite and in [0, pi]")
    t_base_cam = camera_look_at_pose(camera_pos, target_pos, up_hint=up_hint)
    t_palm_cam = pose_to_se3(camera_in_palm)
    t_base_palm = t_base_cam @ invert_se3(t_palm_cam)
    tol_cam = np.array(
        [min(math.pi, float(cone_tol_rad)), min(math.pi, float(cone_tol_rad)), min(math.pi, float(roll_tol_rad))],
        dtype=np.float64,
    )
    tol_palm = np.minimum(math.pi, np.abs(t_palm_cam[:3, :3]) @ tol_cam)
    return {
        "position": [round(float(v), 5) for v in t_base_palm[:3, 3].tolist()],
        "quaternion_xyzw": [round(float(v), 6) for v in rotation_matrix_to_quat_xyzw(t_base_palm[:3, :3])],
        "orientation_tolerance_rad": [round(float(v), 4) for v in tol_palm.tolist()],
    }


def rotate_vector(vector_xyz: Any, quaternion_xyzw: Any) -> np.ndarray:
    """Rotate a 3-D vector by a unit XYZW quaternion."""
    return quat_to_rotation_matrix(quaternion_xyzw) @ as_vector(vector_xyz, 3)


def slerp_quaternion(q0_xyzw: Any, q1_xyzw: Any, fraction: float) -> list[float]:
    """Spherical linear interpolation between two unit XYZW quaternions."""
    t = float(fraction)
    if not math.isfinite(t) or t < 0.0 or t > 1.0:
        raise ValueError("fraction must lie in [0, 1]")
    a = unit_vector(q0_xyzw, 4)
    b = unit_vector(q1_xyzw, 4)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = unit_vector(a + t * (b - a), 4)
    else:
        theta = math.acos(dot)
        sin_theta = math.sin(theta)
        out = (math.sin((1.0 - t) * theta) * a + math.sin(t * theta) * b) / sin_theta
        out = unit_vector(out, 4)
    return [float(x) for x in out.tolist()]


def pivot_pose_about_point(
    pose: Mapping[str, Any],
    pivot_point: Any,
    target_quaternion_xyzw: Any,
) -> dict[str, list[float]]:
    """Rotate a rigid pose to ``target_quaternion_xyzw`` while holding ``pivot_point`` fixed.

    ``pivot_point`` is given in the same world frame as ``pose`` (e.g. a held fingertip or
    cloth contact midpoint from ``evo_fk``) and treated as rigidly attached to ``pose``.
    """
    p0 = as_vector(pose["position"], 3)
    r0 = quat_to_rotation_matrix(pose["quaternion_xyzw"])
    q1 = unit_vector(target_quaternion_xyzw, 4)
    r1 = quat_to_rotation_matrix(q1)
    c = as_vector(pivot_point, 3)
    local_offset = r0.T @ (c - p0)
    p1 = c - r1 @ local_offset
    return {
        "position": [float(x) for x in p1.tolist()],
        "quaternion_xyzw": [float(x) for x in q1.tolist()],
    }


def contact_offset_in_palm(
    palm_pose: Mapping[str, Any],
    contact_point_base: Any,
) -> list[float]:
    """Express a measured world-frame cloth/fingertip contact point in ``palm_pose`` local coordinates."""
    p0 = as_vector(palm_pose["position"], 3)
    r0 = quat_to_rotation_matrix(palm_pose["quaternion_xyzw"])
    c = as_vector(contact_point_base, 3)
    return [float(x) for x in (r0.T @ (c - p0)).tolist()]


def palm_position_from_contact_target(
    contact_target_base: Any,
    target_palm_quaternion_xyzw: Any,
    contact_in_palm_m: Any,
) -> list[float]:
    """Compute the ``base_link`` palm origin that lands ``contact_in_palm_m`` at ``contact_target_base``.

    Accounts for the exact planned laydown palm orientation so pitched laydowns land the
    held cloth corner (not merely the palm origin) on the target receiving corner.
    """
    target = as_vector(contact_target_base, 3)
    rot = quat_to_rotation_matrix(target_palm_quaternion_xyzw)
    offset = as_vector(contact_in_palm_m, 3)
    return [float(x) for x in (target - rot @ offset).tolist()]


def measure_hem_corner_alignment(
    moving_corner_base: Any,
    receiving_corner_base: Any,
    receiving_hem_direction_xy: Any,
    *,
    fold_travel_direction_xy: Any = None,
    max_error_m: float = 0.015,
    uncertainty_m: float = 0.0,
) -> dict[str, Any]:
    """Measure signed perpendicular (overfold > 0) and along-hem corner alignment error.

    Args:
        moving_corner_base: Measured 2-D or 3-D position of the moving cloth corner in ``base_link``.
        receiving_corner_base: Measured 2-D or 3-D position of the target receiving corner.
        receiving_hem_direction_xy: 2-D vector along the receiving hem (e.g. left->right receiving corners).
        fold_travel_direction_xy: Optional 2-D fold travel vector used to orient the perpendicular
            normal so positive ``perpendicular_error_m`` means overfold past the receiving hem.
        max_error_m: Maximum allowed absolute error per axis (including ``uncertainty_m``).
        uncertainty_m: Non-negative measurement uncertainty margin added to each axis error.
    """
    m_xy = np.asarray(moving_corner_base, dtype=np.float64).reshape(-1)[:2]
    r_xy = np.asarray(receiving_corner_base, dtype=np.float64).reshape(-1)[:2]
    if m_xy.size != 2 or r_xy.size != 2 or not (np.isfinite(m_xy).all() and np.isfinite(r_xy).all()):
        raise ValueError("moving_corner_base and receiving_corner_base must have finite XY coordinates")
    hem_hat = unit_vector(np.asarray(receiving_hem_direction_xy, dtype=np.float64).reshape(-1)[:2], 2)
    perp_hat = np.array([-hem_hat[1], hem_hat[0]], dtype=np.float64)
    if fold_travel_direction_xy is not None:
        travel = unit_vector(np.asarray(fold_travel_direction_xy, dtype=np.float64).reshape(-1)[:2], 2)
        if float(np.dot(perp_hat, travel)) < 0.0:
            perp_hat = -perp_hat
    tol = positive_number(max_error_m, "max_error_m")
    unc = float(uncertainty_m)
    if not is_finite_number(unc) or unc < 0.0:
        raise ValueError("uncertainty_m must be finite and non-negative")

    diff = m_xy - r_xy
    perp_err = float(np.dot(diff, perp_hat))
    along_err = float(np.dot(diff, hem_hat))
    dist_xy = float(np.linalg.norm(diff))
    within = (abs(perp_err) + unc <= tol) and (abs(along_err) + unc <= tol)
    return {
        "ok": bool(within),
        "perpendicular_error_m": round(perp_err, 5),
        "along_hem_error_m": round(along_err, 5),
        "euclidean_xy_error_m": round(dist_xy, 5),
        "uncertainty_m": round(unc, 5),
        "max_error_m": round(tol, 5),
        "overfold_m": round(max(0.0, perp_err), 5),
    }


def check_bimanual_hem_alignment(
    left_moving_base: Any,
    right_moving_base: Any,
    left_receiving_base: Any,
    right_receiving_base: Any,
    *,
    fold_travel_direction_xy: Any = None,
    max_error_m: float = 0.015,
    left_uncertainty_m: float = 0.0,
    right_uncertainty_m: float = 0.0,
) -> dict[str, Any]:
    """Evaluate bilateral corner-to-corner alignment along and perpendicular to the receiving hem."""
    l_recv = np.asarray(left_receiving_base, dtype=np.float64).reshape(-1)[:2]
    r_recv = np.asarray(right_receiving_base, dtype=np.float64).reshape(-1)[:2]
    hem_vec = r_recv - l_recv
    left = measure_hem_corner_alignment(
        left_moving_base,
        left_receiving_base,
        hem_vec,
        fold_travel_direction_xy=fold_travel_direction_xy,
        max_error_m=max_error_m,
        uncertainty_m=left_uncertainty_m,
    )
    right = measure_hem_corner_alignment(
        right_moving_base,
        right_receiving_base,
        hem_vec,
        fold_travel_direction_xy=fold_travel_direction_xy,
        max_error_m=max_error_m,
        uncertainty_m=right_uncertainty_m,
    )
    return {
        "ok": bool(left["ok"] and right["ok"]),
        "left": left,
        "right": right,
        "max_error_m": float(max_error_m),
        "max_abs_perpendicular_error_m": round(
            max(abs(left["perpendicular_error_m"]), abs(right["perpendicular_error_m"])), 5
        ),
        "max_abs_along_hem_error_m": round(
            max(abs(left["along_hem_error_m"]), abs(right["along_hem_error_m"])), 5
        ),
    }


def pose_to_se3(pose: Mapping[str, Any] | np.ndarray | Sequence[Any]) -> np.ndarray:
    """Convert a 4x4 SE(3) matrix or Evo pose dict ``{position, quaternion_xyzw}`` to a 4x4 float64 array."""
    if isinstance(pose, Mapping):
        pos = as_vector(pose["position"], 3)
        rot = quat_to_rotation_matrix(pose["quaternion_xyzw"])
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = pos
        return mat
    return as_matrix(pose, 4, 4)


def invert_se3(transform: Any) -> np.ndarray:
    """Return the exact rigid inverse of a 4x4 SE(3) homogeneous transform."""
    mat = as_matrix(transform, 4, 4)
    rot_t = mat[:3, :3].T
    inv = np.eye(4, dtype=np.float64)
    inv[:3, :3] = rot_t
    inv[:3, 3] = -(rot_t @ mat[:3, 3])
    return inv


def _ray(value: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    if value.get("frame") != "base_link":
        raise ValueError("ray must use base_link")
    origin = as_vector(value["origin"], 3)
    direction = unit_vector(value["direction"], 3)
    stamp = value.get("capture_us")
    if not isinstance(stamp, int) or isinstance(stamp, bool) or stamp <= 0:
        raise ValueError("ray must have a capture timestamp")
    return origin, direction, stamp


def triangulate(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    max_skew_s: float = 0.1,
    max_residual_m: float = 0.02,
    min_angle_rad: float = 0.05,
) -> dict[str, Any]:
    """Intersect matching pixels from two calibrated cameras in one capture.

    The residual is a consistency check, not a calibrated uncertainty estimate.
    The caller must verify correspondence and estimate position uncertainty.
    """
    limits = (max_skew_s, max_residual_m, min_angle_rad)
    if any(not is_finite_number(v) or float(v) <= 0 for v in limits) or min_angle_rad >= math.pi / 2:
        raise ValueError("invalid triangulation bounds")
    a, u, ta = _ray(first)
    b, v, tb = _ray(second)
    if abs(ta - tb) / 1e6 > max_skew_s:
        raise ValueError("camera captures are not synchronized")
    cosine = float(np.dot(u, v))
    denominator = 1.0 - cosine * cosine
    if denominator < math.sin(min_angle_rad) ** 2:
        raise ValueError("rays have insufficient triangulation angle")
    w = a - b
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    along_a = (cosine * e - d) / denominator
    along_b = (e - cosine * d) / denominator
    if min(along_a, along_b) <= 0.0:
        raise ValueError("intersection is behind a camera")
    p = a + u * along_a
    q = b + v * along_b
    residual = float(np.linalg.norm(p - q))
    if residual > max_residual_m:
        raise ValueError("matching rays do not intersect within tolerance")
    midpoint = 0.5 * (p + q)
    return {
        "position": tuple(float(x) for x in midpoint.tolist()),
        "residual_m": residual,
        "capture_us": min(ta, tb),
        "geometry_source": "calibrated_triangulation",
    }


def on_measured_plane(
    ray: Mapping[str, Any],
    point: Any,
    normal: Any,
    *,
    verified_on_surface: bool,
) -> dict[str, Any]:
    """Intersect a calibrated ray with a measured plane containing the observed feature."""
    if verified_on_surface is not True:
        raise ValueError("the feature must be verified on the measured surface")
    origin, direction, stamp = _ray(ray)
    plane_point = as_vector(point, 3)
    plane_normal = unit_vector(normal, 3)
    denominator = float(np.dot(direction, plane_normal))
    if abs(denominator) < 0.1:
        raise ValueError("ray is too close to parallel with the surface")
    distance = float(np.dot(plane_point - origin, plane_normal)) / denominator
    if distance <= 0.0:
        raise ValueError("surface is behind the camera")
    hit = origin + direction * distance
    return {
        "position": tuple(float(x) for x in hit.tolist()),
        "capture_us": stamp,
        "geometry_source": "measured_surface",
    }


def _project_onto_plane_vec(vec: np.ndarray, normal_hat: np.ndarray) -> np.ndarray:
    return vec - float(np.dot(vec, normal_hat)) * normal_hat


def material_hinge_arc_points(
    left_start_xyz: Any,
    right_start_xyz: Any,
    left_target_xyz: Any,
    right_target_xyz: Any,
    *,
    num_points: int = 12,
    u_end: float = 1.0,
    apex_scale: float = 1.0,
    max_apex_dz_m: float | None = None,
    cloth_plane_height_m: float | None = None,
    apex_inward_relief_m: float = 0.0045,
    lateral_tension_m: float = 0.0,
    final_draw_m: float = 0.0,
    plane_normal: Sequence[float] = (0.0, 0.0, 1.0),
) -> dict[str, Any]:
    """Generate a constant-radius material-hinge fold curve for two independent contact points.

    Rotates each held cloth contact point about the midpoint crease along a semicircular hinge
    (preventing resting-panel drag and mid-air slack), while supporting independent left/right
    landing targets (to remove skew rather than mirror it), C1 inward apex relief (preventing
    jaw-corner wedging), monotonic lateral tautening (eliminating center U-belly sag on thick
    folds), optional second-half pullback ``final_draw_m``, and partial-arc Stage-S0 carries
    (``u_end=0.5``) that pause at the crease apex.
    """
    n_pts = int(num_points)
    if isinstance(num_points, bool) or n_pts < 2:
        raise ValueError("num_points must be an integer >= 2")
    if not is_finite_number(u_end) or float(u_end) <= 0.0 or float(u_end) > 1.0:
        raise ValueError("u_end must lie in (0, 1]")
    u_lim = float(u_end)
    a_scale = positive_number(apex_scale, "apex_scale")
    max_apex = positive_number(max_apex_dz_m, "max_apex_dz_m") if max_apex_dz_m is not None else None
    for name, val in (
        ("apex_inward_relief_m", apex_inward_relief_m),
        ("lateral_tension_m", lateral_tension_m),
        ("final_draw_m", final_draw_m),
    ):
        if not is_finite_number(val):
            raise ValueError(f"{name} must be a finite number")

    n_hat = unit_vector(plane_normal, 3)
    s_l = as_vector(left_start_xyz, 3)
    s_r = as_vector(right_start_xyz, 3)
    t_l = as_vector(left_target_xyz, 3)
    t_r = as_vector(right_target_xyz, 3)

    d_l = _project_onto_plane_vec(t_l - s_l, n_hat)
    d_r = _project_onto_plane_vec(t_r - s_r, n_hat)
    dist_l = float(np.linalg.norm(d_l))
    dist_r = float(np.linalg.norm(d_r))
    mean_d = 0.5 * (d_l + d_r)
    mean_norm = float(np.linalg.norm(mean_d))
    if mean_norm < 1e-6:
        raise ValueError("Start and target points have degenerate in-plane fold displacement")
    fold_hat = mean_d / mean_norm
    travel_l = d_l / dist_l if dist_l > 1e-6 else fold_hat
    travel_r = d_r / dist_r if dist_r > 1e-6 else fold_hat

    span_0 = _project_onto_plane_vec(s_l - s_r, n_hat)
    span_norm = float(np.linalg.norm(span_0))
    if span_norm < 1e-6:
        raise ValueError("Left and right start points must be laterally separated in-plane")
    lat_hat = span_0 / span_norm

    r_l = 0.5 * dist_l
    r_r = 0.5 * dist_r
    amp_l = min(a_scale * r_l, max_apex) if max_apex is not None else a_scale * r_l
    amp_r = min(a_scale * r_r, max_apex) if max_apex is not None else a_scale * r_r

    h_s_l = float(np.dot(s_l, n_hat))
    h_s_r = float(np.dot(s_r, n_hat))
    h_t_l = float(np.dot(t_l, n_hat))
    h_t_r = float(np.dot(t_r, n_hat))
    min_h = min(h_s_l, h_s_r, h_t_l, h_t_r)
    if cloth_plane_height_m is not None:
        if not is_finite_number(cloth_plane_height_m):
            raise ValueError("cloth_plane_height_m must be finite")
        h_cloth = float(cloth_plane_height_m)
        if h_cloth > min_h + 1e-6:
            raise ValueError(
                f"cloth_plane_height_m ({h_cloth:.4f} m) cannot exceed start/target height ({min_h:.4f} m)"
            )
    else:
        h_cloth = min_h

    s_l_plane = _project_onto_plane_vec(s_l, n_hat)
    s_r_plane = _project_onto_plane_vec(s_r, n_hat)

    u_raw = np.linspace(0.0, 1.0, n_pts + 1, dtype=np.float64)[1:]
    u_s = u_raw * u_raw * (3.0 - 2.0 * u_raw)
    s_prog = u_lim * u_s
    horiz_frac = 0.5 * (1.0 - np.cos(math.pi * s_prog))
    sin_term = np.sin(math.pi * s_prog)

    relief = float(apex_inward_relief_m) * (1.0 - (2.0 * s_prog - 1.0) ** 4)
    tension = float(lateral_tension_m) * (u_s * (2.0 - u_s))
    net_lat = tension - relief

    d_draw = np.clip(2.0 * s_prog - 1.0, 0.0, 1.0)
    draw_shift = float(final_draw_m) * (d_draw * d_draw * (3.0 - 2.0 * d_draw))

    h_base_l = (1.0 - s_prog) * h_s_l + s_prog * h_t_l
    h_base_r = (1.0 - s_prog) * h_s_r + s_prog * h_t_r
    h_above_l = np.maximum(h_base_l - h_cloth, 0.0)
    h_above_r = np.maximum(h_base_r - h_cloth, 0.0)
    z_l = h_cloth + np.sqrt(h_above_l * h_above_l + (amp_l * sin_term) ** 2)
    z_r = h_cloth + np.sqrt(h_above_r * h_above_r + (amp_r * sin_term) ** 2)

    left_pts = (
        s_l_plane[None, :]
        + horiz_frac[:, None] * d_l[None, :]
        + net_lat[:, None] * lat_hat[None, :]
        - draw_shift[:, None] * travel_l[None, :]
        + z_l[:, None] * n_hat[None, :]
    )
    right_pts = (
        s_r_plane[None, :]
        + horiz_frac[:, None] * d_r[None, :]
        - net_lat[:, None] * lat_hat[None, :]
        - draw_shift[:, None] * travel_r[None, :]
        + z_r[:, None] * n_hat[None, :]
    )
    spans = np.linalg.norm(left_pts - right_pts, axis=1)
    return {
        "left_points": left_pts,
        "right_points": right_pts,
        "progress": s_prog,
        "fold_direction": fold_hat,
        "lateral_direction": lat_hat,
        "hinge_radii_m": (r_l, r_r),
        "effective_apex_amp_m": (amp_l, amp_r),
        "peak_dz_m": (float(np.max(z_l) - h_s_l), float(np.max(z_r) - h_s_r)),
        "contact_span_range_m": (float(np.min(spans)), float(np.max(spans))),
    }


def tensioned_chord_descent_points(
    left_apex_xyz: Any,
    right_apex_xyz: Any,
    left_target_xyz: Any,
    right_target_xyz: Any,
    *,
    num_points: int = 10,
    forward_bow_m: float = 0.020,
    vertical_bow_m: float = 0.014,
    descent_power: float = 0.96,
    final_draw_m: float = 0.0,
    plane_normal: Sequence[float] = (0.0, 0.0, 1.0),
) -> dict[str, Any]:
    """Generate a Stage-S1 tensioned chord descent from crease apex to (re-anchored) landing targets.

    Shapes the descent with power exponent ``descent_power`` plus smooth forward and vertical bows
    (``sin(pi * d)``) that keep double-layer fabric taut and clear of the resting panel until
    touchdown, landing at ``target - final_draw_m * travel_dir``. Bounds each hand's effective
    forward bow independently by ``0.95 * descent_power * remaining_travel / pi`` so short
    post-PBVS descents never overshoot and reverse near touchdown.
    """
    n_pts = int(num_points)
    if isinstance(num_points, bool) or n_pts < 2:
        raise ValueError("num_points must be an integer >= 2")
    p_exp = positive_number(descent_power, "descent_power")
    for name, val in (
        ("forward_bow_m", forward_bow_m),
        ("vertical_bow_m", vertical_bow_m),
        ("final_draw_m", final_draw_m),
    ):
        if not is_finite_number(val):
            raise ValueError(f"{name} must be a finite number")
    if float(forward_bow_m) < 0.0 or float(vertical_bow_m) < 0.0:
        raise ValueError("forward_bow_m and vertical_bow_m must be non-negative")

    n_hat = unit_vector(plane_normal, 3)
    a_l = as_vector(left_apex_xyz, 3)
    a_r = as_vector(right_apex_xyz, 3)
    t_l = as_vector(left_target_xyz, 3)
    t_r = as_vector(right_target_xyz, 3)

    d_l = _project_onto_plane_vec(t_l - a_l, n_hat)
    d_r = _project_onto_plane_vec(t_r - a_r, n_hat)
    dist_l = float(np.linalg.norm(d_l))
    dist_r = float(np.linalg.norm(d_r))
    mean_d = 0.5 * (d_l + d_r)
    mean_norm = float(np.linalg.norm(mean_d))
    if mean_norm < 1e-6:
        raise ValueError("Apex and target points have degenerate in-plane fold displacement")
    fold_hat = mean_d / mean_norm
    travel_l = d_l / dist_l if dist_l > 1e-6 else fold_hat
    travel_r = d_r / dist_r if dist_r > 1e-6 else fold_hat

    end_l = t_l - float(final_draw_m) * travel_l
    end_r = t_r - float(final_draw_m) * travel_r
    rem_l = max(0.0, float(np.dot(_project_onto_plane_vec(end_l - a_l, n_hat), travel_l)))
    rem_r = max(0.0, float(np.dot(_project_onto_plane_vec(end_r - a_r, n_hat), travel_r)))
    # Monotonic-progress bound: d/du [rem * d^p + bow * sin(pi*d)] >= 0 near d=1 => bow <= p * rem / pi.
    eff_bow_l = min(float(forward_bow_m), 0.95 * p_exp * rem_l / math.pi)
    eff_bow_r = min(float(forward_bow_m), 0.95 * p_exp * rem_r / math.pi)

    d_raw = np.linspace(0.0, 1.0, n_pts + 1, dtype=np.float64)[1:]
    d = d_raw * d_raw * (3.0 - 2.0 * d_raw)
    d_shaped = np.power(d, p_exp)
    bow = np.sin(math.pi * d)

    left_pts = (
        a_l[None, :]
        + d_shaped[:, None] * (end_l - a_l)[None, :]
        + (eff_bow_l * bow)[:, None] * travel_l[None, :]
        + (float(vertical_bow_m) * bow)[:, None] * n_hat[None, :]
    )
    right_pts = (
        a_r[None, :]
        + d_shaped[:, None] * (end_r - a_r)[None, :]
        + (eff_bow_r * bow)[:, None] * travel_r[None, :]
        + (float(vertical_bow_m) * bow)[:, None] * n_hat[None, :]
    )
    spans = np.linalg.norm(left_pts - right_pts, axis=1)
    return {
        "left_points": left_pts,
        "right_points": right_pts,
        "progress": d,
        "fold_direction": fold_hat,
        "effective_forward_bow_m": (eff_bow_l, eff_bow_r),
        "contact_span_range_m": (float(np.min(spans)), float(np.max(spans))),
    }


def outward_withdraw_targets(
    left_pos_xyz: Any,
    right_pos_xyz: Any,
    fold_direction_xyz: Any,
    *,
    outward_m: float = 0.022,
    forward_m: float = 0.014,
    lift_dz_m: float = 0.060,
    plane_normal: Sequence[float] = (0.0, 0.0, 1.0),
) -> dict[str, Any]:
    """Compute a two-step slide-out + vertical-lift withdrawal that peels jaws off corners without dragging.

    Slides each hand outward along the hem (``±outward_m``) and slightly past the receiving edge
    (``+forward_m`` along ``fold_direction_xyz``), then lifts straight along ``plane_normal``.
    """
    for name, val in (("outward_m", outward_m), ("forward_m", forward_m), ("lift_dz_m", lift_dz_m)):
        if not is_finite_number(val):
            raise ValueError(f"{name} must be a finite number")
    if float(outward_m) < 0.0 or float(lift_dz_m) < 0.0:
        raise ValueError("outward_m and lift_dz_m must be non-negative")
    n_hat = unit_vector(plane_normal, 3)
    l_pos = as_vector(left_pos_xyz, 3)
    r_pos = as_vector(right_pos_xyz, 3)
    f_raw = np.asarray(fold_direction_xyz, dtype=np.float64).reshape(-1)
    if f_raw.size == 2:
        f_vec = np.array([float(f_raw[0]), float(f_raw[1]), 0.0], dtype=np.float64)
    elif f_raw.size == 3:
        f_vec = f_raw
    else:
        raise ValueError("fold_direction_xyz must be a 2-D or 3-D vector")
    f_plane = _project_onto_plane_vec(f_vec, n_hat)
    f_norm = float(np.linalg.norm(f_plane))
    if f_norm < 1e-6:
        raise ValueError("fold_direction_xyz has zero in-plane component")
    fwd_hat = f_plane / f_norm

    span = _project_onto_plane_vec(l_pos - r_pos, n_hat)
    span_norm = float(np.linalg.norm(span))
    if span_norm < 1e-6:
        raise ValueError("Left and right withdrawal positions must be laterally separated")
    out_hat = span / span_norm

    slide_l = l_pos + float(outward_m) * out_hat + float(forward_m) * fwd_hat
    slide_r = r_pos - float(outward_m) * out_hat + float(forward_m) * fwd_hat
    lift_l = slide_l + float(lift_dz_m) * n_hat
    lift_r = slide_r + float(lift_dz_m) * n_hat
    return {
        "slide_left": [float(v) for v in slide_l.tolist()],
        "slide_right": [float(v) for v in slide_r.tolist()],
        "lift_left": [float(v) for v in lift_l.tolist()],
        "lift_right": [float(v) for v in lift_r.tolist()],
        "outward_direction": [float(v) for v in out_hat.tolist()],
        "forward_direction": [float(v) for v in fwd_hat.tolist()],
    }
