"""Calibrated camera projection, depth back-projection, and capture-time FK."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import cv2
import numpy as np

from ..geometry import (
    as_intrinsics,
    as_vector,
    invert_se3,
    on_measured_plane,
    pose_to_se3,
    rotation_matrix_to_quat_xyzw,
    unit_vector,
)

NEAR_M = 1e-6
_DISTORTION_SIZES: dict[str | None, tuple[int, ...]] = {
    None: (0, 4, 5, 8, 12, 14),
    "none": (0,),
    "equidistant": (4,),
    "plumb_bob": (4, 5),
    "rational_polynomial": (8, 12, 14),
}


def _validated_distortion(distortion: Any, distortion_model: str | None) -> np.ndarray:
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if dist.size not in _DISTORTION_SIZES.get(distortion_model, ()) or not np.isfinite(dist).all():
        raise ValueError("Invalid OpenCV distortion coefficients")
    return dist


def undistort_pixels(
    uv_px: Any,
    k: Any,
    distortion: Any = (),
    *,
    distortion_model: str | None = None,
) -> np.ndarray:
    """Undistort ``(N, 2)`` pixel coordinates to normalized optical rays ``(N, 2)``.

    Supports standard pinhole models (``plumb_bob``, ``rational_polynomial``, ``none``/``None``)
    and 4-coefficient ``equidistant`` fisheye calibration (``cv2.fisheye.undistortPoints``).
    """
    k_mat = as_intrinsics(k)
    dist = _validated_distortion(distortion, distortion_model)
    pts = np.asarray(uv_px, dtype=np.float64).reshape(-1, 1, 2)
    if len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    if distortion_model == "equidistant":
        return cv2.fisheye.undistortPoints(pts, k_mat, dist).reshape(-1, 2)
    return cv2.undistortPoints(pts, k_mat, dist).reshape(-1, 2)


_BOX_EDGES = (
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
)

def camera_points(points_3d: Any, t_cam_from_world: Any) -> np.ndarray:
    """Validate (N, 3) finite points and optionally transform them into the camera optical frame."""
    xyz = np.asarray(points_3d, dtype=np.float64)
    if xyz.shape == (0,):
        xyz = xyz.reshape(0, 3)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("points_3d must contain finite (N, 3) coordinates")
    if t_cam_from_world is not None:
        t = np.asarray(t_cam_from_world, dtype=np.float64)
        if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1], atol=1e-8, rtol=0):
            raise ValueError("Expected a finite homogeneous 4x4 t_cam_from_world")
        rot = t[:3, :3]
        if not (float(np.linalg.norm(rot.T @ rot - np.eye(3))) <= 1e-5 and float(np.linalg.det(rot)) > 0):
            raise ValueError("t_cam_from_world must contain a proper rotation")
        xyz = xyz @ rot.T + t[:3, 3]
    return xyz


def project_points_to_image(
    points_3d: Any,
    k: Any,
    *,
    distortion: Any = (),
    distortion_model: str | None = None,
    t_cam_from_world: Any = None,
    image_hw: tuple[int, int] | None = None,
    min_z_m: float = NEAR_M,
) -> dict[str, np.ndarray]:
    """Project metric points into the captured image. Hidden points have NaN pixels.

    Without image dimensions, ``in_bounds`` means a finite projection in front of the camera.
    """
    xyz = camera_points(points_3d, t_cam_from_world)
    k_mat = as_intrinsics(k)
    dist = _validated_distortion(distortion, distortion_model)
    depth = xyz[:, 2]
    front = depth > float(min_z_m)
    uv = np.full((len(xyz), 2), np.nan, dtype=np.float64)
    if front.any():
        zero = np.zeros(3, dtype=np.float64)
        if distortion_model == "equidistant":
            uv[front] = cv2.fisheye.projectPoints(
                xyz[front].reshape(-1, 1, 3), zero, zero, k_mat, dist
            )[0].reshape(-1, 2)
        else:
            uv[front] = cv2.projectPoints(xyz[front], zero, zero, k_mat, dist)[0].reshape(-1, 2)
    bounds = np.isfinite(uv).all(axis=1)
    if image_hw is not None:
        h, w = image_hw
        if not all(isinstance(d, (int, np.integer)) and d > 0 for d in (h, w)):
            raise ValueError("image_hw must contain positive dimensions")
        bounds &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return {"uv_px": uv, "depth_m": depth, "in_front": front, "in_bounds": bounds}


def project_optical_points(
    points_cam: Any,
    k: Any,
    distortion: Any = (),
    *,
    distortion_model: str | None = None,
    min_z_m: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Project optical-frame 3D points ``(N, 3)`` onto image pixels ``(N, 2)``.

    Returns ``(uv, valid)`` where ``valid[i]`` is True when ``points_cam[i]`` is
    finite and lies strictly in front of the camera (``z >= min_z_m``).
    """
    pts = np.asarray(points_cam, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 3)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points_cam must have shape (N, 3)")
    k_mat = as_intrinsics(k)
    dist = _validated_distortion(distortion, distortion_model)
    if dist.size == 0 and distortion_model is None:
        dist = np.zeros(5, dtype=np.float64)

    n_pts = len(pts)
    uv = np.full((n_pts, 2), np.nan, dtype=np.float64)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= float(min_z_m))
    if np.any(valid):
        zero = np.zeros(3, dtype=np.float64)
        if distortion_model == "equidistant":
            proj, _ = cv2.fisheye.projectPoints(pts[valid].reshape(-1, 1, 3), zero, zero, k_mat, dist)
        else:
            proj, _ = cv2.projectPoints(pts[valid].reshape(-1, 1, 3), zero, zero, k_mat, dist)
        uv[valid] = proj.reshape(-1, 2)
        valid &= np.isfinite(uv).all(axis=1)
    return uv, valid


def backproject_depth(
    depth: np.ndarray,
    k: Any,
    *,
    depth_scale_m: float = 1.0,
    distortion: Any = (),
    distortion_model: str | None = None,
    stride: int = 1,
    z_range_m: tuple[float, float] = (0.05, 2.0),
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-project registered depth pixels into optical-frame 3D points (metres).

    Returns ``(points_xyz, uv_px, z_m)`` for valid depth pixels within ``z_range_m``
    and optional boolean ``mask``.
    """
    if depth is None or depth.ndim != 2:
        raise ValueError("depth must be a 2D array")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    scale = float(depth_scale_m)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("depth_scale_m must be finite and positive")
    z_min, z_max = float(z_range_m[0]), float(z_range_m[1])
    if not (math.isfinite(z_min) and math.isfinite(z_max) and 0 <= z_min < z_max):
        raise ValueError("z_range_m must satisfy 0 <= z_min < z_max")
    k_mat = as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64)

    sub_z = depth[::stride, ::stride].astype(np.float64) * scale
    valid = np.isfinite(sub_z) & (sub_z >= z_min) & (sub_z <= z_max)
    if mask is not None:
        if mask.shape != depth.shape:
            raise ValueError("mask shape must match depth shape")
        valid &= np.asarray(mask[::stride, ::stride], dtype=bool)
    v, u = np.nonzero(valid)
    if len(v) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        )
    uv = np.column_stack((stride * u, stride * v)).astype(np.float64)
    rays = undistort_pixels(uv, k_mat, dist, distortion_model=distortion_model)
    z_vals = sub_z[v, u]
    points = np.column_stack((rays, np.ones(len(rays), dtype=np.float64))) * z_vals[:, None]
    return points, uv, z_vals


def backproject_pixel_window(
    depth: np.ndarray,
    k: Any,
    distortion: Any,
    depth_scale_m: float,
    u: float,
    v: float,
    radius: int = 2,
    *,
    distortion_model: str | None = None,
) -> np.ndarray:
    """Back-project one image pixel using the median valid depth inside a square window."""
    h, w = depth.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError(f"Pixel ({u}, {v}) is outside image bounds {w}x{h}")
    r = max(0, int(radius))
    patch = (
        depth[max(0, vi - r) : min(h, vi + r + 1), max(0, ui - r) : min(w, ui + r + 1)].astype(np.float64)
        * depth_scale_m
    )
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        raise ValueError(f"No valid depth near pixel ({u}, {v}) within radius {r}")
    z_m = float(np.median(valid))
    ray = undistort_pixels([[float(u), float(v)]], k, distortion, distortion_model=distortion_model)[0]
    return np.array([float(ray[0]) * z_m, float(ray[1]) * z_m, z_m], dtype=np.float64)


def check_camera_model(frame: Mapping[str, Any]) -> None:
    """Refuse archived poses computed with a second arm model."""
    if "fk_joint_map" in frame:
        raise ValueError("Legacy wrist joint maps are unsupported")


def calibration_fields(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize saved intrinsics and the pinhole fields supplied by ``camera_geometry``."""
    check_camera_model(data)
    out = dict(data)
    intrinsics = out.get("intrinsics")
    if isinstance(intrinsics, dict):
        out = {**intrinsics, **out}
    elif intrinsics is not None and out.get("k") is None:
        out = {**out, "k": intrinsics}
    if out.get("k") is None and all(key in out for key in ("fx", "fy", "cx", "cy")):
        out = {**out, "k": [[out["fx"], 0, out["cx"]], [0, out["fy"], out["cy"]], [0, 0, 1]]}
    if out.get("d") is not None and "distortion" not in out:
        out = {**out, "distortion": out["d"]}
    return out


def register_head_pitch(evo: Any, frame: Mapping[str, Any], corners_px: Any, plane_normal: Any,
                        pitch_limits: Mapping[str, float]) -> dict[str, Any]:
    """Register one exposure from a measured rectangular tabletop, in cyclic corner order.

    Use two vanishing directions to estimate a pitch residual. Only the optical
    transform changes. Keep encoder feedback untouched for all robot motion.
    """
    if (frame.get("geometry_validated") is not True or frame.get("registration_override")
            or (frame.get("calibration") or {}).get("parent_link") != "head_link"):
        raise ValueError("Original registered head_link exposure required")
    corners = np.asarray(corners_px, dtype=float)
    if (corners.shape != (4, 2) or not np.isfinite(corners).all() or np.any(corners < 0)
            or np.any(corners >= [frame["width"], frame["height"]])
            or not cv2.isContourConvex(corners.astype(np.float32))):
        raise ValueError("Four visible rectangular tabletop corners in cyclic order required")
    intr = frame["intrinsics"]
    rays = undistort_pixels(corners, intr["k"], intr.get("d", ()), distortion_model=intr.get("distortion_model"))
    a, b, c, d = np.column_stack((rays, np.ones(4)))
    across = unit_vector(np.cross(np.cross(a, b), np.cross(d, c)))
    along = unit_vector(np.cross(np.cross(a, d), np.cross(b, c)))
    # Reject a skewed quadrilateral or a non-pitch rotation instead of fitting it as tilt.
    angular_error = math.sin(math.radians(3))
    if abs(across @ along) > angular_error:
        raise ValueError("Tabletop edges disagree with rectangular registration")
    optical = pose_to_se3(frame["camera_to_base"])
    normal = optical[:3, :3] @ unit_vector(np.cross(across, along))
    up = unit_vector(plane_normal)
    if normal @ up < 0:
        normal = -normal
    joints = frame["capture_time_state"]["positions"]
    key = "neck_pitch_joint"
    base_pitch = float((frame.get("neck_pitch_registration") or {}).get("effective_rad", joints[key]))
    lo, hi = pitch_limits["lower"], pitch_limits["upper"]

    def head(pitch):
        if not lo <= pitch <= hi:
            raise ValueError("Head registration outside neck limits")
        fk = evo.fk_safe(["head_link"], joints={**joints, key: pitch})
        return pose_to_se3(fk["poses"]["head_link"])

    start = head(base_pitch)
    step = math.copysign(min(.01, (hi - lo) / 4), (lo + hi) / 2 - base_pitch)
    sample = head(base_pitch + step)
    axis = unit_vector(cv2.Rodrigues(sample[:3, :3] @ start[:3, :3].T)[0].ravel() / step)
    n = unit_vector(normal - axis * (normal @ axis))
    u = unit_vector(up - axis * (up @ axis))
    residual = math.atan2(float(axis @ np.cross(n, u)), float(n @ u))
    effective = base_pitch + residual
    delta = head(effective) @ invert_se3(start)
    if (delta[:3, :3] @ normal) @ up < math.cos(math.radians(3)):
        raise ValueError("Head registration inconsistent with table normal")
    corrected = delta @ optical
    return {**frame, "camera_to_base": {"position": corrected[:3, 3].tolist(),
                                        "quaternion_xyzw": rotation_matrix_to_quat_xyzw(corrected[:3, :3])},
            "registration_override": {"capture_us": frame["capture_us"], "reported_rad": joints[key],
                                      "residual_rad": residual, "effective_rad": effective,
                                      "offset_rad": effective - joints[key], "table_corners_px": corners.tolist()}}


def camera_transform(calibration: Mapping[str, Any]) -> Any:
    """Return ``t_cam_from_world`` from calibration dict, inverting ``camera_to_base`` if present."""
    check_camera_model(calibration)
    if calibration.get("t_cam_from_world") is not None:
        return calibration["t_cam_from_world"]
    pose = calibration.get("camera_to_base")
    if pose is None:
        return None
    # Evo reports the optical frame pose in base_link. Projection needs its inverse.
    return invert_se3(pose_to_se3(pose))


def camera_to_base(ctx: Any, observation: Mapping[str, Any], camera: str, *, source: str = "calibrated") -> dict[str, Any]:
    """Return the validated optical-to-base transform saved for this exposure."""
    frame = observation["cameras"][camera]
    check_camera_model(frame)
    if source == "calibrated":
        if (
            frame.get("geometry_validated") is not True
            or not frame.get("camera_to_base")
            or not frame.get("provenance")
        ):
            raise ValueError("Validated camera_to_base and its provenance are unavailable for this capture")
        transform = pose_to_se3(frame["camera_to_base"])
        provenance = frame["provenance"]
    else:
        raise ValueError("Evo v3 requires capture-time calibrated camera geometry")
    return {
        "camera": camera,
        "capture_us": frame["capture_us"],
        "source": source,
        "provenance": provenance,
        "t_base_from_optical": transform.tolist(),
    }


def pixel_ray_in_base(
    pixel_uv: Any,
    k: Any,
    camera_to_base: Any,
    *,
    distortion: Any = (),
    distortion_model: str | None = None,
    capture_us: int = 1,
) -> dict[str, Any]:
    """Compute a calibrated ``base_link`` ray from one full-resolution captured pixel ``(u, v)``.

    Works offline and on RGB-only cameras without depth or an active RPC session. The returned
    dict matches ``sdk.geometry.triangulate`` and ``sdk.geometry.on_measured_plane``.
    """
    uv = as_vector(pixel_uv, 2)
    k_mat = as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if not np.isfinite(dist).all():
        raise ValueError("Invalid distortion coefficients")
    pts = uv.reshape(1, 1, 2)
    if distortion_model == "equidistant":
        if dist.size != 4:
            raise ValueError("Equidistant distortion requires 4 coefficients")
        und = cv2.fisheye.undistortPoints(pts, k_mat, dist)[0, 0]
    else:
        und = cv2.undistortPoints(pts, k_mat, dist)[0, 0]
    ray_cam = unit_vector([float(und[0]), float(und[1]), 1.0], 3)
    t_base_cam = pose_to_se3(camera_to_base)
    origin = t_base_cam[:3, 3]
    direction = unit_vector(t_base_cam[:3, :3] @ ray_cam, 3)
    stamp = int(capture_us)
    if stamp <= 0:
        raise ValueError("capture_us must be positive")
    return {
        "frame": "base_link",
        "origin": [float(x) for x in origin.tolist()],
        "direction": [float(x) for x in direction.tolist()],
        "capture_us": stamp,
    }


def intersect_pixels_with_plane(
    pixels: Any,
    k: Any,
    camera_to_base: Any,
    plane_point: Any,
    plane_normal: Any,
    *,
    distortion: Any = (),
    distortion_model: str | None = None,
    capture_us: int = 1,
    verified_on_surface: bool = True,
) -> list[dict[str, Any]]:
    """Intersect calibrated camera pixel rays with a measured 3-D plane in ``base_link``.

    ``pixels`` may be a mapping ``{label: (u, v)}`` or a sequence of ``(label, (u, v))``
    or ``(u, v)`` items. Works identically for RGB-only and RGB-D cameras.
    """
    point_arr = as_vector(plane_point, 3)
    normal_arr = unit_vector(plane_normal, 3)
    items: list[tuple[str, Any]] = []
    if isinstance(pixels, Mapping):
        items = [(str(label), uv) for label, uv in pixels.items()]
    else:
        for idx, entry in enumerate(pixels):
            if (
                isinstance(entry, (list, tuple))
                and len(entry) == 2
                and isinstance(entry[0], str)
            ):
                items.append((entry[0], entry[1]))
            else:
                items.append((f"px{idx}", entry))

    results: list[dict[str, Any]] = []
    for label, raw_uv in items:
        uv = as_vector(raw_uv, 2)
        try:
            ray = pixel_ray_in_base(
                uv,
                k,
                camera_to_base,
                distortion=distortion,
                distortion_model=distortion_model,
                capture_us=capture_us,
            )
            hit = on_measured_plane(
                ray,
                point_arr,
                normal_arr,
                verified_on_surface=verified_on_surface,
            )
            results.append(
                {
                    "label": label,
                    "pixel": [float(uv[0]), float(uv[1])],
                    "position": [float(x) for x in hit["position"]],
                    "geometry_source": hit["geometry_source"],
                    "ok": True,
                }
            )
        except ValueError as exc:
            results.append(
                {
                    "label": label,
                    "pixel": [float(uv[0]), float(uv[1])],
                    "ok": False,
                    "error": str(exc),
                }
            )
    return results


def project_box_mask(
    image_hw: tuple[int, int],
    box_min: Any,
    box_max: Any,
    box_to_world: Any,
    k: Any,
    t_cam_from_world: Any,
    *,
    distortion: Any = (),
    distortion_model: str | None = None,
    near_z_m: float = 0.08,
    dilate_px: int = 0,
) -> np.ndarray:
    """Project an oriented 3-D box into a 2-D boolean image mask with near-plane clipping."""
    h, w = int(image_hw[0]), int(image_hw[1])
    if h <= 0 or w <= 0:
        raise ValueError("image_hw must contain positive dimensions")
    bmin = as_vector(box_min, 3)
    bmax = as_vector(box_max, 3)
    t_wb = pose_to_se3(box_to_world)
    t_cw = pose_to_se3(t_cam_from_world)
    t_cb = t_cw @ t_wb
    corners_local = np.array(
        [
            [x, y, z]
            for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ],
        dtype=np.float64,
    )
    pts_cam = corners_local @ t_cb[:3, :3].T + t_cb[:3, 3]
    z_near = max(1e-3, float(near_z_m))
    clipped = [p for p in pts_cam if p[2] >= z_near]
    for i, j in _BOX_EDGES:
        a, b = pts_cam[i], pts_cam[j]
        if (a[2] >= z_near) != (b[2] >= z_near):
            frac = (z_near - a[2]) / (b[2] - a[2])
            clipped.append(a + frac * (b - a))
    mask = np.zeros((h, w), dtype=np.uint8)
    if len(clipped) < 3:
        return mask > 0
    proj = project_points_to_image(
        np.asarray(clipped, dtype=np.float64),
        k,
        distortion=distortion,
        distortion_model=distortion_model,
        image_hw=(h, w),
    )
    uv = proj["uv_px"][proj["in_front"]]
    if len(uv) >= 3:
        bound = float(4 * max(w, h))
        uv_c = np.clip(uv, -bound, bound).astype(np.float32)
        hull = cv2.convexHull(uv_c).reshape(-1, 2)
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), (255,))
    if int(dilate_px) > 0:
        rad = int(dilate_px)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
        mask = cv2.dilate(mask, ker)
    return mask > 0
