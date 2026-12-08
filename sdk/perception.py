"""General RGB-D geometric perception, change detection, and agent workspace CLI.

Task-agnostic helpers usable both inside the RAX repository (``sdk.perception``)
and inside generated agent workspaces (``api.perception``):

- ``backproject_depth``: calibrated RGB-D pixel back-projection with distortion.
- ``fit_dominant_plane``: deterministic RANSAC + SVD plane fit with MAD scatter.
- ``height_above_plane``: signed perpendicular height above a fitted plane.
- ``register_static_background``: masked OpenCV ECC affine/translation registration.
- ``measure_background_compensated_change``: ECC-aligned depth rise & optical flow
  relative to a static background region (for grasp gather, slip, contact, or motion
  verification without task-specific magic numbers).

Workspace CLI (saved files and read-only RAX tools, emitting typed JSON):
    python -m api.perception observe [--cameras base left_arm right_arm]
    python -m api.perception project --obs <id> --camera <cam> --pixels u,v ...
    python -m api.perception overlay --image frame.jpg --calibration cam.json --geometry scene.json --output view.png
    python -m api.perception plane-fit --obs <id> --camera <cam>
    python -m api.perception diff --before <obs1> --after <obs2> --camera <cam>
    python -m api.perception sam --obs <id> --camera <cam> --prompt "..."
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Any

import cv2
import numpy as np


def _as_intrinsics(k: Any) -> np.ndarray:
    arr = np.asarray(k, dtype=float)
    if arr.shape not in ((9,), (3, 3)):
        raise ValueError("Expected a 3x3 camera matrix")
    arr = arr.reshape(3, 3)
    if arr[0, 1] != 0 or arr[1, 0] != 0 or not np.array_equal(arr[2], [0, 0, 1]):
        raise ValueError("Unsupported pinhole camera matrix")
    if not np.isfinite(arr).all() or min(float(arr[0, 0]), float(arr[1, 1])) <= 0:
        raise ValueError("Invalid camera intrinsics matrix k")
    return arr


_NEAR_M = 1e-6


def _camera_points(points_3d, t_cam_from_world):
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
        if not (np.linalg.norm(rot.T @ rot - np.eye(3)) <= 1e-5 and np.linalg.det(rot) > 0):
            raise ValueError("t_cam_from_world must contain a proper rotation")
        xyz = xyz @ rot.T + t[:3, 3]
    return xyz


def project_points_to_image(
    points_3d, k, *, distortion=(), distortion_model=None, t_cam_from_world=None, image_hw=None,
) -> dict:
    """Project metric points into the captured image. Hidden points have NaN pixels.

    Without image dimensions, in_bounds means a finite projection in front of the camera.
    """
    xyz = _camera_points(points_3d, t_cam_from_world)
    k_mat = _as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    sizes = {None: (0, 4, 5, 8, 12, 14), "none": (0,), "equidistant": (4,),
             "plumb_bob": (4, 5), "rational_polynomial": (8, 12, 14)}
    if dist.size not in sizes.get(distortion_model, ()) or not np.isfinite(dist).all():
        raise ValueError("Invalid OpenCV distortion coefficients")
    depth = xyz[:, 2]
    front = depth > _NEAR_M
    uv = np.full((len(xyz), 2), np.nan)
    if front.any():
        zero = np.zeros(3)
        if distortion_model == "equidistant":
            uv[front] = cv2.fisheye.projectPoints(xyz[front].reshape(-1, 1, 3), zero, zero, k_mat, dist)[0].reshape(-1, 2)
        else:
            uv[front] = cv2.projectPoints(xyz[front], zero, zero, k_mat, dist)[0].reshape(-1, 2)
    bounds = np.isfinite(uv).all(axis=1)
    if image_hw is not None:
        h, w = image_hw
        if not all(isinstance(d, (int, np.integer)) and d > 0 for d in (h, w)):
            raise ValueError("image_hw must contain positive dimensions")
        bounds &= (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    return {"uv_px": uv, "depth_m": depth, "in_front": front, "in_bounds": bounds}


def _positive_length(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Geometry length must be finite and positive")
    return value


def _xyz(value):
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError("Expected a finite XYZ vector")
    return vector


def _pose_rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 1e-3:
        raise ValueError("Expected a unit quaternion_xyzw")
    axis = q[:3]
    length = np.linalg.norm(axis)
    return cv2.Rodrigues(axis * (2 * math.atan2(length, q[3]) / length))[0] if length else np.eye(3)


def _plane_grid(plane):
    origin = _xyz(plane["origin"])
    normal = _xyz(plane["normal"])
    normal = normal / _positive_length(np.linalg.norm(normal))
    half = _positive_length(plane.get("extent_m", 0.1)) / 2
    steps = plane.get("grid_steps", 4)
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("grid_steps must be a positive integer")
    # Choose the coordinate axis least parallel to the normal.
    u = np.cross(normal, np.eye(3)[np.argmin(abs(normal))])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    vertices = [origin, origin + half * normal]
    for offset in np.linspace(-half, half, steps + 1):
        for along, across in ((u, v), (v, u)):
            centre = origin + offset * across
            vertices.extend((centre - half * along, centre + half * along))
    return vertices


def _optical_field(k, distortion, width, height):
    """Bound the optical rays that reach the image, before lens distortion."""
    u = np.linspace(-1, width, 33)
    v = np.linspace(-1, height, 33)
    border = np.vstack([np.column_stack((u, np.full_like(u, y))) for y in (-1, height)] +
                       [np.column_stack((np.full_like(v, x), v)) for x in (-1, width)])
    rays = cv2.undistortPoints(border[:, None], k, distortion).reshape(-1, 2)
    return rays.min(axis=0), rays.max(axis=0)


def _clip_optical_segment(a, b, field):
    """Clip in camera coordinates before division by Z or conversion to pixel integers."""
    lo, hi = field
    def distances(point):
        xy, depth = point[:2], point[2]
        return (depth - _NEAR_M, *(xy - lo * depth), *(hi * depth - xy))

    enter, leave = 0.0, 1.0
    for da, db in zip(distances(a), distances(b)):
        if da < 0 and db < 0:
            return None
        if da < 0:
            enter = max(enter, da / (da - db))
        elif db < 0:
            leave = min(leave, da / (da - db))
    if enter > leave:
        return None
    return np.array([a + enter * (b - a), b + (1 - leave) * (a - b)])


def render_geometry_overlay(
    image_bgr, k, *, distortion=(), t_cam_from_world=None, points=None, polylines=None,
    planes=None, frames=None, brighten_alpha=1.15, brighten_beta=12.0,
) -> tuple[np.ndarray, dict]:
    """Draw calibrated geometry on a BGR copy. Counts refer to projected vertices.

    Plane extent is the full width of the square. Frame X/Y/Z colors are red/green/blue.
    Each projected entry retains input order and label. Undefined pixels are JSON null.
    """
    start = perf_counter()
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3 or image_bgr.dtype != np.uint8:
        raise ValueError("image_bgr must be an 8-bit BGR image")
    if not np.isfinite([brighten_alpha, brighten_beta]).all():
        raise ValueError("Brightness must be finite")
    image = cv2.addWeighted(image_bgr, brighten_alpha, image_bgr, 0, brighten_beta)
    h, w = image.shape[:2]
    vertices = []
    objects = []
    edges = []
    default_color = (0, 215, 255)

    def add(kind, item, xyz):
        first = len(vertices)
        vertices.extend(xyz)
        objects.append((kind, item.get("label", ""), first, len(vertices), item.get("color_bgr", default_color)))
        return first

    for item in points or ():
        add("point", item, [item["xyz"]])
    for item in polylines or ():
        xyz = item["points"]
        first = add("polyline", item, xyz)
        color = item.get("color_bgr", default_color)
        edges.extend((i, i + 1, color, False) for i in range(first, first + len(xyz) - 1))
        if item.get("closed") and len(xyz) > 2:
            edges.append((len(vertices) - 1, first, color, False))
    for item in planes or ():
        first = add("plane", item, _plane_grid(item))
        edges.extend((i, i + 1, item.get("color_bgr", default_color), i == first)
                     for i in range(first, len(vertices), 2))
    for item in frames or ():
        origin = _xyz(item["position"])
        axes = _pose_rotation(item["quaternion_xyzw"]).T * _positive_length(item.get("axis_length_m", 0.05))
        first = add("frame", item, [origin, *(origin + axes)])
        for offset, color in enumerate(((0, 0, 255), (0, 255, 0), (255, 0, 0)), start=1):
            edges.append((first, first + offset, color, True))

    xyz = _camera_points(vertices, t_cam_from_world)
    proj = project_points_to_image(xyz, k, distortion=distortion, image_hw=(h, w))
    uv, front, visible = proj["uv_px"], proj["in_front"], proj["in_bounds"]
    px = np.rint(np.where(visible[:, None], uv, 0)).astype(np.int32).tolist()
    if edges:
        k_mat = _as_intrinsics(k)
        dist = np.asarray(distortion, dtype=float).reshape(-1)
        field = _optical_field(k_mat, dist, w, h)
        for a, b, color, arrow in edges:
            if not (front[a] or front[b]):
                continue
            segment = _clip_optical_segment(xyz[a], xyz[b], field)
            if segment is None:
                continue
            # Distortion curves straight lines. Sample in ray coordinates after clipping.
            rays = segment / segment[:, 2:3]
            samples = np.linspace(rays[0], rays[1], 17) if dist.any() else rays
            line = cv2.projectPoints(samples, np.zeros(3), np.zeros(3), k_mat, dist)[0].reshape(-1, 2)
            for i, (start_px, end_px) in enumerate(zip(line, line[1:]), 2):
                pair = np.array([start_px, end_px])
                if not np.isfinite(pair).all() or np.max(np.abs(pair)) >= 2**30:
                    continue
                p0, p1 = np.rint(pair).astype(np.int32).tolist()
                crosses, p0, p1 = cv2.clipLine((0, 0, w, h), p0, p1)
                if crosses:
                    draw = cv2.arrowedLine if arrow and visible[b] and i == len(line) else cv2.line
                    draw(image, p0, p1, color, 1, cv2.LINE_AA)
    pixels = [p if finite else None for p, finite in zip(uv.tolist(), np.isfinite(uv).all(axis=1))]
    projected = []
    for kind, label, first, end, color in objects:
        projected.append({"kind": kind, "label": label, "uv_px": pixels[first:end]})
        if first < end and visible[first]:
            if kind == "point":
                cv2.circle(image, px[first], 3, color, -1, cv2.LINE_AA)
            if label:
                x, y = px[first]
                cv2.putText(image, label, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return image, {"projected": projected, "visible": int(visible.sum()), "behind_camera": int((~front).sum()),
                   "out_of_bounds": int((front & ~visible).sum()), "render_ms": (perf_counter() - start) * 1000}


def backproject_depth(
    depth: np.ndarray,
    k: Any,
    *,
    depth_scale_m: float = 1.0,
    distortion: Any = (),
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
    k_mat = _as_intrinsics(k)
    dist = np.asarray(distortion, dtype=float)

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
    rays = cv2.undistortPoints(uv[:, None, :], k_mat, dist)[:, 0, :]
    z_vals = sub_z[v, u]
    points = np.column_stack((rays, np.ones(len(rays), dtype=np.float64))) * z_vals[:, None]
    return points, uv, z_vals


def fit_dominant_plane(
    points: np.ndarray,
    *,
    inlier_threshold_m: float = 0.005,
    refine_threshold_m: float = 0.006,
    min_points: int = 200,
    max_sample: int = 1800,
    iterations: int = 96,
    seed: int = 1462,
) -> dict[str, Any]:
    """Fit the dominant 3D plane via deterministic RANSAC + SVD refinement.

    The returned normal is oriented toward the camera origin (``normal @ -origin > 0``),
    so points closer to the camera than the plane have positive signed height.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < min_points:
        raise ValueError(f"Insufficient 3D points for plane fit ({len(pts)} < {min_points})")

    rng = np.random.default_rng(seed)
    subset = pts[rng.choice(len(pts), min(max_sample, len(pts)), replace=False)]
    best_count = 0
    origin = None
    axis = None
    for _ in range(iterations):
        a, b, c = subset[rng.choice(len(subset), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = float(np.linalg.norm(normal))
        if length < 1e-6:
            continue
        normal /= length
        count = int(np.count_nonzero(np.abs((subset - a) @ normal) <= inlier_threshold_m))
        if count > best_count:
            best_count, origin, axis = count, a, normal

    if origin is None or axis is None or best_count < max(60, int(0.25 * len(subset))):
        raise ValueError("No dominant plane found in point cloud")

    for _ in range(3):
        residual = (pts - origin) @ axis
        patch = pts[np.abs(residual) <= refine_threshold_m]
        if len(patch) < 3:
            raise ValueError("Plane refinement lost consensus")
        origin = patch.mean(axis=0)
        delta = patch - origin
        _, singular, vh = np.linalg.svd(delta.T @ delta)
        if singular[1] / len(patch) < 1e-6:
            raise ValueError("Point cloud does not span a 2D plane")
        axis = vh[-1]

    if float(axis @ (-origin)) < 0:
        axis = -axis

    all_residuals = np.abs((pts - origin) @ axis)
    inliers = all_residuals <= refine_threshold_m
    inlier_count = int(np.count_nonzero(inliers))
    if inlier_count == 0:
        raise ValueError("No plane inliers after refinement")
    mad_m = float(np.median(all_residuals[inliers]))
    return {
        "origin": origin.tolist(),
        "normal": axis.tolist(),
        "mad_m": mad_m,
        "inlier_count": inlier_count,
        "total_points": int(len(pts)),
        "inlier_fraction": float(inlier_count / len(pts)),
    }


def height_above_plane(points: np.ndarray, origin: Any, normal: Any) -> np.ndarray:
    """Signed perpendicular height (metres) of 3D point(s) along ``normal``."""
    pts = np.asarray(points, dtype=np.float64)
    p0 = np.asarray(origin, dtype=np.float64).reshape(3)
    n = np.asarray(normal, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(n))
    if not (math.isfinite(norm) and norm > 0):
        raise ValueError("Invalid plane normal")
    n = n / norm
    return (pts - p0) @ n


def register_static_background(
    before_gray: np.ndarray,
    after_gray: np.ndarray,
    static_mask: np.ndarray,
    *,
    min_pixels: int = 200,
    iterations: int = 80,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Register ``after_gray`` onto ``before_gray`` using masked OpenCV ECC.

    Returns the ``2x3`` warp matrix suitable for
    ``cv2.warpAffine(after_img, warp, size, flags=interp | cv2.WARP_INVERSE_MAP)``.
    """
    if before_gray.shape != after_gray.shape or before_gray.ndim != 2:
        raise ValueError("before_gray and after_gray must be 2D arrays with identical shape")
    mask_bool = np.asarray(static_mask, dtype=bool)
    if mask_bool.shape != before_gray.shape:
        raise ValueError("static_mask shape must match image shape")
    static_pixels = int(np.count_nonzero(mask_bool))
    if static_pixels < min_pixels:
        raise ValueError(f"Insufficient static reference pixels ({static_pixels} < {min_pixels})")

    mask_u8 = mask_bool.astype(np.uint8)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(iterations), float(eps))
    for motion, name in ((cv2.MOTION_AFFINE, "affine"), (cv2.MOTION_TRANSLATION, "translation")):
        try:
            score, transform = cv2.findTransformECC(
                after_gray,
                before_gray,
                np.eye(2, 3, dtype=np.float32),
                motion,
                criteria,
                mask_u8,
            )
            if (
                math.isfinite(float(score))
                and np.isfinite(transform).all()
                and float(np.linalg.det(transform[:, :2])) > 0
            ):
                warp = cv2.invertAffineTransform(transform)
                fy, fx = np.nonzero(mask_bool)
                shifts = np.column_stack((fx, fy)) @ (warp[:, :2] - np.eye(2)).T + warp[:, 2]
                rms_shift = float(np.sqrt(np.mean(np.sum(shifts ** 2, axis=1))))
                return {
                    "warp_2x3": warp,
                    "model": name,
                    "score": float(score),
                    "rms_shift_px": rms_shift,
                    "static_pixels": static_pixels,
                }
        except cv2.error:
            continue
    raise ValueError("Static background could not be registered with ECC")


def measure_background_compensated_change(
    before_bgr: np.ndarray,
    before_depth: np.ndarray,
    after_bgr: np.ndarray,
    after_depth: np.ndarray,
    *,
    k: Any,
    depth_scale_m: float,
    distortion: Any = (),
    static_mask: np.ndarray | None = None,
    active_mask: np.ndarray | None = None,
    target_uv: tuple[float, float] | None = None,
    stride: int = 2,
    plane_range_m: tuple[float, float] = (0.10, 0.55),
    surface_band_m: float = 0.040,
    min_pixels: int = 200,
) -> dict[str, Any]:
    """Measure local depth rise and optical flow compensated for small camera motion.

    Registers the ``after`` RGB-D frame onto the ``before`` frame via ECC over
    ``static_mask`` (defaulting to the upper half of the fitted support plane),
    calibrates depth/flow noise floors on the paired static background, and
    evaluates excess depth rise and optical flow on ``active_mask`` (defaulting
    to the lower half of the fitted support plane).
    """
    diagnostics: dict[str, Any] = {"ecc_ok": False}
    try:
        if (
            before_bgr is None
            or before_depth is None
            or after_bgr is None
            or after_depth is None
            or before_bgr.ndim != 3
            or after_bgr.shape != before_bgr.shape
            or before_depth.shape != before_bgr.shape[:2]
            or after_depth.shape != before_depth.shape
        ):
            raise ValueError("Mismatched or missing registered RGB-D images")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        scale = float(depth_scale_m)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid depth_scale_m")
        k_mat = _as_intrinsics(k)
        dist = np.asarray(distortion, dtype=float)
        z_min, z_max = float(plane_range_m[0]), float(plane_range_m[1])

        h, w = before_depth.shape
        work_w = (w + stride - 1) // stride
        work_h = (h + stride - 1) // stride
        colors = [
            cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
            if stride > 1
            else img.copy()
            for img in (before_bgr, after_bgr)
        ]
        raw_depth = [
            d[::stride, ::stride].astype(np.float32) for d in (before_depth, after_depth)
        ]
        z0 = raw_depth[0] * scale
        y_idx, x_idx = np.indices(z0.shape, dtype=np.float32)
        uv = np.stack((stride * x_idx, stride * y_idx), axis=-1).reshape(-1, 1, 2)
        rays = cv2.undistortPoints(uv, k_mat, dist).reshape(*x_idx.shape, 2)

        sample_step = max(1, 3 if stride <= 2 else 2)
        sampled_z = z0[::sample_step, ::sample_step]
        near = (sampled_z >= z_min) & (sampled_z <= z_max)
        near_pts = (
            np.column_stack((rays[::sample_step, ::sample_step][near], np.ones(int(near.sum()))))
            * sampled_z[near, None]
        )
        plane = fit_dominant_plane(near_pts, min_points=min(min_pixels, 100))
        origin = np.asarray(plane["origin"], dtype=np.float64)
        normal = np.asarray(plane["normal"], dtype=np.float64)
        plane_mad = float(plane["mad_m"])
        diagnostics["plane_mad_m"] = plane_mad

        normal_ray = rays[:, :, 0] * normal[0] + rays[:, :, 1] * normal[1] + normal[2]
        offset = float(normal @ origin)

        def _surface_mask(d_m: np.ndarray) -> np.ndarray:
            return (d_m > 0) & np.isfinite(d_m) & (np.abs(normal_ray * d_m - offset) < surface_band_m)

        surface = _surface_mask(z0)
        if not np.any(surface):
            raise ValueError("No registered surface depth on dominant plane")

        table_depth = np.divide(offset, normal_ray, out=np.zeros_like(normal_ray), where=normal_ray != 0)
        in_range_surface = surface & (table_depth >= z_min) & (table_depth <= z_max)

        if static_mask is not None:
            if static_mask.shape != before_depth.shape:
                raise ValueError("static_mask shape must match image shape")
            static_work = np.asarray(static_mask[::stride, ::stride], dtype=bool) & in_range_surface
        else:
            surf_rows = np.flatnonzero(in_range_surface.any(axis=1))
            split_row = (surf_rows[0] + surf_rows[-1]) / 2.0
            static_work = in_range_surface & (y_idx < split_row)

        if active_mask is not None:
            if active_mask.shape != before_depth.shape:
                raise ValueError("active_mask shape must match image shape")
            active_work = np.asarray(active_mask[::stride, ::stride], dtype=bool) & surface
        else:
            surf_rows = np.flatnonzero(surface.any(axis=1))
            split_row = (surf_rows[0] + surf_rows[-1]) / 2.0
            active_work = surface & (y_idx >= split_row)

        gray = [cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in colors]
        reg = register_static_background(gray[0], gray[1], static_work, min_pixels=min_pixels)
        warp = reg["warp_2x3"]
        size = gray[0].shape[::-1]

        def _align(arr: np.ndarray, interp: int) -> np.ndarray:
            return cv2.warpAffine(arr, warp, size, flags=interp | cv2.WARP_INVERSE_MAP)

        aligned_bgr = _align(colors[1], cv2.INTER_LINEAR)
        aligned_depth = _align(raw_depth[1], cv2.INTER_NEAREST)
        valid_overlap = _align(np.ones_like(z0), cv2.INTER_LINEAR) == 1.0

        paired_surface = surface & _surface_mask(aligned_depth * scale) & valid_overlap
        plane_band = max(3.0 * plane_mad, scale)
        far_mask = static_work & paired_surface & (np.abs(normal_ray * z0 - offset) <= plane_band)
        near_mask = active_work & paired_surface

        cy, cx = np.nonzero(near_mask)
        fy, fx = np.nonzero(far_mask)
        if len(cy) < min_pixels or len(fy) < min_pixels:
            raise ValueError("Insufficient paired active or static reference pixels")

        diagnostics.update(
            ecc_ok=True,
            ecc_model=reg["model"],
            ecc_score=float(reg["score"]),
            ecc_shift_px=float(stride * reg["rms_shift_px"]),
            static_pixels=int(len(fy)),
            active_pixels=int(len(cy)),
        )

        depth_code_mm = 1000.0 * scale
        delta_all_mm = (raw_depth[0] - aligned_depth) * depth_code_mm
        bg_med = float(np.median(delta_all_mm[far_mask]))
        far_delta = delta_all_mm[far_mask] - bg_med
        bg_p95 = float(np.percentile(far_delta, 95))
        bg_mad = float(np.median(np.abs(far_delta)))
        active_delta_mm = delta_all_mm[near_mask] - bg_med
        p95, p99 = (float(v) for v in np.percentile(active_delta_mm, [95, 99]))

        aligned_gray = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2GRAY)
        flow_field = stride * cv2.calcOpticalFlowFarneback(
            gray[0], aligned_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        bg_flow = float(np.percentile(np.linalg.norm(flow_field[far_mask], axis=1), 95))
        active_flow = flow_field[near_mask]
        flow_mag_p90 = float(np.percentile(np.linalg.norm(active_flow, axis=1), 90))

        directed_p90 = None
        if target_uv is not None:
            t_uv = np.asarray(target_uv, dtype=np.float64).reshape(2)
            direction = t_uv - stride * np.column_stack((cx, cy))
            toward = (active_flow * direction).sum(axis=1) / np.maximum(
                1.0, np.linalg.norm(direction, axis=1)
            )
            directed_p90 = float(np.percentile(toward, 90))

        flow_metric = flow_mag_p90 if directed_p90 is None else directed_p90
        if not np.isfinite([flow_metric, bg_flow, p95, p99, bg_med, bg_p95, bg_mad]).all():
            raise ValueError("Non-finite registered flow or depth residual")

        depth_limit = float(max(2.0, bg_p95 + max(depth_code_mm, 1.4826 * bg_mad)))
        flow_limit = float(max(float(stride), 2.0 * bg_flow))
        change_detected = bool(p99 > depth_limit or flow_metric > flow_limit)

        result: dict[str, Any] = {
            "valid": True,
            **diagnostics,
            "delta_p95_mm": p95,
            "delta_p99_mm": p99,
            "frac_gt_2mm": float(np.mean(active_delta_mm > 2.0)),
            "flow_p90_px": flow_mag_p90,
            "bg_flow_p95_px": bg_flow,
            "bg_depth_med_mm": bg_med,
            "bg_depth_p95_mm": bg_p95,
            "bg_depth_mad_mm": bg_mad,
            "excess_depth_p99_mm": float(p99 - max(0.0, bg_p95)),
            "excess_flow_px": float(flow_metric - bg_flow),
            "depth_limit_mm": depth_limit,
            "flow_limit_px": flow_limit,
            "change_detected": change_detected,
        }
        if directed_p90 is not None:
            result["flow_toward_target_p90_px"] = directed_p90
        return result
    except (
        AttributeError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        np.linalg.LinAlgError,
        cv2.error,
    ) as exc:
        return {"valid": False, "reason": str(exc), **diagnostics}


# ---------------------------------------------------------------------------
# Agent-facing workspace CLI (`python -m api.perception ...`)
# Strictly communicates over `RAX_MCP_SOCKET` via `.runtime.Context` and reads
# only observation files inside the agent workspace.
# ---------------------------------------------------------------------------

_KNOWN_CAMERAS = ("base", "left_arm", "right_arm")


def _parse_pixel(token: str) -> list[float]:
    parts = token.split(",")
    if len(parts) != 2:
        raise ValueError(f"Expected pixel 'u,v', got {token!r}")
    u, v = float(parts[0]), float(parts[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        raise ValueError(f"Non-finite pixel coordinates: {token!r}")
    return [u, v]


def _parse_box(token: str) -> list[float]:
    parts = token.split(",")
    if len(parts) != 4:
        raise ValueError(f"Expected 4-number box 'x1,y1,x2,y2', got {token!r}")
    vals = [float(p) for p in parts]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Non-finite box values: {token!r}")
    return vals


def _workspace_file(workspace: Path, path: str | Path) -> Path:
    root = workspace.resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Path outside workspace: {path!r}")
    return target


def _find_saved_observation(workspace: Path, obs_id: str) -> dict[str, Any] | None:
    """Locate an already-saved observation's ``meta.json`` under ``workspace/runtime/frames``."""
    if not obs_id or Path(obs_id).name != obs_id or obs_id in (".", ".."):
        raise ValueError("Expected a single observation ID")
    frames_root = _workspace_file(workspace, "runtime/frames")
    if not frames_root.is_dir():
        return None
    direct = _workspace_file(workspace, frames_root / obs_id / "meta.json")
    if direct.is_file():
        return json.loads(direct.read_text())
    for meta_path in sorted((_workspace_file(workspace, p) for p in frames_root.glob("*/meta.json")),
                            key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            continue
        if meta.get("observation_id") == obs_id or meta.get("frame_id") == obs_id:
            return meta
    return None


def _resolve_observation(ctx: Any | None, workspace: Path, obs_id: str) -> dict[str, Any]:
    saved = _find_saved_observation(workspace, obs_id)
    if saved is not None:
        return saved
    if ctx is None:
        raise FileNotFoundError(f"Observation {obs_id!r} not found under {workspace / 'runtime/frames'}")
    return ctx.value("evo_history", observation_id=obs_id)


def _load_camera_rgbd(
    workspace: Path,
    observation: dict[str, Any],
    camera: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load BGR color, raw uint16 depth, and camera metadata from a workspace observation."""
    ws = Path(workspace).resolve()
    cameras = observation.get("cameras") or {}
    if camera not in cameras:
        raise ValueError(f"Camera {camera!r} missing from observation {observation.get('observation_id')!r}")
    cam = dict(cameras[camera])
    bgr = None
    depth = None

    if cam.get("path"):
        rgb_path = (ws / cam["path"]).resolve()
        if not rgb_path.is_relative_to(ws) or not rgb_path.is_file():
            raise FileNotFoundError(f"RGB frame missing inside workspace: {cam['path']}")
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)

    if cam.get("depth_path"):
        depth_path = (ws / cam["depth_path"]).resolve()
        if not depth_path.is_relative_to(ws) or not depth_path.is_file():
            raise FileNotFoundError(f"Depth frame missing inside workspace: {cam['depth_path']}")
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

    if (bgr is None or depth is None or "k" not in cam) and cam.get("evr_snapshot_path"):
        from .evo_wrist_capture import decode_evr1

        evr_path = (ws / cam["evr_snapshot_path"]).resolve()
        if not evr_path.is_relative_to(ws) or not evr_path.is_file():
            raise FileNotFoundError(f"EVR snapshot missing inside workspace: {cam['evr_snapshot_path']}")
        evr_meta, evr_bgr, evr_depth = decode_evr1(evr_path.read_bytes())
        if bgr is None:
            bgr = evr_bgr
        if depth is None:
            depth = evr_depth
        for key in ("k", "distortion", "depth_scale_m", "width", "height", "registered"):
            cam.setdefault(key, evr_meta.get(key))

    if bgr is None:
        raise ValueError(f"Unable to load RGB image for camera {camera!r}")
    if depth is None:
        raise ValueError(f"No registered depth image available for camera {camera!r}")
    if "k" not in cam or "depth_scale_m" not in cam:
        raise ValueError(f"Camera {camera!r} metadata missing intrinsics 'k' or 'depth_scale_m'")
    return bgr, depth, cam


def cli_observe(ctx: Any, *, cameras: list[str] | None = None) -> dict[str, Any]:
    obs = ctx.value("evo_observe")
    selected = list(cameras) if cameras else list((obs.get("cameras") or {}).keys())
    unknown = [c for c in selected if c not in _KNOWN_CAMERAS]
    if unknown:
        raise ValueError(f"Unknown camera(s): {unknown}")
    out_cams: dict[str, Any] = {}
    all_cams = obs.get("cameras") or {}
    for name in selected:
        if name not in all_cams:
            continue
        meta = all_cams[name]
        out_cams[name] = {
            k: meta[k]
            for k in (
                "width",
                "height",
                "capture_us",
                "path",
                "depth_path",
                "depth_scale_m",
                "registered",
                "serial",
                "evr_snapshot_path",
            )
            if k in meta
        }
    return {
        "ok": True,
        "observation_id": obs.get("observation_id"),
        "frame_id": obs.get("frame_id"),
        "cameras": out_cams,
        "errors": obs.get("errors") or {},
    }


def cli_project(
    ctx: Any,
    *,
    obs_id: str,
    camera: str,
    pixels: list[list[float]],
    radius: int = 3,
    ray_only: bool = False,
) -> dict[str, Any]:
    if not pixels:
        raise ValueError("Provide at least one --pixels u,v entry")
    if not ray_only:
        try:
            reply = ctx.value(
                "evo_pixel_to_position",
                observation_id=obs_id,
                camera=camera,
                pixels=pixels,
                radius=int(radius),
            )
            return {
                "ok": True,
                "mode": "pixel_to_position",
                "observation_id": obs_id,
                "camera": camera,
                "frame": reply.get("frame", "base_link"),
                "points": reply.get("points", []),
            }
        except RuntimeError:
            pass
    rays = []
    frame = "base_link"
    for px in pixels:
        ray = ctx.value("evo_camera_ray", observation_id=obs_id, camera=camera, pixel=px)
        frame = ray.get("frame", frame)
        rays.append({"pixel": px, "origin": ray.get("origin"), "direction": ray.get("direction")})
    return {
        "ok": True,
        "mode": "camera_ray",
        "observation_id": obs_id,
        "camera": camera,
        "frame": frame,
        "rays": rays,
    }


def _json_object(workspace, value):
    raw = value if value.lstrip().startswith("{") else _workspace_file(workspace, value).read_text()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _calibration_fields(data):
    """Normalize saved intrinsics and the pinhole fields supplied by camera_geometry."""
    intrinsics = data.get("intrinsics")
    if isinstance(intrinsics, dict):
        data = {**intrinsics, **data}
    elif intrinsics is not None and data.get("k") is None:
        data = {**data, "k": intrinsics}
    if data.get("k") is None and all(key in data for key in ("fx", "fy", "cx", "cy")):
        data = {**data, "k": [[data["fx"], 0, data["cx"]], [0, data["fy"], data["cy"]], [0, 0, 1]]}
    if data.get("d") is not None and "distortion" not in data:
        data = {**data, "distortion": data["d"]}
    return data


def _camera_transform(calibration):
    if calibration.get("t_cam_from_world") is not None:
        return calibration["t_cam_from_world"]
    pose = calibration.get("camera_to_base")
    if pose is None:
        return None
    # Evo reports the optical frame pose in base_link. Projection needs its inverse.
    r = _pose_rotation(pose["quaternion_xyzw"]).T
    t = np.eye(4)
    t[:3, :3] = r
    t[:3, 3] = -r @ _xyz(pose["position"])
    return t


# Evo v4.3 URDF camera body frames. "base" is the articulated head stream.
_CAMERA_LINKS = {"base": "base_camera", "left_arm": "left_arm_camera", "right_arm": "right_arm_camera"}
# REP-103 optical (right, down, forward) vectors expressed in body (forward, left, up).
_BODY_FROM_OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def _capture_fk(ctx, frame, links, chains):
    state = frame.get("capture_time_state") or {}
    stamp, source = frame.get("capture_us"), state.get("source_us")
    if type(stamp) is not int or type(source) is not int or min(stamp, source) <= 0 or abs(source - stamp) > 20_000:
        raise ValueError("FK needs the joint sample synchronized to this camera exposure")
    joints = state.get("positions") or {}
    # evo_fk fills omitted joint values from current feedback. Require every
    # articulated ancestor of these frames before asking it to evaluate old data.
    required = {"hip_pitch_joint", "carriage_joint"}
    for chain in chains:
        if chain == "head":
            required.update(("neck_pitch_joint", "neck_yaw_joint"))
        else:
            required.update(f"{chain}_joint{i}" for i in range(1, 8))
    if not required.issubset(joints) or not all(type(v) in (int, float) and math.isfinite(v) for v in joints.values()):
        raise ValueError("Incomplete or invalid capture-time joint positions")
    result = ctx.value("evo_fk", joints=joints, links=links)
    if result.get("frame") != "base_link":
        raise ValueError("Expected FK poses in base_link")
    return result["poses"]


def _base_from_pose(pose):
    transform = np.eye(4)
    transform[:3, :3] = _pose_rotation(pose["quaternion_xyzw"])
    transform[:3, 3] = _xyz(pose["position"])
    return transform


def camera_to_base(ctx, observation, camera, *, source="calibrated"):
    """Return T_base_from_optical for this exposure, in metres, with provenance.

    Calibrated mode reads only the saved Evo frame. Explicit CAD mode uses
    read-only FK at capture time for the v4.3 Waveshare mounting geometry.
    """
    if camera not in _CAMERA_LINKS:
        raise ValueError("Expected the base, left_arm, or right_arm camera")
    frame = observation["cameras"][camera]
    if source == "calibrated":
        if frame.get("geometry_validated") is not True or not frame.get("camera_to_base") or not frame.get("provenance"):
            raise ValueError("Validated camera_to_base and its provenance are unavailable for this capture")
        transform = _base_from_pose(frame["camera_to_base"])
        provenance = frame["provenance"]
    elif source == "cad":
        if frame.get("serial") or frame.get("registered"):
            raise ValueError("The v4.3 Waveshare mount cannot be assumed for an external RGB-D camera")
        link = _CAMERA_LINKS[camera]
        chain = "head" if camera == "base" else camera.split("_")[0]
        pose = _capture_fk(ctx, frame, [link], [chain])[link]
        transform = _base_from_pose(pose)
        transform[:3, :3] = transform[:3, :3] @ _BODY_FROM_OPTICAL
        provenance = f"Evo v4.3 URDF {link}, nominal REP-103 optical axes"
    else:
        raise ValueError("Camera source must be calibrated or cad")
    return {"camera": camera, "capture_us": frame["capture_us"], "source": source, "provenance": provenance,
            "t_base_from_optical": transform.tolist()}


def jaw_tip_fk(ctx, observation, camera, side):
    """Return the modelled jaw centre in base_link at this camera exposure, in metres."""
    if camera not in _CAMERA_LINKS or side not in ("left", "right"):
        raise ValueError("Expected a head/wrist camera and left or right gripper")
    frame = observation["cameras"][camera]
    link = f"{side}_finger_tip"
    tip = _xyz(_capture_fk(ctx, frame, [link], [side])[link]["position"])
    return {"link": link, "frame": "base_link", "capture_us": frame["capture_us"], "position_base_m": tip.tolist()}


def project_jaw_tip(ctx, observation, camera, side, *, source="calibrated"):
    """Project the URDF fingertip centre of the selected gripper in the raw capture.

    The fixed frame is the jaw centre at tip height. The model does not supply
    separate moving contact-pad positions. Pixels beyond the image are retained
    with in_bounds=False. Behind-camera points have uv_px=None.
    """
    extrinsic = camera_to_base(ctx, observation, camera, source=source)
    frame = _calibration_fields(observation["cameras"][camera])
    model, distortion = frame.get("distortion_model"), frame.get("distortion")
    if frame.get("k") is None or distortion is None or model is None:
        raise ValueError("Projection needs intrinsics and a supported distortion model for the captured image")
    tip = jaw_tip_fk(ctx, observation, camera, side)
    projected = project_points_to_image([tip["position_base_m"]], frame["k"], distortion=distortion, distortion_model=model,
                                        t_cam_from_world=np.linalg.inv(extrinsic["t_base_from_optical"]),
                                        image_hw=(frame["height"], frame["width"]))
    pixel = projected["uv_px"][0]
    return {**extrinsic, **tip, "depth_m": float(projected["depth_m"][0]),
            "uv_px": pixel.tolist() if np.isfinite(pixel).all() else None, "in_bounds": bool(projected["in_bounds"][0])}


def cli_overlay(args, context_factory):
    """Load calibration and geometry locally. Open a session only for missing data or FK."""
    ws = args.workspace.resolve()
    if __package__ == "api":
        ws = _workspace_file(Path(__file__).resolve().parents[1], ws)
    geometry = _json_object(ws, args.geometry)
    calibration = _json_object(ws, args.calibration) if args.calibration else {}
    output = _workspace_file(ws, args.output)
    if output.suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise ValueError("Overlay output must be PNG or JPEG")
    frame = geometry.pop("frame", None)
    if frame not in (None, "optical", "base_link"):
        raise ValueError("Geometry frame must be optical or base_link")
    if args.links and frame == "optical":
        raise ValueError("--links requires geometry in base_link")
    with ExitStack() as stack:
        ctx = None

        def session():
            nonlocal ctx
            if ctx is None:
                ctx = stack.enter_context(context_factory())
            return ctx

        observation = {}
        if args.obs:
            if not args.camera:
                raise ValueError("--obs requires --camera")
            observation = _find_saved_observation(ws, args.obs)
            if observation is None:
                observation = session().value("evo_history", observation_id=args.obs)
            cam = observation["cameras"][args.camera]
            calibration = {**_calibration_fields(cam), **_calibration_fields(calibration)}
            image_path = _workspace_file(ws, cam["path"])
        else:
            image_path = _workspace_file(ws, args.image)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        wants_base = bool(args.links) or frame == "base_link"
        calibration = _calibration_fields(calibration)
        need_intrinsics = calibration.get("k") is None
        need_pose = wants_base and _camera_transform(calibration) is None
        if args.obs and (need_intrinsics or need_pose):
            live = session().value("evo_camera_geometry", camera=args.camera, capture_us=cam["capture_us"],
                                   width=image.shape[1], height=image.shape[0])
            live = _calibration_fields(live)
            if need_intrinsics:
                for key in ("k", "distortion", "distortion_model"):
                    if key in live:
                        calibration[key] = live[key]
            if need_pose:
                for key in ("camera_to_base", "t_cam_from_world", "geometry_validated"):
                    if key in live:
                        calibration[key] = live[key]
            if not calibration.get("capture_time_state") and live.get("capture_time_state"):
                calibration["capture_time_state"] = live["capture_time_state"]
        if calibration.get("k") is None:
            raise ValueError("Missing camera intrinsics. Supply --calibration with k and optional distortion")
        model = calibration.get("distortion_model")
        if model is not None:
            sizes = {"plumb_bob": (4, 5), "rational_polynomial": (8, 12, 14), "none": (0,)}
            if len(calibration.get("distortion", ())) not in sizes.get(model, ()):
                raise ValueError(f"Unsupported pinhole distortion model or coefficients: {model}")
        for key, size in (("width", image.shape[1]), ("height", image.shape[0])):
            if key in calibration and calibration[key] != size:
                raise ValueError(f"Image {key} differs from calibration")
        transform = None if frame == "optical" else _camera_transform(calibration)
        if wants_base and transform is None:
            raise ValueError("Base-link geometry and FK links require a calibrated base-to-camera transform")
        if transform is not None and calibration.get("geometry_validated") is False:
            raise ValueError("Camera-to-base geometry is not validated")
        fk_source = None
        if args.links:
            state = calibration.get("capture_time_state", observation.get("state"))
            joints = (state or {}).get("positions")
            if args.obs and not joints:
                raise ValueError("FK overlay requires recorded joint positions for this observation")
            poses = session().value("evo_fk", links=args.links, **({"joints": joints} if joints else {}))["poses"]
            fk_source = ("capture" if calibration.get("capture_time_state") else "observation") if joints else "current"
            geometry.setdefault("frames", []).extend({**poses[name], "label": name} for name in args.links)
        annotated, summary = render_geometry_overlay(
            image, calibration["k"], distortion=calibration.get("distortion", ()),
            t_cam_from_world=transform, brighten_alpha=args.brighten,
            brighten_beta=0 if args.brighten == 1 else 12, **geometry,
        )
    encoded, data = cv2.imencode(output.suffix.lower(), annotated)
    if not encoded:
        raise OSError(f"Could not encode overlay for {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp.write(data)
            temp.flush()
            temp_path.replace(output)
        finally:
            temp_path.unlink(missing_ok=True)
    return {"ok": True, "output": str(output), **({"fk_joints": fk_source} if args.links else {}), **summary}


def cli_plane_fit(
    ctx: Any | None,
    *,
    obs_id: str,
    camera: str,
    workspace: Path,
    stride: int = 4,
    z_range_m: tuple[float, float] = (0.10, 0.55),
) -> dict[str, Any]:
    obs = _resolve_observation(ctx, workspace, obs_id)
    _, depth, cam = _load_camera_rgbd(workspace, obs, camera)
    pts, _, _ = backproject_depth(
        depth,
        cam["k"],
        depth_scale_m=float(cam["depth_scale_m"]),
        distortion=cam.get("distortion", ()),
        stride=int(stride),
        z_range_m=z_range_m,
    )
    plane = fit_dominant_plane(pts)
    cam_height = float(height_above_plane(np.zeros(3, dtype=np.float64), plane["origin"], plane["normal"]))
    return {
        "ok": True,
        "observation_id": obs.get("observation_id", obs_id),
        "camera": camera,
        "frame": f"{camera}_optical_frame",
        "origin_cam_m": plane["origin"],
        "normal_cam": plane["normal"],
        "mad_m": plane["mad_m"],
        "inlier_count": plane["inlier_count"],
        "inlier_fraction": plane["inlier_fraction"],
        "height_camera_above_plane_m": cam_height,
    }


def cli_diff(
    ctx: Any | None,
    *,
    before_id: str,
    after_id: str,
    camera: str,
    workspace: Path,
    target_uv: tuple[float, float] | None = None,
    stride: int = 2,
) -> dict[str, Any]:
    obs_before = _resolve_observation(ctx, workspace, before_id)
    obs_after = _resolve_observation(ctx, workspace, after_id)
    bgr0, depth0, cam0 = _load_camera_rgbd(workspace, obs_before, camera)
    bgr1, depth1, _ = _load_camera_rgbd(workspace, obs_after, camera)
    result = measure_background_compensated_change(
        bgr0,
        depth0,
        bgr1,
        depth1,
        k=cam0["k"],
        depth_scale_m=float(cam0["depth_scale_m"]),
        distortion=cam0.get("distortion", ()),
        target_uv=target_uv,
        stride=int(stride),
    )
    return {
        "ok": bool(result.get("valid")),
        "before_observation_id": obs_before.get("observation_id", before_id),
        "after_observation_id": obs_after.get("observation_id", after_id),
        "camera": camera,
        **result,
    }


def cli_sam(
    ctx: Any,
    *,
    obs_id: str,
    camera: str,
    prompt: str | None = None,
    box: list[float] | None = None,
    roi: list[float] | None = None,
    space: str | None = None,
    timeout_s: float = 125.0,
) -> dict[str, Any]:
    from .sam import Sam

    kwargs: dict[str, Any] = {}
    if prompt:
        kwargs["prompt"] = prompt
    if box is not None:
        kwargs["box"] = box
    if roi is not None:
        kwargs["roi"] = roi
    if space:
        kwargs["space"] = space
    sam = Sam(ctx)
    job = sam.segment(obs_id, camera=camera, **kwargs)
    result = sam.wait(job, timeout_s=float(timeout_s))
    frames_summary = []
    for frame in result.get("frames", ()):
        objects = [
            {
                "id": obj.get("id"),
                "score": obj.get("score"),
                "box": obj.get("box"),
                "mask_path": (obj.get("mask") or {}).get("path"),
            }
            for obj in frame.get("objects", ())
        ]
        frames_summary.append(
            {
                "overlay_path": (frame.get("overlay") or {}).get("path"),
                "object_count": len(objects),
                "objects": objects,
            }
        )
    return {
        "ok": True,
        "job_id": job.get("job_id"),
        "observation_id": obs_id,
        "camera": camera,
        "frames": frames_summary,
    }


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m api.perception",
        description="Agent-facing multimodal perception CLI over RAX_MCP_SOCKET.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_obs = sub.add_parser("observe", help="Capture a fresh observation and return compact camera metadata.")
    p_obs.add_argument("--cameras", nargs="+", choices=_KNOWN_CAMERAS, help="Subset of cameras to report")

    p_proj = sub.add_parser("project", help="Project image pixel(s) to 3D base_link position or calibrated ray.")
    p_proj.add_argument("--obs", required=True, help="Observation ID")
    p_proj.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_proj.add_argument("--pixels", nargs="+", required=True, help="Pixel coordinates as u,v pairs")
    p_proj.add_argument("--radius", type=int, default=3, help="Depth patch radius in pixels (default 3)")
    p_proj.add_argument("--ray-only", action="store_true", help="Always query calibrated camera_ray")

    overlay = sub.add_parser("overlay", help="Draw geometry on a calibrated workspace image.")
    source = overlay.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Workspace image path")
    source.add_argument("--obs", help="Saved observation ID")
    overlay.add_argument("--camera", choices=_KNOWN_CAMERAS)
    overlay.add_argument("--workspace", type=Path, default=Path.cwd())
    overlay.add_argument("--calibration", help="File or inline JSON with k, distortion, optional t_cam_from_world")
    overlay.add_argument("--geometry", required=True, help="File or inline JSON with points, polylines, planes, frames")
    overlay.add_argument("--links", nargs="+", help="Add FK frames in base_link")
    overlay.add_argument("--brighten", type=float, default=1.15, help="Brightness gain (1 disables brightening)")
    overlay.add_argument("--output", required=True, help="Workspace PNG or JPEG output path")

    p_plane = sub.add_parser("plane-fit", help="Fit dominant 3D support plane from a saved RGB-D observation.")
    p_plane.add_argument("--obs", required=True, help="Observation ID or frame_id")
    p_plane.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_plane.add_argument("--workspace", type=Path, default=Path.cwd(), help="Agent workspace directory")
    p_plane.add_argument("--stride", type=int, default=4)
    p_plane.add_argument("--z-min", type=float, default=0.10)
    p_plane.add_argument("--z-max", type=float, default=0.55)

    p_diff = sub.add_parser("diff", help="ECC background-compensated RGB + depth change check between two captures.")
    p_diff.add_argument("--before", required=True, help="Before observation ID or frame_id")
    p_diff.add_argument("--after", required=True, help="After observation ID or frame_id")
    p_diff.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_diff.add_argument("--workspace", type=Path, default=Path.cwd())
    p_diff.add_argument("--target-uv", help="Optional target pixel 'u,v' for directed optical flow")
    p_diff.add_argument("--stride", type=int, default=2)

    p_sam = sub.add_parser("sam", help="Run synchronous SAM segmentation via evo_sam_segment + evo_sam_result.")
    p_sam.add_argument("--obs", required=True, help="Observation ID")
    p_sam.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_sam.add_argument("--prompt", help="Text prompt")
    p_sam.add_argument("--box", help="Bounding box x1,y1,x2,y2")
    p_sam.add_argument("--roi", help="ROI x1,y1,x2,y2")
    p_sam.add_argument("--space", choices=("captured", "rectified"))
    p_sam.add_argument("--timeout", type=float, default=125.0)

    return parser


def main(argv: list[str] | None = None, *, context_factory: Any | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if context_factory is None:
        from .runtime import Context
        context_factory = Context

    def _run_with_optional_ctx(fn):
        # Local workspace-cached plane-fit / diff can succeed offline without opening RAX_MCP_SOCKET.
        try:
            return fn(None)
        except FileNotFoundError:
            with context_factory() as ctx:
                return fn(ctx)

    if cmd == "overlay":
        try:
            result = cli_overlay(args, context_factory)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
            result = {"ok": False, "error": str(exc)}
    elif cmd == "plane-fit":
        result = _run_with_optional_ctx(
            lambda ctx: cli_plane_fit(
                ctx,
                obs_id=args.obs,
                camera=args.camera,
                workspace=args.workspace,
                stride=args.stride,
                z_range_m=(args.z_min, args.z_max),
            )
        )
    elif cmd == "diff":
        if args.target_uv:
            tu, tv = _parse_pixel(args.target_uv)
            target: tuple[float, float] | None = (tu, tv)
        else:
            target = None
        result = _run_with_optional_ctx(
            lambda ctx: cli_diff(
                ctx,
                before_id=args.before,
                after_id=args.after,
                camera=args.camera,
                workspace=args.workspace,
                target_uv=target,
                stride=args.stride,
            )
        )
    else:
        with context_factory() as ctx:
            if cmd == "observe":
                result = cli_observe(ctx, cameras=args.cameras)
            elif cmd == "project":
                pixels = [_parse_pixel(tok) for tok in args.pixels]
                result = cli_project(
                    ctx,
                    obs_id=args.obs,
                    camera=args.camera,
                    pixels=pixels,
                    radius=args.radius,
                    ray_only=args.ray_only,
                )
            elif cmd == "sam":
                result = cli_sam(
                    ctx,
                    obs_id=args.obs,
                    camera=args.camera,
                    prompt=args.prompt,
                    box=_parse_box(args.box) if args.box else None,
                    roi=_parse_box(args.roi) if args.roi else None,
                    space=args.space,
                    timeout_s=args.timeout,
                )
            else:
                parser.error(f"Unknown command: {cmd}")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
