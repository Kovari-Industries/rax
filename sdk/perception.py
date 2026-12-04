"""General RGB-D geometric perception and background-compensated visual change detection.

Task-agnostic helpers usable both inside the RAX repository (``sdk.perception``)
and inside generated agent workspaces (``api.perception``):

- ``backproject_depth``: calibrated RGB-D pixel back-projection with distortion.
- ``fit_dominant_plane``: deterministic RANSAC + SVD plane fit with MAD scatter.
- ``height_above_plane``: signed perpendicular height above a fitted plane.
- ``register_static_background``: masked OpenCV ECC affine/translation registration.
- ``measure_background_compensated_change``: ECC-aligned depth rise & optical flow
  relative to a static background region (for grasp gather, slip, contact, or motion
  verification without task-specific magic numbers).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def _as_intrinsics(k: Any) -> np.ndarray:
    arr = np.asarray(k, dtype=float).reshape(3, 3)
    if not np.isfinite(arr).all() or min(float(arr[0, 0]), float(arr[1, 1])) <= 0:
        raise ValueError("Invalid camera intrinsics matrix k")
    return arr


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
