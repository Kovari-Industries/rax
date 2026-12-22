"""ECC static-background registration and background-compensated RGB-D change detection."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..geometry import as_intrinsics, as_vector, invert_se3, pose_to_se3
from .camera import project_box_mask, project_points_to_image, undistort_pixels
from .plane import fit_dominant_plane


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
                rms_shift = float(np.sqrt(np.mean(np.sum(shifts**2, axis=1))))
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
    distortion_model: str | None = None,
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
        k_mat = as_intrinsics(k)
        dist = np.asarray(distortion, dtype=np.float64)
        z_min, z_max = float(plane_range_m[0]), float(plane_range_m[1])

        h, w = before_depth.shape
        work_w = (w + stride - 1) // stride
        work_h = (h + stride - 1) // stride
        colors = [
            cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA) if stride > 1 else img.copy()
            for img in (before_bgr, after_bgr)
        ]
        raw_depth = [d[::stride, ::stride].astype(np.float32) for d in (before_depth, after_depth)]
        z0 = raw_depth[0] * scale
        y_idx, x_idx = np.indices(z0.shape, dtype=np.float32)
        uv = np.stack((stride * x_idx, stride * y_idx), axis=-1).reshape(-1, 1, 2)
        rays = undistort_pixels(uv, k_mat, dist, distortion_model=distortion_model).reshape(*x_idx.shape, 2)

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


def merge_per_hand_evidence(
    per_camera_points: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    camera_order: Sequence[str] = ("base", "left_arm", "right_arm"),
    hand_preferences: Sequence[Sequence[str]] = (
        ("base", "left_arm", "right_arm"),
        ("base", "right_arm", "left_arm"),
    ),
    prefer_single_camera: str = "base",
) -> dict[str, Any] | None:
    """Aggregate dual-hand proof-lift or contact evidence across single or wrist-only cameras.

    Prefers a single camera observing both hands (e.g. ``base``, or any camera where both
    hands pass), then merges per-hand evidence across cameras according to ``hand_preferences``.
    Returns ``None`` when fewer than ``len(hand_preferences)`` hands have evidence.
    """
    n_hands = len(hand_preferences)
    for name in camera_order:
        cam_pts = per_camera_points.get(name)
        if not cam_pts or len(cam_pts) < n_hands:
            continue
        if not all(idx in cam_pts for idx in range(n_hands)):
            continue
        pts = [dict(cam_pts[idx]) for idx in range(n_hands)]
        if name == prefer_single_camera or all(bool(pt.get("ok")) for pt in pts):
            return {"ok": all(bool(pt.get("ok")) for pt in pts), "camera": name, "points": pts}

    merged: list[dict[str, Any]] = []
    used_cams: list[str] = []
    for hand_idx, prefs in enumerate(hand_preferences):
        chosen: dict[str, Any] | None = None
        for cname in prefs:
            cand = per_camera_points.get(cname, {}).get(hand_idx)
            if cand is not None:
                chosen = dict(cand)
                if cname not in used_cams:
                    used_cams.append(cname)
                break
        if chosen is not None:
            merged.append(chosen)
    if len(merged) == n_hands:
        return {
            "ok": all(bool(pt.get("ok")) for pt in merged),
            "camera": "+".join(used_cams),
            "points": merged,
        }
    return None


# KOVARI fine-tip contact midpoint in the Evo palm frame. The STEP toe ends at
# 78 mm, the modeled rubber pad center is at 73 mm and the slide origin at -27.36 mm.
OPENARM_FINE_TIP_NIP_IN_PALM_M = (-0.01819465, 0.0, 0.04564)

_DEFAULT_HAND_EXCLUSION_BOXES: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.042, -0.090, -0.140), (0.042, 0.090, -0.020)),
    ((-0.032, -0.055, -0.035), (0.032, 0.055, 0.055)),
)


def align_frames_ransac(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
    max_shift_px: float = 40.0,
    min_inliers: int = 8,
    max_features: int = 1500,
) -> dict[str, Any]:
    """Align ``after_bgr`` onto ``before_bgr`` via ORB + RANSAC homography outside ``exclude_mask``."""
    if before_bgr.ndim != 3 or after_bgr.shape != before_bgr.shape:
        raise ValueError("before_bgr and after_bgr must be 3-channel images with identical shape")
    h, w = before_bgr.shape[:2]
    g0 = cv2.cvtColor(before_bgr, cv2.COLOR_BGR2GRAY)
    g1 = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)
    if exclude_mask is not None:
        if exclude_mask.shape != (h, w):
            raise ValueError("exclude_mask shape must match image shape")
        mask_u8 = (~np.asarray(exclude_mask, dtype=bool)).astype(np.uint8) * 255
    else:
        mask_u8 = np.full((h, w), 255, dtype=np.uint8)

    orb = cv2.ORB.create(int(max_features))
    kp0, des0 = orb.detectAndCompute(g0, mask_u8)
    kp1, des1 = orb.detectAndCompute(g1, mask_u8)
    fallback = {
        "aligned": False,
        "aligned_bgr": after_bgr.copy(),
        "valid_mask": np.ones((h, w), dtype=bool),
        "homography": np.eye(3, dtype=np.float64),
        "median_shift_px": 0.0,
        "inliers": 0,
    }
    if des0 is None or des1 is None or len(kp0) < max(12, min_inliers) or len(kp1) < max(12, min_inliers):
        return fallback
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des0, des1), key=lambda m: m.distance)[:300]
    if len(matches) < int(min_inliers):
        return fallback
    pts0 = np.asarray([kp0[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts1 = np.asarray([kp1[m.trainIdx].pt for m in matches], dtype=np.float32)
    homography, inliers = cv2.findHomography(pts1, pts0, cv2.RANSAC, 2.5)
    if homography is None or inliers is None:
        return fallback
    inl = inliers.ravel().astype(bool)
    n_inliers = int(np.count_nonzero(inl))
    if n_inliers < int(min_inliers):
        return fallback
    shift = float(np.median(np.linalg.norm(pts0[inl] - pts1[inl], axis=1)))
    if not math.isfinite(shift) or shift > float(max_shift_px):
        fallback["median_shift_px"] = shift if math.isfinite(shift) else 0.0
        fallback["inliers"] = n_inliers
        return fallback
    warped = cv2.warpPerspective(after_bgr, homography, (w, h), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones((h, w), dtype=np.float32), homography, (w, h), flags=cv2.INTER_LINEAR) > 0.99
    unexcl = mask_u8 > 0
    check_mask = unexcl & valid
    n_unexcl = int(np.count_nonzero(unexcl))
    n_check = int(np.count_nonzero(check_mask))
    if n_unexcl >= 100 and n_check < int(0.65 * n_unexcl):
        fallback["median_shift_px"] = shift
        fallback["inliers"] = n_inliers
        return fallback
    if n_check >= 40:
        g1_warp = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        _, _, raw_mad = _estimate_exposure_model(g0, g1, check_mask)
        _, _, warp_mad = _estimate_exposure_model(g0, g1_warp, check_mask)
        if warp_mad > raw_mad + 1.0:
            fallback["median_shift_px"] = shift
            fallback["inliers"] = n_inliers
            return fallback
    return {
        "aligned": True,
        "aligned_bgr": warped,
        "valid_mask": valid,
        "homography": homography,
        "median_shift_px": shift,
        "inliers": n_inliers,
    }


def _downward_tip_workspace_mask(
    shape_hw: tuple[int, int],
    stride: int,
    t_base_cam: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    tip_base: np.ndarray,
    *,
    distortion_model: str | None = None,
    max_ray_distance_m: float,
    max_plane_distance_m: float,
    require_downward_rays: bool = True,
) -> np.ndarray:
    hs, ws_ = shape_hw
    yy, xx = np.indices((hs, ws_), dtype=np.float64)
    uv = np.stack((xx * stride, yy * stride), axis=-1).reshape(-1, 1, 2)
    und = undistort_pixels(uv, k_mat, dist, distortion_model=distortion_model).reshape(hs, ws_, 2)
    rays_cam = np.concatenate((und, np.ones((hs, ws_, 1), dtype=np.float64)), axis=-1)
    rays_cam = rays_cam / np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    rays_base = rays_cam @ t_base_cam[:3, :3].T
    orig = t_base_cam[:3, 3]
    v_to_tip = tip_base - orig
    proj_t = np.maximum(0.0, np.sum(rays_base * v_to_tip[None, None, :], axis=-1))
    closest = orig[None, None, :] + rays_base * proj_t[..., None]
    ray_dist = np.linalg.norm(closest - tip_base[None, None, :], axis=-1)
    mask = ray_dist < float(max_ray_distance_m)
    if require_downward_rays:
        z_plane = min(float(orig[2]) - 0.04, float(tip_base[2]))
        down = rays_base[..., 2] < -0.04
        t_hit = np.where(down, (z_plane - orig[2]) / np.where(down, rays_base[..., 2], -1.0), -1.0)
        hit_x = orig[0] + t_hit * rays_base[..., 0]
        hit_y = orig[1] + t_hit * rays_base[..., 1]
        dist_xy = np.hypot(hit_x - tip_base[0], hit_y - tip_base[1])
        mask &= down & (t_hit > 0.08) & (t_hit < 1.80) & (dist_xy < float(max_plane_distance_m))
    return mask


def _fit_exposure_candidates(
    g0: np.ndarray,
    g1: np.ndarray,
    static_mask: np.ndarray,
) -> dict[str, Any]:
    """Fit additive, multiplicative, and affine exposure models on unsaturated static pixels.

    Returns ``best`` ``(alpha, beta, mad)``, all ``plausible`` models whose static-background MAD
    lies within ``best_mad + 0.75`` (so low-contrast backgrounds where additive bias and
    multiplicative gain are unidentifiable never extrapolate confidently to bright cloth),
    plus ``reliable`` and ``unsaturated_pixels``.
    """
    f0 = g0.astype(np.float32)
    f1 = g1.astype(np.float32)
    unsat = static_mask & (f0 >= 25.0) & (f0 <= 230.0) & (f1 >= 25.0) & (f1 <= 230.0)
    if int(np.count_nonzero(unsat)) < 80:
        unsat = static_mask & (f0 >= 8.0) & (f0 <= 248.0) & (f1 >= 8.0) & (f1 <= 248.0)
    n_unsat = int(np.count_nonzero(unsat))
    if n_unsat < 40:
        return {
            "best": (1.0, 0.0, 0.0),
            "plausible": [(1.0, 0.0, 0.0)],
            "reliable": False,
            "unsaturated_pixels": n_unsat,
        }

    x = f0[unsat]
    y = f1[unsat]
    # Model 1: pure additive bias (exact for brightness shifts).
    beta_add = float(np.median(y - x))
    res_add = float(np.median(np.abs(y - np.clip(x + beta_add, 0.0, 255.0))))
    candidates: list[tuple[float, float, float]] = [(1.0, beta_add, res_add)]
    best = candidates[0]

    # Model 2: pure multiplicative gain (exact for real camera shutter/ISO auto-exposure).
    alpha_mul = float(np.clip(np.median(y / np.maximum(x, 1.0)), 0.65, 1.50))
    res_mul = float(np.median(np.abs(y - np.clip(alpha_mul * x, 0.0, 255.0))))
    candidates.append((alpha_mul, 0.0, res_mul))
    if res_mul + 0.05 < best[2]:
        best = candidates[-1]

    # Model 3: affine gain + bias when static background spans enough contrast.
    x_span = float(np.percentile(x, 85) - np.percentile(x, 15))
    y_span = float(np.percentile(y, 85) - np.percentile(y, 15))
    if x_span >= 20.0:
        alpha_lin = float(np.clip(y_span / x_span, 0.65, 1.50))
        beta_lin = float(np.median(y - alpha_lin * x))
        res_lin = float(np.median(np.abs(y - np.clip(alpha_lin * x + beta_lin, 0.0, 255.0))))
        candidates.append((alpha_lin, beta_lin, res_lin))
        if res_lin + 0.25 < best[2]:
            best = candidates[-1]

    plausible = [c for c in candidates if c[2] <= best[2] + 0.75]
    return {
        "best": best,
        "plausible": plausible or [best],
        "reliable": True,
        "unsaturated_pixels": n_unsat,
    }


def _estimate_exposure_model(
    g0: np.ndarray,
    g1: np.ndarray,
    static_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Fit a robust global exposure mapping ``g1 ~= clip(alpha * g0 + beta, 0, 255)`` on static pixels."""
    return _fit_exposure_candidates(g0, g1, static_mask)["best"]


def _largest_component(mask_bool: np.ndarray, min_pixels: int) -> np.ndarray:
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_labels <= 1:
        return np.zeros_like(mask_bool, dtype=bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if int(stats[best, cv2.CC_STAT_AREA]) < int(min_pixels):
        return np.zeros_like(mask_bool, dtype=bool)
    return labels == best


def _receding_edge_evidence(
    before: np.ndarray,
    after: np.ndarray,
    *,
    near_cloth: np.ndarray,
    after_cloth: np.ndarray,
    vacated: np.ndarray,
    background: np.ndarray,
    flow: np.ndarray,
    lift: np.ndarray,
    stride: int,
    min_pixels: int,
    min_fraction: float,
) -> dict[str, Any] | None:
    """Check a retreating silhouette against independent detail inside the same moving cloth."""
    # Flow and projected lift are in full-resolution pixels. Allow cloth to
    # trail the tip, but reject jitter, mostly transverse and outsized motion.
    distance = float(np.linalg.norm(lift))
    direction = lift / distance
    along = flow @ direction
    across = flow[..., 0] * direction[1] - flow[..., 1] * direction[0]
    moving = (
        near_cloth
        & (along >= max(2 * stride, 0.15 * distance))
        & (along > np.abs(across))
        & (np.linalg.norm(flow, axis=2) <= 1.25 * distance)
    )
    required = max(min_pixels, math.ceil(min_fraction * int(near_cloth.sum())))
    edge = _largest_component(moving & vacated, min_pixels=required)
    # Require the old exterior edge. A hole in the cloth mask can be a shadow.
    if not edge.any() or not np.any(cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8)) & background):
        return None

    # Follow only the connected motion reaching this edge. Compare the same
    # texture with and without flow compensation, away from the silhouette,
    # gripper mask and invalid image borders at both sampling positions.
    _, labels = cv2.connectedComponents(moving.astype(np.uint8))
    connected = labels == labels[edge][0]
    kernel = np.ones((13, 13), np.uint8)
    overlap = cv2.erode((near_cloth & after_cloth).astype(np.uint8), kernel, borderValue=0)
    interior = connected & (overlap > 0)
    if int(interior.sum()) < min_pixels:
        return None
    yy, xx = np.indices(before.shape, dtype=np.float32)
    uv = np.dstack((xx, yy)) + flow / float(stride)

    def sample(image: np.ndarray) -> np.ndarray:
        return cv2.remap(image, uv, None, cv2.INTER_LINEAR)

    destination = cv2.erode(after_cloth.astype(np.float32), kernel, borderValue=0)
    inside = interior & (sample(destination) > 0.99)
    if int(inside.sum()) < min_pixels:
        return None

    def texture(gray: np.ndarray) -> np.ndarray:
        # Three standard deviations fit within the eroded six-pixel margin.
        gray = gray.astype(np.float32)
        return gray - cv2.GaussianBlur(gray, kernel.shape, 2.0)

    src = texture(before)[inside]
    dst = texture(after)
    fixed = dst[inside]
    tracked = sample(dst)[inside]
    if min(src.std(), fixed.std(), tracked.std()) < 1.0:
        return None
    fixed_corr, tracked_corr = np.corrcoef([src, fixed, tracked])[0, 1:]
    # A moving shadow can drag optical flow along a stationary hem. Require
    # positive texture agreement and a clear gain over the stationary match.
    if not (tracked_corr >= 0.25 and tracked_corr - fixed_corr >= 0.20):
        return None
    return {
        "edge_pixels": int(edge.sum()),
        "fraction": float(edge.sum() / near_cloth.sum()),
        "texture_pixels": int(inside.sum()),
        "tracked_correlation": round(float(tracked_corr), 3),
        "fixed_correlation": round(float(fixed_corr), 3),
    }


def measure_contact_adjacent_motion(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    *,
    k: Any,
    camera_to_base: Any,
    working_palm_before: Any,
    working_palm_after: Any,
    camera_to_base_after: Any = None,
    distortion: Any = (),
    distortion_model: str | None = None,
    tip_in_palm_m: Sequence[float] = OPENARM_FINE_TIP_NIP_IN_PALM_M,
    exclusion_boxes_in_palm: Sequence[tuple[Sequence[float], Sequence[float]]] | None = None,
    exclusion_dilate_px: int = 8,
    max_ray_distance_m: float = 0.25,
    near_ray_distance_m: float = 0.16,
    max_plane_distance_m: float = 0.48,
    require_downward_rays: bool = True,
    max_observer_shift_m: float = 0.004,
    foreground_hsv_bounds: Mapping[str, float] | None = None,
    after_object_mask: np.ndarray | None = None,
    stride: int = 2,
    min_pixels: int = 200,
    change_threshold: float = 22.0,
    uncertain_threshold: float = 14.0,
    min_new_foreground_fraction: float = 0.025,
    overlay_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify grasped-object co-motion during a proof lift using RGB + calibrated poses only.

    Masks out the swept working hand/gripper volume in ``before`` and ``after``, aligns the
    stationary observer frames via RANSAC homography, restricts to the workspace rays adjacent
    to the fingertips (and optionally to the main connected object component in ``after`` so a
    detached empty jaw is excluded). With HSV segmentation, require contrast and either
    new foreground or a receding edge with tracked interior texture. Gains use
    after-component contrast and area. Recession requires before-component contrast,
    visible change on remaining cloth and directed loss of nearby before cloth.
    The default contact is the Evo fine-tip pad midpoint. Supply the measured
    palm-local contact for other tooling.
    """
    try:
        if (
            before_bgr is None
            or after_bgr is None
            or before_bgr.ndim != 3
            or after_bgr.shape != before_bgr.shape
        ):
            raise ValueError("before_bgr and after_bgr must be 3-channel images with identical shape")
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        if not 0 < min_new_foreground_fraction <= 1:
            raise ValueError("min_new_foreground_fraction must be in (0, 1]")
        h, w = before_bgr.shape[:2]
        k_mat = as_intrinsics(k)
        dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
        t_bc0 = pose_to_se3(camera_to_base)
        t_cb = invert_se3(t_bc0)
        tp0 = pose_to_se3(working_palm_before)
        tp1 = pose_to_se3(working_palm_after)

        t_bc1 = pose_to_se3(camera_to_base_after) if camera_to_base_after is not None else t_bc0
        t_cb1 = invert_se3(t_bc1)
        observer_shift_m = float(np.linalg.norm(t_bc1[:3, 3] - t_bc0[:3, 3]))

        boxes = tuple(exclusion_boxes_in_palm) if exclusion_boxes_in_palm is not None else _DEFAULT_HAND_EXCLUSION_BOXES
        excl_full = np.zeros((h, w), dtype=bool)
        for alpha in (0.0, 0.5, 1.0):
            t_interp = tp0.copy()
            t_interp[:3, 3] = (1.0 - alpha) * tp0[:3, 3] + alpha * tp1[:3, 3]
            for bmin, bmax in boxes:
                excl_full |= project_box_mask(
                    (h, w),
                    bmin,
                    bmax,
                    t_interp,
                    k_mat,
                    t_cb,
                    distortion=dist,
                    distortion_model=distortion_model,
                    dilate_px=int(exclusion_dilate_px),
                )

        tip_local = as_vector(tip_in_palm_m, 3)
        tip0 = tp0[:3, :3] @ tip_local + tp0[:3, 3]
        tip1 = tp1[:3, :3] @ tip_local + tp1[:3, 3]
        lift_vec_m = tip1 - tip0
        lift_m = float(np.linalg.norm(lift_vec_m))

        # A wrist can turn in place. Bound the apparent motion of a fixed point
        # at the contact as well as the translation of the optical center.
        contact_shift_m = float(np.linalg.norm(((t_cb1 - t_cb) @ np.r_[tip0, 1.0])[:3]))
        observer_stationary = max(observer_shift_m, contact_shift_m) <= float(max_observer_shift_m)
        projected = project_points_to_image(
            np.vstack((tp0[:3, 3], tip0, tp1[:3, 3], tip1)),
            k_mat,
            distortion=dist,
            distortion_model=distortion_model,
            t_cam_from_world=t_cb,
            image_hw=(h, w),
        )
        uv_pt = projected["uv_px"]
        after_projection = project_points_to_image(
            tip1[None, :], k_mat, distortion=dist, distortion_model=distortion_model,
            t_cam_from_world=t_cb1, image_hw=(h, w),
        )
        tips_in_view = bool(projected["in_bounds"][1] and after_projection["in_bounds"][0])

        work_w = (w + stride - 1) // stride
        work_h = (h + stride - 1) // stride
        i0s = cv2.resize(before_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if stride > 1 else before_bgr.copy()
        i1s = cv2.resize(after_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if stride > 1 else after_bgr.copy()
        excl_s = excl_full[::stride, ::stride]

        yy, xx = np.indices((work_h, work_w), dtype=np.float32) * float(stride)
        fwd2d = (uv_pt[1] - uv_pt[0]) + (uv_pt[3] - uv_pt[2])
        if np.isfinite(uv_pt).all() and float(np.linalg.norm(fwd2d)) > 5.0:
            uf = fwd2d / float(np.linalg.norm(fwd2d))
            p_ref = 0.5 * (uv_pt[0] + uv_pt[2])
            ahead_s = ((xx - p_ref[0]) * uf[0] + (yy - p_ref[1]) * uf[1]) > 0.0
        else:
            ahead_s = np.ones((work_h, work_w), dtype=bool)

        reg = align_frames_ransac(i0s, i1s, exclude_mask=excl_s | (~ahead_s))
        i1w = reg["aligned_bgr"]
        valid_s = reg["valid_mask"]

        g0 = cv2.cvtColor(i0s, cv2.COLOR_BGR2GRAY)
        g1 = cv2.cvtColor(i1w, cv2.COLOR_BGR2GRAY)

        tip_mid = 0.5 * (tip0 + tip1)
        ws_wide = _downward_tip_workspace_mask(
            (work_h, work_w),
            stride,
            t_bc0,
            k_mat,
            dist,
            tip_mid,
            distortion_model=distortion_model,
            max_ray_distance_m=max_ray_distance_m,
            max_plane_distance_m=max_plane_distance_m,
            require_downward_rays=require_downward_rays,
        )
        ws_near = _downward_tip_workspace_mask(
            (work_h, work_w),
            stride,
            t_bc0,
            k_mat,
            dist,
            tip_mid,
            distortion_model=distortion_model,
            max_ray_distance_m=near_ray_distance_m,
            max_plane_distance_m=max_plane_distance_m,
            require_downward_rays=require_downward_rays,
        )
        adj_s = ws_wide & (~excl_s) & ahead_s & valid_s

        # Fit global exposure gain/bias on static background outside the working hand/ROI first,
        # so both after-frame foreground segmentation and grayscale diff are exposure-invariant.
        static_bg_init = (~excl_s) & (~ws_near) & ahead_s & valid_s
        if int(np.count_nonzero(static_bg_init)) < 200:
            static_bg_init = (~excl_s) & valid_s
        exp_alpha, exp_beta, bg_res_mad = _estimate_exposure_model(g0, g1, static_bg_init)

        obj_union = np.zeros((work_h, work_w), dtype=bool)
        new_foreground_fraction = None
        c0 = c1 = t0 = None
        if after_object_mask is not None:
            if after_object_mask.shape != (h, w):
                raise ValueError("after_object_mask shape must match image shape")
            obj1 = np.asarray(after_object_mask[::stride, ::stride], dtype=bool) & adj_s
            eval_mask = _largest_component(obj1, min_pixels=min_pixels)
            eval_near = eval_mask & ws_near
            obj_union = eval_mask
        elif foreground_hsv_bounds is not None:
            hsv0 = cv2.cvtColor(i0s, cv2.COLOR_BGR2HSV)
            hsv1 = cv2.cvtColor(i1w, cv2.COLOR_BGR2HSV)
            v_min = float(foreground_hsv_bounds.get("v_min", 100.0))
            v_max = float(foreground_hsv_bounds.get("v_max", 255.0))
            s_min = float(foreground_hsv_bounds.get("s_min", 0.0))
            s_max = float(foreground_hsv_bounds.get("s_max", 80.0))
            v_min_after = float(np.clip(exp_alpha * v_min + exp_beta, 20.0, 240.0))
            ker = np.ones((7, 7), dtype=np.uint8)
            raw0 = (
                (hsv0[..., 2] >= v_min)
                & (hsv0[..., 2] <= v_max)
                & (hsv0[..., 1] >= s_min)
                & (hsv0[..., 1] <= s_max)
                & adj_s
            )
            raw1 = (
                (hsv1[..., 2] >= v_min_after)
                & (hsv1[..., 2] <= v_max)
                & (hsv1[..., 1] >= s_min)
                & (hsv1[..., 1] <= s_max)
                & adj_s
            )
            c0 = cv2.morphologyEx(raw0.astype(np.uint8), cv2.MORPH_OPEN, ker) > 0
            c1 = cv2.morphologyEx(raw1.astype(np.uint8), cv2.MORPH_OPEN, ker) > 0
            t0 = _largest_component(c0, min_pixels=min_pixels)
            eval_mask = _largest_component(c1, min_pixels=min_pixels)
            # Compare against all previous foreground, including disconnected folds.
            # The default requires at least half a p95 tail's worth of new silhouette.
            new_foreground_fraction = float(np.count_nonzero(eval_mask & ~c0)) / max(1, int(eval_mask.sum()))
            obj_union = t0 | eval_mask
            t1_near = eval_mask & ws_near
            if int(np.count_nonzero(t1_near)) < min_pixels:
                t1_near = eval_mask
            eval_near = (
                (cv2.dilate(t1_near.astype(np.uint8), np.ones((11, 11), dtype=np.uint8)) > 0)
                & (~excl_s)
                & valid_s
                & (obj_union & ws_near)
            )
        else:
            eval_mask = adj_s
            eval_near = adj_s & ws_near
            obj_union = eval_mask

        eval_pixels = int(np.count_nonzero(eval_mask))
        if eval_pixels < int(min_pixels):
            return {
                "valid": False,
                "retained": False,
                "verdict": "insufficient_roi",
                "reason": f"Insufficient unoccluded adjacent pixels ({eval_pixels} < {min_pixels})",
                "eval_pixels": eval_pixels,
                "observer_shift_m": round(observer_shift_m, 5),
                "observer_contact_shift_m": round(contact_shift_m, 5),
                "observer_stationary": observer_stationary,
                "lift_m": round(lift_m, 4),
            }

        # Refine exposure model on static pixels strictly outside gripper and before/after object.
        # Never reintroduce before-only foreground (t0) into static_bg during fallback.
        static_bg = (~excl_s) & (~obj_union) & ahead_s & valid_s
        if int(np.count_nonzero(static_bg)) < 200:
            static_bg = (~excl_s) & (~obj_union) & valid_s
        exp_fit = _fit_exposure_candidates(g0, g1, static_bg if int(np.count_nonzero(static_bg)) >= 80 else static_bg_init)
        exp_alpha, exp_beta, bg_res_mad = exp_fit["best"]
        exp_reliable = bool(exp_fit["reliable"])
        plausible_models: list[tuple[float, float, float]] = list(exp_fit["plausible"])

        g0_f = g0.astype(np.float32)
        g0_pred = np.clip(exp_alpha * g0_f + exp_beta, 0.0, 255.0).astype(np.uint8)
        diff = cv2.GaussianBlur(cv2.absdiff(g0_pred, g1).astype(np.float32), (5, 5), 1.0)
        bg_mask_noise = static_bg if int(np.count_nonzero(static_bg)) >= 200 else static_bg_init
        bg_diff_p75 = float(np.percentile(diff[bg_mask_noise], 75)) if int(np.count_nonzero(bg_mask_noise)) >= 100 else 0.0
        eff_change_threshold = max(float(change_threshold), 3.0 * bg_diff_p75)
        eff_uncertain_threshold = max(float(uncertain_threshold), 2.0 * bg_diff_p75)

        p95 = float(np.percentile(diff[eval_mask], 95))
        p98 = float(np.percentile(diff[eval_mask], 98))
        near_edge_p95 = (
            float(np.percentile(diff[eval_near], 95))
            if int(np.count_nonzero(eval_near)) >= min(min_pixels, 100)
            else p95
        )

        # Exposure-model identifiability check: when multiple exposure models fit the static
        # background equally well (e.g., low-contrast dark table), require ALL plausible models
        # to support retention before emitting verdict="retained".
        fg_med = float(np.median(g0_f[eval_mask]))
        fg_preds = [float(np.clip(a * fg_med + b, 0.0, 255.0)) for a, b, _ in plausible_models]
        exposure_ambiguity_fg = float(max(fg_preds) - min(fg_preds)) if len(fg_preds) > 1 else 0.0
        min_plausible_p95 = p95
        # A receding hem exposes background, which the after component excludes.
        # Test contrast on the original cloth under the same exposure hypotheses.
        min_before_p95 = float(np.percentile(diff[t0], 95)) if t0 is not None and t0.any() else None
        vacated = (~c1 & (diff >= eff_change_threshold)) if c1 is not None else None
        for a_alt, b_alt, _ in plausible_models:
            if abs(a_alt - exp_alpha) < 1e-4 and abs(b_alt - exp_beta) < 1e-3:
                continue
            g0_alt = np.clip(a_alt * g0_f + b_alt, 0.0, 255.0).astype(np.uint8)
            diff_alt = cv2.GaussianBlur(cv2.absdiff(g0_alt, g1).astype(np.float32), (5, 5), 1.0)
            min_plausible_p95 = min(min_plausible_p95, float(np.percentile(diff_alt[eval_mask], 95)))
            if min_before_p95 is not None and t0 is not None and vacated is not None:
                min_before_p95 = min(min_before_p95, float(np.percentile(diff_alt[t0], 95)))
                vacated &= diff_alt >= eff_change_threshold

        directed_flow_p90 = None
        flow = None
        duv = None
        if np.isfinite(uv_pt[1]).all() and np.isfinite(uv_pt[3]).all():
            duv = uv_pt[3] - uv_pt[1]
            duv_norm = float(np.linalg.norm(duv))
            if duv_norm > 2.0:
                u_lift = duv / duv_norm
                flow = float(stride) * cv2.calcOpticalFlowFarneback(
                    g0_pred, g1, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                ef = flow[eval_mask]
                directed_flow_p90 = float(np.percentile(ef[:, 0] * u_lift[0] + ef[:, 1] * u_lift[1], 90))

        retention_basis = None
        receding_edge = None
        visible_lift = tips_in_view and lift_vec_m[2] > 0
        if observer_stationary and visible_lift and exp_reliable:
            if new_foreground_fraction is None or new_foreground_fraction >= min_new_foreground_fraction:
                if min_plausible_p95 >= eff_change_threshold:
                    retention_basis = "contrast" if new_foreground_fraction is None else "new_foreground"
            elif (
                min_before_p95 is not None and min_before_p95 >= eff_change_threshold
                and min_plausible_p95 >= eff_uncertain_threshold
                and reg["aligned"] and flow is not None and duv is not None and vacated is not None
                and t0 is not None and c0 is not None and c1 is not None
            ):
                receding_edge = _receding_edge_evidence(
                    g0_pred, g1, near_cloth=t0 & ws_near, after_cloth=eval_mask,
                    vacated=vacated, background=adj_s & ~c0 & ~c1,
                    flow=flow, lift=duv, stride=stride, min_pixels=min_pixels,
                    min_fraction=min_new_foreground_fraction,
                )
                if receding_edge is not None:
                    retention_basis = "receding_edge"
        retained = retention_basis is not None
        if not observer_stationary:
            verdict = "observer_moved"
        elif retained:
            verdict = "retained"
        elif not visible_lift or p95 >= eff_uncertain_threshold or near_edge_p95 >= eff_uncertain_threshold:
            verdict = "uncertain"
        else:
            verdict = "empty"

        saved_overlay = None
        if overlay_path is not None:
            out_path = Path(overlay_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vis = i1w.copy()
            vis[excl_s] = np.clip(
                vis[excl_s].astype(np.float32) * 0.45 + np.array([0, 0, 140], dtype=np.float32),
                0,
                255,
            ).astype(np.uint8)
            vis[eval_mask] = np.clip(
                vis[eval_mask].astype(np.float32) * 0.68 + np.array([0, 95, 0], dtype=np.float32),
                0,
                255,
            ).astype(np.uint8)
            if np.isfinite(uv_pt[1]).all() and np.isfinite(uv_pt[3]).all():
                p0_px = tuple(np.round(uv_pt[1] / stride).astype(int))
                p1_px = tuple(np.round(uv_pt[3] / stride).astype(int))
                cv2.arrowedLine(vis, p0_px, p1_px, (0, 255, 255), 2, tipLength=0.25)
            masked_diff = np.where(obj_union if receding_edge else eval_mask, diff, 0.0)
            heat = cv2.applyColorMap(np.clip(masked_diff * 3.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            panel = np.hstack((vis, heat))
            contrast = f"receding edge p95={min_before_p95:.1f}" if receding_edge else f"p95={p95:.1f}"
            banner = f"{verdict.upper()} | {contrast} near={near_edge_p95:.1f} obs={observer_shift_m * 1000:.1f}mm"
            color = (0, 220, 0) if retained else ((0, 215, 255) if verdict == "uncertain" else (60, 80, 255))
            cv2.putText(panel, banner, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
            cv2.imwrite(str(out_path), panel, [cv2.IMWRITE_JPEG_QUALITY, 82])
            saved_overlay = str(out_path)

        result: dict[str, Any] = {
            "valid": True,
            "retained": retained,
            "verdict": verdict,
            "retention_basis": retention_basis,
            "receding_edge": receding_edge,
            "adjacent_diff_p95": round(p95, 2),
            "tips_in_view": tips_in_view,
            "tip_in_palm_m": tip_local.tolist(),
            "new_foreground_fraction": new_foreground_fraction,
            "adjacent_diff_p98": round(p98, 2),
            "near_edge_diff_p95": round(near_edge_p95, 2),
            "change_threshold": round(eff_change_threshold, 2),
            "uncertain_threshold": round(eff_uncertain_threshold, 2),
            "exposure_gain": round(exp_alpha, 4),
            "exposure_bias": round(exp_beta, 2),
            "exposure_reliable": exp_reliable,
            "exposure_unsaturated_pixels": int(exp_fit["unsaturated_pixels"]),
            "exposure_ambiguity_fg": round(exposure_ambiguity_fg, 2),
            "min_plausible_diff_p95": round(min_plausible_p95, 2),
            "min_plausible_before_diff_p95": round(min_before_p95, 2) if min_before_p95 is not None else None,
            "bg_diff_p75": round(bg_diff_p75, 2),
            "bg_residual_mad": round(bg_res_mad, 2),
            "eval_pixels": eval_pixels,
            "lift_m": round(lift_m, 4),
            "lift_dz_m": round(float(lift_vec_m[2]), 4),
            "observer_shift_m": round(observer_shift_m, 5),
            "observer_contact_shift_m": round(contact_shift_m, 5),
            "observer_stationary": observer_stationary,
            "ransac_aligned": bool(reg["aligned"]),
            "ransac_shift_px": round(float(stride) * float(reg["median_shift_px"]), 2),
            "ransac_inliers": int(reg["inliers"]),
        }
        if directed_flow_p90 is not None:
            result["directed_flow_p90_px"] = round(directed_flow_p90, 2)
        if saved_overlay is not None:
            result["overlay_path"] = saved_overlay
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
        return {"valid": False, "retained": False, "verdict": "error", "reason": str(exc)}
