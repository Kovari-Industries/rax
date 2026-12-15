"""Deterministic RANSAC + SVD dominant-plane fitting and height-above-plane queries."""
from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

import numpy as np

from ..geometry import unit_vector


def plane_tangent_basis(normal: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return an orthonormal tangent pair ``(u_hat, v_hat)`` perpendicular to ``normal``."""
    n = unit_vector(normal, 3)
    axis = np.eye(3, dtype=np.float64)[int(np.argmin(np.abs(n)))]
    u_hat = np.cross(n, axis)
    u_hat /= float(np.linalg.norm(u_hat))
    v_hat = np.cross(n, u_hat)
    v_hat /= float(np.linalg.norm(v_hat))
    return u_hat, v_hat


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
    inlier_delta = pts[inliers] - origin
    _, _, inlier_vh = np.linalg.svd(inlier_delta.T @ inlier_delta)
    proj = inlier_delta @ inlier_vh[:2].T
    span_major_m = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
    span_minor_m = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
    aspect_ratio = float(span_major_m / max(span_minor_m, 1e-6))
    origin_dist = float(np.linalg.norm(origin))
    cos_inc = abs(float(axis @ (-origin)) / origin_dist) if origin_dist > 1e-9 else 1.0
    grazing_angle_deg = float(math.degrees(math.asin(max(0.0, min(1.0, cos_inc)))))
    warnings: list[str] = []
    if span_minor_m < 0.08 or aspect_ratio > 6.0:
        warnings.append(
            f"narrow_support: inlier span {span_major_m * 1000.0:.0f}x{span_minor_m * 1000.0:.0f}mm "
            f"(aspect {aspect_ratio:.1f}); do not overwrite a verified plane from a narrow strip"
        )
    if grazing_angle_deg < 20.0:
        warnings.append(
            f"grazing_angle: viewing angle {grazing_angle_deg:.1f} deg < 20 deg; "
            "verify normal tilt on overlay before trusting plane"
        )
    return {
        "origin": origin.tolist(),
        "normal": axis.tolist(),
        "mad_m": mad_m,
        "inlier_count": inlier_count,
        "total_points": int(len(pts)),
        "inlier_fraction": float(inlier_count / len(pts)),
        "span_major_m": round(span_major_m, 5),
        "span_minor_m": round(span_minor_m, 5),
        "grazing_angle_deg": round(grazing_angle_deg, 2),
        "broad_support": not warnings,
        "warnings": warnings,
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


def fit_dominant_plane_multi(
    point_clouds: Mapping[str, np.ndarray],
    *,
    inlier_threshold_m: float = 0.006,
    refine_threshold_m: float = 0.008,
    min_points: int = 200,
    max_sample: int = 1800,
    iterations: int = 96,
    seed: int = 1462,
    max_divergence_deg: float = 2.5,
    orient_z_positive: bool = True,
) -> dict[str, Any]:
    """Fit one shared dominant plane by pooling 3D point clouds from multiple cameras.

    When two or more cameras yield valid individual planes whose normals diverge by
    more than ``max_divergence_deg`` (for instance due to slight extrinsic bias or
    unequal point density across dual wrists), the returned plane balances their unit
    normals and median-refines the origin across all pooled points.
    """
    clouds: list[np.ndarray] = []
    used_names: list[str] = []
    for name, raw_pts in point_clouds.items():
        pts = np.asarray(raw_pts, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[1] == 3:
            pts = pts[np.isfinite(pts).all(axis=1)]
            if len(pts) > 0:
                clouds.append(pts)
                used_names.append(str(name))
    if not clouds:
        raise ValueError("No valid 3D points across camera clouds")

    merged = np.vstack(clouds)
    if len(merged) > 30000:
        merged = merged[:: max(1, len(merged) // 30000)]
    pooled = fit_dominant_plane(
        merged,
        inlier_threshold_m=inlier_threshold_m,
        refine_threshold_m=refine_threshold_m,
        min_points=min_points,
        max_sample=max_sample,
        iterations=iterations,
        seed=seed,
    )
    pooled_normal = unit_vector(pooled["normal"], 3)
    if orient_z_positive and pooled_normal[2] < 0.0:
        pooled_normal = -pooled_normal
    pooled["normal"] = pooled_normal.tolist()
    pooled["cameras"] = list(used_names)
    pooled["source"] = "rgbd_plane_fit_multi" if len(used_names) > 1 else "rgbd_plane_fit"

    if len(clouds) >= 2:
        per_cam: list[tuple[np.ndarray, np.ndarray]] = []
        for cloud in clouds:
            try:
                sample = cloud[:: max(1, len(cloud) // 30000)] if len(cloud) > 30000 else cloud
                fit = fit_dominant_plane(
                    sample,
                    inlier_threshold_m=inlier_threshold_m,
                    refine_threshold_m=refine_threshold_m,
                    min_points=min_points,
                    max_sample=max_sample,
                    iterations=iterations,
                    seed=seed,
                )
            except ValueError:
                continue
            n = unit_vector(fit["normal"], 3)
            if orient_z_positive and n[2] < 0.0:
                n = -n
            per_cam.append((np.asarray(fit["origin"], dtype=np.float64).reshape(3), n))
        if len(per_cam) >= 2:
            max_div_deg = max(
                math.degrees(math.acos(min(1.0, max(-1.0, float(a[1] @ b[1])))))
                for i, a in enumerate(per_cam)
                for b in per_cam[i + 1 :]
            )
            pooled["max_camera_divergence_deg"] = round(max_div_deg, 3)
            if max_div_deg > float(max_divergence_deg):
                avg_normal = unit_vector(np.sum([n for _, n in per_cam], axis=0), 3)
                if orient_z_positive and avg_normal[2] < 0.0:
                    avg_normal = -avg_normal
                avg_origin = np.mean([o for o, _ in per_cam], axis=0)
                signed = (merged - avg_origin) @ avg_normal
                inliers = np.abs(signed) <= max(float(refine_threshold_m) * 2.5, 0.02)
                if np.any(inliers):
                    avg_origin = avg_origin + float(np.median(signed[inliers])) * avg_normal
                    signed = (merged - avg_origin) @ avg_normal
                mad_m = float(np.median(np.abs(signed[inliers]))) if np.any(inliers) else float(pooled["mad_m"])
                pooled["origin"] = avg_origin.tolist()
                pooled["normal"] = avg_normal.tolist()
                pooled["mad_m"] = mad_m
                pooled["inlier_count"] = int(np.count_nonzero(inliers))
                pooled["inlier_fraction"] = float(np.mean(inliers))
                pooled["source"] = "rgbd_plane_fit_multi_balanced"
    return pooled
