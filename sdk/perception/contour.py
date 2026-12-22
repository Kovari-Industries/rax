"""Pure 2-D contour, straight-hem fitting, and RGB-only wrist hem alignment helpers (no depth required)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..geometry import as_vector, invert_se3, is_finite_number, pose_to_se3, unit_vector
from .camera import as_intrinsics, project_box_mask, project_points_to_image, undistort_pixels

_DEFAULT_WRIST_HAND_BOXES: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.032, -0.060, -0.045), (0.032, 0.060, 0.062)),
    ((-0.040, -0.090, -0.095), (0.040, 0.090, -0.030)),
)


def fit_robust_rectangle_2d(
    points: Any,
    tolerance: float = 4.0,
    *,
    trim: float = 3.0,
    refine: bool = True,
) -> dict[str, Any]:
    """Fit a 2-D rectangle from the long straight hems of a closed contour.

    Uses length-squared-weighted 4-fold heading voting (making perpendicular edges reinforce
    each other while suppressing jagged corners or small occlusions), uniform arclength
    resampling, and optional per-side Huber line refinement + per-side median edge offsets so
    a curled corner or notch on one side does not rotate or shift the opposite hem.

    Args:
        points: Closed 2-D contour coordinates of shape ``(N, 2)`` or OpenCV ``(N, 1, 2)``.
        tolerance: Polygon approximation and Huber residual scale in the same units as ``points``
            (e.g., pixels for image/rectified contours, or meters for tabletop coordinates).
        trim: Percentile trim in ``[0, 25)`` for initial coarse side assignment.
        refine: When ``True``, refine heading via per-side ``cv2.DIST_HUBER`` line fits and
            estimate the four side offsets independently by median.
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(pts) < 4 or not np.isfinite(pts).all():
        raise ValueError("points must contain at least 4 finite 2-D coordinates")
    tol = float(tolerance)
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tolerance must be a finite positive number")
    trim_pct = float(trim)
    if not math.isfinite(trim_pct) or trim_pct < 0.0 or trim_pct >= 25.0:
        raise ValueError("trim must lie in [0, 25)")

    poly = cv2.approxPolyDP(pts.astype(np.float32), tol, True).reshape(-1, 2).astype(np.float64)
    if len(poly) < 3:
        poly = pts
    edges = np.roll(poly, -1, axis=0) - poly
    weights = np.sum(edges * edges, axis=1)
    headings = np.arctan2(edges[:, 1], edges[:, 0])
    total_w = float(weights.sum())
    if total_w <= 1e-12:
        raise ValueError("Degenerate zero-length contour")
    vote = complex(np.sum(weights * np.exp(4j * headings)) / total_w)
    angle = float(np.angle(vote)) / 4.0
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c, -s], [s, c]], dtype=np.float64)

    # Sample uniformly by arclength so heading and side offsets are independent of vertex density.
    segments = np.roll(pts, -1, axis=0) - pts
    lengths = np.linalg.norm(segments, axis=1)
    keep = lengths > 1e-9
    if int(np.count_nonzero(keep)) < 3:
        raise ValueError("Degenerate contour with fewer than 3 non-zero segments")
    pts_k = pts[keep]
    seg_k = segments[keep]
    len_k = lengths[keep]
    ends = np.cumsum(len_k)
    n_samples = max(len(pts_k), 256)
    samples = np.linspace(0.0, float(ends[-1]), n_samples, endpoint=False)
    idx = np.clip(np.searchsorted(ends, samples, side="right"), 0, len(len_k) - 1)
    alpha = 1.0 - (ends[idx] - samples) / len_k[idx]
    xy = (pts_k[idx] + alpha[:, None] * seg_k[idx]) @ axes

    bounds_lo, bounds_hi = np.percentile(xy, (trim_pct, 100.0 - trim_pct), axis=0)
    x0, y0 = float(bounds_lo[0]), float(bounds_lo[1])
    x1, y1 = float(bounds_hi[0]), float(bounds_hi[1])

    was_refined = False
    if refine:
        dists = np.abs(np.vstack((xy[:, 0] - x0, xy[:, 0] - x1, xy[:, 1] - y0, xy[:, 1] - y1)))
        nearest = np.argmin(dists, axis=0)
        votes: list[complex] = []
        for side in range(4):
            samples_side = xy[nearest == side]
            if len(samples_side) < 2:
                continue
            line = cv2.fitLine(samples_side.astype(np.float32), cv2.DIST_HUBER, tol, 0.0, 0.0).ravel()
            votes.append(complex(np.exp(4j * math.atan2(float(line[1]), float(line[0])))) * len(samples_side))
        if len(votes) == 4:
            offset = float(np.angle(sum(votes))) / 4.0
            co, so = math.cos(offset), math.sin(offset)
            rotation = np.array([[co, -so], [so, co]], dtype=np.float64)
            axes = axes @ rotation
            angle = float(math.atan2(axes[1, 0], axes[0, 0]))
            refined = xy @ rotation
            side_vals = [float(np.median(refined[nearest == side, side // 2])) for side in range(4)]
            rx0, rx1, ry0, ry1 = side_vals
            if rx1 > rx0 and ry1 > ry0:
                x0, x1, y0, y1 = rx0, rx1, ry0, ry1
                was_refined = True

    span_x = x1 - x0
    span_y = y1 - y0
    if span_x <= 1e-9 or span_y <= 1e-9:
        raise ValueError("Degenerate fitted rectangle with zero width or height")
    corners_local = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    corners = corners_local @ axes.T
    center = corners.mean(axis=0)
    # Canonicalize long-axis heading in (-pi/2, pi/2] to eliminate quarter-turn ambiguity,
    # and order corners consistently counter-clockwise starting from lowest polar angle.
    long_axis = axes[:, 0] if span_x >= span_y else axes[:, 1]
    long_angle = float(math.atan2(float(long_axis[1]), float(long_axis[0])))
    if long_angle <= -0.5 * math.pi:
        long_angle += math.pi
    elif long_angle > 0.5 * math.pi:
        long_angle -= math.pi
    rel = corners - center[None, :]
    order = np.argsort(np.arctan2(rel[:, 1], rel[:, 0]))
    corners = corners[order]
    short_side, long_side = sorted((float(span_x), float(span_y)))
    return {
        "corners": corners,
        "center": [float(center[0]), float(center[1])],
        "angle_rad": float(angle),
        "long_axis_angle_rad": float(long_angle),
        "width": float(long_side),
        "height": float(short_side),
        "area": float(long_side * short_side),
        "aspect_ratio": float(long_side / short_side),
        "agreement": float(abs(vote)),
        "refined": bool(was_refined),
    }


def huber_line_fit_2d(
    pts_fl: Any,
    *,
    delta: float = 0.002,
    iters: int = 8,
    weights: Any = None,
    ransac_init: bool = True,
) -> dict[str, Any]:
    """Robust RANSAC-initialized Huber-IRLS fit of straight line ``fwd = f0 + slope * lat``.

    Deterministic 2-point RANSAC initialization resists high-leverage outliers at extreme ``lat``
    values (e.g., shadow-hole contour notches), followed by Huber-IRLS refinement with optional
    per-point ``weights`` (for balanced left/right wrist pooling).
    """
    pts = np.asarray(pts_fl, dtype=np.float64).reshape(-1, 2)
    n = len(pts)
    if n < 2 or not np.isfinite(pts).all():
        raise ValueError("pts_fl must contain at least 2 finite [fwd, lat] points")
    d_scale = float(delta)
    if not is_finite_number(d_scale) or d_scale <= 0.0:
        raise ValueError("delta must be a finite positive number")
    n_iters = max(1, int(iters))

    fwd = pts[:, 0]
    lat = pts[:, 1]
    if weights is not None:
        base_w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if base_w.shape != (n,) or not np.isfinite(base_w).all() or np.any(base_w < 0.0):
            raise ValueError("weights must be finite non-negative with length matching pts_fl")
        if float(base_w.sum()) <= 1e-12:
            raise ValueError("weights must have positive sum")
    else:
        base_w = np.ones(n, dtype=np.float64)

    f0 = float(np.median(fwd))
    slope = 0.0
    inlier_thresh = max(d_scale * 2.5, 0.004)
    if ransac_init and n >= 4:
        # Deterministic strided pair sweep (zero RNG nondeterminism, O(k^2) with k <= 32).
        k_idx = np.unique(np.linspace(0, n - 1, min(n, 32), dtype=int))
        best_score = -1.0
        best_f0, best_sl = f0, slope
        for ii in range(len(k_idx)):
            i = int(k_idx[ii])
            for jj in range(ii + 1, len(k_idx)):
                j = int(k_idx[jj])
                d_lat = float(lat[j] - lat[i])
                if abs(d_lat) < 0.015:
                    continue
                sl = float(fwd[j] - fwd[i]) / d_lat
                if abs(sl) > 1.2:
                    continue
                c0 = float(fwd[i]) - sl * float(lat[i])
                res_cand = np.abs(fwd - (c0 + sl * lat))
                inl_mask = res_cand <= inlier_thresh
                score = float(np.sum(base_w[inl_mask] * (1.0 - 0.5 * (res_cand[inl_mask] / inlier_thresh))))
                if score > best_score:
                    best_score = score
                    best_f0, best_sl = c0, sl
        if best_score > 0.0:
            f0, slope = best_f0, best_sl

    res0 = np.abs(fwd - (f0 + slope * lat))
    huber_w = np.where(res0 <= d_scale, 1.0, d_scale / np.maximum(res0, 1e-9))
    if ransac_init and n >= 4:
        # Hard-suppress gross high-leverage outliers (> 6 * inlier_thresh from the RANSAC consensus)
        # so distant contour glitches cannot pull the final weighted least-squares slope.
        huber_w = np.where(res0 <= 6.0 * inlier_thresh, huber_w, 0.0)
        if float(np.sum(base_w * huber_w)) <= 1e-12:
            huber_w = np.ones(n, dtype=np.float64)

    for _ in range(n_iters):
        w = base_w * huber_w
        sw = float(np.sum(w))
        if sw <= 1e-12:
            break
        sy = float(np.sum(w * lat))
        sx = float(np.sum(w * fwd))
        syy = float(np.sum(w * lat * lat))
        syx = float(np.sum(w * lat * fwd))
        det = sw * syy - sy * sy
        if det <= 1e-12:
            f0 = sx / sw
            slope = 0.0
            break
        f0 = (syy * sx - sy * syx) / det
        slope = (sw * syx - sy * sx) / det
        res = np.abs(fwd - (f0 + slope * lat))
        huber_w = np.where(res <= d_scale, 1.0, d_scale / np.maximum(res, 1e-9))
        if ransac_init and n >= 4:
            huber_w = np.where(res <= 6.0 * inlier_thresh, huber_w, 0.0)

    res = np.abs(fwd - (f0 + slope * lat))
    mad = float(np.median(res))
    inlier_frac = float(np.mean(res <= max(d_scale * 2.5, 0.008)))
    return {
        "f0": float(f0),
        "slope": float(slope),
        "yaw_rad": float(math.atan(slope)),
        "mad": float(mad),
        "inlier_frac": float(inlier_frac),
        "n": int(n),
    }


def _fold_local_basis(table_origin: Any, table_normal: Any, fold_direction: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(origin, n_hat, u_fwd, u_lat)`` orthonormal frame on the tabletop plane."""
    origin = as_vector(table_origin, 3)
    n_hat = unit_vector(table_normal, 3)
    f_raw = np.asarray(fold_direction, dtype=np.float64).reshape(-1)
    if f_raw.size == 2:
        f_vec = np.array([float(f_raw[0]), float(f_raw[1]), 0.0], dtype=np.float64)
    elif f_raw.size == 3:
        f_vec = f_raw
    else:
        raise ValueError("fold_direction must be a 2-D or 3-D vector")
    f_plane = f_vec - float(np.dot(f_vec, n_hat)) * n_hat
    f_norm = float(np.linalg.norm(f_plane))
    if f_norm < 1e-6:
        raise ValueError("fold_direction has zero in-plane component")
    u_fwd = f_plane / f_norm
    u_lat = np.cross(n_hat, u_fwd)
    u_lat = u_lat / float(np.linalg.norm(u_lat))
    return origin, n_hat, u_fwd, u_lat


def _bgr_to_lab_float(bgr: np.ndarray) -> np.ndarray:
    """Convert OpenCV uint8 BGR image to CIE Lab float32 (L in [0, 100], a/b in [-128, 127])."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = lab[..., 0] * (100.0 / 255.0)
    lab[..., 1] = lab[..., 1] - 128.0
    lab[..., 2] = lab[..., 2] - 128.0
    return lab


def _extract_wrist_hem_points(
    view: Mapping[str, Any],
    side: str,
    plane_origin: np.ndarray,
    n_hat: np.ndarray,
    u_fwd: np.ndarray,
    u_lat: np.ndarray,
    *,
    table_xy_bounds: tuple[float, float, float, float] | None,
    nominal_hem_prior: Mapping[str, Any] | None,
    ref_slope: float,
    min_cloth_l: float,
    min_bimodal_lab_sep: float,
    max_chroma_dist: float,
    min_ray_down_dot: float,
    max_ray_range_m: float,
    min_area_px: int,
    min_far_pts: int,
    exclusion_dilate_px: int,
    stride: int,
    overlay_path: Path | None = None,
) -> dict[str, Any]:
    """Extract unclipped far-hem and outer side-edge points in fold-local ``(fwd, lat)`` coordinates."""
    bgr = view.get("bgr")
    if not isinstance(bgr, np.ndarray) or bgr.ndim != 3:
        raise ValueError(f"{side}_view missing 3-channel uint8 'bgr' image")
    h, w = bgr.shape[:2]
    k_mat = as_intrinsics(view["k"])
    dist = np.asarray(view.get("distortion", ()), dtype=np.float64).reshape(-1)
    dist_model = view.get("distortion_model")
    t_bc = pose_to_se3(view["camera_to_base"])
    t_cb = invert_se3(t_bc)

    work_w = max(1, (w + stride - 1) // stride)
    work_h = max(1, (h + stride - 1) // stride)
    bgr_s = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA) if stride > 1 else bgr.copy()

    # 1) Calibrated downward tabletop-plane ROI mask (eliminates background walls/floor/door).
    yy, xx = np.indices((work_h, work_w), dtype=np.float64)
    uv_grid = np.stack((xx * stride, yy * stride), axis=-1).reshape(-1, 1, 2)
    und = undistort_pixels(uv_grid, k_mat, dist, distortion_model=dist_model).reshape(work_h, work_w, 2)
    rays_cam = np.concatenate((und, np.ones((work_h, work_w, 1), dtype=np.float64)), axis=-1)
    rays_cam = rays_cam / np.linalg.norm(rays_cam, axis=-1, keepdims=True)
    rays_base = rays_cam @ t_bc[:3, :3].T
    cam_orig = t_bc[:3, 3]

    down_dot = -np.sum(rays_base * n_hat[None, None, :], axis=-1)
    denom = np.where(down_dot >= float(min_ray_down_dot), -down_dot, -1.0)
    num = float(np.dot(plane_origin - cam_orig, n_hat))
    t_hit = np.where(down_dot >= float(min_ray_down_dot), num / denom, -1.0)
    hit_x = cam_orig[0] + t_hit * rays_base[..., 0]
    hit_y = cam_orig[1] + t_hit * rays_base[..., 1]
    roi_s = (down_dot >= float(min_ray_down_dot)) & (t_hit >= 0.08) & (t_hit <= float(max_ray_range_m))
    if table_xy_bounds is not None:
        x_lo, x_hi, y_lo, y_hi = (float(v) for v in table_xy_bounds)
        roi_s &= (hit_x >= x_lo) & (hit_x <= x_hi) & (hit_y >= y_lo) & (hit_y <= y_hi)

    # 2) Project calibrated hand/gripper exclusion boxes for ALL supplied palms (self + opposite hand).
    excl_full = np.zeros((h, w), dtype=bool)
    boxes = view.get("exclusion_boxes_in_palm") or _DEFAULT_WRIST_HAND_BOXES
    for palm_pose in view.get("palm_poses") or ():
        if palm_pose is None:
            continue
        t_bp = pose_to_se3(palm_pose)
        for bmin, bmax in boxes:
            excl_full |= project_box_mask(
                (h, w),
                bmin,
                bmax,
                t_bp,
                k_mat,
                t_cb,
                distortion=dist,
                distortion_model=dist_model,
                dilate_px=int(exclusion_dilate_px),
            )
    excl_s = excl_full[::stride, ::stride]
    valid_s = roi_s & (~excl_s)
    empty_out: dict[str, Any] = {
        "far_pts": None,
        "side_pts": None,
        "ray_down_dots": None,
        "area_full": 0,
        "bimodal_lab_sep": 0.0,
        "roi_pixels": int(np.count_nonzero(valid_s)),
    }
    if int(np.count_nonzero(valid_s)) < max(80, min_area_px // (stride * stride)):
        return empty_out

    # 3) Adaptive local bimodal cloth-vs-table CIE Lab segmentation (handles glare and arm shadows).
    lab = _bgr_to_lab_float(bgr_s)
    l_valid = lab[..., 0][valid_s]
    a_valid = lab[..., 1][valid_s]
    b_valid = lab[..., 2][valid_s]
    chroma_valid = np.hypot(a_valid, b_valid)

    l_p35 = float(np.percentile(l_valid, 35))
    l_p80 = float(np.percentile(l_valid, 80))
    dark_sel = l_valid <= l_p35
    bright_sel = (l_valid >= max(float(min_cloth_l), l_p80)) & (chroma_valid <= 26.0)
    if int(np.count_nonzero(dark_sel)) < 30 or int(np.count_nonzero(bright_sel)) < max(30, min_area_px // (stride * stride * 2)):
        return empty_out

    table_lab = np.array(
        [float(np.median(l_valid[dark_sel])), float(np.median(a_valid[dark_sel])), float(np.median(b_valid[dark_sel]))],
        dtype=np.float32,
    )
    cloth_lab = np.array(
        [float(np.median(l_valid[bright_sel])), float(np.median(a_valid[bright_sel])), float(np.median(b_valid[bright_sel]))],
        dtype=np.float32,
    )
    contrast = cloth_lab - table_lab
    contrast_norm = float(np.linalg.norm(contrast))
    empty_out["bimodal_lab_sep"] = round(contrast_norm, 2)
    if contrast_norm < float(min_bimodal_lab_sep) or float(cloth_lab[0] - table_lab[0]) < 18.0 or float(cloth_lab[0]) < float(min_cloth_l):
        return empty_out

    proj = np.sum((lab - table_lab[None, None, :]) * contrast[None, None, :], axis=-1) / contrast_norm
    chroma_d = np.hypot(lab[..., 1] - cloth_lab[1], lab[..., 2] - cloth_lab[2])
    raw = (valid_s & (proj >= 0.35 * contrast_norm) & (chroma_d <= float(max_chroma_dist))).astype(np.uint8) * 255
    ker = np.ones((5, 5), dtype=np.uint8)
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, ker)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, ker)
    cleaned[~valid_s] = 0

    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    if n_lab <= 1:
        return empty_out
    best_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area_full = int(stats[best_id, cv2.CC_STAT_AREA]) * stride * stride
    empty_out["area_full"] = area_full
    if area_full < int(min_area_px):
        return empty_out

    comp_u8 = ((labels == best_id).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return empty_out
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 12:
        return empty_out

    # Project the full ordered contour onto the receiving-layer plane so we can compute clean
    # local contour tangents in fold-local (fwd, lat) space and separate far hem from side edges.
    invalid_dil = cv2.dilate((~valid_s).astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0
    cx, cy = contour[:, 0], contour[:, 1]
    unclipped_all = (cx > 2) & (cx < work_w - 3) & (cy > 2) & (cy < work_h - 3) & (~invalid_dil[cy, cx])
    if int(np.count_nonzero(unclipped_all)) < int(min_far_pts):
        return empty_out

    uv_all = contour.astype(np.float64) * float(stride)
    und_all = undistort_pixels(uv_all, k_mat, dist, distortion_model=dist_model)
    rc_all = np.concatenate((und_all, np.ones((len(und_all), 1), dtype=np.float64)), axis=-1)
    rc_all = rc_all / np.linalg.norm(rc_all, axis=-1, keepdims=True)
    rb_all = rc_all @ t_bc[:3, :3].T
    dd_all = -np.sum(rb_all * n_hat[None, :], axis=-1)
    denom_all = np.where(dd_all >= float(min_ray_down_dot), -dd_all, -1.0)
    th_all = np.where(dd_all >= float(min_ray_down_dot), num / denom_all, -1.0)
    valid_c = unclipped_all & (dd_all >= float(min_ray_down_dot)) & (th_all >= 0.08) & (th_all <= float(max_ray_range_m))
    if int(np.count_nonzero(valid_c)) < int(min_far_pts):
        return empty_out

    pts_base_all = cam_orig[None, :] + np.maximum(th_all, 0.0)[:, None] * rb_all
    rel_all = pts_base_all - plane_origin[None, :]
    fl_all = np.column_stack((rel_all @ u_fwd, rel_all @ u_lat))

    # Compute local tangent along the ordered contour over +/-win steps in (fwd, lat) space.
    win = max(3, min(8, len(fl_all) // 20))
    tan_fl = np.roll(fl_all, -win, axis=0) - np.roll(fl_all, win, axis=0)
    tan_norm = np.linalg.norm(tan_fl, axis=1)
    good_tan = valid_c & np.roll(valid_c, -win) & np.roll(valid_c, win) & (tan_norm > 1e-4)

    # Expected hem unit tangent (along lateral axis tilted by ref_slope) and side-edge tangent (perpendicular).
    hem_dir = np.array([float(ref_slope), 1.0], dtype=np.float64)
    hem_dir = hem_dir / float(np.linalg.norm(hem_dir))
    side_dir = np.array([1.0, -float(ref_slope)], dtype=np.float64)
    side_dir = side_dir / float(np.linalg.norm(side_dir))

    tan_unit = np.where(tan_norm[:, None] > 1e-6, tan_fl / np.maximum(tan_norm[:, None], 1e-6), 0.0)
    cos_hem = np.abs(tan_unit @ hem_dir)
    cos_side = np.abs(tan_unit @ side_dir)
    # Require tangent within ~35 deg of expected hem (cos >= 0.82) for far-hem points,
    # and within ~35 deg of expected side edge (cos >= 0.82) for outer side-edge points.
    is_hem_tan = good_tan & (cos_hem >= 0.82)
    is_side_tan = good_tan & (cos_side >= 0.82)

    pts_fl_hem = fl_all[is_hem_tan]
    dd_hem = dd_all[is_hem_tan]
    pts_fl_side = fl_all[is_side_tan]

    # Optional prior search band around nominal receiving hem to reject coherent distractors
    # (e.g., suspended moving panel or internal crease ridge).
    prior_f0 = None
    prior_slope = float(ref_slope)
    prior_band = None
    if isinstance(nominal_hem_prior, Mapping) and is_finite_number(nominal_hem_prior.get("f0_m")):
        prior_f0 = float(nominal_hem_prior["f0_m"])
        if is_finite_number(nominal_hem_prior.get("slope")):
            prior_slope = float(nominal_hem_prior["slope"])
        band_val = nominal_hem_prior.get("search_band_fwd_m", 0.12)
        if is_finite_number(band_val) and float(band_val) > 0.0:
            prior_band = float(band_val)

    # 4) Bin hem-tangent contour pixels along lateral axis to extract the straight far hem (max fwd per bin).
    far_pts: np.ndarray | None = None
    far_dots: np.ndarray | None = None
    if len(pts_fl_hem) >= int(min_far_pts):
        lat_min, lat_max = float(pts_fl_hem[:, 1].min()), float(pts_fl_hem[:, 1].max())
        lat_span = lat_max - lat_min
        if lat_span >= 0.015:
            n_bins = int(np.clip(round(lat_span / 0.004), 8, 48))
            edges = np.linspace(lat_min + 0.06 * lat_span, lat_max - 0.06 * lat_span, n_bins + 1)
            f_list: list[np.ndarray] = []
            d_list: list[float] = []
            for i in range(n_bins):
                in_bin = (pts_fl_hem[:, 1] >= edges[i]) & (pts_fl_hem[:, 1] < edges[i + 1])
                if np.any(in_bin):
                    sub = pts_fl_hem[in_bin]
                    sub_d = dd_hem[in_bin]
                    if prior_f0 is not None and prior_band is not None:
                        expected_f = prior_f0 + prior_slope * sub[:, 1]
                        in_band = np.abs(sub[:, 0] - expected_f) <= prior_band
                        if not np.any(in_band):
                            continue
                        sub = sub[in_band]
                        sub_d = sub_d[in_band]
                    idx_max = int(np.argmax(sub[:, 0]))
                    f_list.append(sub[idx_max])
                    d_list.append(float(sub_d[idx_max]))
            if len(f_list) >= int(min_far_pts):
                cand_pts = np.asarray(f_list, dtype=np.float64)
                cand_dots = np.asarray(d_list, dtype=np.float64)
                # Keep consensus inliers of the single-wrist straight hem (rejecting isolated
                # shadow-notch or raised-rim glitches before dual-wrist pooling).
                if len(cand_pts) >= max(int(min_far_pts), 6):
                    s_fit = huber_line_fit_2d(cand_pts, delta=0.003, ransac_init=True)
                    s_res = np.abs(cand_pts[:, 0] - (s_fit["f0"] + s_fit["slope"] * cand_pts[:, 1]))
                    s_inl = s_res <= 0.015
                    if int(np.count_nonzero(s_inl)) >= int(min_far_pts):
                        cand_pts = cand_pts[s_inl]
                        cand_dots = cand_dots[s_inl]
                far_pts = cand_pts
                far_dots = cand_dots

    # 5) Bin side-tangent contour pixels along forward axis to extract outer side edge.
    side_pts: np.ndarray | None = None
    if len(pts_fl_side) >= 5:
        fwd_min, fwd_max = float(pts_fl_side[:, 0].min()), float(pts_fl_side[:, 0].max())
        fwd_span = fwd_max - fwd_min
        if fwd_span >= 0.025:
            n_fbins = int(np.clip(round(fwd_span / 0.004), 8, 48))
            f_edges = np.linspace(fwd_min + 0.08 * fwd_span, fwd_max - 0.08 * fwd_span, n_fbins + 1)
            s_list: list[np.ndarray] = []
            for i in range(n_fbins):
                in_bin = (pts_fl_side[:, 0] >= f_edges[i]) & (pts_fl_side[:, 0] < f_edges[i + 1])
                if np.any(in_bin):
                    sub = pts_fl_side[in_bin]
                    idx_ext = int(np.argmax(sub[:, 1])) if side == "left" else int(np.argmin(sub[:, 1]))
                    s_list.append(sub[idx_ext])
            if len(s_list) >= 5:
                s_cand = np.asarray(s_list, dtype=np.float64)
                # Keep outer-edge consensus inliers (rejecting interior shadow-notch dots on the opposite side).
                if len(s_cand) >= 6:
                    inv_n = 1.0 / math.hypot(1.0, float(ref_slope))
                    orth = (s_cand[:, 1] + float(ref_slope) * s_cand[:, 0]) * inv_n
                    outer_ref = float(np.percentile(orth, 85 if side == "left" else 15))
                    s_inl = np.abs(orth - outer_ref) <= 0.025
                    if int(np.count_nonzero(s_inl)) >= 5:
                        s_cand = s_cand[s_inl]
                side_pts = s_cand

    if overlay_path is not None:
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        vis = bgr_s.copy()
        vis[~roi_s] = (vis[~roi_s].astype(np.float32) * 0.35).astype(np.uint8)
        vis[excl_s] = np.clip(vis[excl_s].astype(np.float32) * 0.4 + np.array([0, 0, 140], dtype=np.float32), 0, 255).astype(np.uint8)
        cv2.drawContours(vis, [contour], -1, (40, 200, 40), 1)
        for pts_plot, color in ((far_pts, (0, 60, 255)), (side_pts, (255, 190, 0))):
            if pts_plot is not None and len(pts_plot) > 0:
                p3 = plane_origin[None, :] + pts_plot[:, 0:1] * u_fwd[None, :] + pts_plot[:, 1:2] * u_lat[None, :]
                proj_uv = project_points_to_image(
                    p3, k_mat, distortion=dist, distortion_model=dist_model, t_cam_from_world=t_cb, image_hw=(h, w)
                )["uv_px"]
                for u_p, v_p in proj_uv:
                    if math.isfinite(u_p) and math.isfinite(v_p):
                        cv2.circle(vis, (int(round(u_p / stride)), int(round(v_p / stride))), 3, color, -1)
        cv2.putText(
            vis,
            f"{side}: far={0 if far_pts is None else len(far_pts)} side={0 if side_pts is None else len(side_pts)} sep={contrast_norm:.1f}",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 240, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(str(overlay_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 84])

    return {
        "far_pts": far_pts,
        "side_pts": side_pts,
        "ray_down_dots": far_dots,
        "area_full": area_full,
        "bimodal_lab_sep": round(contrast_norm, 2),
        "roi_pixels": int(np.count_nonzero(valid_s)),
    }


def _validate_side_edge_fl(
    side_pts: np.ndarray | None,
    ref_slope: float,
    *,
    min_side_pts: int,
    min_side_fwd_span_m: float,
    max_side_mad_m: float,
    side_inlier_frac_min: float,
) -> tuple[float | None, dict[str, Any]]:
    if side_pts is None or len(side_pts) == 0:
        return None, {"ok": False, "n": 0, "fwd_span_m": 0.0, "mad_m": None, "inlier_frac": 0.0}
    n = int(len(side_pts))
    sl = float(ref_slope)
    inv_norm = 1.0 / math.hypot(1.0, sl)
    fwd_along = (side_pts[:, 0] - sl * side_pts[:, 1]) * inv_norm
    lat_orth = (side_pts[:, 1] + sl * side_pts[:, 0]) * inv_norm
    fwd_span = float(fwd_along.max() - fwd_along.min())
    lat_med = float(np.median(lat_orth))
    res = np.abs(lat_orth - lat_med)
    mad = float(np.median(res))
    inlier_tol = max(3.0 * float(max_side_mad_m), 0.002)
    inlier_frac = float(np.mean(res <= inlier_tol))
    ok = (
        n >= int(min_side_pts)
        and fwd_span >= float(min_side_fwd_span_m)
        and mad <= float(max_side_mad_m)
        and inlier_frac >= float(side_inlier_frac_min)
    )
    lat_outer = float(np.median(side_pts[:, 1])) if ok else None
    return lat_outer, {
        "ok": bool(ok),
        "n": n,
        "fwd_span_m": round(fwd_span, 5),
        "mad_m": round(mad, 5),
        "inlier_frac": round(inlier_frac, 4),
    }


def detect_bimanual_receiving_hem(
    *,
    left_view: Mapping[str, Any] | None,
    right_view: Mapping[str, Any] | None,
    table_origin: Any,
    table_normal: Sequence[float] = (0.0, 0.0, 1.0),
    fold_direction: Sequence[float] = (1.0, 0.0),
    receiving_layer_height_m: float = 0.004,
    layer_height_uncertainty_m: float = 0.006,
    table_xy_bounds: tuple[float, float, float, float] | None = None,
    nominal_hem_prior: Mapping[str, Any] | None = None,
    ref_slope: float = 0.0,
    ref_width_m: float | None = None,
    huber_delta_m: float = 0.004,
    mad_sigma_m: float = 0.007,
    dual_min_lat_span_m: float = 0.10,
    min_far_pts: int = 6,
    min_side_pts: int = 6,
    min_side_fwd_span_m: float = 0.035,
    max_side_mad_m: float = 0.008,
    side_inlier_frac_min: float = 0.75,
    hem_width_tol_m: float = 0.025,
    min_cloth_l: float = 68.0,
    min_bimodal_lab_sep: float = 16.0,
    max_chroma_dist: float = 28.0,
    min_ray_down_dot: float = 0.22,
    max_ray_range_m: float = 1.35,
    min_area_px: int = 600,
    exclusion_dilate_px: int = 8,
    stride: int = 2,
    observation_id: str | None = None,
    overlay_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Detect the receiving far hem and outer side edges in fold-local coordinates from wrist RGB only.

    Uses calibrated downward tabletop ray-plane intersections (eliminating white background walls),
    dual-hand calibrated exclusion masks, adaptive bimodal CIE Lab cloth-vs-table segmentation
    (handling both glare and heavy shadows), equal-weight coupled dual-wrist Huber-IRLS line
    fitting, leave-one-wrist-out disagreement diagnostics, strict dual-wrist side-edge gating
    for lateral center, and first-order plane-height parallax uncertainty propagation.
    """
    t_orig, n_hat, u_fwd, u_lat = _fold_local_basis(table_origin, table_normal, fold_direction)
    plane_origin = t_orig + float(receiving_layer_height_m) * n_hat

    prior_ref_slope = float(ref_slope)
    prior_ref_width = float(ref_width_m) if ref_width_m is not None else None
    if isinstance(nominal_hem_prior, Mapping):
        if is_finite_number(nominal_hem_prior.get("slope")) and ref_slope == 0.0:
            prior_ref_slope = float(nominal_hem_prior["slope"])
        if is_finite_number(nominal_hem_prior.get("width_m")) and prior_ref_width is None:
            prior_ref_width = float(nominal_hem_prior["width_m"])

    ov_root = Path(overlay_dir) if overlay_dir is not None else None
    per_side: dict[str, dict[str, Any]] = {}
    for side, view in (("left", left_view), ("right", right_view)):
        if view is None:
            per_side[side] = {
                "far_pts": None,
                "side_pts": None,
                "ray_down_dots": None,
                "area_full": 0,
                "bimodal_lab_sep": 0.0,
                "roi_pixels": 0,
            }
            continue
        ov_p = (ov_root / f"wrist_hem_{side}.jpg") if ov_root is not None else None
        view_plane_orig = (
            as_vector(view["table_origin"], 3) + float(receiving_layer_height_m) * n_hat
            if view.get("table_origin") is not None
            else plane_origin
        )
        per_side[side] = _extract_wrist_hem_points(
            view,
            side,
            view_plane_orig,
            n_hat,
            u_fwd,
            u_lat,
            table_xy_bounds=table_xy_bounds,
            nominal_hem_prior=nominal_hem_prior,
            ref_slope=prior_ref_slope,
            min_cloth_l=min_cloth_l,
            min_bimodal_lab_sep=min_bimodal_lab_sep,
            max_chroma_dist=max_chroma_dist,
            min_ray_down_dot=min_ray_down_dot,
            max_ray_range_m=max_ray_range_m,
            min_area_px=min_area_px,
            min_far_pts=min_far_pts,
            exclusion_dilate_px=exclusion_dilate_px,
            stride=stride,
            overlay_path=ov_p,
        )

    pts_l = per_side["left"]["far_pts"]
    pts_r = per_side["right"]["far_pts"]
    has_l = pts_l is not None and len(pts_l) >= int(min_far_pts)
    has_r = pts_r is not None and len(pts_r) >= int(min_far_pts)
    cloth_present = (per_side["left"]["area_full"] >= int(min_area_px)) or (per_side["right"]["area_full"] >= int(min_area_px))

    all_dots = [
        d for d in (per_side["left"]["ray_down_dots"], per_side["right"]["ray_down_dots"])
        if d is not None and len(d) > 0
    ]
    if all_dots:
        dots = np.concatenate(all_dots)
        sin_e = np.clip(dots, 0.1, 0.9999)
        cot_med = float(np.median(np.sqrt(1.0 - sin_e * sin_e) / sin_e))
        plane_height_unc = float(layer_height_uncertainty_m) * cot_med
    else:
        plane_height_unc = 0.0

    mode = "none"
    valid = False
    f0_hem: float | None = None
    slope_hem = prior_ref_slope
    mad_m: float | None = None
    inlier_frac = 0.0
    confidence = 0.0
    left_res_mad: float | None = None
    right_res_mad: float | None = None
    wrist_disagreement_m: float | None = None
    lat_span_m = 0.0

    if has_l and has_r and pts_l is not None and pts_r is not None:
        pts_all = np.vstack((pts_l, pts_r))
        lat_span_m = float(pts_all[:, 1].max() - pts_all[:, 1].min())
        if lat_span_m >= float(dual_min_lat_span_m):
            # Equal total weight per wrist so one wrist cannot drown out the other.
            w_pool = np.concatenate((
                np.full(len(pts_l), 0.5 / float(len(pts_l)), dtype=np.float64),
                np.full(len(pts_r), 0.5 / float(len(pts_r)), dtype=np.float64),
            ))
            fit = huber_line_fit_2d(pts_all, delta=huber_delta_m, weights=w_pool)
            f0_hem = fit["f0"]
            slope_hem = fit["slope"]
            mad_m = fit["mad"]
            inlier_frac = fit["inlier_frac"]
            res_l = np.abs(pts_l[:, 0] - (f0_hem + slope_hem * pts_l[:, 1]))
            res_r = np.abs(pts_r[:, 0] - (f0_hem + slope_hem * pts_r[:, 1]))
            left_res_mad = float(np.median(res_l))
            right_res_mad = float(np.median(res_r))
            f0_l_only = float(np.median(pts_l[:, 0] - slope_hem * pts_l[:, 1]))
            f0_r_only = float(np.median(pts_r[:, 0] - slope_hem * pts_r[:, 1]))
            wrist_disagreement_m = abs(f0_l_only - f0_r_only)
            cnt_factor = min(1.0, float(min(len(pts_l), len(pts_r))) / 12.0)
            mad_factor = math.exp(-0.5 * (mad_m / max(float(mad_sigma_m), 1e-4)) ** 2)
            disagree_factor = math.exp(-0.5 * (wrist_disagreement_m / 0.012) ** 2)
            confidence = float(np.clip(cnt_factor * mad_factor * inlier_frac * disagree_factor, 0.0, 1.0))
            mode = "dual_wrist"
            valid = confidence >= 0.25

    if mode == "none" and (has_l or has_r):
        pts_single = pts_l if has_l else pts_r
        assert pts_single is not None
        mode = "single_left" if has_l else "single_right"
        lat_span_m = float(pts_single[:, 1].max() - pts_single[:, 1].min())
        f0_vals = pts_single[:, 0] - prior_ref_slope * pts_single[:, 1]
        f0_med = float(np.median(f0_vals))
        res_s = np.abs(f0_vals - f0_med)
        mad_m = float(np.median(res_s))
        inlier_frac = float(np.mean(res_s <= max(float(huber_delta_m) * 2.5, 0.008)))
        cnt_factor = min(1.0, float(len(pts_single)) / 12.0)
        mad_factor = math.exp(-0.5 * (mad_m / max(float(mad_sigma_m), 1e-4)) ** 2)
        confidence = float(np.clip(0.55 * cnt_factor * mad_factor * inlier_frac, 0.0, 0.65))
        f0_hem = f0_med
        slope_hem = prior_ref_slope
        if has_l:
            left_res_mad = mad_m
        else:
            right_res_mad = mad_m
        valid = confidence >= 0.20

    side_slope = slope_hem if (mode == "dual_wrist" and (valid or (mad_m is not None and mad_m <= 0.012))) else prior_ref_slope
    lat_outer_l, side_info_l = _validate_side_edge_fl(
        per_side["left"]["side_pts"],
        side_slope,
        min_side_pts=min_side_pts,
        min_side_fwd_span_m=min_side_fwd_span_m,
        max_side_mad_m=max_side_mad_m,
        side_inlier_frac_min=side_inlier_frac_min,
    )
    lat_outer_r, side_info_r = _validate_side_edge_fl(
        per_side["right"]["side_pts"],
        side_slope,
        min_side_pts=min_side_pts,
        min_side_fwd_span_m=min_side_fwd_span_m,
        max_side_mad_m=max_side_mad_m,
        side_inlier_frac_min=side_inlier_frac_min,
    )

    lat_mid: float | None = None
    width_m: float | None = None
    if mode == "dual_wrist" and lat_outer_l is not None and lat_outer_r is not None:
        w_cand = float(lat_outer_l - lat_outer_r)
        width_ok = w_cand > 0.12 and (
            prior_ref_width is None or abs(w_cand - prior_ref_width) <= float(hem_width_tol_m)
        )
        if width_ok:
            width_m = w_cand
            lat_mid = 0.5 * (lat_outer_l + lat_outer_r)

    recv_l_base: list[float] | None = None
    recv_r_base: list[float] | None = None
    if f0_hem is not None and lat_outer_l is not None and lat_outer_r is not None and width_m is not None:
        fl = f0_hem + slope_hem * lat_outer_l
        fr = f0_hem + slope_hem * lat_outer_r
        recv_l_base = [round(float(v), 5) for v in (plane_origin + fl * u_fwd + lat_outer_l * u_lat).tolist()]
        recv_r_base = [round(float(v), 5) for v in (plane_origin + fr * u_fwd + lat_outer_r * u_lat).tolist()]

    return {
        "valid": bool(valid),
        "mode": mode,
        "observation_id": observation_id,
        "cloth_present": bool(cloth_present),
        "f0_hem_m": None if f0_hem is None else round(float(f0_hem), 5),
        "slope_hem": round(float(slope_hem), 5),
        "yaw_hem_rad": round(float(math.atan(slope_hem)), 5),
        "mad_m": None if mad_m is None else round(float(mad_m), 5),
        "inlier_frac": round(float(inlier_frac), 4),
        "confidence": round(float(confidence), 4),
        "n_left": 0 if pts_l is None else int(len(pts_l)),
        "n_right": 0 if pts_r is None else int(len(pts_r)),
        "lat_span_m": round(float(lat_span_m), 5),
        "left_residual_mad_m": None if left_res_mad is None else round(float(left_res_mad), 5),
        "right_residual_mad_m": None if right_res_mad is None else round(float(right_res_mad), 5),
        "wrist_disagreement_m": None if wrist_disagreement_m is None else round(float(wrist_disagreement_m), 5),
        "plane_height_uncertainty_m": round(float(plane_height_unc), 5),
        "receiving_layer_height_m": round(float(receiving_layer_height_m), 5),
        "lat_outer_left_m": None if lat_outer_l is None else round(float(lat_outer_l), 5),
        "lat_outer_right_m": None if lat_outer_r is None else round(float(lat_outer_r), 5),
        "width_m": None if width_m is None else round(float(width_m), 5),
        "lat_mid_m": None if lat_mid is None else round(float(lat_mid), 5),
        "side_left": side_info_l,
        "side_right": side_info_r,
        "bimodal_lab_sep_left": per_side["left"]["bimodal_lab_sep"],
        "bimodal_lab_sep_right": per_side["right"]["bimodal_lab_sep"],
        "receiving_left_corner_base": recv_l_base,
        "receiving_right_corner_base": recv_r_base,
    }


def compute_hem_reanchor(
    nominal_left_base: Any,
    nominal_right_base: Any,
    detections: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    table_origin: Any,
    table_normal: Sequence[float] = (0.0, 0.0, 1.0),
    fold_direction: Sequence[float] = (1.0, 0.0),
    stale_observation_ids: Sequence[str] = (),
    min_confidence: float = 0.35,
    single_wrist_min_confidence: float = 0.25,
    max_wrist_disagreement_m: float = 0.015,
    max_innovation_fwd_m: float = 0.045,
    max_innovation_lat_m: float = 0.035,
    max_innovation_yaw_deg: float = 8.0,
    max_correction_m: float = 0.030,
    single_wrist_max_correction_m: float = 0.020,
    confirm_threshold_m: float = 0.015,
    confirm_agreement_m: float = 0.010,
    require_confirm_above_threshold: bool = True,
) -> dict[str, Any]:
    """Compute a prior-gated, observability-safe PBVS receiving-hem re-anchor without sim fudge offsets.

    Rejects stale observations, discordant dual-wrist fits, and implausible innovations instead of
    silently clipping them; requires 2 distinct confirmation frames for large corrections
    (> ``confirm_threshold_m``) when ``require_confirm_above_threshold=True``; and preserves the
    original target height along ``table_normal``.
    """
    t_orig, n_hat, u_fwd, u_lat = _fold_local_basis(table_origin, table_normal, fold_direction)
    nom_l = as_vector(nominal_left_base, 3)
    nom_r = as_vector(nominal_right_base, 3)

    def _reject(reason: str, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "applied": False,
            "reason": reason,
            "left_target_base": [float(v) for v in nom_l.tolist()],
            "right_target_base": [float(v) for v in nom_r.tolist()],
        }
        if extra:
            out.update(extra)
        return out

    det_list: list[Mapping[str, Any]] = (
        [detections] if isinstance(detections, Mapping) else [d for d in detections if isinstance(d, Mapping)]
    )
    if not det_list:
        return _reject("no_detections")

    stale_set = {str(s).strip() for s in stale_observation_ids if str(s).strip()}
    seen_obs_ids: set[str] = set()
    valid_dets: list[Mapping[str, Any]] = []
    for det in det_list:
        obs_id = det.get("observation_id")
        obs_key = obs_id.strip() if isinstance(obs_id, str) and obs_id.strip() else None
        if obs_key is not None and obs_key in stale_set:
            return _reject("stale_observation_id", {"observation_id": obs_key})
        if obs_key is not None and obs_key in seen_obs_ids:
            continue
        if det.get("valid") is not True or not is_finite_number(det.get("f0_hem_m")):
            continue
        mode_d = str(det.get("mode", ""))
        conf = det.get("confidence", 0.0)
        req_conf = float(min_confidence) if mode_d == "dual_wrist" else float(single_wrist_min_confidence)
        if not is_finite_number(conf) or float(conf) < req_conf:
            continue
        if mode_d == "dual_wrist":
            dis = det.get("wrist_disagreement_m")
            if dis is not None and is_finite_number(dis) and float(dis) > float(max_wrist_disagreement_m):
                continue
        if obs_key is not None:
            seen_obs_ids.add(obs_key)
        valid_dets.append(det)

    if not valid_dets:
        return _reject("no_valid_confident_detection")

    # Project nominal targets into fold-local frame while preserving their exact plane heights.
    rel_l = nom_l - t_orig
    rel_r = nom_r - t_orig
    f_nom_l, lat_nom_l, h_nom_l = float(np.dot(rel_l, u_fwd)), float(np.dot(rel_l, u_lat)), float(np.dot(rel_l, n_hat))
    f_nom_r, lat_nom_r, h_nom_r = float(np.dot(rel_r, u_fwd)), float(np.dot(rel_r, u_lat)), float(np.dot(rel_r, n_hat))
    lat_span_nom = lat_nom_l - lat_nom_r
    nom_slope = (f_nom_l - f_nom_r) / lat_span_nom if abs(lat_span_nom) > 1e-4 else 0.0
    nom_yaw = math.atan(nom_slope)

    dual_dets = [d for d in valid_dets if d.get("mode") == "dual_wrist"]
    active = dual_dets if dual_dets else valid_dets
    use_dual = bool(dual_dets)

    f0_vals = np.array([float(d["f0_hem_m"]) for d in active], dtype=np.float64)
    if len(active) >= 2 and float(f0_vals.max() - f0_vals.min()) > float(confirm_agreement_m):
        return _reject(
            "inconsistent_consecutive_detections",
            {"f0_spread_m": round(float(f0_vals.max() - f0_vals.min()), 5)},
        )

    w_conf = np.array([max(1e-3, float(d["confidence"])) for d in active], dtype=np.float64)
    w_conf = w_conf / float(w_conf.sum())
    f0_est = float(np.sum(w_conf * f0_vals))
    slope_est = float(np.sum(w_conf * np.array([float(d["slope_hem"]) for d in active], dtype=np.float64))) if use_dual else nom_slope
    yaw_est = math.atan(slope_est)

    lat_mids = [float(d["lat_mid_m"]) for d in active if use_dual and is_finite_number(d.get("lat_mid_m"))]
    raw_dlat = (float(np.median(lat_mids)) - 0.5 * (lat_nom_l + lat_nom_r)) if lat_mids else 0.0
    raw_dyaw = yaw_est - nom_yaw

    lat_eval_l = lat_nom_l + raw_dlat
    lat_eval_r = lat_nom_r + raw_dlat
    raw_dfwd_l = (f0_est + slope_est * lat_eval_l) - f_nom_l
    raw_dfwd_r = (f0_est + slope_est * lat_eval_r) - f_nom_r

    raw_info = {
        "mode": "dual_wrist" if use_dual else str(active[-1].get("mode")),
        "detections_used": len(active),
        "raw_dfwd_left_m": round(raw_dfwd_l, 5),
        "raw_dfwd_right_m": round(raw_dfwd_r, 5),
        "raw_dlat_m": round(raw_dlat, 5),
        "raw_dyaw_deg": round(math.degrees(raw_dyaw), 3),
        "confidence": round(float(np.mean([float(d["confidence"]) for d in active])), 4),
    }

    # Reject grossly inconsistent innovations instead of silently clipping them.
    if max(abs(raw_dfwd_l), abs(raw_dfwd_r)) > float(max_innovation_fwd_m):
        return _reject("forward_innovation_exceeded", raw_info)
    if abs(raw_dlat) > float(max_innovation_lat_m):
        return _reject("lateral_innovation_exceeded", raw_info)
    if use_dual and abs(math.degrees(raw_dyaw)) > float(max_innovation_yaw_deg):
        return _reject("yaw_innovation_exceeded", raw_info)

    max_step_req = max(abs(raw_dfwd_l), abs(raw_dfwd_r), abs(raw_dlat))
    if require_confirm_above_threshold and max_step_req > float(confirm_threshold_m) and len(active) < 2:
        return _reject("large_correction_requires_confirmation_frame", raw_info)

    cap = float(max_correction_m) if use_dual else min(float(max_correction_m), float(single_wrist_max_correction_m))
    dlat = float(np.clip(raw_dlat, -cap, cap)) if use_dual else 0.0
    lat_adj_l = lat_nom_l + dlat
    lat_adj_r = lat_nom_r + dlat
    dfwd_l = float(np.clip((f0_est + slope_est * lat_adj_l) - f_nom_l, -cap, cap))
    dfwd_r = float(np.clip((f0_est + slope_est * lat_adj_r) - f_nom_r, -cap, cap))

    adj_l = t_orig + (f_nom_l + dfwd_l) * u_fwd + lat_adj_l * u_lat + h_nom_l * n_hat
    adj_r = t_orig + (f_nom_r + dfwd_r) * u_fwd + lat_adj_r * u_lat + h_nom_r * n_hat
    return {
        "applied": True,
        "reason": "ok",
        **raw_info,
        "applied_dfwd_left_m": round(dfwd_l, 5),
        "applied_dfwd_right_m": round(dfwd_r, 5),
        "applied_dlat_m": round(dlat, 5),
        "left_target_base": [round(float(v), 5) for v in adj_l.tolist()],
        "right_target_base": [round(float(v), 5) for v in adj_r.tolist()],
    }


__all__ = [
    "compute_hem_reanchor",
    "detect_bimanual_receiving_hem",
    "fit_robust_rectangle_2d",
    "huber_line_fit_2d",
]
