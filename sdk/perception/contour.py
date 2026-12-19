"""Pure 2-D contour and straight-hem geometric fitting helpers (RGB-only, no depth required)."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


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
    short_side, long_side = sorted((float(span_x), float(span_y)))
    return {
        "corners": corners,
        "center": [float(center[0]), float(center[1])],
        "angle_rad": float(angle),
        "width": float(long_side),
        "height": float(short_side),
        "area": float(long_side * short_side),
        "aspect_ratio": float(long_side / short_side),
        "agreement": float(abs(vote)),
        "refined": bool(was_refined),
    }


__all__ = ["fit_robust_rectangle_2d"]
