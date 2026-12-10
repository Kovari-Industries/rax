"""General RGB-D geometric perception, change detection, and agent workspace CLI.

Task-agnostic helpers usable both inside the RAX repository (``sdk.perception``)
and inside generated agent workspaces (``api.perception``):

- ``backproject_depth``: calibrated RGB-D pixel back-projection with distortion.
- ``fit_dominant_plane``: deterministic RANSAC + SVD plane fit with MAD scatter.
- ``height_above_plane``: signed perpendicular height above a fitted plane.
- ``project_points_to_image``: calibrated 3D camera-frame projection onto RGB pixels.
- ``render_table_geometry_overlay``: `< 5 ms` pure-OpenCV tabletop grid, normal
  vector, and vertical height-above-plane (`dz mm`) drop-line verification overlay.
- ``register_static_background``: masked OpenCV ECC affine/translation registration.
- ``measure_background_compensated_change``: ECC-aligned depth rise & optical flow
  relative to a static background region (for grasp gather, slip, contact, or motion
  verification without task-specific magic numbers).

Workspace CLI (saved files and read-only RAX tools, emitting typed JSON):
    python -m api.perception observe [--cameras base left_arm right_arm] [--include-images]
    python -m api.perception project --obs <id> --camera <cam> --pixels u,v ...
    python -m api.perception overlay --image frame.jpg --calibration cam.json --geometry scene.json --output view.png
    python -m api.perception plane-fit --obs <id> --camera <cam>
    python -m api.perception overlay --obs <id> --camera <cam> --output out.png [--pixels label:u,v ...]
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
import hashlib
from collections.abc import Mapping, Sequence
import time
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


def _project_table_points(
    points_cam: Any,
    k: Any,
    distortion: Any = (),
    *,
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
    k_mat = _as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if dist.size == 0:
        dist = np.zeros(5, dtype=np.float64)

    n_pts = len(pts)
    uv = np.full((n_pts, 2), np.nan, dtype=np.float64)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] >= float(min_z_m))
    if np.any(valid):
        proj, _ = cv2.projectPoints(
            pts[valid].reshape(-1, 1, 3),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            k_mat,
            dist,
        )
        uv[valid] = proj.reshape(-1, 2)
        valid &= np.isfinite(uv).all(axis=1)
    return uv, valid


def _pose_to_se3(camera_to_base: Mapping[str, Any] | np.ndarray) -> np.ndarray:
    """Convert a 4x4 matrix or Evo pose dict ``{position, quaternion_xyzw}`` to SE(3)."""
    if isinstance(camera_to_base, Mapping):
        pos = np.asarray(camera_to_base["position"], dtype=np.float64).reshape(3)
        q = np.asarray(camera_to_base["quaternion_xyzw"], dtype=np.float64).reshape(4)
        q_norm = float(np.linalg.norm(q))
        if not (np.isfinite(pos).all() and np.isfinite(q).all() and q_norm > 1e-8):
            raise ValueError("Invalid camera_to_base pose")
        qx, qy, qz, qw = (q / q_norm).tolist()
        rot = np.array(
            [
                [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
                [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
                [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
            ],
            dtype=np.float64,
        )
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = pos
        return mat
    mat = np.asarray(camera_to_base, dtype=np.float64)
    if mat.shape != (4, 4) or not np.isfinite(mat).all():
        raise ValueError("camera_to_base must be a finite 4x4 SE(3) matrix or pose dict")
    return mat


def _base_to_cam_point(point_base: np.ndarray, t_base_cam: np.ndarray) -> np.ndarray:
    rot = t_base_cam[:3, :3]
    trans = t_base_cam[:3, 3]
    return rot.T @ (point_base - trans)


def _normalize_labeled_points(
    points: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
    frame: str,
) -> list[tuple[str, np.ndarray, str]]:
    if points is None:
        return []
    out: list[tuple[str, np.ndarray, str]] = []
    if isinstance(points, Mapping):
        for label, coords in points.items():
            vec = np.asarray(coords, dtype=np.float64).reshape(3)
            if not np.isfinite(vec).all():
                raise ValueError(f"Non-finite 3D coordinates for point {label!r}")
            out.append((str(label), vec, frame))
    else:
        for idx, item in enumerate(points):
            label = str(item.get("label", f"p{idx}"))
            raw = item["position"] if "position" in item else item["xyz"]
            vec = np.asarray(raw, dtype=np.float64).reshape(3)
            if not np.isfinite(vec).all():
                raise ValueError(f"Non-finite 3D coordinates for point {label!r}")
            out.append((label, vec, frame))
    return out


def _plane_tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(normal @ ref)) > 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_hat = np.cross(normal, ref)
    u_hat /= float(np.linalg.norm(u_hat))
    v_hat = np.cross(normal, u_hat)
    v_hat /= float(np.linalg.norm(v_hat))
    return u_hat, v_hat


def _draw_outlined_text(
    canvas: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int],
    *,
    scale: float = 0.45,
    thickness: int = 1,
) -> None:
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_table_geometry_overlay(
    bgr: np.ndarray,
    *,
    k: Any,
    plane: Mapping[str, Any],
    output_path: str | Path,
    distortion: Any = (),
    points_cam: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    points_base: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    camera_to_base: Mapping[str, Any] | np.ndarray | None = None,
    waypoints_cam: Sequence[Any] | None = None,
    waypoints_base: Sequence[Any] | None = None,
    grid_origin_cam: Any | None = None,
    grid_extent_m: float = 0.16,
    grid_step_m: float = 0.04,
    normal_arrow_m: float = 0.08,
) -> dict[str, Any]:
    """Render a fast (< 5 ms) 3D-to-2D tabletop geometry verification overlay on RGB.

    Projects onto a copy of ``bgr``:
    - A metric grid lying on the fitted tabletop plane plus its surface normal arrow
      (so grazing-angle or tilted plane fits are immediately obvious visually).
    - Every labeled 3D point (camera-frame or ``base_link`` when ``camera_to_base``
      is given) with its perpendicular drop-line onto the fitted plane and exact
      signed height label ``dz = +XX.Xmm`` (exposing hover gaps before closing).
    - Optional planned waypoint polylines and their tabletop shadow projection.
    """
    t0 = time.perf_counter()
    if bgr is None or bgr.ndim != 3:
        raise ValueError("bgr must be an HxWx3 image array")
    k_mat = _as_intrinsics(k)
    origin_raw = plane.get("origin", plane.get("origin_cam_m"))
    normal_raw = plane.get("normal", plane.get("normal_cam"))
    if origin_raw is None or normal_raw is None:
        raise ValueError("plane must define 'origin'/'normal' (or 'origin_cam_m'/'normal_cam')")
    plane_origin = np.asarray(origin_raw, dtype=np.float64).reshape(3)
    plane_normal = np.asarray(normal_raw, dtype=np.float64).reshape(3)
    n_norm = float(np.linalg.norm(plane_normal))
    if not (np.isfinite(plane_origin).all() and np.isfinite(plane_normal).all() and n_norm > 1e-8):
        raise ValueError("Invalid plane origin or normal")
    plane_normal = plane_normal / n_norm
    plane_mad_m = float(plane["mad_m"]) if plane.get("mad_m") is not None else None

    t_base_cam = _pose_to_se3(camera_to_base) if camera_to_base is not None else None
    if (points_base or waypoints_base) and t_base_cam is None:
        raise ValueError("camera_to_base is required to project base_link points or waypoints")

    entries = _normalize_labeled_points(points_cam, "camera")
    for label, pt_base, frame in _normalize_labeled_points(points_base, "base_link"):
        assert t_base_cam is not None
        entries.append((label, _base_to_cam_point(pt_base, t_base_cam), frame))

    wp_cam_list: list[np.ndarray] = []
    for raw in waypoints_cam or ():
        wp = np.asarray(raw, dtype=np.float64).reshape(3)
        if not np.isfinite(wp).all():
            raise ValueError("Non-finite waypoint in waypoints_cam")
        wp_cam_list.append(wp)
    for raw in waypoints_base or ():
        assert t_base_cam is not None
        wp = np.asarray(raw, dtype=np.float64).reshape(3)
        if not np.isfinite(wp).all():
            raise ValueError("Non-finite waypoint in waypoints_base")
        wp_cam_list.append(_base_to_cam_point(wp, t_base_cam))

    canvas = bgr.copy()
    h, w = canvas.shape[:2]

    def _in_frame(uv_pt: np.ndarray, ok_flag: bool) -> bool:
        return bool(ok_flag and 0.0 <= uv_pt[0] < w and 0.0 <= uv_pt[1] < h)

    # Choose grid center: explicit origin -> mean foot of supplied points -> plane origin.
    if grid_origin_cam is not None:
        g_raw = np.asarray(grid_origin_cam, dtype=np.float64).reshape(3)
        g_dz = float(height_above_plane(g_raw, plane_origin, plane_normal))
        grid_center = g_raw - g_dz * plane_normal
    elif entries:
        feet = [
            pt - float(height_above_plane(pt, plane_origin, plane_normal)) * plane_normal
            for _, pt, _ in entries
        ]
        grid_center = np.mean(feet, axis=0)
    else:
        grid_center = plane_origin

    # 1. Draw metric tabletop plane grid (blended subtly onto RGB so cloth stays crisp).
    u_hat, v_hat = _plane_tangent_basis(plane_normal)
    step = max(float(grid_step_m), 1e-3)
    extent = max(float(grid_extent_m), step)
    n_steps = max(1, int(round(extent / step)))
    offsets = [i * step for i in range(-n_steps, n_steps + 1)]
    grid_layer = canvas.copy()
    grid_samples: list[np.ndarray] = []
    line_pairs: list[tuple[int, int]] = []
    for off in offsets:
        for axis_a, axis_b in ((u_hat, v_hat), (v_hat, u_hat)):
            p0 = grid_center + off * axis_a - extent * axis_b
            p1 = grid_center + off * axis_a + extent * axis_b
            idx0 = len(grid_samples)
            grid_samples.append(p0)
            grid_samples.append(p1)
            line_pairs.append((idx0, idx0 + 1))
    if grid_samples:
        grid_uv, grid_valid = _project_table_points(
            np.asarray(grid_samples, dtype=np.float64), k_mat, distortion, min_z_m=0.02
        )
        for i0, i1 in line_pairs:
            if grid_valid[i0] and grid_valid[i1]:
                p0_px = (int(round(grid_uv[i0, 0])), int(round(grid_uv[i0, 1])))
                p1_px = (int(round(grid_uv[i1, 0])), int(round(grid_uv[i1, 1])))
                cv2.line(grid_layer, p0_px, p1_px, (180, 230, 80), 1, cv2.LINE_AA)
    cv2.addWeighted(grid_layer, 0.55, canvas, 0.45, 0.0, dst=canvas)

    # 2. Draw plane normal vector arrow at grid_center.
    arrow_pts = np.vstack([grid_center, grid_center + float(normal_arrow_m) * plane_normal])
    arrow_uv, arrow_valid = _project_table_points(arrow_pts, k_mat, distortion, min_z_m=0.02)
    if arrow_valid[0] and arrow_valid[1]:
        p0_px = (int(round(arrow_uv[0, 0])), int(round(arrow_uv[0, 1])))
        p1_px = (int(round(arrow_uv[1, 0])), int(round(arrow_uv[1, 1])))
        cv2.arrowedLine(canvas, p0_px, p1_px, (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.22)
        _draw_outlined_text(canvas, "N", (p1_px[0] + 4, p1_px[1] - 4), (255, 160, 255), scale=0.48)

    # 3. Draw optional waypoints polyline + plane shadow.
    waypoints_out: list[dict[str, Any]] = []
    if wp_cam_list:
        wp_arr = np.asarray(wp_cam_list, dtype=np.float64)
        wp_dz = height_above_plane(wp_arr, plane_origin, plane_normal)
        wp_feet = wp_arr - wp_dz[:, None] * plane_normal[None, :]
        wp_uv, wp_valid = _project_table_points(wp_arr, k_mat, distortion, min_z_m=0.02)
        wf_uv, wf_valid = _project_table_points(wp_feet, k_mat, distortion, min_z_m=0.02)
        for i in range(len(wp_arr) - 1):
            if wf_valid[i] and wf_valid[i + 1]:
                a = (int(round(wf_uv[i, 0])), int(round(wf_uv[i, 1])))
                b = (int(round(wf_uv[i + 1, 0])), int(round(wf_uv[i + 1, 1])))
                cv2.line(canvas, a, b, (90, 150, 220), 1, cv2.LINE_AA)
            if wp_valid[i] and wp_valid[i + 1]:
                a = (int(round(wp_uv[i, 0])), int(round(wp_uv[i, 1])))
                b = (int(round(wp_uv[i + 1, 0])), int(round(wp_uv[i + 1, 1])))
                cv2.arrowedLine(canvas, a, b, (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.18)
        for i, pt in enumerate(wp_cam_list):
            dz_mm = float(wp_dz[i] * 1000.0)
            in_fr = _in_frame(wp_uv[i], bool(wp_valid[i]))
            if wp_valid[i]:
                px = (int(round(wp_uv[i, 0])), int(round(wp_uv[i, 1])))
                cv2.circle(canvas, px, 4, (0, 200, 255), -1, cv2.LINE_AA)
                _draw_outlined_text(canvas, f"w{i} ({dz_mm:+.1f}mm)", (px[0] + 6, px[1] - 4), (0, 220, 255), scale=0.4)
            waypoints_out.append(
                {
                    "index": i,
                    "position_cam_m": [round(float(v), 5) for v in pt.tolist()],
                    "height_above_plane_mm": round(dz_mm, 2),
                    "uv": [round(float(wp_uv[i, 0]), 2), round(float(wp_uv[i, 1]), 2)] if wp_valid[i] else None,
                    "in_frame": in_fr,
                }
            )

    # 4. Draw labeled 3D points + perpendicular drop-lines to plane foot.
    points_out: list[dict[str, Any]] = []
    if entries:
        pts_arr = np.asarray([pt for _, pt, _ in entries], dtype=np.float64)
        dz_arr = height_above_plane(pts_arr, plane_origin, plane_normal)
        feet_arr = pts_arr - dz_arr[:, None] * plane_normal[None, :]
        pt_uv, pt_valid = _project_table_points(pts_arr, k_mat, distortion, min_z_m=0.02)
        ft_uv, ft_valid = _project_table_points(feet_arr, k_mat, distortion, min_z_m=0.02)
        for i, (label, pt, frame) in enumerate(entries):
            dz_mm = float(dz_arr[i] * 1000.0)
            color = (0, 255, 255) if dz_mm >= 0.0 else (0, 60, 255)
            if pt_valid[i] and ft_valid[i]:
                p_px = (int(round(pt_uv[i, 0])), int(round(pt_uv[i, 1])))
                f_px = (int(round(ft_uv[i, 0])), int(round(ft_uv[i, 1])))
                cv2.line(canvas, p_px, f_px, color, 2, cv2.LINE_AA)
                cv2.drawMarker(canvas, f_px, (180, 255, 180), cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
            if pt_valid[i]:
                p_px = (int(round(pt_uv[i, 0])), int(round(pt_uv[i, 1])))
                cv2.circle(canvas, p_px, 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(canvas, p_px, 4, color, -1, cv2.LINE_AA)
                tx = min(max(4, p_px[0] + 7), max(4, w - 160))
                ty = min(max(18, p_px[1] - 6), max(18, h - 6))
                _draw_outlined_text(canvas, f"{label}: {dz_mm:+.1f}mm", (tx, ty), color, scale=0.44)
            points_out.append(
                {
                    "label": label,
                    "frame": frame,
                    "position_cam_m": [round(float(v), 5) for v in pt.tolist()],
                    "foot_cam_m": [round(float(v), 5) for v in feet_arr[i].tolist()],
                    "uv": [round(float(pt_uv[i, 0]), 2), round(float(pt_uv[i, 1]), 2)] if pt_valid[i] else None,
                    "foot_uv": [round(float(ft_uv[i, 0]), 2), round(float(ft_uv[i, 1]), 2)] if ft_valid[i] else None,
                    "height_above_plane_mm": round(dz_mm, 2),
                    "in_frame": _in_frame(pt_uv[i], bool(pt_valid[i])),
                }
            )

    # 5. Top-left HUD banner with plane normal, MAD scatter, and any support warnings.
    mad_str = f"MAD={plane_mad_m * 1000.0:.2f}mm  " if plane_mad_m is not None else ""
    hud = (
        f"{mad_str}n=[{plane_normal[0]:+.3f}, {plane_normal[1]:+.3f}, {plane_normal[2]:+.3f}]  "
        f"grid={int(round(step * 1000.0))}mm"
    )
    _draw_outlined_text(canvas, hud, (8, 20), (240, 255, 240), scale=0.45)
    plane_warnings = [str(item) for item in (plane.get("warnings") or ())]
    if plane_warnings:
        warn_text = "WARN: " + "; ".join(w.split(":", 1)[0] for w in plane_warnings)
        _draw_outlined_text(canvas, warn_text, (8, 38), (40, 140, 255), scale=0.45)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        raise OSError(f"Failed to write overlay image: {out_path}")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ok": True,
        "output_path": str(out_path),
        "plane_origin_cam_m": [round(float(v), 5) for v in plane_origin],
        "plane_normal_cam": [round(float(v), 5) for v in plane_normal],
        "plane_mad_m": round(plane_mad_m, 6) if plane_mad_m is not None else None,
        "broad_support": bool(plane.get("broad_support", not plane_warnings)),
        "plane_warnings": plane_warnings,
        "points": points_out,
        "waypoints": waypoints_out,
        "latency_ms": round(elapsed_ms, 2),
    }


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
        raw = evr_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != cam.get("evr_sha256"):
            raise ValueError("Wrist snapshot does not match this observation")
        evr_meta, evr_bgr, evr_depth = decode_evr1(raw)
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


def cli_observe(ctx: Any, *, cameras: list[str] | None = None, include_images: bool = False) -> dict[str, Any]:
    image_blocks = {}
    if include_images:
        reply = ctx.call("evo_observe", include_images=True)
        obs = json.loads(next(block["text"] for block in reply["content"] if block["type"] == "text"))
        images = [block for block in reply["content"] if block["type"] == "image"]
        if images:
            image_blocks = dict(zip(obs["cameras"], images, strict=True))
    else:
        obs = ctx.value("evo_observe", include_images=False)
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
                "depth_available",
                "depth_scale_m",
                "registered",
                "geometry_validated",
                "camera_to_base",
                "camera_in_palm",
                "fk_joint_map",
                "serial",
                "evr_snapshot_path",
            )
            if k in meta
        }
    result = {
        "ok": True,
        "observation_id": obs.get("observation_id"),
        "frame_id": obs.get("frame_id"),
        "cameras": out_cams,
        "errors": obs.get("errors") or {},
    }
    if include_images:
        result["images"] = [{"camera": name, **image_blocks[name]} for name in out_cams if name in image_blocks]
    return result


def cli_project(
    ctx: Any | None,
    *,
    obs_id: str,
    camera: str,
    pixels: list[list[float]],
    radius: int = 3,
    ray_only: bool = False,
    workspace: Path | None = None,
) -> dict[str, Any]:
    if not pixels:
        raise ValueError("Provide at least one --pixels u,v entry")
    if not ray_only and ctx is not None:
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
    # Local fallback for host-attached calibrated wrist RGB-D observations.
    if not ray_only and workspace is not None:
        saved = _find_saved_observation(workspace, obs_id)
        if saved is not None:
            cam_meta = (saved.get("cameras") or {}).get(camera) or {}
            if (
                cam_meta.get("geometry_validated") is True
                and cam_meta.get("registered") is True
                and cam_meta.get("camera_to_base") is not None
                and (cam_meta.get("depth_path") or cam_meta.get("evr_snapshot_path"))
            ):
                _, depth, cam = _load_camera_rgbd(workspace, saved, camera)
                t_base_cam = _pose_to_se3(cam["camera_to_base"])
                points = []
                for u, v in pixels:
                    try:
                        p_cam = _backproject_pixel_window(
                            depth,
                            cam["k"],
                            cam.get("distortion", ()),
                            float(cam["depth_scale_m"]),
                            u,
                            v,
                            radius=int(radius),
                        )
                        p_base = t_base_cam[:3, :3] @ p_cam + t_base_cam[:3, 3]
                        points.append(
                            {
                                "pixel": [float(u), float(v)],
                                "position": [float(x) for x in p_base],
                                "position_cam": [float(x) for x in p_cam],
                                "ok": True,
                            }
                        )
                    except ValueError as exc:
                        points.append({"pixel": [float(u), float(v)], "ok": False, "error": str(exc)})
                return {
                    "ok": True,
                    "mode": "local_calibrated_rgbd",
                    "observation_id": saved.get("observation_id", obs_id),
                    "camera": camera,
                    "frame": "base_link",
                    "geometry_validated": bool(cam.get("geometry_validated", False)),
                    "points": points,
                }
    if ctx is None:
        raise RuntimeError(f"Unable to project camera {camera!r} locally without an active RAX context")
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
    if args.geometry is None:
        raise ValueError("--geometry is required for an image overlay")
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
    out: dict[str, Any] = {
        "ok": True,
        "observation_id": obs.get("observation_id", obs_id),
        "camera": camera,
        "frame": f"{camera}_optical_frame",
        "origin_cam_m": plane["origin"],
        "normal_cam": plane["normal"],
        "mad_m": plane["mad_m"],
        "inlier_count": plane["inlier_count"],
        "inlier_fraction": plane["inlier_fraction"],
        "span_major_m": plane["span_major_m"],
        "span_minor_m": plane["span_minor_m"],
        "grazing_angle_deg": plane["grazing_angle_deg"],
        "broad_support": plane["broad_support"],
        "warnings": plane["warnings"],
        "height_camera_above_plane_m": cam_height,
    }
    out["geometry_validated"] = cam.get("geometry_validated") is True and cam.get("registered") is True
    if out["geometry_validated"] and cam.get("camera_to_base") is not None:
        t_base_cam = _pose_to_se3(cam["camera_to_base"])
        origin_base = t_base_cam[:3, :3] @ np.asarray(plane["origin"], dtype=np.float64) + t_base_cam[:3, 3]
        normal_base = t_base_cam[:3, :3] @ np.asarray(plane["normal"], dtype=np.float64)
        if normal_base[2] < 0.0:
            normal_base = -normal_base
        out["origin_base_m"] = [float(x) for x in origin_base]
        out["normal_base"] = [float(x) for x in normal_base]
        out["table_z_base_m"] = float(origin_base[2])
    return out


def _parse_labeled_pixel(token: str, default_label: str) -> tuple[str, list[float]]:
    if ":" in token:
        label, coords = token.split(":", 1)
        label = label.strip() or default_label
    else:
        label, coords = default_label, token
    return label, _parse_pixel(coords)


def _parse_labeled_xyz(token: str, default_label: str) -> tuple[str, list[float]]:
    if ":" in token:
        label, coords = token.split(":", 1)
        label = label.strip() or default_label
    else:
        label, coords = default_label, token
    parts = coords.split(",")
    if len(parts) != 3:
        raise ValueError(f"Expected 3D point '[label:]x,y,z', got {token!r}")
    vals = [float(p) for p in parts]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Non-finite 3D coordinates: {token!r}")
    return label, vals


def _backproject_pixel_window(
    depth: np.ndarray,
    k: Any,
    distortion: Any,
    depth_scale_m: float,
    u: float,
    v: float,
    radius: int = 2,
) -> np.ndarray:
    h, w = depth.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        raise ValueError(f"Pixel ({u}, {v}) is outside image bounds {w}x{h}")
    r = max(0, int(radius))
    patch = depth[max(0, vi - r) : min(h, vi + r + 1), max(0, ui - r) : min(w, ui + r + 1)].astype(np.float64) * depth_scale_m
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        raise ValueError(f"No valid depth near pixel ({u}, {v}) within radius {r}")
    z_m = float(np.median(valid))
    k_mat = _as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64)
    ray = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), k_mat, dist)[0, 0]
    return np.array([float(ray[0]) * z_m, float(ray[1]) * z_m, z_m], dtype=np.float64)


def cli_table_overlay(
    ctx: Any | None,
    *,
    obs_id: str,
    camera: str,
    output_path: Path,
    workspace: Path,
    pixels: Sequence[tuple[str, list[float]]] = (),
    points_cam: Sequence[tuple[str, list[float]]] = (),
    points_base: Sequence[tuple[str, list[float]]] = (),
    radius: int = 2,
    stride: int = 4,
    z_range_m: tuple[float, float] = (0.10, 0.55),
    grid_extent_m: float = 0.16,
    grid_step_m: float = 0.04,
) -> dict[str, Any]:
    workspace = workspace.resolve()
    if __package__ == "api":
        workspace = _workspace_file(Path(__file__).resolve().parents[1], workspace)
    if not camera:
        raise ValueError("A camera is required for a saved tabletop overlay")
    output_path = _workspace_file(workspace, output_path)
    obs = _resolve_observation(ctx, workspace, obs_id)
    bgr, depth, cam = _load_camera_rgbd(workspace, obs, camera)
    if _calibration_fields(cam).get("distortion_model") not in (None, "", "plumb_bob", "rational_polynomial"):
        raise ValueError("Table overlay needs a pinhole RGB-D calibration")
    depth_scale = float(cam["depth_scale_m"])
    distortion = cam.get("distortion", ())
    pts, _, _ = backproject_depth(
        depth,
        cam["k"],
        depth_scale_m=depth_scale,
        distortion=distortion,
        stride=int(stride),
        z_range_m=z_range_m,
    )
    plane = fit_dominant_plane(pts)

    cam_map: dict[str, Any] = {label: xyz for label, xyz in points_cam}
    pixel_errors: dict[str, str] = {}
    for label, (u, v) in pixels:
        try:
            cam_map[label] = _backproject_pixel_window(depth, cam["k"], distortion, depth_scale, u, v, radius=radius)
        except ValueError as exc:
            pixel_errors[label] = str(exc)

    base_map: dict[str, Any] = {label: xyz for label, xyz in points_base}
    rendered = render_table_geometry_overlay(
        bgr,
        k=cam["k"],
        plane=plane,
        output_path=output_path,
        distortion=distortion,
        points_cam=cam_map or None,
        points_base=base_map or None,
        camera_to_base=cam.get("camera_to_base") if cam.get("geometry_validated") is True else None,
        grid_extent_m=grid_extent_m,
        grid_step_m=grid_step_m,
    )
    return {
        **rendered,
        "observation_id": obs.get("observation_id", obs_id),
        "camera": camera,
        "pixel_errors": pixel_errors,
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
    p_obs.add_argument("--include-images", action="store_true", help="Include inline MCP JPEG blocks in the JSON output")

    p_proj = sub.add_parser("project", help="Project image pixel(s) to 3D base_link position or calibrated ray.")
    p_proj.add_argument("--obs", required=True, help="Observation ID")
    p_proj.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_proj.add_argument("--pixels", nargs="+", required=True, help="Pixel coordinates as u,v pairs")
    p_proj.add_argument("--workspace", type=Path, default=Path.cwd(), help="Agent workspace directory")
    p_proj.add_argument("--radius", type=int, default=3, help="Depth patch radius in pixels (default 3)")
    p_proj.add_argument("--ray-only", action="store_true", help="Always query calibrated camera_ray")

    overlay = sub.add_parser("overlay", help="Draw geometry on a calibrated workspace image.")
    source = overlay.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Workspace image path")
    source.add_argument("--obs", help="Saved observation ID")
    overlay.add_argument("--camera", choices=_KNOWN_CAMERAS)
    overlay.add_argument("--workspace", type=Path, default=Path.cwd())
    overlay.add_argument("--calibration", help="File or inline JSON with k, distortion, optional t_cam_from_world")
    overlay.add_argument("--geometry", help="File or inline JSON with points, polylines, planes, frames")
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

    p_ovl = overlay
    p_ovl.add_argument("--pixels", nargs="*", default=(), help="Labeled image pixels '[label:]u,v' to back-project")
    p_ovl.add_argument("--points-cam", nargs="*", default=(), help="Labeled camera-frame 3D points '[label:]x,y,z'")
    p_ovl.add_argument("--points-base", nargs="*", default=(), help="Labeled base_link 3D points '[label:]x,y,z'")
    p_ovl.add_argument("--radius", type=int, default=2, help="Depth median window radius for --pixels (default 2)")
    p_ovl.add_argument("--stride", type=int, default=4)
    p_ovl.add_argument("--z-min", type=float, default=0.10)
    p_ovl.add_argument("--z-max", type=float, default=0.55)
    p_ovl.add_argument("--grid-extent-m", type=float, default=0.16)
    p_ovl.add_argument("--grid-step-m", type=float, default=0.04)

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

    if cmd == "overlay" and (args.geometry is not None or args.image is not None):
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
    elif cmd == "overlay":
        labeled_pixels = [_parse_labeled_pixel(tok, f"px{i}") for i, tok in enumerate(args.pixels)]
        labeled_cam = [_parse_labeled_xyz(tok, f"cam{i}") for i, tok in enumerate(args.points_cam)]
        labeled_base = [_parse_labeled_xyz(tok, f"base{i}") for i, tok in enumerate(args.points_base)]
        result = _run_with_optional_ctx(
            lambda ctx: cli_table_overlay(
                ctx,
                obs_id=args.obs,
                camera=args.camera,
                output_path=args.output,
                workspace=args.workspace,
                pixels=labeled_pixels,
                points_cam=labeled_cam,
                points_base=labeled_base,
                radius=args.radius,
                stride=args.stride,
                z_range_m=(args.z_min, args.z_max),
                grid_extent_m=args.grid_extent_m,
                grid_step_m=args.grid_step_m,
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
                result = cli_observe(ctx, cameras=args.cameras, include_images=args.include_images)
            elif cmd == "project":
                pixels = [_parse_pixel(tok) for tok in args.pixels]
                result = cli_project(
                    ctx,
                    obs_id=args.obs,
                    camera=args.camera,
                    pixels=pixels,
                    radius=args.radius,
                    ray_only=args.ray_only,
                    workspace=args.workspace,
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
    print(json.dumps(result, separators=(",", ":"), sort_keys=True, allow_nan=False))
    return 0 if result.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
