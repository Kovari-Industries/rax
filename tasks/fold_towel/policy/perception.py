"""Zero-SAM CPU perception for Evo v3 towel folding on Jetson Orin.

Combines:
1. Dominant tabletop plane calibration from registered RGB-D (``fit_dominant_plane``).
2. Hybrid depth-height + adaptive CIE Lab tabletop-contrast foreground segmentation
   (works on any towel color with RGB-D and degrades cleanly to RGB-only).
3. Online grasped-cloth appearance lock ahead of closed OpenArm pads.
4. Orientation-invariant rigid-wrist far-hem & strict dual-wrist side-edge tracker
   (``WristHemDetector`` + ``CausalFeatureState``), ported from ``neon-v4-apex``
   with real lens distortion handling and dynamic OpenArm self-masking.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import importlib
import importlib.util
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np


def _load_geometry() -> Any:
    mod_name = "_towel_fold_bundle_geometry"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    geom_path = Path(__file__).resolve().with_name("geometry.py")
    spec = importlib.util.spec_from_file_location(mod_name, geom_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load sibling geometry module from {geom_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_plane_fitter() -> Any:
    for mod_name in ("api.perception.plane", "sdk.perception.plane"):
        try:
            mod = importlib.import_module(mod_name)
            return mod.fit_dominant_plane
        except ImportError:
            continue
    return None


def _load_rgb_image(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Failed to read RGB image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_depth_image(path: str | Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2:
        raise FileNotFoundError(f"Failed to read 2D depth PNG: {path}")
    return depth


@dataclass(frozen=True)
class CameraModel:
    """Calibrated Evo v3 camera intrinsics, lens distortion, and capture-time extrinsics."""

    name: str
    width: int
    height: int
    k_mat: np.ndarray
    distortion: np.ndarray
    distortion_model: str | None
    camera_to_base: np.ndarray
    depth_scale_m: float = 0.001

    @classmethod
    def from_meta(cls, name: str, meta: Mapping[str, Any]) -> CameraModel:
        geom = _load_geometry()
        width = int(meta["width"])
        height = int(meta["height"])
        intr = meta.get("intrinsics")
        if isinstance(intr, Mapping):
            k_raw = intr.get("k")
            if k_raw is None and all(k in intr for k in ("fx", "fy", "cx", "cy")):
                k_raw = [[intr["fx"], 0.0, intr["cx"]], [0.0, intr["fy"], intr["cy"]], [0.0, 0.0, 1.0]]
            dist_raw = intr.get("d", intr.get("distortion", meta.get("distortion", ())))
            dist_model = intr.get("distortion_model", meta.get("distortion_model"))
        else:
            k_raw = meta.get("k", intr)
            if k_raw is None and all(k in meta for k in ("fx", "fy", "cx", "cy")):
                k_raw = [[meta["fx"], 0.0, meta["cx"]], [0.0, meta["fy"], meta["cy"]], [0.0, 0.0, 1.0]]
            dist_raw = meta.get("distortion", meta.get("d", ()))
            dist_model = meta.get("distortion_model")
        if k_raw is None:
            raise ValueError(f"Camera {name!r} metadata missing intrinsics")
        k_mat = np.asarray(k_raw, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(dist_raw if dist_raw is not None else (), dtype=np.float64).reshape(-1)
        cam_pose = meta.get("camera_to_base")
        if cam_pose is None:
            raise ValueError(f"Camera {name!r} metadata missing camera_to_base")
        t_base_opt = geom.pose_to_se3(cam_pose)
        depth_scale = float(meta.get("depth_scale_m", 0.001))
        return cls(
            name=name,
            width=width,
            height=height,
            k_mat=k_mat,
            distortion=dist,
            distortion_model=str(dist_model) if dist_model is not None else None,
            camera_to_base=t_base_opt,
            depth_scale_m=depth_scale,
        )

    def undistort_pixels(self, uv: np.ndarray) -> np.ndarray:
        """Map pixel coordinates ``(N, 2)`` to normalized optical rays ``(N, 3)`` with ``z = 1``."""
        pts = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64)
        if self.distortion_model == "equidistant" and self.distortion.size == 4:
            undist = cv2.fisheye.undistortPoints(
                pts.reshape(-1, 1, 2), self.k_mat, self.distortion
            ).reshape(-1, 2)
        elif self.distortion.size in (4, 5, 8, 12, 14) and np.any(np.abs(self.distortion) > 1e-12):
            undist = cv2.undistortPoints(
                pts.reshape(-1, 1, 2), self.k_mat, self.distortion
            ).reshape(-1, 2)
        else:
            fx = float(self.k_mat[0, 0])
            fy = float(self.k_mat[1, 1])
            cx = float(self.k_mat[0, 2])
            cy = float(self.k_mat[1, 2])
            undist = np.column_stack([(pts[:, 0] - cx) / fx, (pts[:, 1] - cy) / fy])
        return np.column_stack([undist, np.ones(len(undist), dtype=np.float64)])

    def project_base_points(self, pts_base: np.ndarray, *, min_z_m: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
        """Project ``base_link`` 3D points ``(N, 3)`` into pixel coordinates."""
        geom = _load_geometry()
        pts = np.asarray(pts_base, dtype=np.float64).reshape(-1, 3)
        t_opt_base = geom.invert_se3(self.camera_to_base)
        pts_cam = pts @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
        uv, valid = geom.project_optical_points_distorted(
            pts_cam, self.k_mat, self.distortion, self.distortion_model, min_z_m=min_z_m
        )
        valid &= (uv[:, 0] >= 0.0) & (uv[:, 0] < self.width) & (uv[:, 1] >= 0.0) & (uv[:, 1] < self.height)
        return uv, valid

    def intersect_pixels_with_plane(
        self,
        uv: np.ndarray,
        plane_origin: np.ndarray,
        plane_normal: np.ndarray,
        *,
        min_ray_dot: float = 0.05,
        min_depth_m: float = 0.03,
        max_depth_m: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Intersect camera rays for pixels ``uv`` with a 3D plane in ``base_link``."""
        geom = _load_geometry()
        rays_opt = self.undistort_pixels(uv)
        if len(rays_opt) == 0:
            return np.empty((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)
        rot = self.camera_to_base[:3, :3]
        origin_cam = self.camera_to_base[:3, 3]
        dirs_base = rays_opt @ rot.T
        dirs_norm = np.linalg.norm(dirs_base, axis=1, keepdims=True)
        dirs_base = dirs_base / np.maximum(dirs_norm, 1e-12)

        p0 = np.asarray(plane_origin, dtype=np.float64).reshape(3)
        n = geom.unit_vec3(plane_normal)
        denom = dirs_base @ n
        numer = float((p0 - origin_cam) @ n)
        valid = np.abs(denom) >= float(min_ray_dot)
        t = np.full(len(dirs_base), np.nan, dtype=np.float64)
        t[valid] = numer / denom[valid]
        valid &= np.isfinite(t) & (t >= float(min_depth_m)) & (t <= float(max_depth_m))
        pts = np.full((len(dirs_base), 3), np.nan, dtype=np.float64)
        if np.any(valid):
            pts[valid] = origin_cam[None, :] + t[valid, None] * dirs_base[valid]
        return pts, valid

    def backproject_depth_to_base(
        self,
        depth: np.ndarray,
        *,
        stride: int = 2,
        z_range_m: tuple[float, float] = (0.10, 2.20),
        mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Back-project registered depth pixels into ``base_link`` 3D points ``(pts_base, uv)``."""
        step = max(1, int(stride))
        sub_z = depth[::step, ::step].astype(np.float64) * self.depth_scale_m
        valid = np.isfinite(sub_z) & (sub_z >= float(z_range_m[0])) & (sub_z <= float(z_range_m[1]))
        if mask is not None:
            valid &= np.asarray(mask[::step, ::step], dtype=bool)
        vs, us = np.nonzero(valid)
        if len(vs) == 0:
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
        uv = np.column_stack([us * step, vs * step]).astype(np.float64)
        rays_opt = self.undistort_pixels(uv)
        pts_opt = rays_opt * sub_z[vs, us][:, None]
        pts_base = pts_opt @ self.camera_to_base[:3, :3].T + self.camera_to_base[:3, 3]
        return pts_base, uv


@dataclass(frozen=True)
class TablePlane:
    """Measured tabletop surface in ``base_link`` with upward normal (``normal[2] > 0``)."""

    origin: np.ndarray
    normal: np.ndarray
    mad_m: float
    inlier_fraction: float
    span_major_m: float
    span_minor_m: float
    broad_support: bool
    camera: str
    source: str = "rgbd_plane_fit"

    def height_above(self, pts_base: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_base, dtype=np.float64)
        return (pts - self.origin) @ self.normal

    def project_onto_plane(self, pts_base: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_base, dtype=np.float64)
        h = self.height_above(pts)
        if pts.ndim == 1:
            return pts - float(h) * self.normal
        return pts - h[:, None] * self.normal[None, :]

    def tangent_basis(self) -> tuple[np.ndarray, np.ndarray]:
        """Orthonormal ``(u_hat, v_hat)`` on the table plane aligned with robot ``+X`` forward, ``+Y`` left."""
        geom = _load_geometry()
        x_proj = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_proj = x_proj - float(x_proj @ self.normal) * self.normal
        if float(np.linalg.norm(x_proj)) < 1e-3:
            x_proj = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            x_proj = x_proj - float(x_proj @ self.normal) * self.normal
        u_hat = geom.unit_vec3(x_proj)
        v_hat = geom.unit_vec3(np.cross(self.normal, u_hat))
        return u_hat, v_hat

    def base_to_table_2d(self, pts_base: np.ndarray) -> np.ndarray:
        u_hat, v_hat = self.tangent_basis()
        delta = np.asarray(pts_base, dtype=np.float64) - self.origin
        return np.stack([delta @ u_hat, delta @ v_hat], axis=-1)

    def table_2d_to_base(self, uv_2d: np.ndarray, height_m: float = 0.0) -> np.ndarray:
        u_hat, v_hat = self.tangent_basis()
        arr = np.asarray(uv_2d, dtype=np.float64)
        return (
            self.origin
            + arr[..., 0:1] * u_hat
            + arr[..., 1:2] * v_hat
            + float(height_m) * self.normal
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin": [round(float(v), 5) for v in self.origin],
            "normal": [round(float(v), 6) for v in self.normal],
            "mad_m": round(float(self.mad_m), 5),
            "inlier_fraction": round(float(self.inlier_fraction), 4),
            "span_major_m": round(float(self.span_major_m), 4),
            "span_minor_m": round(float(self.span_minor_m), 4),
            "broad_support": bool(self.broad_support),
            "camera": self.camera,
            "source": self.source,
        }


def _fallback_ransac_plane(
    points: np.ndarray,
    *,
    inlier_threshold_m: float,
    refine_threshold_m: float,
    min_points: int,
    seed: int = 1462,
) -> dict[str, Any]:
    """Deterministic RANSAC + SVD plane fit fallback if ``api/sdk.perception.plane`` is absent."""
    pts = np.asarray(points, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < min_points:
        raise ValueError(f"Insufficient 3D points for plane fit ({len(pts)} < {min_points})")
    rng = np.random.default_rng(seed)
    subset = pts[rng.choice(len(pts), min(1800, len(pts)), replace=False)]
    best_count = 0
    origin = None
    axis = None
    for _ in range(96):
        a, b, c = subset[rng.choice(len(subset), 3, replace=False)]
        n = np.cross(b - a, c - a)
        length = float(np.linalg.norm(n))
        if length < 1e-6:
            continue
        n /= length
        count = int(np.count_nonzero(np.abs((subset - a) @ n) <= inlier_threshold_m))
        if count > best_count:
            best_count, origin, axis = count, a, n
    if origin is None or axis is None or best_count < max(60, int(0.25 * len(subset))):
        raise ValueError("No dominant plane found in point cloud")
    for _ in range(3):
        patch = pts[np.abs((pts - origin) @ axis) <= refine_threshold_m]
        if len(patch) < 3:
            raise ValueError("Plane refinement lost consensus")
        origin = patch.mean(axis=0)
        _, singular, vh = np.linalg.svd((patch - origin).T @ (patch - origin))
        if singular[1] / len(patch) < 1e-6:
            raise ValueError("Point cloud does not span a 2D plane")
        axis = vh[-1]
    residuals = np.abs((pts - origin) @ axis)
    inliers = residuals <= refine_threshold_m
    inlier_delta = pts[inliers] - origin
    _, _, inlier_vh = np.linalg.svd(inlier_delta.T @ inlier_delta)
    proj = inlier_delta @ inlier_vh[:2].T
    span_major = float(np.percentile(proj[:, 0], 95) - np.percentile(proj[:, 0], 5))
    span_minor = float(np.percentile(proj[:, 1], 95) - np.percentile(proj[:, 1], 5))
    return {
        "origin": origin.tolist(),
        "normal": axis.tolist(),
        "mad_m": float(np.median(residuals[inliers])),
        "inlier_fraction": float(np.count_nonzero(inliers) / len(pts)),
        "span_major_m": span_major,
        "span_minor_m": span_minor,
        "broad_support": bool(span_minor >= 0.08 and (span_major / max(span_minor, 1e-6)) <= 6.0),
    }


def fit_tabletop_plane(
    depth: np.ndarray,
    camera: CameraModel,
    params: Mapping[str, Any],
    *,
    search_bounds_xyz: Mapping[str, Sequence[float]] | None = None,
) -> TablePlane:
    """Fit the dominant tabletop plane in ``base_link`` from registered RGB-D."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    stride = int(p_cfg.get("plane_depth_stride", 4))
    z_range = tuple(float(v) for v in p_cfg.get("depth_z_range_m", (0.15, 2.20)))
    pts_base, _ = camera.backproject_depth_to_base(depth, stride=stride, z_range_m=(z_range[0], z_range[1]))

    bounds = search_bounds_xyz or p_cfg.get("table_search_bounds", {})
    if bounds and len(pts_base) > 0:
        keep = np.ones(len(pts_base), dtype=bool)
        for idx, axis in enumerate(("x", "y", "z")):
            if axis in bounds:
                lo, hi = float(bounds[axis][0]), float(bounds[axis][1])
                keep &= (pts_base[:, idx] >= lo) & (pts_base[:, idx] <= hi)
        if int(np.count_nonzero(keep)) >= int(p_cfg.get("plane_min_points", 200)):
            pts_base = pts_base[keep]

    inlier_th = float(p_cfg.get("plane_inlier_threshold_m", 0.006))
    refine_th = float(p_cfg.get("plane_refine_threshold_m", 0.008))
    min_pts = int(p_cfg.get("plane_min_points", 200))
    fitter = _import_plane_fitter()
    if fitter is not None:
        raw = fitter(
            pts_base,
            inlier_threshold_m=inlier_th,
            refine_threshold_m=refine_th,
            min_points=min_pts,
        )
    else:
        raw = _fallback_ransac_plane(
            pts_base,
            inlier_threshold_m=inlier_th,
            refine_threshold_m=refine_th,
            min_points=min_pts,
        )

    origin = np.asarray(raw["origin"], dtype=np.float64).reshape(3)
    normal = geom.unit_vec3(raw["normal"])
    if normal[2] < 0.0:
        normal = -normal
    max_tilt_deg = float(p_cfg.get("max_table_tilt_deg", 12.0))
    tilt_deg = math.degrees(math.acos(min(1.0, max(-1.0, float(normal[2])))))
    if tilt_deg > max_tilt_deg:
        raise ValueError(f"Fitted plane tilt {tilt_deg:.1f} deg exceeds tabletop limit {max_tilt_deg:.1f} deg")
    return TablePlane(
        origin=origin,
        normal=normal,
        mad_m=float(raw["mad_m"]),
        inlier_fraction=float(raw["inlier_fraction"]),
        span_major_m=float(raw["span_major_m"]),
        span_minor_m=float(raw["span_minor_m"]),
        broad_support=bool(raw.get("broad_support", True)),
        camera=camera.name,
        source="rgbd_plane_fit",
    )


@dataclass(frozen=True)
class ClothAppearance:
    """Online cloth color signature (normalized RGB + CIE Lab) learned per trial."""

    chroma_mean_normrgb: np.ndarray
    chroma_radius: float
    lab_mean: np.ndarray
    lab_std: np.ndarray
    min_intensity_sum: float
    source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "chroma_mean_normrgb": [round(float(v), 5) for v in self.chroma_mean_normrgb],
            "chroma_radius": round(float(self.chroma_radius), 5),
            "lab_mean": [round(float(v), 3) for v in self.lab_mean],
            "lab_std": [round(float(v), 3) for v in self.lab_std],
            "min_intensity_sum": round(float(self.min_intensity_sum), 2),
            "source": self.source,
        }


@dataclass(frozen=True)
class TowelFootprint:
    """Metric 3D rectangular footprint of the towel on the fitted tabletop plane."""

    corners_base: dict[str, np.ndarray]  # near_left, near_right, far_left, far_right
    center_base: np.ndarray
    long_axis_base: np.ndarray
    short_axis_base: np.ndarray
    length_m: float
    width_m: float
    area_m2: float
    mask_area_m2: float
    rectangularity: float
    aspect_ratio: float
    appearance: ClothAppearance
    mask_area_px: int
    depth_used: bool
    camera: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners_base": {k: [round(float(x), 5) for x in v] for k, v in self.corners_base.items()},
            "center_base": [round(float(x), 5) for x in self.center_base],
            "length_m": round(float(self.length_m), 4),
            "width_m": round(float(self.width_m), 4),
            "area_m2": round(float(self.area_m2), 5),
            "mask_area_m2": round(float(self.mask_area_m2), 5),
            "rectangularity": round(float(self.rectangularity), 4),
            "aspect_ratio": round(float(self.aspect_ratio), 4),
            "mask_area_px": int(self.mask_area_px),
            "depth_used": bool(self.depth_used),
            "camera": self.camera,
            "appearance": self.appearance.to_dict(),
        }


def _rgb_to_lab_float(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIE Lab (L in [0, 100], a/b centered near 0)."""
    lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out = np.empty_like(lab_u8)
    out[..., 0] = lab_u8[..., 0] * (100.0 / 255.0)
    out[..., 1] = lab_u8[..., 1] - 128.0
    out[..., 2] = lab_u8[..., 2] - 128.0
    return out


def _appearance_from_rgb_pixels(
    rgb_pixels: np.ndarray,
    lab_pixels: np.ndarray,
    params: Mapping[str, Any],
    *,
    source: str,
) -> ClothAppearance:
    p_cfg = params.get("perception", {})
    f = rgb_pixels.astype(np.float32)
    s = f[:, 0] + f[:, 1] + f[:, 2]
    valid = s >= float(p_cfg.get("cloth_min_intensity_sum", 30.0))
    if np.count_nonzero(valid) >= 16:
        f = f[valid]
        s = s[valid]
        lab_use = lab_pixels[valid]
    else:
        lab_use = lab_pixels
        s = np.maximum(s, 1.0)
    chroma = f / s[:, None]
    mu_c = np.median(chroma, axis=0)
    mu_c = mu_c / max(float(np.sum(mu_c)), 1e-6)
    dist_c = np.linalg.norm(chroma - mu_c[None, :], axis=1)
    p95 = float(np.percentile(dist_c, 95))
    radius = float(
        np.clip(
            max(p95 * 2.5, float(p_cfg.get("min_chroma_radius", 0.09))),
            float(p_cfg.get("min_chroma_radius", 0.09)),
            float(p_cfg.get("max_chroma_radius", 0.24)),
        )
    )
    lab_mean = np.median(lab_use, axis=0)
    lab_mad = np.median(np.abs(lab_use - lab_mean[None, :]), axis=0) * 1.4826
    lab_std = np.maximum(lab_mad, float(p_cfg.get("min_cloth_lab_sigma", 4.5)))
    min_sum = float(max(float(p_cfg.get("cloth_min_intensity_sum", 30.0)), np.percentile(s, 2) * 0.45))
    return ClothAppearance(
        chroma_mean_normrgb=mu_c.astype(np.float64),
        chroma_radius=radius,
        lab_mean=lab_mean.astype(np.float64),
        lab_std=lab_std.astype(np.float64),
        min_intensity_sum=min_sum,
        source=source,
    )


def _table_roi_mask(
    camera: CameraModel,
    table_plane: TablePlane,
    bounds_xy: tuple[tuple[float, float], tuple[float, float]],
) -> np.ndarray:
    """Project reachable tabletop XY rectangle onto image coordinates (zero hardcoded pixel crops)."""
    geom = _load_geometry()
    (x_lo, x_hi), (y_lo, y_hi) = bounds_xy
    xs = np.linspace(x_lo, x_hi, 7)
    ys = np.linspace(y_lo, y_hi, 7)
    ring_xy = np.vstack(
        [
            np.column_stack([xs, np.full_like(xs, y_lo)]),
            np.column_stack([np.full_like(ys, x_hi), ys]),
            np.column_stack([xs[::-1], np.full_like(xs, y_hi)]),
            np.column_stack([np.full_like(ys, x_lo), ys[::-1]]),
        ]
    )
    # Solve z on fitted table plane: (x - x0)*nx + (y - y0)*ny + (z - z0)*nz = 0
    ox, oy, oz = table_plane.origin.tolist()
    nx, ny, nz = table_plane.normal.tolist()
    zs = oz - ((ring_xy[:, 0] - ox) * nx + (ring_xy[:, 1] - oy) * ny) / max(nz, 1e-6)
    pts_base = np.column_stack([ring_xy[:, 0], ring_xy[:, 1], zs])
    # Project all in-front boundary points (including those outside image bounds) so
    # fillConvexPoly clips cleanly to the viewport without shrinking the ROI inward.
    t_opt_base = geom.invert_se3(camera.camera_to_base)
    pts_cam = pts_base @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
    uv, valid = geom.project_optical_points_distorted(
        pts_cam, camera.k_mat, camera.distortion, camera.distortion_model, min_z_m=0.05
    )
    pts_px = uv[valid]
    mask = np.zeros((camera.height, camera.width), dtype=np.uint8)
    if len(pts_px) >= 3:
        max_span = float(max(camera.width, camera.height) * 4)
        pts_px = np.clip(pts_px, -max_span, max_span)
        hull = cv2.convexHull(pts_px.astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), 255)
    else:
        mask[:, :] = 255
    return mask


def _order_rect_corners(corners_2d: np.ndarray, corners_base: np.ndarray) -> dict[str, np.ndarray]:
    """Order 4 tabletop rectangle corners into near_left, near_right, far_left, far_right.

    In tabletop 2D coordinates ``(u, v)``, ``+u`` is robot forward (``+X``) and
    ``+v`` is robot left (``+Y``).
    """
    order_u = np.argsort(corners_2d[:, 0])
    near_idx = order_u[:2]
    far_idx = order_u[2:]
    near_sorted = near_idx[np.argsort(corners_2d[near_idx, 1])]  # [right (small v), left (large v)]
    far_sorted = far_idx[np.argsort(corners_2d[far_idx, 1])]
    return {
        "near_right": corners_base[int(near_sorted[0])],
        "near_left": corners_base[int(near_sorted[1])],
        "far_right": corners_base[int(far_sorted[0])],
        "far_left": corners_base[int(far_sorted[1])],
    }


def segment_towel_on_table(
    rgb: np.ndarray,
    depth: np.ndarray | None,
    camera: CameraModel,
    table_plane: TablePlane,
    params: Mapping[str, Any],
    *,
    self_mask_polys: list[dict[str, Any]] | None = None,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> TowelFootprint | None:
    """Segment the towel without SAM 3.1 using fused RGB-D height + CIE Lab tabletop contrast."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    h_img, w_img = rgb.shape[:2]
    search = p_cfg.get("table_search_bounds", {"x": [0.25, 0.90], "y": [-0.55, 0.55]})
    x_bounds = (float(search["x"][0]), float(search["x"][1]))
    y_bounds = (float(search["y"][0]), float(search["y"][1]))
    if workspace_xy is not None:
        x_bounds = (max(x_bounds[0], workspace_xy[0][0]), min(x_bounds[1], workspace_xy[0][1]))
        y_bounds = (max(y_bounds[0], workspace_xy[1][0]), min(y_bounds[1], workspace_xy[1][1]))
        if x_bounds[0] >= x_bounds[1] or y_bounds[0] >= y_bounds[1]:
            x_bounds = (float(search["x"][0]), float(search["x"][1]))
            y_bounds = (float(search["y"][0]), float(search["y"][1]))

    roi = _table_roi_mask(camera, table_plane, (x_bounds, y_bounds)) > 0
    if self_mask_polys:
        sm = np.zeros((h_img, w_img), dtype=np.uint8)
        for item in self_mask_polys:
            poly = np.round(np.asarray(item["polygon_px"], dtype=np.float64)).astype(np.int32)
            if len(poly) >= 3:
                cv2.fillConvexPoly(sm, poly, 255)
        roi &= sm == 0
    if int(np.count_nonzero(roi)) < 200:
        return None

    # Work at a bounded resolution (~<= 480px wide) for < 15 ms CPU execution on Jetson Orin.
    scale = 1.0 if w_img <= 480 else (480.0 / float(w_img))
    if scale < 1.0:
        sw = max(64, int(round(w_img * scale)))
        sh = max(48, int(round(h_img * scale)))
        rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        roi_s = cv2.resize(roi.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
        depth_s = (
            cv2.resize(depth, (sw, sh), interpolation=cv2.INTER_NEAREST)
            if depth is not None
            else None
        )
    else:
        sw, sh = w_img, h_img
        rgb_s = rgb
        roi_s = roi
        depth_s = depth

    lab_s = _rgb_to_lab_float(rgb_s)
    depth_used = False
    height_map = np.full((sh, sw), np.nan, dtype=np.float32)
    elevated_mask = np.zeros((sh, sw), dtype=bool)

    if depth_s is not None and depth_s.shape == (sh, sw):
        z_m = depth_s.astype(np.float64) * camera.depth_scale_m
        z_lo, z_hi = tuple(float(v) for v in p_cfg.get("depth_z_range_m", (0.15, 2.20)))
        valid_d = roi_s & np.isfinite(z_m) & (z_m >= z_lo) & (z_m <= z_hi)
        if int(np.count_nonzero(valid_d)) >= 150:
            depth_used = True
            vs, us = np.nonzero(valid_d)
            uv_full = np.column_stack([us / scale, vs / scale]).astype(np.float64)
            rays_opt = camera.undistort_pixels(uv_full)
            pts_opt = rays_opt * z_m[vs, us][:, None]
            pts_base = pts_opt @ camera.camera_to_base[:3, :3].T + camera.camera_to_base[:3, 3]
            heights = table_plane.height_above(pts_base)
            height_map[vs, us] = heights.astype(np.float32)
            cloth_max_h = float(p_cfg.get("cloth_max_height_m", 0.055))
            elevated_mask[vs, us] = heights > cloth_max_h

    # Estimate tabletop background Lab distribution from ROI border ring (and low-height pixels when depth exists).
    roi_u8 = roi_s.astype(np.uint8) * 255
    erode_k = max(5, int(round(min(sh, sw) * float(p_cfg.get("bg_border_fraction", 0.08)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_k + 1, 2 * erode_k + 1))
    inner = cv2.erode(roi_u8, kernel) > 0
    border_ring = roi_s & (~inner) & (~elevated_mask)
    bg_band = float(p_cfg.get("table_bg_height_band_m", 0.004))
    if depth_used:
        low_table = roi_s & np.isfinite(height_map) & (np.abs(height_map) <= bg_band)
        bg_mask = (border_ring & low_table) if int(np.count_nonzero(border_ring & low_table)) >= 80 else low_table
        if int(np.count_nonzero(bg_mask)) < 80:
            bg_mask = border_ring
    else:
        bg_mask = border_ring
    if int(np.count_nonzero(bg_mask)) < 40:
        bg_mask = roi_s & (~elevated_mask)

    bg_lab = lab_s[bg_mask]
    bg_med = np.median(bg_lab, axis=0)
    bg_mad = np.median(np.abs(bg_lab - bg_med[None, :]), axis=0) * 1.4826
    min_sig_l = float(p_cfg.get("bg_min_sigma_l", 3.5))
    min_sig_ab = float(p_cfg.get("bg_min_sigma_ab", 2.5))
    bg_sig = np.maximum(bg_mad, np.array([min_sig_l, min_sig_ab, min_sig_ab], dtype=np.float32))
    # Weighted robust Mahalanobis distance in CIE Lab.
    z_lab = (lab_s - bg_med[None, None, :]) / bg_sig[None, None, :]
    d_lab = np.sqrt(0.65 * z_lab[..., 0] ** 2 + 1.25 * z_lab[..., 1] ** 2 + 1.25 * z_lab[..., 2] ** 2)

    lab_thresh = float(p_cfg.get("towel_lab_z_threshold", 4.2))
    lab_thresh_depth = float(p_cfg.get("towel_lab_z_with_depth_threshold", 2.0))
    cloth_min_h = float(p_cfg.get("cloth_min_height_m", 0.0025))
    cloth_max_h = float(p_cfg.get("cloth_max_height_m", 0.055))

    fg = roi_s & (~elevated_mask) & (d_lab >= lab_thresh)
    if depth_used:
        raised = np.isfinite(height_map) & (height_map >= cloth_min_h) & (height_map <= cloth_max_h)
        fg |= roi_s & raised & (d_lab >= lab_thresh_depth)
    else:
        # Adaptive fallback in RGB-only mode: combine fixed z-threshold with Otsu over scaled Lab distance.
        roi_vals = d_lab[roi_s & (~elevated_mask)]
        if roi_vals.size >= 100:
            hi_clip = max(float(np.percentile(roi_vals, 99)), lab_thresh * 2.0)
            norm_u8 = np.clip((d_lab / max(hi_clip, 1e-3)) * 255.0, 0.0, 255.0).astype(np.uint8)
            otsu_t, _ = cv2.threshold(norm_u8[roi_s & (~elevated_mask)], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            eff_thresh = max(lab_thresh, (float(otsu_t) / 255.0) * hi_clip * 0.85)
            fg = roi_s & (~elevated_mask) & (d_lab >= eff_thresh)

    fg_u8 = (fg.astype(np.uint8)) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k_close)

    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if n_lab <= 1:
        return None

    min_area_m2 = float(p_cfg.get("min_towel_area_m2", 0.025))
    max_area_m2 = float(p_cfg.get("max_towel_area_m2", 0.65))
    best_candidate: tuple[float, TowelFootprint] | None = None

    for comp_id in range(1, n_lab):
        area_px_s = int(stats[comp_id, cv2.CC_STAT_AREA])
        if area_px_s < 40:
            continue
        comp_u8 = ((labels == comp_id).astype(np.uint8)) * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
        if len(contour) < 8:
            continue
        uv_full = contour / scale
        pts_base, ok_pts = camera.intersect_pixels_with_plane(uv_full, table_plane.origin, table_plane.normal)
        pts_base = pts_base[ok_pts]
        if len(pts_base) < 8:
            continue
        pts_2d = table_plane.base_to_table_2d(pts_base)
        # Compute metric polygon area via shoelace formula on projected contour.
        x2, y2 = pts_2d[:, 0], pts_2d[:, 1]
        mask_area_m2 = 0.5 * abs(float(np.dot(x2, np.roll(y2, -1)) - np.dot(y2, np.roll(x2, -1))))
        if not (min_area_m2 <= mask_area_m2 <= max_area_m2):
            continue

        rect = cv2.minAreaRect(pts_2d.astype(np.float32))
        box_2d = cv2.boxPoints(rect).astype(np.float64)
        w_r, h_r = float(rect[1][0]), float(rect[1][1])
        length_m = max(w_r, h_r)
        width_m = min(w_r, h_r)
        rect_area_m2 = length_m * width_m
        if width_m < 0.05 or rect_area_m2 <= 1e-6:
            continue
        rectangularity = float(np.clip(mask_area_m2 / rect_area_m2, 0.0, 1.0))
        if rectangularity < float(p_cfg.get("min_segmentation_rectangularity", 0.45)):
            continue

        corners_base_arr = table_plane.table_2d_to_base(box_2d, height_m=0.0)
        corners_ordered = _order_rect_corners(box_2d, corners_base_arr)
        center_base = table_plane.table_2d_to_base(np.asarray(rect[0], dtype=np.float64), height_m=0.0)
        # Edge directions of fitted rectangle
        e0 = box_2d[1] - box_2d[0]
        e1 = box_2d[2] - box_2d[1]
        if float(np.linalg.norm(e0)) >= float(np.linalg.norm(e1)):
            long_2d, short_2d = e0, e1
        else:
            long_2d, short_2d = e1, e0
        u_hat, v_hat = table_plane.tangent_basis()
        long_axis = geom.unit_vec3(long_2d[0] * u_hat + long_2d[1] * v_hat)
        short_axis = geom.unit_vec3(short_2d[0] * u_hat + short_2d[1] * v_hat)

        # Sample interior pixels for online cloth appearance model (erode away edge bleeding).
        eroded_comp = cv2.erode(comp_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        sample_mask = eroded_comp if int(np.count_nonzero(eroded_comp)) >= 25 else (comp_u8 > 0)
        appearance = _appearance_from_rgb_pixels(
            rgb_s[sample_mask], lab_s[sample_mask], params, source=f"table_segment:{camera.name}"
        )

        fp = TowelFootprint(
            corners_base=corners_ordered,
            center_base=center_base,
            long_axis_base=long_axis,
            short_axis_base=short_axis,
            length_m=length_m,
            width_m=width_m,
            area_m2=rect_area_m2,
            mask_area_m2=mask_area_m2,
            rectangularity=rectangularity,
            aspect_ratio=float(length_m / max(width_m, 1e-6)),
            appearance=appearance,
            mask_area_px=int(round(area_px_s / (scale * scale))),
            depth_used=depth_used,
            camera=camera.name,
        )
        score = mask_area_m2 * (0.5 + 0.5 * rectangularity)
        if best_candidate is None or score > best_candidate[0]:
            best_candidate = (score, fp)

    return None if best_candidate is None else best_candidate[1]


def lock_cloth_appearance_from_wrists(
    left_rgb: np.ndarray | None,
    right_rgb: np.ndarray | None,
    left_cam: CameraModel | None,
    right_cam: CameraModel | None,
    left_palm_se3: np.ndarray | None,
    right_palm_se3: np.ndarray | None,
    left_opening: float,
    right_opening: float,
    profile: Any,
    table_plane: TablePlane,
    params: Mapping[str, Any],
    *,
    left_depth: np.ndarray | None = None,
    right_depth: np.ndarray | None = None,
) -> ClothAppearance | None:
    """Learn live cloth appearance ahead of the closed OpenArm pads (for Fold-2-only mode)."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    margin_px = float(p_cfg.get("self_mask_margin_px", 3.0))
    rgb_samples: list[np.ndarray] = []
    lab_samples: list[np.ndarray] = []

    for rgb, cam, palm_se3, opening, depth in (
        (left_rgb, left_cam, left_palm_se3, left_opening, left_depth),
        (right_rgb, right_cam, right_palm_se3, right_opening, right_depth),
    ):
        if rgb is None or cam is None or palm_se3 is None:
            continue
        h_img, w_img = rgb.shape[:2]
        sm = np.zeros((h_img, w_img), dtype=np.uint8)
        polys = geom.project_self_mask_polygons(
            profile,
            opening,
            palm_se3_in_base=palm_se3,
            camera_to_base_se3=cam.camera_to_base,
            k_mat=cam.k_mat,
            distortion=cam.distortion,
            distortion_model=cam.distortion_model,
            image_hw=(h_img, w_img),
            margin_px=margin_px,
        )
        for item in polys:
            poly = np.round(item["polygon_px"]).astype(np.int32)
            cv2.fillConvexPoly(sm, poly, 255)

        # Project a 3D patch right ahead of the nip (+30..+120 mm along palm +Z) on the table plane.
        nip_base = palm_se3[:3, 3] + palm_se3[:3, :3] @ profile.nip_in_palm_m
        fwd = palm_se3[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fwd = fwd - float(fwd @ table_plane.normal) * table_plane.normal
        if float(np.linalg.norm(fwd)) < 1e-4:
            fwd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        fwd = geom.unit_vec3(fwd)
        lat = geom.unit_vec3(np.cross(table_plane.normal, fwd))
        nip_proj = table_plane.project_onto_plane(nip_base)
        probe_3d = np.array(
            [
                nip_proj + d_fwd * fwd + d_lat * lat
                for d_fwd in (0.025, 0.06, 0.10)
                for d_lat in (-0.04, 0.0, 0.04)
            ],
            dtype=np.float64,
        )
        uv, valid = cam.project_base_points(probe_3d)
        pts = uv[valid]
        patch_mask = np.zeros((h_img, w_img), dtype=np.uint8)
        if len(pts) >= 3:
            hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
            cv2.fillConvexPoly(patch_mask, np.round(hull).astype(np.int32), 255)
        else:
            patch_mask[h_img // 4 : (3 * h_img) // 4, w_img // 4 : (3 * w_img) // 4] = 255
        cand = (patch_mask > 0) & (sm == 0)
        if depth is not None and depth.shape == (h_img, w_img):
            z_m = depth.astype(np.float64) * cam.depth_scale_m
            valid_d = cand & (z_m >= 0.08) & (z_m <= 1.50)
            if int(np.count_nonzero(valid_d)) >= 40:
                vs, us = np.nonzero(valid_d)
                rays = cam.undistort_pixels(np.column_stack([us, vs]).astype(np.float64))
                pts_base = (rays * z_m[vs, us][:, None]) @ cam.camera_to_base[:3, :3].T + cam.camera_to_base[:3, 3]
                heights = table_plane.height_above(pts_base)
                near_cloth = (heights >= -0.005) & (heights <= float(p_cfg.get("cloth_max_height_m", 0.055)))
                if int(np.count_nonzero(near_cloth)) >= 30:
                    filt = np.zeros_like(cand)
                    filt[vs[near_cloth], us[near_cloth]] = True
                    cand = filt
        if int(np.count_nonzero(cand)) >= 25:
            lab_img = _rgb_to_lab_float(rgb)
            rgb_samples.append(rgb[cand])
            lab_samples.append(lab_img[cand])

    if not rgb_samples:
        return None
    return _appearance_from_rgb_pixels(
        np.vstack(rgb_samples), np.vstack(lab_samples), params, source="wrist_online_lock"
    )


def huber_line_x_of_y(
    pts_xy: np.ndarray,
    delta: float = 0.002,
    iters: int = 8,
) -> tuple[np.ndarray, float, float]:
    """Robust Huber-IRLS fit of straight far hem ``x = x0 + slope * y``."""
    y = pts_xy[:, 1].astype(np.float64, copy=False)
    x = pts_xy[:, 0].astype(np.float64, copy=False)
    n = len(x)
    if n < 2:
        raise ValueError("Need at least 2 points for line fit")
    w = np.ones(n, dtype=np.float64)
    coef = np.array([float(np.median(x)), 0.0], dtype=np.float64)
    for _ in range(iters):
        sw = float(np.sum(w))
        if sw <= 1e-12:
            break
        sy = float(np.sum(w * y))
        sx = float(np.sum(w * x))
        syy = float(np.sum(w * y * y))
        syx = float(np.sum(w * y * x))
        det = sw * syy - sy * sy
        if det <= 1e-12:
            coef = np.array([sx / sw, 0.0], dtype=np.float64)
            break
        coef[0] = (syy * sx - sy * syx) / det
        coef[1] = (sw * syx - sy * sx) / det
        res = np.abs(x - (coef[0] + coef[1] * y))
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-9))
    res = np.abs(x - (coef[0] + coef[1] * y))
    mad = float(np.median(res))
    inlier_frac = float(np.mean(res <= max(delta * 2.0, 0.003)))
    return coef, mad, inlier_frac


class WristHemDetector:
    """Orientation-invariant rigid-wrist far-hem and side-edge detector for Evo v3.

    Preserves all ``neon-v4-apex`` perception invariants:
    - Dynamic aperture-aware OpenArm self-masking.
    - Coupled dual-wrist Huber-IRLS far-hem line fit with graceful single-wrist
      ``x0`` fallback preserving differential yaw (``ref_slope``).
    - Strict dual-wrist full-span straight side-edge gating for ``y_mid`` (zero
      single-wrist ``y_mid`` fallback).
    - Generalized to arbitrary image resolution, real distortion models, tilted
      tabletop planes, and arbitrary wrist-camera mounting rotations.
    """

    def __init__(
        self,
        profile: Any,
        appearance: ClothAppearance,
        table_plane: TablePlane,
        params: Mapping[str, Any],
    ) -> None:
        self.profile = profile
        self.appearance = appearance
        self.table_plane = table_plane
        w_cfg = params.get("wrist_hem", {})
        self.huber_delta = float(w_cfg.get("huber_delta_m", 0.002))
        self.mad_sigma = float(max(w_cfg.get("mad_sigma_m", 0.002), 1e-4))
        self.margin_px = float(w_cfg.get("self_mask_margin_px", 2.0))
        self.min_area_px = int(w_cfg.get("fg_min_area_px", 400))
        self.min_far_pts = int(w_cfg.get("min_far_pts", 6))
        self.min_side_pts = int(max(4, w_cfg.get("min_side_pts", 10)))
        self.min_side_x_span_m = float(max(0.0, w_cfg.get("min_side_x_span_m", 0.045)))
        self.max_side_mad_m = float(max(w_cfg.get("max_side_mad_m", 0.0015), 1e-4))
        self.side_inlier_frac_min = float(np.clip(w_cfg.get("side_inlier_frac_min", 0.85), 0.0, 1.0))
        self.hem_width_tol_m = float(max(w_cfg.get("hem_width_tol_m", 0.015), 1e-3))
        self.dual_min_y_span_m = float(w_cfg.get("dual_min_y_span_m", 0.12))
        self.lab_gate_z = float(w_cfg.get("cloth_lab_gate_z", 3.2))

    def _segment_cloth(
        self,
        rgb: np.ndarray,
        self_mask: np.ndarray,
        tight: bool = False,
    ) -> np.ndarray:
        """Segment cloth pixels using fused normalized-RGB chromaticity + CIE Lab gate."""
        f = rgb.astype(np.float32)
        s = f[:, :, 0] + f[:, :, 1] + f[:, :, 2]
        mu = self.appearance.chroma_mean_normrgb.astype(np.float32)
        r = self.appearance.chroma_radius * (0.6 if tight else 1.0)
        r2 = np.float32(r * r)
        dr = f[:, :, 0] - mu[0] * s
        dg = f[:, :, 1] - mu[1] * s
        db = f[:, :, 2] - mu[2] * s
        chroma_ok = (s >= self.appearance.min_intensity_sum) & ((dr * dr + dg * dg + db * db) <= (r2 * s * s))

        lab = _rgb_to_lab_float(rgb)
        lab_mu = self.appearance.lab_mean.astype(np.float32)
        lab_sig = self.appearance.lab_std.astype(np.float32)
        z = (lab - lab_mu[None, None, :]) / lab_sig[None, None, :]
        d_lab = np.sqrt(z[..., 0] ** 2 + z[..., 1] ** 2 + z[..., 2] ** 2)
        gate = self.lab_gate_z * (0.75 if tight else 1.0)
        return ((self_mask == 0) & chroma_ok & (d_lab <= gate)).astype(np.uint8)

    def _build_self_masks(
        self,
        camera: CameraModel,
        palm_se3: np.ndarray,
        opening_fraction: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        geom = _load_geometry()
        sm_all = np.zeros((camera.height, camera.width), dtype=np.uint8)
        sm_pad = np.zeros((camera.height, camera.width), dtype=np.uint8)
        polys = geom.project_self_mask_polygons(
            self.profile,
            opening_fraction,
            palm_se3_in_base=palm_se3,
            camera_to_base_se3=camera.camera_to_base,
            k_mat=camera.k_mat,
            distortion=camera.distortion,
            distortion_model=camera.distortion_model,
            image_hw=(camera.height, camera.width),
            margin_px=self.margin_px,
        )
        for item in polys:
            pts = np.round(item["polygon_px"]).astype(np.int32)
            cv2.fillConvexPoly(sm_all, pts, 255)
            if item["part_type"] == "pad":
                cv2.fillConvexPoly(sm_pad, pts, 255)
        return sm_all, sm_pad

    def _extract_edges_2d(
        self,
        rgb: np.ndarray,
        side: str,
        camera: CameraModel,
        self_mask: np.ndarray,
        *,
        tight: bool = False,
    ) -> dict[str, Any]:
        """Extract unclipped far-hem and outer side-edge points in tabletop 2D coordinates."""
        h_img, w_img = rgb.shape[:2]
        stride = max(1, int(round(w_img / 320.0)))
        rgb_s = rgb[::stride, ::stride]
        sm_s = self_mask[::stride, ::stride]
        cm_s = self._segment_cloth(rgb_s, sm_s, tight=tight)
        area_full = int(cm_s.sum()) * stride * stride
        if area_full < self.min_area_px:
            return {"far_pts": None, "side_pts": None, "area_full": area_full}

        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(cm_s, connectivity=8)
        if n_lab <= 1:
            return {"far_pts": None, "side_pts": None, "area_full": 0}
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        comp_area = int(stats[best, cv2.CC_STAT_AREA]) * stride * stride
        if comp_area < self.min_area_px:
            return {"far_pts": None, "side_pts": None, "area_full": comp_area}

        comp_u8 = ((labels == best).astype(np.uint8)) * 255
        contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return {"far_pts": None, "side_pts": None, "area_full": comp_area}
        contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(contour) < 12:
            return {"far_pts": None, "side_pts": None, "area_full": comp_area}

        # Reject contour pixels touching image borders or touching the dilated self-mask.
        sm_dil = cv2.dilate(sm_s, np.ones((5, 5), dtype=np.uint8))
        sh, sw = comp_u8.shape
        cx, cy = contour[:, 0], contour[:, 1]
        unclipped = (cx > 2) & (cx < sw - 3) & (cy > 2) & (cy < sh - 3) & (sm_dil[cy, cx] == 0)
        if int(np.count_nonzero(unclipped)) < self.min_far_pts:
            return {"far_pts": None, "side_pts": None, "area_full": comp_area}

        uv_full = contour[unclipped].astype(np.float64) * float(stride)
        pts_base, valid = camera.intersect_pixels_with_plane(
            uv_full, self.table_plane.origin, self.table_plane.normal
        )
        pts_base = pts_base[valid]
        if len(pts_base) < self.min_far_pts:
            return {"far_pts": None, "side_pts": None, "area_full": comp_area}
        pts_2d = self.table_plane.base_to_table_2d(pts_base)

        # Bin along Y (lateral) to extract the farthest X boundary = far hem (camera-rotation invariant!).
        y_min, y_max = float(pts_2d[:, 1].min()), float(pts_2d[:, 1].max())
        y_span = y_max - y_min
        far_pts: np.ndarray | None = None
        if y_span >= 0.015:
            n_bins = int(np.clip(round(y_span / 0.004), 8, 48))
            edges = np.linspace(y_min + 0.12 * y_span, y_max - 0.12 * y_span, n_bins + 1)
            far_list = []
            for i in range(n_bins):
                in_bin = (pts_2d[:, 1] >= edges[i]) & (pts_2d[:, 1] < edges[i + 1])
                if np.any(in_bin):
                    sub = pts_2d[in_bin]
                    far_list.append(sub[int(np.argmax(sub[:, 0]))])
            if len(far_list) >= self.min_far_pts:
                far_pts = np.asarray(far_list, dtype=np.float64)

        # Bin along X (forward) in clean interior [20%..85%] to extract outer side edge.
        x_min, x_max = float(pts_2d[:, 0].min()), float(pts_2d[:, 0].max())
        x_span = x_max - x_min
        side_pts: np.ndarray | None = None
        if x_span >= 0.025:
            n_xbins = int(np.clip(round(x_span / 0.004), 8, 48))
            x_edges = np.linspace(x_min + 0.18 * x_span, x_max - 0.12 * x_span, n_xbins + 1)
            side_list = []
            for i in range(n_xbins):
                in_bin = (pts_2d[:, 0] >= x_edges[i]) & (pts_2d[:, 0] < x_edges[i + 1])
                if np.any(in_bin):
                    sub = pts_2d[in_bin]
                    idx_ext = int(np.argmax(sub[:, 1])) if side == "left" else int(np.argmin(sub[:, 1]))
                    side_list.append(sub[idx_ext])
            if len(side_list) >= 5:
                side_pts = np.asarray(side_list, dtype=np.float64)

        return {"far_pts": far_pts, "side_pts": side_pts, "area_full": comp_area}

    def _validate_side_edge(
        self,
        s_pts: np.ndarray | None,
        ref_slope: float,
    ) -> tuple[float | None, dict[str, Any]]:
        if s_pts is None or len(s_pts) == 0:
            return None, {"ok": False, "n": 0, "x_span_m": 0.0, "mad_m": None, "inlier_frac": 0.0}
        n = int(len(s_pts))
        sl = float(ref_slope)
        inv_norm = 1.0 / math.hypot(1.0, sl)
        x_along = (s_pts[:, 0] - sl * s_pts[:, 1]) * inv_norm
        y_orth = (s_pts[:, 1] + sl * s_pts[:, 0]) * inv_norm
        x_span = float(x_along.max() - x_along.min())
        y_orth_med = float(np.median(y_orth))
        res = np.abs(y_orth - y_orth_med)
        mad = float(np.median(res))
        inlier_tol = max(3.0 * self.max_side_mad_m, 1e-4)
        inlier_frac = float(np.mean(res <= inlier_tol))
        ok = (
            n >= self.min_side_pts
            and x_span >= self.min_side_x_span_m
            and mad <= self.max_side_mad_m
            and inlier_frac >= self.side_inlier_frac_min
        )
        y_outer = float(np.median(s_pts[:, 1])) if ok else None
        return y_outer, {
            "ok": bool(ok),
            "n": n,
            "x_span_m": x_span,
            "mad_m": mad,
            "inlier_frac": inlier_frac,
        }

    def detect_bimanual_hem(
        self,
        *,
        left_rgb: np.ndarray | None,
        right_rgb: np.ndarray | None,
        left_cam: CameraModel | None,
        right_cam: CameraModel | None,
        left_palm_se3: np.ndarray | None,
        right_palm_se3: np.ndarray | None,
        left_opening: float,
        right_opening: float,
        ref_slope: float,
        ref_width: float | None,
        allow_close_approach_fallback: bool = True,
    ) -> dict[str, Any]:
        """Run coupled bimanual Huber-IRLS far-hem fit + strict dual-wrist side-edge gating."""
        per_side: dict[str, dict[str, Any]] = {}
        for side, rgb, cam, palm_se3, op in (
            ("left", left_rgb, left_cam, left_palm_se3, left_opening),
            ("right", right_rgb, right_cam, right_palm_se3, right_opening),
        ):
            if rgb is None or cam is None or palm_se3 is None:
                per_side[side] = {"far_pts": None, "side_pts": None, "area_full": 0, "mask_mode": "none"}
                continue
            sm_all, sm_pad = self._build_self_masks(cam, palm_se3, op)
            out = self._extract_edges_2d(rgb, side, cam, sm_all, tight=False)
            if out["far_pts"] is not None:
                out["mask_mode"] = "full_self_mask"
                per_side[side] = out
                continue
            if allow_close_approach_fallback:
                out2 = self._extract_edges_2d(rgb, side, cam, sm_pad, tight=True)
                if out2["far_pts"] is not None:
                    out2["mask_mode"] = "pad_mask_tight_chroma"
                    per_side[side] = out2
                    continue
                if out2["area_full"] > out["area_full"]:
                    out2["mask_mode"] = "pad_mask_area_only"
                    per_side[side] = out2
                    continue
            out["mask_mode"] = "full_self_mask"
            per_side[side] = out

        pts_l = per_side["left"]["far_pts"]
        pts_r = per_side["right"]["far_pts"]
        s_pts_l = per_side["left"]["side_pts"]
        s_pts_r = per_side["right"]["side_pts"]
        area_l = int(per_side["left"]["area_full"])
        area_r = int(per_side["right"]["area_full"])
        mode_l = str(per_side["left"]["mask_mode"])
        mode_r = str(per_side["right"]["mask_mode"])

        has_l = pts_l is not None and len(pts_l) >= 4
        has_r = pts_r is not None and len(pts_r) >= 4
        cloth_present = (area_l >= self.min_area_px) or (area_r >= self.min_area_px)
        flat_hem_view = (mode_l == "full_self_mask") and (mode_r == "full_self_mask")

        dual_fit = None
        side_slope = float(ref_slope)
        if has_l and has_r:
            pts = np.vstack([pts_l, pts_r])
            y_span = float(pts[:, 1].max() - pts[:, 1].min())
            if y_span >= self.dual_min_y_span_m:
                coef, mad, inlier_frac = huber_line_x_of_y(pts, delta=self.huber_delta)
                n_min = min(len(pts_l), len(pts_r))
                cnt_factor = min(1.0, n_min / 12.0)
                mad_factor = math.exp(-0.5 * (mad / self.mad_sigma) ** 2)
                conf = float(np.clip(cnt_factor * mad_factor * inlier_frac, 0.0, 1.0))
                dual_fit = (coef, mad, inlier_frac, conf)
                if conf >= 0.2:
                    side_slope = float(coef[1])

        y_outer_l, side_info_l = self._validate_side_edge(s_pts_l, side_slope)
        y_outer_r, side_info_r = self._validate_side_edge(s_pts_r, side_slope)

        y_mid_meas: float | None = None
        width_meas: float | None = None
        if flat_hem_view and y_outer_l is not None and y_outer_r is not None:
            w_cand = float(y_outer_l - y_outer_r)
            if ref_width is None or float(ref_width) <= 0.0:
                width_ok = w_cand > 0.12
            else:
                width_ok = (w_cand > 0.12) and (abs(w_cand - float(ref_width)) <= self.hem_width_tol_m)
            if width_ok:
                width_meas = w_cand
                y_mid_meas = 0.5 * (y_outer_l + y_outer_r)

        side_meta = {
            "flat_hem_view": bool(flat_hem_view),
            "mask_mode_L": mode_l,
            "mask_mode_R": mode_r,
            "side_ok_L": bool(side_info_l["ok"]),
            "side_ok_R": bool(side_info_r["ok"]),
            "side_n_L": int(side_info_l["n"]),
            "side_n_R": int(side_info_r["n"]),
            "side_span_L_m": float(side_info_l["x_span_m"]),
            "side_span_R_m": float(side_info_r["x_span_m"]),
            "side_mad_L_m": side_info_l["mad_m"],
            "side_mad_R_m": side_info_r["mad_m"],
            "y_outer_L": y_outer_l,
            "y_outer_R": y_outer_r,
            "y_mid": y_mid_meas,
            "width": width_meas,
            "area_L": area_l,
            "area_R": area_r,
        }

        if dual_fit is not None:
            coef, mad, inlier_frac, conf = dual_fit
            return {
                "mode": "dual_wrist",
                "valid": conf >= 0.2,
                "cloth_present": cloth_present,
                "x0_hem": float(coef[0]),
                "slope_hem": float(coef[1]),
                "yaw_hem": float(math.atan(coef[1])),
                "mad_m": mad,
                "inlier_frac": inlier_frac,
                "confidence": conf,
                "n_L": len(pts_l),
                "n_R": len(pts_r),
                **side_meta,
            }

        if has_l or has_r:
            pts_single = pts_l if has_l else pts_r
            mode = "single_left" if has_l else "single_right"
            x0_vals = pts_single[:, 0] - float(ref_slope) * pts_single[:, 1]
            x0_med = float(np.median(x0_vals))
            mad = float(np.median(np.abs(x0_vals - x0_med)))
            inlier_frac = float(np.mean(np.abs(x0_vals - x0_med) <= max(self.huber_delta * 2.0, 0.003)))
            cnt_factor = min(1.0, len(pts_single) / 12.0)
            mad_factor = math.exp(-0.5 * (mad / self.mad_sigma) ** 2)
            conf = float(np.clip(0.55 * cnt_factor * mad_factor * inlier_frac, 0.0, 0.65))
            return {
                "mode": mode,
                "valid": conf >= 0.15,
                "cloth_present": cloth_present,
                "x0_hem": x0_med,
                "slope_hem": float(ref_slope),
                "yaw_hem": float(math.atan(ref_slope)),
                "mad_m": mad,
                "inlier_frac": inlier_frac,
                "confidence": conf,
                "n_L": len(pts_l) if has_l else 0,
                "n_R": len(pts_r) if has_r else 0,
                **side_meta,
            }

        return {
            "mode": "none",
            "valid": False,
            "cloth_present": cloth_present,
            "x0_hem": None,
            "slope_hem": float(ref_slope),
            "yaw_hem": float(math.atan(ref_slope)),
            "mad_m": None,
            "inlier_frac": 0.0,
            "confidence": 0.0,
            "n_L": 0,
            "n_R": 0,
            **side_meta,
        }


class CausalFeatureState:
    """Confidence-weighted causal far-hem tracker with outlier & contradiction protection.

    Direct port of ``neon-v4-apex``:
    - Confidence-weighted EMA on nominal in-gate updates.
    - Rejects isolated single-frame outlier jumps.
    - Re-anchors on genuine persistent shifts confirmed over 2 consecutive
      consistent high-confidence observations.
    - Preserves differential yaw under single-wrist occlusion.
    - Updates ``y_mid_est`` strictly on dual-wrist full-span straight side edges.
    """

    def __init__(
        self,
        default_width_m: float,
        *,
        innov_gate_x_m: float = 0.015,
        innov_gate_yaw_rad: float = math.radians(3.0),
        hem_width_tol_m: float = 0.015,
        y_mid_min_conf: float = 0.5,
    ) -> None:
        self.default_width_m = float(default_width_m)
        self.innov_gate_x_m = float(innov_gate_x_m)
        self.innov_gate_yaw_rad = float(innov_gate_yaw_rad)
        self.hem_width_tol_m = float(max(hem_width_tol_m, 1e-3))
        self.y_mid_min_conf = float(np.clip(y_mid_min_conf, 0.0, 1.0))
        self.reset()

    def reset(self) -> None:
        self.initialized = False
        self.dual_seen = False
        self.ever_seen_cloth = False
        self.x0_est: float | None = None
        self.slope_est: float = 0.0
        self.y_mid_est: float | None = None
        self.width_est: float = self.default_width_m
        self.confidence: float = 0.0
        self.last_meas_confidence: float = 0.0
        self.obs_age: int = 0
        self.y_mid_obs_age: int = 0
        self.source_mode: str = "uninitialized"
        self.y_mid_source_mode: str = "uninitialized"
        self.update_count: int = 0
        self.y_mid_update_count: int = 0
        self.rejected_outliers: int = 0
        self.contradiction_resets: int = 0
        self._pending_x0: float | None = None
        self._pending_slope: float | None = None
        self._pending_count: int = 0

    def seed_yaw(self, yaw_rad: float) -> None:
        if not self.dual_seen:
            self.slope_est = math.tan(float(yaw_rad))

    def _is_y_mid_eligible(self, meas: Mapping[str, Any], is_dual: bool, conf_m: float) -> bool:
        if not is_dual or conf_m < self.y_mid_min_conf or meas.get("y_mid") is None:
            return False
        if not bool(meas.get("flat_hem_view", True)):
            return False
        if not (bool(meas.get("side_ok_L", True)) and bool(meas.get("side_ok_R", True))):
            return False
        wm = meas.get("width")
        if wm is not None and abs(float(wm) - self.default_width_m) > self.hem_width_tol_m:
            return False
        return True

    def _hold_y_mid(self) -> None:
        self.y_mid_obs_age += 1
        self.y_mid_source_mode = "held" if self.y_mid_est is not None else "uninitialized"

    def update(self, meas: Mapping[str, Any]) -> None:
        if meas.get("cloth_present", False):
            self.ever_seen_cloth = True
        self.last_meas_confidence = float(meas.get("confidence", 0.0))

        if not meas.get("valid", False) or meas.get("x0_hem") is None:
            self.obs_age += 1
            self.source_mode = "historical_hold" if self.initialized else "uninitialized"
            self._hold_y_mid()
            self._pending_count = 0
            return

        x0_m = float(meas["x0_hem"])
        slope_m = float(meas["slope_hem"])
        conf_m = float(meas["confidence"])
        mode_m = str(meas["mode"])
        is_dual = mode_m == "dual_wrist"
        y_mid_ok = self._is_y_mid_eligible(meas, is_dual, conf_m)

        if not self.initialized:
            self.x0_est = x0_m
            if is_dual:
                self.slope_est = slope_m
                self.dual_seen = True
            if y_mid_ok:
                self.y_mid_est = float(meas["y_mid"])
                if meas.get("width") is not None:
                    self.width_est = float(meas["width"])
                self.y_mid_obs_age = 0
                self.y_mid_update_count = 1
                self.y_mid_source_mode = "dual_full_span"
            else:
                self._hold_y_mid()
            self.confidence = conf_m
            self.obs_age = 0
            self.initialized = True
            self.source_mode = mode_m
            self.update_count = 1
            self._pending_count = 0
            return

        assert self.x0_est is not None
        dx = abs(x0_m - self.x0_est)
        dyaw = abs(math.atan(slope_m) - math.atan(self.slope_est)) if is_dual else 0.0

        if dx <= self.innov_gate_x_m and dyaw <= self.innov_gate_yaw_rad:
            beta = float(np.clip(0.35 * conf_m, 0.05, 0.45))
            self.x0_est = float(self.x0_est + beta * (x0_m - self.x0_est))
            if is_dual:
                if not self.dual_seen:
                    self.slope_est = slope_m
                    self.dual_seen = True
                else:
                    self.slope_est = float(self.slope_est + beta * (slope_m - self.slope_est))
            if y_mid_ok:
                ym = float(meas["y_mid"])
                if self.y_mid_est is None or abs(ym - self.y_mid_est) <= self.innov_gate_x_m:
                    self.y_mid_est = ym if self.y_mid_est is None else float(self.y_mid_est + beta * (ym - self.y_mid_est))
                    self.y_mid_obs_age = 0
                    self.y_mid_update_count += 1
                    self.y_mid_source_mode = "dual_full_span"
                    if meas.get("width") is not None:
                        wm = float(meas["width"])
                        if abs(wm - self.width_est) <= self.hem_width_tol_m:
                            self.width_est = float(self.width_est + beta * (wm - self.width_est))
                else:
                    self._hold_y_mid()
            else:
                self._hold_y_mid()
            self.confidence = float(max(conf_m, 0.85 * self.confidence))
            self.obs_age = 0
            self.source_mode = mode_m
            self.update_count += 1
            self._pending_count = 0
            self._pending_x0 = None
            self._pending_slope = None
            return

        if conf_m >= 0.45:
            if (
                self._pending_x0 is not None
                and abs(x0_m - self._pending_x0) <= 0.5 * self.innov_gate_x_m
                and (
                    not is_dual
                    or self._pending_slope is None
                    or abs(math.atan(slope_m) - math.atan(self._pending_slope)) <= 0.5 * self.innov_gate_yaw_rad
                )
            ):
                self._pending_count += 1
            else:
                self._pending_x0 = x0_m
                self._pending_slope = slope_m if is_dual else self.slope_est
                self._pending_count = 1

            if self._pending_count >= 2:
                self.x0_est = x0_m
                if is_dual:
                    self.slope_est = slope_m
                    self.dual_seen = True
                if y_mid_ok:
                    self.y_mid_est = float(meas["y_mid"])
                    if meas.get("width") is not None:
                        self.width_est = float(meas["width"])
                    self.y_mid_obs_age = 0
                    self.y_mid_update_count += 1
                    self.y_mid_source_mode = "dual_full_span_reanchored"
                else:
                    self._hold_y_mid()
                self.confidence = conf_m
                self.obs_age = 0
                self.source_mode = f"{mode_m}_reanchored"
                self.update_count += 1
                self.contradiction_resets += 1
                self._pending_count = 0
                self._pending_x0 = None
                self._pending_slope = None
                return

        self.rejected_outliers += 1
        self.obs_age += 1
        self.source_mode = "outlier_rejected_hold"
        self._hold_y_mid()

    def to_dict(self) -> dict[str, Any]:
        return {
            "initialized": self.initialized,
            "dual_seen": self.dual_seen,
            "ever_seen_cloth": self.ever_seen_cloth,
            "x0_est": None if self.x0_est is None else round(self.x0_est, 6),
            "yaw_est_deg": round(math.degrees(math.atan(self.slope_est)), 4),
            "y_mid_est": None if self.y_mid_est is None else round(self.y_mid_est, 6),
            "width_est": round(self.width_est, 6),
            "confidence": round(self.confidence, 4),
            "last_meas_confidence": round(self.last_meas_confidence, 4),
            "obs_age": self.obs_age,
            "y_mid_obs_age": self.y_mid_obs_age,
            "source_mode": self.source_mode,
            "y_mid_source_mode": self.y_mid_source_mode,
            "update_count": self.update_count,
            "y_mid_update_count": self.y_mid_update_count,
            "rejected_outliers": self.rejected_outliers,
            "contradiction_resets": self.contradiction_resets,
        }


def verify_proof_lift(
    *,
    before_rgb: np.ndarray,
    after_rgb: np.ndarray,
    before_depth: np.ndarray | None,
    after_depth: np.ndarray | None,
    camera: CameraModel,
    table_plane: TablePlane,
    grasp_points_base: Sequence[np.ndarray],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify both grasped towel corners rose off the table after proof lift."""
    v_cfg = params.get("verification", {})
    min_lift_m = float(v_cfg.get("min_proof_lift_m", 0.018))
    min_rgb_diff = float(v_cfg.get("min_proof_lift_rgb_diff", 14.0))
    patch_r = int(v_cfg.get("proof_lift_patch_radius_px", 18))
    h_img, w_img = after_rgb.shape[:2]

    per_point: list[dict[str, Any]] = []
    all_ok = True
    for idx, pt in enumerate(grasp_points_base):
        uv, valid = camera.project_base_points(np.asarray(pt, dtype=np.float64).reshape(1, 3))
        if not bool(valid[0]):
            per_point.append({"index": idx, "ok": False, "reason": "grasp_point_out_of_fov"})
            all_ok = False
            continue
        u0, v0 = int(round(float(uv[0, 0]))), int(round(float(uv[0, 1])))
        u_lo, u_hi = max(0, u0 - patch_r), min(w_img, u0 + patch_r + 1)
        v_lo, v_hi = max(0, v0 - patch_r), min(h_img, v0 + patch_r + 1)

        # RGB change check (catches empty-jaw air lifts on RGB-only stations too).
        diff_patch = np.abs(
            after_rgb[v_lo:v_hi, u_lo:u_hi].astype(np.float32)
            - before_rgb[v_lo:v_hi, u_lo:u_hi].astype(np.float32)
        ).mean(axis=2)
        rgb_p90 = float(np.percentile(diff_patch, 90)) if diff_patch.size else 0.0

        lift_m: float | None = None
        if before_depth is not None and after_depth is not None:
            patch_a = after_depth[v_lo:v_hi, u_lo:u_hi].astype(np.float64) * camera.depth_scale_m
            patch_b = before_depth[v_lo:v_hi, u_lo:u_hi].astype(np.float64) * camera.depth_scale_m
            valid_a = (patch_a >= 0.10) & (patch_a <= 2.20)
            valid_b = (patch_b >= 0.10) & (patch_b <= 2.20)
            if int(np.count_nonzero(valid_a)) >= 12 and int(np.count_nonzero(valid_b)) >= 12:
                va, ua = np.nonzero(valid_a)
                vb, ub = np.nonzero(valid_b)
                ra = camera.undistort_pixels(np.column_stack([ua + u_lo, va + v_lo]).astype(np.float64))
                rb = camera.undistort_pixels(np.column_stack([ub + u_lo, vb + v_lo]).astype(np.float64))
                pa_base = (ra * patch_a[va, ua][:, None]) @ camera.camera_to_base[:3, :3].T + camera.camera_to_base[:3, 3]
                pb_base = (rb * patch_b[vb, ub][:, None]) @ camera.camera_to_base[:3, :3].T + camera.camera_to_base[:3, 3]
                ha = float(np.percentile(table_plane.height_above(pa_base), 90))
                hb = float(np.percentile(table_plane.height_above(pb_base), 50))
                lift_m = ha - hb

        if lift_m is not None:
            ok_pt = lift_m >= min_lift_m
        else:
            ok_pt = rgb_p90 >= min_rgb_diff
        per_point.append(
            {
                "index": idx,
                "ok": bool(ok_pt),
                "lift_m": None if lift_m is None else round(lift_m, 4),
                "rgb_diff_p90": round(rgb_p90, 2),
            }
        )
        all_ok &= ok_pt

    return {"ok": bool(all_ok), "points": per_point}


def verify_settled_fold(
    fp1: TowelFootprint | None,
    fp2: TowelFootprint | None,
    initial_area_m2: float | None,
    expected_area_ratio: float,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify two consecutive post-withdrawal observations show a neat, settled fold."""
    v_cfg = params.get("verification", {})
    max_drift_m = float(v_cfg.get("max_settled_drift_m", 0.012))
    area_tol = float(v_cfg.get("area_ratio_tolerance", 0.14))
    min_rect = float(v_cfg.get("min_fold_rectangularity", 0.65))
    max_aspect = float(v_cfg.get("max_fold_aspect_ratio", 3.2))

    if fp1 is None or fp2 is None:
        return {"ok": False, "reason": "towel_not_segmented_in_post_release_frames"}

    center_drift_m = float(np.linalg.norm(fp2.center_base - fp1.center_base))
    corner_drifts = [
        float(np.linalg.norm(fp2.corners_base[k] - fp1.corners_base[k]))
        for k in ("near_left", "near_right", "far_left", "far_right")
    ]
    max_corner_drift_m = max(corner_drifts)
    settled = center_drift_m <= max_drift_m and max_corner_drift_m <= max_drift_m * 1.5

    area_ratio: float | None = None
    area_ok = True
    if initial_area_m2 is not None and initial_area_m2 > 1e-4:
        area_ratio = float(fp2.area_m2 / initial_area_m2)
        area_ok = abs(area_ratio - float(expected_area_ratio)) <= area_tol

    rect_ok = fp2.rectangularity >= min_rect
    aspect_ok = fp2.aspect_ratio <= max_aspect
    ok = settled and area_ok and rect_ok and aspect_ok
    reasons = []
    if not settled:
        reasons.append(f"unsettled_drift_{max_corner_drift_m * 1000:.1f}mm")
    if not area_ok and area_ratio is not None:
        reasons.append(f"area_ratio_{area_ratio:.2f}_vs_{expected_area_ratio:.2f}")
    if not rect_ok:
        reasons.append(f"low_rectangularity_{fp2.rectangularity:.2f}")
    if not aspect_ok:
        reasons.append(f"high_aspect_{fp2.aspect_ratio:.2f}")

    return {
        "ok": bool(ok),
        "reason": "" if ok else "; ".join(reasons),
        "center_drift_m": round(center_drift_m, 5),
        "max_corner_drift_m": round(max_corner_drift_m, 5),
        "area_m2": round(fp2.area_m2, 5),
        "area_ratio": None if area_ratio is None else round(area_ratio, 4),
        "expected_area_ratio": round(float(expected_area_ratio), 4),
        "rectangularity": round(fp2.rectangularity, 4),
        "aspect_ratio": round(fp2.aspect_ratio, 4),
    }


def load_camera_frames_from_observation(
    obs: Mapping[str, Any],
    workspace: Path | None,
) -> dict[str, dict[str, Any]]:
    """Load RGB, optional 16-bit depth PNG, and calibrated ``CameraModel`` per available camera."""
    cameras = obs.get("cameras")
    if not isinstance(cameras, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for cam_name, meta in cameras.items():
        if not isinstance(meta, Mapping):
            continue
        rgb_rel = meta.get("path")
        if not isinstance(rgb_rel, str) or not rgb_rel:
            continue
        rgb_path = Path(rgb_rel)
        if not rgb_path.is_absolute() and workspace is not None:
            rgb_path = workspace / rgb_path
        if not rgb_path.is_file():
            continue
        rgb = _load_rgb_image(rgb_path)
        depth = None
        depth_rel = meta.get("depth_path")
        if isinstance(depth_rel, str) and depth_rel:
            depth_path = Path(depth_rel)
            if not depth_path.is_absolute() and workspace is not None:
                depth_path = workspace / depth_path
            if depth_path.is_file():
                depth = _load_depth_image(depth_path)
        cam_model = None
        if meta.get("camera_to_base") is not None and (
            meta.get("intrinsics") is not None or meta.get("k") is not None or "fx" in meta
        ):
            cam_model = CameraModel.from_meta(str(cam_name), meta)
        out[str(cam_name)] = {
            "rgb": rgb,
            "depth": depth,
            "camera": cam_model,
            "path": str(rgb_rel),
            "meta": dict(meta),
        }
    return out
