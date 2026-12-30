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
from dataclasses import dataclass, replace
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


def _import_multi_plane_fitter() -> Any:
    for mod_name in ("api.perception.plane", "sdk.perception.plane"):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "fit_dominant_plane_multi", None)
            if fn is not None:
                return fn
        except ImportError:
            continue
    return None


def _import_evidence_merger() -> Any:
    for mod_name in ("api.perception.change", "sdk.perception.change"):
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "merge_per_hand_evidence", None)
            if fn is not None:
                return fn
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
class TableFrame:
    """Registered tabletop in base_link, independent of the source of the plane."""

    origin: np.ndarray
    normal: np.ndarray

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


@dataclass(frozen=True)
class TablePlane(TableFrame):
    """Table frame with measured depth fit statistics."""

    mad_m: float
    inlier_fraction: float
    span_major_m: float
    span_minor_m: float
    broad_support: bool
    camera: str
    source: str = "rgbd_plane_fit"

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


def _filter_table_search_points(
    pts_base: np.ndarray,
    bounds: Mapping[str, Sequence[float]] | None,
) -> np.ndarray:
    """Filter 3D ``base_link`` points to the configured tabletop search box."""
    if not bounds or len(pts_base) == 0:
        return pts_base
    keep = np.ones(len(pts_base), dtype=bool)
    for idx, axis in enumerate(("x", "y", "z")):
        if axis in bounds:
            lo, hi = float(bounds[axis][0]), float(bounds[axis][1])
            keep &= (pts_base[:, idx] >= lo) & (pts_base[:, idx] <= hi)
    return pts_base[keep]


def _fit_plane_from_points(
    pts_base: np.ndarray,
    params: Mapping[str, Any],
    *,
    camera_name: str,
    source: str = "rgbd_plane_fit",
) -> TablePlane:
    """Fit and validate a tabletop plane from pre-filtered 3D ``base_link`` points."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    inlier_th = float(p_cfg.get("plane_inlier_threshold_m", 0.006))
    refine_th = float(p_cfg.get("plane_refine_threshold_m", 0.008))
    min_pts = int(p_cfg.get("plane_min_points", 200))
    if len(pts_base) < min_pts:
        raise ValueError(f"Insufficient 3D points inside tabletop search bounds ({len(pts_base)} < {min_pts})")
    if len(pts_base) > 30000:
        step = max(1, len(pts_base) // 30000)
        pts_base = pts_base[::step]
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
        camera=camera_name,
        source=source,
    )


def fit_tabletop_plane(
    depth: np.ndarray,
    camera: CameraModel,
    params: Mapping[str, Any],
    *,
    search_bounds_xyz: Mapping[str, Sequence[float]] | None = None,
) -> TablePlane:
    """Fit the dominant tabletop plane in ``base_link`` from registered RGB-D."""
    p_cfg = params.get("perception", {})
    stride = int(p_cfg.get("plane_depth_stride", 4))
    z_range = tuple(float(v) for v in p_cfg.get("depth_z_range_m", (0.15, 2.20)))
    pts_base, _ = camera.backproject_depth_to_base(depth, stride=stride, z_range_m=(z_range[0], z_range[1]))
    bounds = search_bounds_xyz or p_cfg.get("table_search_bounds", {})
    pts_base = _filter_table_search_points(pts_base, bounds)
    return _fit_plane_from_points(pts_base, params, camera_name=camera.name, source="rgbd_plane_fit")


def fit_tabletop_plane_multi(
    cameras_and_depths: Sequence[tuple[CameraModel, np.ndarray]],
    params: Mapping[str, Any],
    *,
    search_bounds_xyz: Mapping[str, Sequence[float]] | None = None,
) -> TablePlane:
    """Fit one shared tabletop plane in ``base_link`` by pooling multiple calibrated RGB-D cameras."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    stride = int(p_cfg.get("plane_depth_stride", 4))
    z_range = tuple(float(v) for v in p_cfg.get("depth_z_range_m", (0.15, 2.20)))
    bounds = search_bounds_xyz or p_cfg.get("table_search_bounds", {})
    cloud_map: dict[str, np.ndarray] = {}
    for camera, depth in cameras_and_depths:
        pts_base, _ = camera.backproject_depth_to_base(depth, stride=stride, z_range_m=(z_range[0], z_range[1]))
        pts_base = _filter_table_search_points(pts_base, bounds)
        if len(pts_base) > 0:
            cloud_map[camera.name] = pts_base
    if not cloud_map:
        raise ValueError("No 3D points inside tabletop search bounds across calibrated RGB-D cameras")

    inlier_th = float(p_cfg.get("plane_inlier_threshold_m", 0.006))
    refine_th = float(p_cfg.get("plane_refine_threshold_m", 0.008))
    min_pts = int(p_cfg.get("plane_min_points", 200))
    multi_fitter = _import_multi_plane_fitter()
    if multi_fitter is not None:
        raw = multi_fitter(
            cloud_map,
            inlier_threshold_m=inlier_th,
            refine_threshold_m=refine_th,
            min_points=min_pts,
            max_divergence_deg=2.5,
            orient_z_positive=True,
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
            camera="+".join(raw.get("cameras", list(cloud_map.keys()))),
            source=str(raw.get("source", "rgbd_plane_fit_multi")),
        )

    merged = np.vstack(list(cloud_map.values()))
    cam_label = "+".join(cloud_map.keys())
    src = "rgbd_plane_fit_multi" if len(cloud_map) > 1 else "rgbd_plane_fit"
    return _fit_plane_from_points(merged, params, camera_name=cam_label, source=src)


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
    contour_2d: np.ndarray | None = None
    edge_consensus: float = 0.0
    # Relative motion on a common projection plane only. Never use these as grasp targets.
    rgb_corners_base: dict[str, np.ndarray] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "corners_base": {k: [round(float(x), 5) for x in v] for k, v in self.corners_base.items()},
            "center_base": [round(float(x), 5) for x in self.center_base],
            "length_m": round(float(self.length_m), 4),
            "width_m": round(float(self.width_m), 4),
            "area_m2": round(float(self.area_m2), 5),
            "mask_area_m2": round(float(self.mask_area_m2), 5),
            "rectangularity": round(float(self.rectangularity), 4),
            "edge_consensus": round(self.edge_consensus, 4),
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
        cv2.fillConvexPoly(mask, np.round(hull).astype(np.int32), (255,))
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


def _resolve_table_xy_bounds(
    params: Mapping[str, Any],
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute XY tabletop perception bounds, allowing nip-reach margin beyond palm workspace."""
    p_cfg = params.get("perception", {})
    search = p_cfg.get("table_search_bounds", {"x": [0.25, 0.90], "y": [-0.55, 0.55]})
    x_bounds = (float(search["x"][0]), float(search["x"][1]))
    y_bounds = (float(search["y"][0]), float(search["y"][1]))
    if workspace_xy is not None:
        margin = max(0.0, float(p_cfg.get("workspace_margin_m", 0.14)))
        x_lo = max(x_bounds[0], workspace_xy[0][0] - margin)
        x_hi = min(x_bounds[1], workspace_xy[0][1] + margin)
        y_lo = max(y_bounds[0], workspace_xy[1][0] - margin)
        y_hi = min(y_bounds[1], workspace_xy[1][1] + margin)
        if x_lo < x_hi and y_lo < y_hi:
            x_bounds = (x_lo, x_hi)
            y_bounds = (y_lo, y_hi)
    return x_bounds, y_bounds


def _estimate_table_bg_lab(
    lab_s: np.ndarray,
    height_map: np.ndarray,
    bg_mask: np.ndarray,
    border_ring: np.ndarray,
    depth_used: bool,
    p_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate robust tabletop Lab median and scale, splitting bimodal table+cloth regions."""
    bg_lab = lab_s[bg_mask]
    bg_med = np.median(bg_lab, axis=0)
    bg_mad = np.median(np.abs(bg_lab - bg_med[None, :]), axis=0) * 1.4826

    if len(bg_lab) >= 80 and (float(bg_mad[0]) > 7.5 or float(np.linalg.norm(bg_mad[1:])) > 5.5):
        ch = int(np.argmax(bg_mad))
        vals = bg_lab[:, ch]
        lo_v = float(np.percentile(vals, 1))
        hi_v = float(np.percentile(vals, 99))
        if hi_v - lo_v >= 10.0:
            scaled = np.clip((vals - lo_v) / (hi_v - lo_v) * 255.0, 0.0, 255.0).astype(np.uint8)
            otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = lo_v + (float(otsu_u8) / 255.0) * (hi_v - lo_v)
            lo_sel = vals <= thresh
            hi_sel = ~lo_sel
            if int(np.count_nonzero(lo_sel)) >= 30 and int(np.count_nonzero(hi_sel)) >= 30:
                med_lo = np.median(bg_lab[lo_sel], axis=0)
                med_hi = np.median(bg_lab[hi_sel], axis=0)
                if float(np.linalg.norm(med_hi - med_lo)) >= 8.0:
                    chosen = lo_sel
                    decided_by_height = False
                    if depth_used:
                        bg_h = height_map[bg_mask]
                        h_lo = bg_h[lo_sel]
                        h_hi = bg_h[hi_sel]
                        h_lo = h_lo[np.isfinite(h_lo)]
                        h_hi = h_hi[np.isfinite(h_hi)]
                        if len(h_lo) >= 25 and len(h_hi) >= 25:
                            mh_lo = float(np.median(h_lo))
                            mh_hi = float(np.median(h_hi))
                            if abs(mh_lo - mh_hi) >= 0.0005:
                                chosen = lo_sel if mh_lo < mh_hi else hi_sel
                                decided_by_height = True
                    if not decided_by_height:
                        in_border = border_ring[bg_mask]
                        b_lo = int(np.count_nonzero(lo_sel & in_border))
                        b_hi = int(np.count_nonzero(hi_sel & in_border))
                        if b_lo != b_hi:
                            chosen = lo_sel if b_lo > b_hi else hi_sel
                        else:
                            chosen = lo_sel if int(np.count_nonzero(lo_sel)) >= int(np.count_nonzero(hi_sel)) else hi_sel
                    clean = bg_lab[chosen]
                    bg_med = np.median(clean, axis=0)
                    bg_mad = np.median(np.abs(clean - bg_med[None, :]), axis=0) * 1.4826

    min_sig_l = float(p_cfg.get("bg_min_sigma_l", 3.5))
    min_sig_ab = float(p_cfg.get("bg_min_sigma_ab", 2.5))
    bg_sig = np.maximum(bg_mad, np.array([min_sig_l, min_sig_ab, min_sig_ab], dtype=np.float32))
    return bg_med, bg_sig


def _local_plane_heights(
    pts_base: np.ndarray,
    global_heights: np.ndarray,
    in_bounds: np.ndarray,
) -> np.ndarray:
    """Remove small per-camera plane tilt/offset so millimeter cloth thickness stays consistent."""
    on_tab = in_bounds & np.isfinite(global_heights) & (np.abs(global_heights) <= 0.020)
    if int(np.count_nonzero(on_tab)) < 120:
        return global_heights
    sub_pts = pts_base[on_tab]
    sub_h = global_heights[on_tab]
    # Subsample for fast Huber-style IRLS fit of residual plane: h ≈ a*x + b*y + c.
    step = max(1, len(sub_pts) // 2500)
    x = np.column_stack([sub_pts[::step, 0], sub_pts[::step, 1], np.ones(len(sub_pts[::step]), dtype=np.float64)])
    y = sub_h[::step]
    w = np.ones_like(y)
    coef = np.zeros(3, dtype=np.float64)
    for _ in range(4):
        xw = x * w[:, None]
        try:
            coef = np.linalg.lstsq(xw, y * w, rcond=None)[0]
        except np.linalg.LinAlgError:
            return global_heights
        resid = np.abs(y - x @ coef)
        w = 1.0 / np.maximum(resid, 0.002)
    # Guard against wild slopes (> 3 deg correction indicates non-planar scene).
    if math.hypot(float(coef[0]), float(coef[1])) > 0.06:
        return global_heights
    correction = pts_base[:, 0] * coef[0] + pts_base[:, 1] * coef[1] + coef[2]
    return global_heights - correction


def _projected_hand_mask(
    shape: tuple[int, int],
    polygons: Sequence[Mapping[str, Any]],
    depth: np.ndarray | None,
    camera: CameraModel,
    cfg: Mapping[str, Any],
) -> np.ndarray:
    """Keep silhouettes unless registered depth places a sample beyond the hand."""
    far = np.zeros(shape, dtype=np.float32)
    # Overlapping boxes must retain the farthest possible hand surface.
    for item in sorted(polygons, key=lambda poly: poly.get("max_depth_m", np.inf)):
        poly = np.rint(item["polygon_px"]).astype(np.int32)
        if len(poly) >= 3:
            cv2.fillConvexPoly(far, poly, float(item.get("max_depth_m", np.inf)))
    if depth is None or depth.shape != shape or "self_mask_depth_margin_m" not in cfg:
        return far > 0
    z = depth.astype(np.float32) * camera.depth_scale_m
    lo, hi = cfg.get("depth_z_range_m", (0.15, 2.20))
    margin = float(cfg["self_mask_depth_margin_m"])
    behind = (z >= lo) & (z <= hi) & (z > far + margin)
    return (far > 0) & ~behind


def _extract_camera_cloth_mask(
    rgb: np.ndarray,
    depth: np.ndarray | None,
    camera: CameraModel,
    table_plane: TablePlane,
    params: Mapping[str, Any],
    *,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    self_mask_polys: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Compute scaled foreground cloth mask + height map for one calibrated camera."""
    p_cfg = params.get("perception", {})
    h_img, w_img = rgb.shape[:2]
    roi = _table_roi_mask(camera, table_plane, (x_bounds, y_bounds)) > 0
    if self_mask_polys:
        sm = np.zeros((h_img, w_img), dtype=np.uint8)
        for item in self_mask_polys:
            poly = np.round(np.asarray(item["polygon_px"], dtype=np.float64)).astype(np.int32)
            if len(poly) >= 3:
                cv2.fillConvexPoly(sm, poly, (255,))
        roi &= sm == 0
    if int(np.count_nonzero(roi)) < 200:
        return None

    # Work at a bounded resolution (~<= 480px wide) for < 15 ms CPU execution on Jetson Orin.
    scale = 1.0 if w_img <= 480 else (480.0 / float(w_img))
    if scale < 1.0:
        sw = max(64, int(round(w_img * scale)))
        sh = max(48, int(round(h_img * scale)))
        rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        roi_s = np.asarray(cv2.resize(roi.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST), dtype=np.uint8) > 0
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
    local_height_map = np.full((sh, sw), np.nan, dtype=np.float32)
    off_plane_mask = np.zeros((sh, sw), dtype=bool)
    cloth_max_h = float(p_cfg.get("cloth_max_height_m", 0.055))
    below_tol_m = float(p_cfg.get("table_below_reject_m", 0.025))
    pts_base_map: np.ndarray | None = None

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
            out_xy = (
                (pts_base[:, 0] < x_bounds[0])
                | (pts_base[:, 0] > x_bounds[1])
                | (pts_base[:, 1] < y_bounds[0])
                | (pts_base[:, 1] > y_bounds[1])
            )
            local_heights = _local_plane_heights(pts_base, heights, ~out_xy)
            height_map[vs, us] = heights.astype(np.float32)
            local_height_map[vs, us] = local_heights.astype(np.float32)
            off_plane_mask[vs, us] = (heights > cloth_max_h) | (heights < -below_tol_m) | out_xy
            pts_base_map = np.full((sh, sw, 3), np.nan, dtype=np.float32)
            pts_base_map[vs, us] = pts_base.astype(np.float32)

    # Estimate tabletop background Lab distribution from on-table pixels / ROI border ring.
    roi_u8 = roi_s.astype(np.uint8) * 255
    erode_k = max(5, int(round(min(sh, sw) * float(p_cfg.get("bg_border_fraction", 0.08)))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_k + 1, 2 * erode_k + 1))
    inner = np.asarray(cv2.erode(roi_u8, kernel), dtype=np.uint8) > 0
    border_ring = roi_s & (~inner) & (~off_plane_mask)
    if depth_used:
        on_table_band = max(0.015, float(p_cfg.get("table_bg_height_band_m", 0.004)))
        on_table = roi_s & (~off_plane_mask) & np.isfinite(local_height_map) & (np.abs(local_height_map) <= on_table_band)
        bg_mask = on_table if int(np.count_nonzero(on_table)) >= 80 else border_ring
    else:
        bg_mask = border_ring
    if int(np.count_nonzero(bg_mask)) < 40:
        bg_mask = roi_s & (~off_plane_mask)
    if int(np.count_nonzero(bg_mask)) < 20:
        return None

    bg_med, bg_sig = _estimate_table_bg_lab(lab_s, local_height_map, bg_mask, border_ring, depth_used, p_cfg)
    # Weighted robust Mahalanobis distance in CIE Lab.
    z_lab = (lab_s - bg_med[None, None, :]) / bg_sig[None, None, :]
    d_lab = np.sqrt(0.65 * z_lab[..., 0] ** 2 + 1.25 * z_lab[..., 1] ** 2 + 1.25 * z_lab[..., 2] ** 2)

    lab_thresh = float(p_cfg.get("towel_lab_z_threshold", 4.2))
    lab_thresh_depth = float(p_cfg.get("towel_lab_z_with_depth_threshold", 2.0))
    cloth_min_h = float(p_cfg.get("cloth_min_height_m", 0.0025))

    fg = roi_s & (~off_plane_mask) & (d_lab >= lab_thresh)
    if depth_used:
        raised = np.isfinite(local_height_map) & (local_height_map >= cloth_min_h) & (local_height_map <= cloth_max_h)
        fg |= roi_s & (~off_plane_mask) & raised & (d_lab >= lab_thresh_depth)
    else:
        # Adaptive fallback in RGB-only mode: combine fixed z-threshold with Otsu over scaled Lab distance.
        roi_vals = d_lab[roi_s & (~off_plane_mask)]
        if roi_vals.size >= 100:
            hi_clip = max(float(np.percentile(roi_vals, 99)), lab_thresh * 2.0)
            norm_u8 = np.clip((d_lab / max(hi_clip, 1e-3)) * 255.0, 0.0, 255.0).astype(np.uint8)
            otsu_t, _ = cv2.threshold(norm_u8[roi_s & (~off_plane_mask)], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            eff_thresh = max(lab_thresh, (float(otsu_t) / 255.0) * hi_clip * 0.85)
            fg = roi_s & (~off_plane_mask) & (d_lab >= eff_thresh)

    fg_u8 = (fg.astype(np.uint8)) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_OPEN, k_open)
    fg_u8 = cv2.morphologyEx(fg_u8, cv2.MORPH_CLOSE, k_close)
    fg_u8[~(roi_s & (~off_plane_mask))] = 0
    return {
        "fg_u8": fg_u8,
        "scale": scale,
        "rgb_s": rgb_s,
        "lab_s": lab_s,
        "height_map": height_map,
        "pts_base_map": pts_base_map,
        "depth_used": depth_used,
        "camera": camera,
    }


def _edge_rectangle(
    points: np.ndarray, tolerance: float, *, trim: int = 1, refine: bool = False,
) -> tuple[np.ndarray, float]:
    """Fit a rectangle using the long, straight parts of the hem.

    Four times the segment heading makes perpendicular edges vote together.
    Weight by length squared so a jagged occlusion has little leverage. Use
    trimmed bounds for side assignment and robustly fit each paired hem.
    """
    poly = cv2.approxPolyDP(points.astype(np.float32), tolerance, True).reshape(-1, 2)
    edges = np.roll(poly, -1, axis=0) - poly
    weights = np.sum(edges ** 2, axis=1)
    headings = np.arctan2(edges[:, 1], edges[:, 0])
    vote = np.sum(weights * np.exp(4j * headings)) / max(float(weights.sum()), 1e-12)
    angle = float(np.angle(vote)) / 4
    c, s = math.cos(angle), math.sin(angle)
    axes = np.array([[c, -s], [s, c]])
    # Sample uniformly by arclength, independent of contour compression.
    segments = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(segments, axis=1)
    ends = np.cumsum(lengths)
    samples = np.linspace(0, ends[-1], max(len(points), 256), endpoint=False)
    idx = np.searchsorted(ends, samples, side="right")
    alpha = 1 - (ends[idx] - samples) / lengths[idx]
    xy = (points[idx] + alpha[:, None] * segments[idx]) @ axes
    (x0, y0), (x1, y1) = np.percentile(xy, (trim, 100 - trim), axis=0)
    if refine:
        # Refine the heading from the full edges. Changes in a few polygon
        # vertices should not rotate the estimated corners between frames.
        nearest = np.argmin(np.abs([xy[:, 0] - x0, xy[:, 0] - x1, xy[:, 1] - y0, xy[:, 1] - y1]), axis=0)
        votes: list[complex] = []
        for side in range(4):
            samples_side = xy[nearest == side]
            if len(samples_side) < 2:
                continue
            dx, dy, _, _ = cv2.fitLine(samples_side.astype(np.float32), cv2.DIST_HUBER, tolerance, 0, 0).ravel()
            votes.append(np.exp(4j * math.atan2(dy, dx)) * len(samples_side))
        if len(votes) == 4:
            offset = float(np.angle(sum(votes))) / 4
            c, s = math.cos(offset), math.sin(offset)
            rotation = np.array([[c, -s], [s, c]])
            axes = axes @ rotation
            # A partial occlusion changes how much of the perimeter belongs
            # to each side. Estimate the four offsets separately so samples
            # on one side cannot move the opposite edge.
            refined = xy @ rotation
            x0, x1, y0, y1 = [
                float(np.median(refined[nearest == side, side // 2])) for side in range(4)
            ]
    return np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]]) @ axes.T, float(abs(vote))


def wrist_rgb_corners(
    footprint: TowelFootprint, views: Sequence[Mapping[str, Any]], plane: TablePlane, params: Mapping[str, Any],
) -> dict[str, np.ndarray] | None:
    """Measure visual hem drift without back-projecting noisy depth samples.

    Use the registered component to locate cloth and background colour samples.
    Sample the original RGB images on a common metric grid. The table projection
    has parallax on raised fabric, so use it only for comparisons at rest.
    """
    cfg = params["perception"]
    points = footprint.contour_2d
    if points is None or len(views) < 2:
        return None
    tolerance = float(cfg["max_edge_error_m"])
    res = max(0.002, float(cfg.get("multi_cam_grid_resolution_m", 0.005))) / 2
    band = float(cfg.get("cloth_max_height_m", 0.055))
    origin = np.floor((points.min(axis=0) - 2 * band) / res) * res
    nx, ny = np.ceil((points.max(axis=0) + 2 * band - origin) / res).astype(int)
    if min(nx, ny) < 5 or max(nx, ny) > 1000:
        return None
    grid = np.zeros((ny, nx), np.uint8)
    cv2.fillPoly(grid, [np.rint((points - origin) / res).astype(np.int32)], 1)
    dist = res * (cv2.distanceTransform(grid, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - grid, cv2.DIST_L2, 5))
    xy = np.indices(grid.shape)[::-1].reshape(2, -1).T * res + origin
    xyz = plane.table_2d_to_base(xy)
    mask = np.zeros_like(grid)
    for view in views:
        camera = view["camera"]
        uv, visible = camera.project_base_points(xyz)
        valid = visible.reshape(grid.shape)
        pixels = uv.reshape(ny, nx, 2).astype(np.float32)
        rgb = cv2.remap(view["rgb"], pixels, None, cv2.INTER_LINEAR)
        lab = _rgb_to_lab_float(rgb)
        inside = valid & (dist > tolerance)
        outside = valid & (dist < -tolerance) & (dist > -band)
        if not inside.any() or not outside.any():
            return None
        cloth = np.median(lab[inside], axis=0)
        table = np.median(lab[outside], axis=0)
        contrast = cloth - table
        if np.linalg.norm(contrast) < float(cfg.get("multi_cam_min_bimodal_lab_sep", 12.0)):
            return None
        # Permit shadows while requiring a third of the local cloth/table contrast.
        similar = np.linalg.norm(lab[:, :, 1:] - cloth[1:], axis=2) < cfg["max_cloth_chroma_distance"]
        mask[valid & similar & ((lab - table) @ contrast > (contrast @ contrast) / 3)] = 1
    mask[dist < -2 * band] = 0
    size = 2 * math.floor(tolerance / (2 * res)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    _, labels = cv2.connectedComponents(mask)
    counts = np.bincount(np.asarray(labels[grid > 0], dtype=np.intp))
    if len(counts) < 2:
        return None
    selected = labels == (1 + np.argmax(counts[1:]))
    if np.count_nonzero(selected & (grid > 0)) < cfg["min_edge_consensus"] * np.count_nonzero(grid):
        return None
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 8:
        return None
    box, agreement = _edge_rectangle(contour * res + origin, tolerance, trim=5, refine=True)
    if not agreement >= cfg["min_edge_consensus"]:
        return None
    return _order_rect_corners(box, plane.table_2d_to_base(box))


def plan_support(fp: TowelFootprint, plan: Any, plane: TablePlane, params: Mapping[str, Any], *,
                 grasp_only: bool = False) -> dict[str, Any]:
    """Check each proposed hem contact against the actual mask, including cutouts."""
    cfg = params["perception"]
    if fp.contour_2d is None:
        return {"ok": False, "reason": "missing_contour"}
    # A crease slide only touches the two grasp points. Its destination is bare table.
    keys = ("left_grasp", "right_grasp") if grasp_only else ("left_grasp", "right_grasp", "left_receive", "right_receive")
    pts = plane.base_to_table_2d(np.vstack([getattr(plan, k + "_base") for k in keys]))
    distances = {k: float(cv2.pointPolygonTest(fp.contour_2d, tuple(pt), True)) for k, pt in zip(keys, pts)}
    why = ""
    tol = (
        float(cfg.get("rgb_max_edge_error_m", max(float(cfg["max_edge_error_m"]), 0.025)))
        if getattr(fp, "depth_used", True) is False
        else float(cfg["max_edge_error_m"])
    )
    if fp.edge_consensus < float(cfg["min_edge_consensus"]):
        why = "ambiguous_edge_orientation"
    elif not all(abs(d) <= tol for d in distances.values()):
        why = "unsupported_hem"
    return {"ok": not why, "reason": why, "edge_distances_m": distances, "edge_consensus": fp.edge_consensus}


def _footprint_from_table_2d_contour(
    pts_2d: np.ndarray,
    *,
    table_plane: TablePlane,
    params: Mapping[str, Any],
    rgb_samples: np.ndarray,
    lab_samples: np.ndarray,
    mask_area_px: int,
    depth_used: bool,
    camera_label: str,
) -> tuple[float, TowelFootprint] | None:
    """Validate and build a ``TowelFootprint`` from a 2D tabletop contour polygon."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    if len(pts_2d) < 8:
        return None
    x2, y2 = pts_2d[:, 0], pts_2d[:, 1]
    mask_area_m2 = 0.5 * abs(float(np.dot(x2, np.roll(y2, -1)) - np.dot(y2, np.roll(x2, -1))))
    min_area_m2 = float(p_cfg.get("min_towel_area_m2", 0.025))
    max_area_m2 = float(p_cfg.get("max_towel_area_m2", 0.65))
    if not (min_area_m2 <= mask_area_m2 <= max_area_m2):
        return None

    paired = "+" in camera_label and bool(p_cfg.get("require_view_agreement"))
    box_2d, consensus = _edge_rectangle(
        pts_2d, float(p_cfg.get("max_edge_error_m", 0.01)), trim=5 if paired else 1, refine=paired,
    )
    w_r, h_r = (float(np.linalg.norm(box_2d[i] - box_2d[i-1])) for i in (1, 2))
    length_m = max(w_r, h_r)
    width_m = min(w_r, h_r)
    rect_area_m2 = length_m * width_m
    if width_m < 0.05 or rect_area_m2 <= 1e-6:
        return None
    rectangularity = float(np.clip(mask_area_m2 / rect_area_m2, 0.0, 1.0))
    if rectangularity < float(p_cfg.get("min_segmentation_rectangularity", 0.45)):
        return None

    corners_base_arr = table_plane.table_2d_to_base(box_2d, height_m=0.0)
    corners_ordered = _order_rect_corners(box_2d, corners_base_arr)
    center_base = table_plane.table_2d_to_base(box_2d.mean(axis=0), height_m=0.0)
    e0 = box_2d[1] - box_2d[0]
    e1 = box_2d[2] - box_2d[1]
    if float(np.linalg.norm(e0)) >= float(np.linalg.norm(e1)):
        long_2d, short_2d = e0, e1
    else:
        long_2d, short_2d = e1, e0
    u_hat, v_hat = table_plane.tangent_basis()
    long_axis = geom.unit_vec3(long_2d[0] * u_hat + long_2d[1] * v_hat)
    short_axis = geom.unit_vec3(short_2d[0] * u_hat + short_2d[1] * v_hat)
    appearance = _appearance_from_rgb_pixels(
        rgb_samples, lab_samples, params, source=f"table_segment:{camera_label}"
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
        mask_area_px=int(mask_area_px),
        depth_used=depth_used,
        camera=camera_label,
        contour_2d=pts_2d.astype(np.float32),
        edge_consensus=consensus,
    )
    score = mask_area_m2 * (0.5 + 0.5 * rectangularity)
    return score, fp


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
    x_bounds, y_bounds = _resolve_table_xy_bounds(params, workspace_xy)
    extracted = _extract_camera_cloth_mask(
        rgb,
        depth,
        camera,
        table_plane,
        params,
        x_bounds=x_bounds,
        y_bounds=y_bounds,
        self_mask_polys=self_mask_polys,
    )
    if extracted is None:
        return None
    fg_u8 = extracted["fg_u8"]
    scale = float(extracted["scale"])
    rgb_s = extracted["rgb_s"]
    lab_s = extracted["lab_s"]
    depth_used = bool(extracted["depth_used"])

    n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(fg_u8, connectivity=8)
    if n_lab <= 1:
        return None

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
        eroded_comp = np.asarray(cv2.erode(comp_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), dtype=np.uint8) > 0
        sample_mask = eroded_comp if int(np.count_nonzero(eroded_comp)) >= 25 else (comp_u8 > 0)
        cand = _footprint_from_table_2d_contour(
            pts_2d,
            table_plane=table_plane,
            params=params,
            rgb_samples=rgb_s[sample_mask],
            lab_samples=lab_s[sample_mask],
            mask_area_px=int(round(area_px_s / (scale * scale))),
            depth_used=depth_used,
            camera_label=camera.name,
        )
        if cand is not None and (best_candidate is None or cand[0] > best_candidate[0]):
            best_candidate = cand

    return None if best_candidate is None else best_candidate[1]


def _source_centres(source: int, reduced: int) -> np.ndarray:
    """Nearest input index to each output pixel centre, breaking ties upward."""
    return ((2 * np.arange(reduced) + 1) * source) // (2 * reduced)


def _single_surface_samples(
    cells: np.ndarray, heights: np.ndarray, cloth: np.ndarray, limit_m: float,
) -> np.ndarray:
    """Keep cells resolving one surface in one camera, before comparing cameras."""
    # Grazing depth rays can hit both a hem and the table at the same XY.
    # Averaging across a depth step invents a surface. A cell with conflicting
    # colour labels also cannot provide unambiguous support for either class.
    count = np.bincount(cells)
    foreground = np.bincount(cells, weights=cloth, minlength=len(count))
    low = np.full(len(count), np.inf)
    high = np.full(len(count), -np.inf)
    np.minimum.at(low, cells, heights)
    np.maximum.at(high, cells, heights)
    consistent = ((foreground == 0) | (foreground == count)) & ((high - low) < limit_m)
    return consistent[cells]


def _outline_samples(
    foreground: np.ndarray, heights: np.ndarray, tolerance_m: float, min_flat_fraction: float,
) -> np.ndarray:
    """Reject isolated raised objects on a flat sheet without slicing through folded cloth."""
    near = np.abs(heights) < tolerance_m
    if np.count_nonzero(foreground & near) >= min_flat_fraction * np.count_nonzero(foreground):
        return foreground & near
    return foreground


def _supported_outline(
    outline: np.ndarray, high_contrast: np.ndarray, rows: np.ndarray, cols: np.ndarray,
    grid_shape: tuple[int, int], resolution_m: float, tolerance_m: float,
) -> np.ndarray:
    """Keep borderline colours only within one edge tolerance of clear cloth.

    A reflected patch of tabletop can cross a wrist's colour threshold and
    join the towel during seam closing. Measure distance once from resolved,
    high-contrast cloth in table coordinates. Weak samples cannot propagate
    support to each other, and missing samples never become cloth.
    """
    seeds = outline & high_contrast
    if not np.any(seeds):
        return seeds
    background = np.ones(grid_shape, np.uint8)
    background[rows[seeds], cols[seeds]] = 0
    distance = cv2.distanceTransform(background, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return outline & (distance[rows, cols] * resolution_m <= tolerance_m)


def _dense_cloth_cells(grid: np.ndarray, min_density: float) -> np.ndarray:
    density = cv2.boxFilter((grid > 0).astype(np.float32), -1, (5, 5))
    return (grid > 0) & (density >= min_density)


def _measured_hem_mask(
    component: np.ndarray, rows: np.ndarray, cols: np.ndarray, heights: np.ndarray,
    *, max_height_m: float, min_density: float,
) -> np.ndarray:
    """Retain narrow runs of measured cloth lost to opening the fused mask.

    Only resolved foreground samples enter here. A run must stay near the
    table, pass the same density test as the outline and connect through
    measured neighbours to the selected towel. Never span a missing cell.
    """
    grid = np.zeros_like(component, dtype=np.uint8)
    near = np.abs(heights) < max_height_m
    grid[rows[near], cols[near]] = 1
    measured = _dense_cloth_cells(grid, min_density)
    count, labels = cv2.connectedComponents(measured.astype(np.uint8), connectivity=4)
    labels = np.asarray(labels, dtype=np.int32)
    attached = np.zeros(count, dtype=bool)
    attached[labels[component]] = True
    attached[0] = False
    return component | attached[labels]


def _wrist_frame_coverage(
    fp: TowelFootprint, cameras: Sequence[CameraModel], margin_m: float, resolution_m: float,
) -> float:
    """Check the entire fitted perimeter, including space to see past each hem.

    A pair of clipped views can agree perfectly on the visible patch. Sample
    at the segmentation grid spacing and allow complementary fields of view.
    """
    along = fp.long_axis_base * (fp.length_m / 2 + margin_m)
    across = fp.short_axis_base * (fp.width_m / 2 + margin_m)
    offsets = np.array([along + across, along - across, -along - across, -along + across])
    outline = fp.center_base + np.concatenate([
        np.linspace(a, b, max(1, math.ceil(np.linalg.norm(b - a) / resolution_m)), endpoint=False)
        for a, b in zip(offsets, np.roll(offsets, -1, axis=0))
    ])
    covered = np.zeros(len(outline), dtype=bool)
    for camera in cameras:
        _, visible = camera.project_base_points(outline)
        covered |= visible
    return float(np.mean(covered))


def segment_towel_multi_camera(
    camera_views: Sequence[Mapping[str, Any]],
    table_plane: TablePlane,
    params: Mapping[str, Any],
    *,
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> TowelFootprint | None:
    """Fuse tabletop observations from multiple calibrated cameras in ``base_link``.

    Pools on-table RGB/Lab points from all contributing cameras onto a shared 2D
    tabletop grid so every camera uses one consistent tabletop-vs-cloth boundary
    (avoiding per-camera background polarity inversions on close-up wrist views).
    """
    p_cfg = params.get("perception", {})
    x_bounds, y_bounds = _resolve_table_xy_bounds(params, workspace_xy)
    cloth_max_h = float(p_cfg.get("cloth_max_height_m", 0.055))
    below_tol_m = float(p_cfg.get("table_below_reject_m", 0.025))
    z_lo, z_hi = tuple(float(v) for v in p_cfg.get("depth_z_range_m", (0.15, 2.20)))

    heights_list: list[np.ndarray] = []
    pts_2d_list: list[np.ndarray] = []
    lab_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    contributors: list[CameraModel] = []
    view_meta: list[tuple[int, int, str]] = []
    point_cursor = 0
    any_depth = False

    for view in camera_views:
        rgb = view.get("rgb")
        cam = view.get("camera")
        if rgb is None or cam is None:
            continue
        h_img, w_img = rgb.shape[:2]
        roi = _table_roi_mask(cam, table_plane, (x_bounds, y_bounds)) > 0
        self_mask_polys = view.get("self_mask_polys")
        if self_mask_polys:
            roi &= ~_projected_hand_mask((h_img, w_img), self_mask_polys, view.get("depth"), cam, p_cfg)
        if int(np.count_nonzero(roi)) < 200:
            continue

        scale = 1.0 if w_img <= 480 else (480.0 / float(w_img))
        if scale < 1.0:
            sw = max(64, int(round(w_img * scale)))
            sh = max(48, int(round(h_img * scale)))
            rgb_s = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            sw, sh = w_img, h_img
            rgb_s = rgb
        # Area-averaged RGB represents the centre of each source patch.
        # Sample ROI, registered depth and ray at the same source pixel.
        # Using nearest resize and dividing by scale mixes two different
        # optical rays, especially on grazing wrist views.
        u_src = _source_centres(w_img, sw)
        v_src = _source_centres(h_img, sh)
        roi_s = roi[np.ix_(v_src, u_src)]
        raw_depth = view.get("depth")
        depth_s = (raw_depth[np.ix_(v_src, u_src)]
                   if raw_depth is not None and raw_depth.shape == (h_img, w_img) else None)

        lab_s = _rgb_to_lab_float(rgb_s)
        pts_base: np.ndarray | None = None
        vs_keep: np.ndarray | None = None
        us_keep: np.ndarray | None = None

        if depth_s is not None and depth_s.shape == (sh, sw):
            z_m = depth_s.astype(np.float64) * cam.depth_scale_m
            valid_d = roi_s & np.isfinite(z_m) & (z_m >= z_lo) & (z_m <= z_hi)
            if p_cfg.get("require_view_agreement"):
                # Use measured samples only. Mixed pixels at occlusion boundaries
                # can land on the table when neither surface is at that depth.
                depth_f = z_m.astype(np.float32)
                limit = float(p_cfg["multi_cam_max_registration_disagreement_m"])
                patch = np.ones((3, 3), np.uint8)
                spread = cv2.dilate(depth_f, patch) - cv2.erode(depth_f, patch)
                valid_d &= (np.abs(cv2.medianBlur(depth_f, 5) - depth_f) < limit / 2)
                valid_d &= spread < below_tol_m
            vs, us = np.nonzero(valid_d)
            if len(vs) >= 150:
                any_depth = True
                # Keep all samples on the reduced raster for the per-cell
                # depth spread. Striding can hide one side of a depth step.
                if not p_cfg.get("require_view_agreement"):
                    step = max(1, int(math.ceil(len(vs) / 14000.0)))
                    vs, us = vs[::step], us[::step]
                uv_full = np.column_stack([u_src[us], v_src[vs]]).astype(np.float64)
                rays_opt = cam.undistort_pixels(uv_full)
                pts_opt = rays_opt * z_m[vs, us][:, None]
                pts = pts_opt @ cam.camera_to_base[:3, :3].T + cam.camera_to_base[:3, 3]
                hs = table_plane.height_above(pts)
                keep = (
                    (pts[:, 0] >= x_bounds[0])
                    & (pts[:, 0] <= x_bounds[1])
                    & (pts[:, 1] >= y_bounds[0])
                    & (pts[:, 1] <= y_bounds[1])
                    & (hs >= -below_tol_m)
                    & (hs <= cloth_max_h)
                )
                if int(np.count_nonzero(keep)) >= 60:
                    pts_base = pts[keep]
                    vs_keep = vs[keep]
                    us_keep = us[keep]

        if pts_base is None or vs_keep is None or us_keep is None:
            if p_cfg.get("require_view_agreement"):
                # Ray intersections with the plane cannot verify measured depth.
                continue
            vs, us = np.nonzero(roi_s)
            if len(vs) < 150:
                continue
            step = max(1, int(math.ceil(len(vs) / 14000.0)))
            vs, us = vs[::step], us[::step]
            uv_full = np.column_stack([u_src[us], v_src[vs]]).astype(np.float64)
            pts, ok_p = cam.intersect_pixels_with_plane(uv_full, table_plane.origin, table_plane.normal)
            keep = (
                ok_p
                & (pts[:, 0] >= x_bounds[0])
                & (pts[:, 0] <= x_bounds[1])
                & (pts[:, 1] >= y_bounds[0])
                & (pts[:, 1] <= y_bounds[1])
            )
            if int(np.count_nonzero(keep)) < 60:
                continue
            pts_base = pts[keep]
            vs_keep = vs[keep]
            us_keep = us[keep]

        pts_2d_view = table_plane.base_to_table_2d(pts_base)
        pts_2d_list.append(pts_2d_view)
        heights_list.append(table_plane.height_above(pts_base))
        lab_list.append(lab_s[vs_keep, us_keep])
        rgb_list.append(rgb_s[vs_keep, us_keep])
        contributors.append(cam)
        n_pts_view = len(pts_2d_view)
        view_meta.append((point_cursor, point_cursor + n_pts_view, cam.name))
        point_cursor += n_pts_view

    if p_cfg.get("require_view_agreement") and len(view_meta) < 2:
        if diagnostics is not None:
            diagnostics["reason"] = "missing_calibrated_wrist_support"
        return None
    if not pts_2d_list:
        return None
    pts_2d_all = np.vstack(pts_2d_list)
    lab_all = np.vstack(lab_list)
    rgb_all = np.vstack(rgb_list)

    res_m = max(0.002, float(p_cfg.get("multi_cam_grid_resolution_m", 0.005)))
    pad_m = 0.04
    u_min = float(np.min(pts_2d_all[:, 0])) - pad_m
    u_max = float(np.max(pts_2d_all[:, 0])) + pad_m
    v_min = float(np.min(pts_2d_all[:, 1])) - pad_m
    v_max = float(np.max(pts_2d_all[:, 1])) + pad_m
    nu = int(math.ceil((u_max - u_min) / res_m)) + 1
    nv = int(math.ceil((v_max - v_min) / res_m)) + 1
    if nu < 5 or nv < 5 or nu > 1000 or nv > 1000:
        return None

    iu = np.clip(np.round((pts_2d_all[:, 0] - u_min) / res_m).astype(np.int32), 0, nu - 1)
    iv = np.clip(np.round((pts_2d_all[:, 1] - v_min) / res_m).astype(np.int32), 0, nv - 1)
    table_grid = np.zeros((nv, nu), dtype=np.uint8)
    table_grid[iv, iu] = 255

    seam_m = float(p_cfg.get("multi_cam_seam_close_m", 0.07))
    if p_cfg.get("require_view_agreement"):
        seam_m = min(seam_m, below_tol_m)
    close_cells = max(3, int(round(seam_m / res_m)))
    if close_cells % 2 == 0:
        close_cells += 1
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_cells, close_cells))
    table_grid = np.asarray(cv2.morphologyEx(table_grid, cv2.MORPH_CLOSE, close_kernel), dtype=np.uint8)

    rim_cells = max(5, int(round(0.05 / res_m)))
    if rim_cells % 2 == 0:
        rim_cells += 1
    inner_table = (
        np.asarray(
            cv2.erode(table_grid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim_cells, rim_cells))),
            dtype=np.uint8,
        )
        > 0
    )
    on_rim = ((table_grid > 0) & (~inner_table))[iv, iu]

    # Use a common contrast channel and foreground polarity across the wrists.
    high_contrast = np.ones(len(lab_all), dtype=bool)
    fg_mask: np.ndarray | None = None
    med_all = np.median(lab_all, axis=0)
    mad_all = np.median(np.abs(lab_all - med_all[None, :]), axis=0) * 1.4826
    min_bimodal_sep = float(p_cfg.get("multi_cam_min_bimodal_lab_sep", 12.0))
    if len(lab_all) >= 120 and (float(mad_all[0]) > 5.0 or float(np.linalg.norm(mad_all[1:])) > 4.0):
        ch = int(np.argmax(mad_all))
        vals = lab_all[:, ch]
        lo_v = float(np.percentile(vals, 1))
        hi_v = float(np.percentile(vals, 99))
        if hi_v - lo_v >= min_bimodal_sep:
            scaled = np.clip((vals - lo_v) / (hi_v - lo_v) * 255.0, 0.0, 255.0).astype(np.uint8)
            otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            thresh = lo_v + (float(otsu_u8) / 255.0) * (hi_v - lo_v)
            m0 = vals <= thresh
            m1 = ~m0
            if int(np.count_nonzero(m0)) >= 40 and int(np.count_nonzero(m1)) >= 40:
                med0 = np.median(lab_all[m0], axis=0)
                med1 = np.median(lab_all[m1], axis=0)
                if float(np.linalg.norm(med1 - med0)) >= min_bimodal_sep:
                    r0 = float(np.mean(on_rim[m0]))
                    r1 = float(np.mean(on_rim[m1]))
                    bg_sel = m0 if r0 >= r1 else m1
                    bg_med = np.median(lab_all[bg_sel], axis=0)
                    fg_sel = ~bg_sel
                    if p_cfg.get("require_view_agreement"):
                        # Different camera exposures can put the lighter tabletop
                        # above the pooled threshold. Keep the same class polarity.
                        for start, end, _ in view_meta:
                            local = scaled[start:end]
                            split, _ = cv2.threshold(local, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                            dark = local <= split
                            if min(int(dark.sum()), int((~dark).sum())) < 40:
                                continue
                            channel = vals[start:end]
                            low, high = np.median(channel[dark]), np.median(channel[~dark])
                            if high - low < min_bimodal_sep:
                                continue
                            # Half the minimum class separation gives a confident
                            # interior on either polarity. Otsu can split at the
                            # class median on uniform fabric, so cap the margin there.
                            cut = lo_v + (float(split) / 255.0) * (hi_v - lo_v)
                            if r0 >= r1:
                                fg_sel[start:end] = ~dark
                                high_contrast[start:end] = channel >= min(high, cut + min_bimodal_sep / 2)
                            else:
                                fg_sel[start:end] = dark
                                high_contrast[start:end] = channel <= max(low, cut - min_bimodal_sep / 2)
                    fg_delta = np.linalg.norm(lab_all - bg_med[None, :], axis=1)
                    fg_mask = fg_sel & (fg_delta >= 0.7 * min_bimodal_sep)

    if fg_mask is None:
        rim_lab = lab_all[on_rim] if int(np.count_nonzero(on_rim)) >= 40 else lab_all
        bg_med = np.median(rim_lab, axis=0)
        bg_mad = np.median(np.abs(rim_lab - bg_med[None, :]), axis=0) * 1.4826
        min_sig_l = float(p_cfg.get("bg_min_sigma_l", 3.5))
        min_sig_ab = float(p_cfg.get("bg_min_sigma_ab", 2.5))
        bg_sig = np.maximum(bg_mad, np.array([min_sig_l, min_sig_ab, min_sig_ab], dtype=np.float32))
        z_lab = (lab_all - bg_med[None, :]) / bg_sig[None, :]
        d_lab = np.sqrt(0.65 * z_lab[:, 0] ** 2 + 1.25 * z_lab[:, 1] ** 2 + 1.25 * z_lab[:, 2] ** 2)
        fg_mask = d_lab >= float(p_cfg.get("towel_lab_z_threshold", 4.2))

    if p_cfg.get("require_view_agreement") and np.any(fg_mask):
        # Reject differently coloured tools touching the cloth. Ignore
        # luminance so a wrist shadow does not create a false hem.
        chroma = lab_all[:, 1:]
        center = np.median(chroma[fg_mask], axis=0)
        fg_mask &= np.linalg.norm(chroma - center, axis=1) < float(p_cfg["max_cloth_chroma_distance"])

    heights = np.concatenate(heights_list)
    resolved = np.ones_like(fg_mask)
    if p_cfg.get("require_view_agreement"):
        for start, end, _ in view_meta:
            sl = slice(start, end)
            resolved[sl] = _single_surface_samples(
                iv[sl] * nu + iu[sl], heights[sl], fg_mask[sl], float(p_cfg["multi_cam_max_registration_disagreement_m"]),
            )
        fg_mask &= resolved
        if diagnostics is not None:
            diagnostics["ambiguous_wrist_samples"] = int(np.count_nonzero(~resolved))

    if int(np.count_nonzero(fg_mask)) < 40:
        return None

    outline = fg_mask
    open_size = 5
    if p_cfg.get("require_view_agreement"):
        # Bound the span between the opening kernel's outer cell centres
        # by the edge tolerance. A wider opening erases narrow visible hems
        # differently in the two independent registration masks.
        tolerance = float(p_cfg["max_edge_error_m"])
        open_size = min(open_size, 2 * math.floor(tolerance / (2 * res_m)) + 1)
        # Filter just the fused outline. The independent wrist checks must
        # still see height disagreements, even on a flat sheet.
        outline = _outline_samples(fg_mask, heights, tolerance, float(p_cfg["min_flat_cloth_fraction"]))
        supported = _supported_outline(outline, high_contrast, iv, iu, (nv, nu), res_m, tolerance)
        if diagnostics is not None:
            diagnostics["off_plane_outline_samples_removed"] = int(np.count_nonzero(fg_mask & ~outline))
            diagnostics["low_contrast_outline_samples_removed"] = int(np.count_nonzero(outline & ~supported))
        outline = supported
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))

    def _extract_best(sel_mask: np.ndarray, label: str) -> tuple[TowelFootprint | None, np.ndarray | None]:
        if int(np.count_nonzero(sel_mask)) < 40:
            return None, None
        fg_grid = np.zeros((nv, nu), dtype=np.uint8)
        fg_grid[iv[sel_mask], iu[sel_mask]] = 255
        if p_cfg.get("require_view_agreement"):
            # Suppress isolated projections before they can bridge a seam.
            fg_grid[~_dense_cloth_cells(fg_grid, float(p_cfg["min_cloth_cell_density"]))] = 0
        fg_grid = cv2.morphologyEx(fg_grid, cv2.MORPH_CLOSE, close_kernel)
        fg_grid = cv2.morphologyEx(fg_grid, cv2.MORPH_OPEN, open_kernel)

        n_lab, labels, stats, _ = cv2.connectedComponentsWithStats(fg_grid, connectivity=8)
        if n_lab <= 1:
            return None, None

        best_cand: tuple[float, TowelFootprint, np.ndarray] | None = None
        for comp_id in range(1, n_lab):
            if int(stats[comp_id, cv2.CC_STAT_AREA]) < 20:
                continue
            comp_u8 = ((labels == comp_id).astype(np.uint8)) * 255
            contours, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                continue
            contour_px = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
            if len(contour_px) < 8:
                continue
            contour_2d = np.column_stack(
                [u_min + contour_px[:, 0] * res_m, v_min + contour_px[:, 1] * res_m]
            )
            in_comp = sel_mask & (labels[iv, iu] == comp_id)
            if int(np.count_nonzero(in_comp)) < 20:
                in_comp = sel_mask
            cand = _footprint_from_table_2d_contour(
                contour_2d,
                table_plane=table_plane,
                params=params,
                rgb_samples=rgb_all[in_comp],
                lab_samples=lab_all[in_comp],
                mask_area_px=int(np.count_nonzero(in_comp)),
                depth_used=any_depth,
                camera_label=label,
            )
            if cand is not None and (best_cand is None or cand[0] > best_cand[0]):
                best_cand = (cand[0], cand[1], comp_u8 > 0)
        if best_cand is None:
            return None, None
        return best_cand[1], best_cand[2]

    cam_label = "+".join(cam.name for cam in contributors)
    fp_multi, component = _extract_best(outline, cam_label)
    if fp_multi is None or component is None:
        return None

    # Guard against inter-camera extrinsic misregistration bloating overlapping views of the
    # same towel: compare per-camera foreground masks ONLY inside their shared observed
    # tabletop footprint. Well-registered complementary halves agree ~100% inside the
    # shared FOV (so union stitching stays intact), whereas extrinsically offset views
    # disagree inside the shared FOV and inflate the union area.
    if len(view_meta) >= 2:
        max_reg_sep = float(p_cfg.get("multi_cam_max_registration_disagreement_m", 0.045))
        min_ov = float(p_cfg.get("multi_cam_disagreement_overlap_min", 0.45))
        max_bloat = float(p_cfg.get("multi_cam_max_union_bloat_ratio", 1.15))
        # Keep directly observed cells separate from the stitched contour.
        # Closing seams is useful for the outline but fabricates common support
        # at occlusions and image boundaries if applied to registration.
        height_grids: list[np.ndarray] = []
        singles: list[tuple[TowelFootprint, np.ndarray, np.ndarray]] = []
        for s_idx, e_idx, v_name in view_meta:
            sel_v = np.zeros_like(fg_mask)
            sel_v[s_idx:e_idx] = fg_mask[s_idx:e_idx]
            fp_v, grid_v = _extract_best(sel_v, v_name)
            if fp_v is not None and grid_v is not None:
                tgrid_v = np.zeros((nv, nu), dtype=np.uint8)
                keep_v = resolved[s_idx:e_idx]
                v_idx, u_idx = iv[s_idx:e_idx][keep_v], iu[s_idx:e_idx][keep_v]
                tgrid_v[v_idx, u_idx] = 255
                if p_cfg.get("require_view_agreement"):
                    # Compare directly resolved per-camera cloth cells rather than
                    # a single morphologically opened component, so shadows splitting
                    # one camera's contour do not fabricate registration error.
                    measured = np.zeros_like(tgrid_v)
                    measured[iv[sel_v], iu[sel_v]] = 1
                    grid_v = measured > 0
                    indices = v_idx * nu + u_idx
                    count = np.bincount(indices, minlength=nv * nu)
                    total = np.bincount(indices, weights=heights[s_idx:e_idx][keep_v], minlength=nv * nu)
                    height_grids.append((total / np.maximum(1, count)).reshape(nv, nu))
                else:
                    tgrid_v = cv2.morphologyEx(tgrid_v, cv2.MORPH_CLOSE, close_kernel)
                singles.append((fp_v, grid_v, tgrid_v > 0))
        if len(singles) < 2 and p_cfg.get("require_view_agreement"):
            if diagnostics is not None:
                diagnostics["reason"] = "insufficient_independent_wrist_masks"
            return None
        if len(singles) >= 2:
            max_single_area = max(fp_v.area_m2 for fp_v, _, _ in singles)
            bloat_ratio = fp_multi.area_m2 / max(max_single_area, 1e-6)
            misregistered = False
            if bloat_ratio >= max_bloat or p_cfg.get("require_view_agreement"):
                for i in range(len(singles)):
                    _, gi, ti = singles[i]
                    ai = int(np.count_nonzero(gi))
                    for j in range(i + 1, len(singles)):
                        _, gj, tj = singles[j]
                        aj = int(np.count_nonzero(gj))
                        ov = float(np.count_nonzero(gi & gj)) / float(max(1, min(ai, aj)))
                        if ov < min_ov and not p_cfg.get("require_view_agreement"):
                            continue
                        shared_fov = ti & tj
                        gi_s = gi & shared_fov
                        gj_s = gj & shared_fov
                        ni_s = int(np.count_nonzero(gi_s))
                        nj_s = int(np.count_nonzero(gj_s))
                        if ni_s < 20 or nj_s < 20:
                            if p_cfg.get("require_view_agreement"):
                                if diagnostics is not None:
                                    diagnostics["reason"] = "insufficient_shared_wrist_support"
                                return None
                            continue
                        vi_s, ui_s = np.nonzero(gi_s)
                        vj_s, uj_s = np.nonzero(gj_s)
                        ci_s = np.array([u_min + float(np.mean(ui_s)) * res_m, v_min + float(np.mean(vi_s)) * res_m])
                        cj_s = np.array([u_min + float(np.mean(uj_s)) * res_m, v_min + float(np.mean(vj_s)) * res_m])
                        sep_shared = float(np.linalg.norm(ci_s - cj_s))
                        if diagnostics is not None:
                            diagnostics.update(shared_centroid_gap_m=sep_shared, max_registration_gap_m=max_reg_sep,
                                               cameras=[singles[i][0].camera, singles[j][0].camera])
                        if p_cfg.get("require_view_agreement"):
                            # A tilted view can agree at the center and still place a
                            # hem below the table. Check the outer depth residuals too.
                            dz = float(np.percentile(np.abs(height_grids[i][shared_fov] - height_grids[j][shared_fov]), 90))
                            if diagnostics is not None:
                                diagnostics.update(shared_height_gap_p90_m=dz, shared_cells=int(shared_fov.sum()))
                            if not dz < max_reg_sep:
                                misregistered = True
                                break
                        if not sep_shared < max_reg_sep:
                            misregistered = True
                            break
                    if misregistered:
                        break
            if misregistered:
                if p_cfg.get("require_view_agreement"):
                    if diagnostics is not None:
                        diagnostics["reason"] = "wrist_registration_disagreement"
                    return None
                singles.sort(key=lambda item: (-float(item[0].rectangularity), -float(item[0].area_m2)))
                return singles[0][0]

    if p_cfg.get("require_view_agreement"):
        coverage = _wrist_frame_coverage(fp_multi, contributors, float(p_cfg["max_edge_error_m"]), res_m)
        if diagnostics is not None:
            diagnostics["wrist_perimeter_coverage"] = coverage
        if coverage < 1.0:
            if diagnostics is not None:
                diagnostics["reason"] = "wrist_frame_clips_hem"
            return None

        # Keep the fitted pose and independent registration masks unchanged.
        # Contact support needs the local hem, including measured strips the
        # shape estimator removed while smoothing the overall rectangle.
        support = _measured_hem_mask(
            component, iv[outline], iu[outline], heights[outline],
            max_height_m=float(p_cfg["max_edge_error_m"]), min_density=float(p_cfg["min_cloth_cell_density"]),
        )
        restored = int(np.count_nonzero(support & ~component))
        if diagnostics is not None:
            diagnostics["restored_hem_cells"] = restored
        if restored:
            contours, _ = cv2.findContours(support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            pixels = max(contours, key=cv2.contourArea).reshape(-1, 2)
            contour = (pixels * res_m + [u_min, v_min]).astype(np.float32)
            fp_multi = replace(fp_multi, contour_2d=contour)

    return fp_multi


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
            cv2.fillConvexPoly(sm, poly, (255,))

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
            cv2.fillConvexPoly(patch_mask, np.round(hull).astype(np.int32), (255,))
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
            cv2.fillConvexPoly(sm_all, pts, (255,))
            if item["part_type"] == "pad":
                cv2.fillConvexPoly(sm_pad, pts, (255,))
        return sm_all, sm_pad

    def grasp_heights(
        self,
        frame: Mapping[str, Any],
        palms: tuple[np.ndarray, np.ndarray],
        openings: tuple[float, float],
        points_base: np.ndarray,
        params: Mapping[str, Any],
    ) -> list[float | None]:
        """Measure visible cloth near each grasp in the table frame, excluding both hands."""
        camera, depth = frame.get("camera"), frame.get("depth")
        if camera is None or depth is None or depth.shape != frame["rgb"].shape[:2]:
            return [None, None]
        mask = np.zeros_like(depth, dtype=np.uint8)
        for palm, opening in zip(palms, openings):
            hand, _ = self._build_self_masks(camera, palm, opening)
            mask |= hand
        cloth = self._segment_cloth(frame["rgb"], mask)
        z_hi = float(params.get("perception", {}).get("depth_z_range_m", (0.15, 2.20))[1])
        xyz, _ = camera.backproject_depth_to_base(depth, mask=cloth, stride=1, z_range_m=(0.05, z_hi))
        xy = self.table_plane.base_to_table_2d(xyz)
        heights = self.table_plane.height_above(xyz)
        cfg = params["verification"]
        radius = float(cfg["cloth_patch_radius_m"])
        minimum = int(cfg["min_cloth_samples"])
        result: list[float | None] = []
        for center in self.table_plane.base_to_table_2d(points_base):
            local = heights[np.linalg.norm(xy - center, axis=1) <= radius]
            # Use the same robust statistic on both captures. A handful of
            # stray depth pixels must never count as a grasp.
            result.append(float(np.median(local)) if len(local) >= minimum else None)
        return result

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
    detector: WristHemDetector,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    grasp_points_base: np.ndarray,
    nips_base: np.ndarray,
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Require matching RGB-D cloth evidence at both hands in distinct captures.

    Prefers a single camera observing both hands (e.g. calibrated ``base``), and
    falls back to combining per-hand evidence across calibrated wrist cameras
    (``left_arm`` for hand 0, ``right_arm`` for hand 1) on wrist-only stations.
    """
    min_lift = float(params["verification"]["min_proof_lift_m"])
    radius = float(params["verification"]["cloth_patch_radius_m"])
    nip_heights = detector.table_plane.height_above(nips_base)
    evidence: list[str] = []
    per_cam_points: dict[str, dict[int, dict[str, Any]]] = {}
    for name in ("base", "left_arm", "right_arm"):
        first = before["cams"].get(name)
        last = after["cams"].get(name)
        if not first or not last:
            continue
        t0 = first["meta"].get("capture_us")
        t1 = last["meta"].get("capture_us")
        if t0 is None or t1 is None or t1 <= t0:
            continue
        baseline = detector.grasp_heights(first, before["palms"], before["openings"], grasp_points_base, params)
        lifted = detector.grasp_heights(last, after["palms"], after["openings"], nips_base, params)
        cam_pts: dict[int, dict[str, Any]] = {}
        for i, (low, high) in enumerate(zip(baseline, lifted)):
            if low is None or high is None:
                continue
            delta = high - low
            ok = delta >= min_lift and high >= min_lift and abs(high - nip_heights[i]) <= radius
            cam_pts[i] = {"index": i, "ok": bool(ok), "lift_m": round(delta, 4), "camera": name}
        if cam_pts:
            per_cam_points[name] = cam_pts
        evidence.append(name)

    merger = _import_evidence_merger()
    if merger is not None:
        combined = merger(
            per_cam_points,
            camera_order=("base", "left_arm", "right_arm"),
            hand_preferences=(("base", "left_arm", "right_arm"), ("base", "right_arm", "left_arm")),
            prefer_single_camera="base",
        )
        if combined is not None:
            return combined
        return {"ok": False, "reason": "insufficient_rgbd_cloth_evidence", "cameras": evidence}

    # Fallback when SDK change merger is unavailable.
    for name in ("base", "left_arm", "right_arm"):
        cam_pts = per_cam_points.get(name, {})
        if len(cam_pts) == 2 and (name == "base" or all(pt["ok"] for pt in cam_pts.values())):
            points = [cam_pts[0], cam_pts[1]]
            return {"ok": all(pt["ok"] for pt in points), "camera": name, "points": points}
    hand_prefs = (("base", "left_arm", "right_arm"), ("base", "right_arm", "left_arm"))
    merged: list[dict[str, Any]] = []
    used_cams: list[str] = []
    for hand_idx, prefs in enumerate(hand_prefs):
        for cname in prefs:
            cand = per_cam_points.get(cname, {}).get(hand_idx)
            if cand is not None:
                merged.append(cand)
                if cname not in used_cams:
                    used_cams.append(cname)
                break
    if len(merged) == 2:
        return {"ok": all(pt["ok"] for pt in merged), "camera": "+".join(used_cams), "points": merged}
    return {"ok": False, "reason": "insufficient_rgbd_cloth_evidence", "cameras": evidence}


def refine_grasp_at_hover(
    *,
    detector: WristHemDetector,
    cams: Mapping[str, dict[str, Any]],
    palms: tuple[np.ndarray, np.ndarray],
    openings: tuple[float, float],
    left_target_base: np.ndarray,
    right_target_base: np.ndarray,
    travel_dir_base: np.ndarray,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Measure the cloth edge right below each wrist camera at hover and return bounded XY/Z corrections."""
    pk = params.get("pickup", {})
    max_xy_m = max(0.0, float(pk.get("hover_refine_max_xy_m", 0.04)))
    max_z_m = max(0.0, float(pk.get("hover_refine_max_z_m", 0.025)))
    min_samples = max(12, int(params.get("verification", {}).get("min_cloth_samples", 12)))
    search_r = max(0.08, 2.5 * max_xy_m)
    plane = detector.table_plane
    n_hat = plane.normal

    t_vec = np.asarray(travel_dir_base, dtype=np.float64).reshape(3)
    t_vec = t_vec - float(t_vec @ n_hat) * n_hat
    t_norm = float(np.linalg.norm(t_vec))
    t_hat = t_vec / t_norm if t_norm > 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    e_vec = np.cross(n_hat, t_hat)
    e_norm = float(np.linalg.norm(e_vec))
    e_hat = e_vec / e_norm if e_norm > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)

    deltas = [np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)]
    side_reports: dict[str, dict[str, Any]] = {}
    targets = (
        ("left", "left_arm", np.asarray(left_target_base, dtype=np.float64).reshape(3)),
        ("right", "right_arm", np.asarray(right_target_base, dtype=np.float64).reshape(3)),
    )

    for idx, (side_name, cam_name, target_pt) in enumerate(targets):
        frame = cams.get(cam_name)
        if not frame or frame.get("camera") is None or frame.get("depth") is None:
            side_reports[side_name] = {"applied": False, "reason": "no_wrist_rgbd"}
            continue
        camera = frame["camera"]
        rgb = frame["rgb"]
        depth = frame["depth"]
        if depth.shape != rgb.shape[:2]:
            side_reports[side_name] = {"applied": False, "reason": "depth_shape_mismatch"}
            continue

        self_mask = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for palm, opening in zip(palms, openings):
            hand, _ = detector._build_self_masks(camera, palm, opening)
            self_mask |= hand
        cloth_mask = detector._segment_cloth(rgb, self_mask)
        if int(np.count_nonzero(cloth_mask)) < min_samples:
            side_reports[side_name] = {"applied": False, "reason": "no_cloth_visible", "camera": cam_name}
            continue

        xyz, uv = camera.backproject_depth_to_base(depth, mask=cloth_mask, stride=2, z_range_m=(0.05, 0.90))
        if len(xyz) < min_samples:
            side_reports[side_name] = {"applied": False, "reason": "insufficient_cloth_depth", "camera": cam_name}
            continue

        heights = plane.height_above(xyz)
        rel = xyz - target_pt[None, :]
        along_t = rel @ t_hat
        along_e = rel @ e_hat
        near = (np.hypot(along_t, along_e) <= search_r) & (heights >= -0.025) & (heights <= 0.06)
        if int(np.count_nonzero(near)) < min_samples:
            side_reports[side_name] = {"applied": False, "reason": "no_cloth_near_target", "camera": cam_name}
            continue

        loc_t = along_t[near]
        loc_e = along_e[near]
        loc_h = heights[near]
        loc_uv = uv[near]

        # Detect the leading cloth edge along travel_dir (low percentile) and verify it is unclipped in FOV.
        h_img, w_img = rgb.shape[:2]
        edge_t = float(np.percentile(loc_t, 10))
        edge_band = np.abs(loc_t - edge_t) <= 0.012
        edge_uv = loc_uv[edge_band] if np.any(edge_band) else loc_uv
        border_px = 6.0
        unclipped_frac = float(
            np.mean(
                (edge_uv[:, 0] > border_px)
                & (edge_uv[:, 0] < w_img - border_px)
                & (edge_uv[:, 1] > border_px)
                & (edge_uv[:, 1] < h_img - border_px)
            )
        )

        # Lateral shift along the cloth edge is disabled by default so inward wrist-FOV
        # cloth bias never pulls a wrist across the torso into self-collision.
        delta_e = 0.0
        if bool(pk.get("hover_refine_allow_lateral", False)):
            e_lo, e_hi = float(np.percentile(loc_e, 5)), float(np.percentile(loc_e, 95))
            e_margin = 0.015
            if e_hi - e_lo >= 2.0 * e_margin:
                raw_e = float(np.clip(0.0, e_lo + e_margin, e_hi - e_margin))
            else:
                raw_e = 0.5 * (e_lo + e_hi)
            delta_e = float(np.clip(raw_e, -0.015, 0.015))

        delta_t = edge_t if unclipped_frac >= 0.5 else 0.0
        xy_vec = delta_t * t_hat + delta_e * e_hat
        xy_norm = float(np.linalg.norm(xy_vec))
        if xy_norm > max_xy_m and xy_norm > 1e-9:
            xy_vec = xy_vec * (max_xy_m / xy_norm)

        target_h = float(plane.height_above(target_pt.reshape(1, 3))[0])
        meas_h = float(np.median(loc_h[edge_band])) if np.any(edge_band) else float(np.median(loc_h))
        dz = float(np.clip(meas_h - target_h, -max_z_m, max_z_m))
        delta = xy_vec + dz * n_hat
        deltas[idx] = delta
        side_reports[side_name] = {
            "applied": True,
            "camera": cam_name,
            "samples": int(np.count_nonzero(near)),
            "edge_unclipped_frac": round(unclipped_frac, 3),
            "delta_t_mm": round(float(xy_vec @ t_hat) * 1000.0, 2),
            "delta_e_mm": round(float(xy_vec @ e_hat) * 1000.0, 2),
            "delta_z_mm": round(dz * 1000.0, 2),
            "delta_base": [round(float(v), 5) for v in delta],
        }

    applied_any = any(r.get("applied") for r in side_reports.values())
    return deltas[0], deltas[1], {"applied": applied_any, "sides": side_reports}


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

    if initial_area_m2 is None or not math.isfinite(initial_area_m2) or initial_area_m2 <= 0.0:
        return {"ok": False, "reason": "missing_initial_towel_area"}
    area_ratio = float(fp2.area_m2 / initial_area_m2)
    # Half and quarter acceptance bands must never intersect, even on a relaxed replay.
    area_tol = min(area_tol, 0.12)
    area_ok = all(abs(fp.area_m2 / initial_area_m2 - expected_area_ratio) <= area_tol for fp in (fp1, fp2))
    rect_ok = all(fp.rectangularity >= min_rect for fp in (fp1, fp2))
    aspect_ok = all(fp.aspect_ratio <= max_aspect for fp in (fp1, fp2))
    ok = settled and area_ok and rect_ok and aspect_ok
    reasons = []
    if not settled:
        reasons.append(f"unsettled_drift_{max_corner_drift_m * 1000:.1f}mm")
    if not area_ok:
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
        "area_ratio": round(area_ratio, 4),
        "expected_area_ratio": round(float(expected_area_ratio), 4),
        "rectangularity": round(fp2.rectangularity, 4),
        "aspect_ratio": round(fp2.aspect_ratio, 4),
    }


def calibrate_table_from_cams(
    cams: Mapping[str, dict[str, Any]],
    params: Mapping[str, Any],
) -> tuple[TablePlane | None, str]:
    """Fit tabletop plane across calibrated RGB-D cameras (base -> multi-wrist -> single -> optional fallback)."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    preferred = tuple(p_cfg.get("table_plane_cameras", ("base", "left_arm", "right_arm")))
    paired = params.get("mode") == "observe_only"
    if paired:
        preferred = ("left_arm", "right_arm")
    allow_narrow = not paired and bool(p_cfg.get("allow_narrow_plane_support", False))
    errors: list[str] = []
    tried: set[str] = set()

    if "base" in preferred:
        b = cams.get("base")
        if b is None:
            errors.append("base:missing")
        elif b.get("camera") is None:
            errors.append("base:uncalibrated")
        elif b.get("depth") is None:
            errors.append("base:no_depth")
        else:
            tried.add("base")
            try:
                pl = fit_tabletop_plane(b["depth"], b["camera"], params)
                if pl.broad_support or allow_narrow:
                    return pl, ""
                errors.append("base:narrow_plane_support")
            except Exception as exc:
                errors.append(f"base:{exc}")

    rgbd = [
        (cams[c]["camera"], cams[c]["depth"])
        for c in preferred
        if cams.get(c) and cams[c].get("camera") is not None and cams[c].get("depth") is not None
    ]
    if len(rgbd) >= 2:
        try:
            pl = fit_tabletop_plane_multi(rgbd, params)
            if paired and set(pl.camera.split("+")) != set(preferred):
                return None, "both_wrists_must_support_plane"
            if pl.broad_support or allow_narrow:
                return pl, ""
            errors.append(f"{pl.camera}:narrow_plane_support")
        except Exception as exc:
            errors.append(f"multi:{exc}")

    if paired:
        return None, "; ".join(errors) or "paired_wrist_depth_required"

    for c in preferred:
        if c in tried:
            continue
        entry = cams.get(c)
        if not entry:
            errors.append(f"{c}:missing")
            continue
        if entry.get("camera") is None or entry.get("depth") is None:
            if c != "base":
                errors.append(f"{c}:{'uncalibrated' if entry.get('camera') is None else 'no_depth'}")
            continue
        try:
            pl = fit_tabletop_plane(entry["depth"], entry["camera"], params)
            if pl.broad_support or allow_narrow:
                return pl, ""
            errors.append(f"{c}:narrow_plane_support")
        except Exception as exc:
            errors.append(f"{c}:{exc}")

    if bool(p_cfg.get("allow_rgb_only_fallback_plane", False)):
        fb = p_cfg.get("fallback_table_plane")
        if isinstance(fb, Mapping) and "origin" in fb and "normal" in fb:
            return TablePlane(
                origin=np.asarray(fb["origin"], dtype=np.float64).reshape(3),
                normal=geom.unit_vec3(fb["normal"]),
                mad_m=0.0,
                inlier_fraction=1.0,
                span_major_m=1.0,
                span_minor_m=1.0,
                broad_support=True,
                camera="fallback",
                source="configured_rgb_only_fallback",
            ), ""
    return None, "; ".join(errors) if errors else "no_rgbd_camera_with_depth"


def segment_towel_from_cams(
    cams: Mapping[str, dict[str, Any]],
    table_plane: TablePlane,
    profile: Any,
    palms: tuple[np.ndarray, np.ndarray],
    openings: tuple[float, float],
    params: Mapping[str, Any],
    workspace_xy: tuple[tuple[float, float], tuple[float, float]] | None,
    diagnostics: dict[str, Any] | None = None,
) -> TowelFootprint | None:
    """Segment towel from best calibrated view (base -> fused dual wrists -> single wrist)."""
    geom = _load_geometry()
    p_cfg = params.get("perception", {})
    preferred = tuple(p_cfg.get("localize_cameras", ("base", "left_arm", "right_arm")))
    margin_px = float(p_cfg.get("self_mask_margin_px", 3.0))

    def _masks(cam: CameraModel, rgb: np.ndarray) -> list[dict[str, Any]]:
        return [
            poly
            for palm, op in zip(palms, openings)
            for poly in geom.project_self_mask_polygons(
                profile,
                op,
                palm_se3_in_base=palm,
                camera_to_base_se3=cam.camera_to_base,
                k_mat=cam.k_mat,
                distortion=cam.distortion,
                distortion_model=cam.distortion_model,
                image_hw=rgb.shape[:2],
                margin_px=margin_px,
            )
        ]

    require_agreement = p_cfg.get("require_view_agreement", False)
    base_fp = None
    if "base" in preferred and cams.get("base") and cams["base"].get("camera") is not None:
        b = cams["base"]
        base_fp = segment_towel_on_table(
            b["rgb"], b.get("depth"), b["camera"], table_plane, params,
            self_mask_polys=_masks(b["camera"], b["rgb"]), workspace_xy=workspace_xy,
        )
        if base_fp is not None and not require_agreement:
            return base_fp

    views: list[dict[str, Any]] = [
        {
            "rgb": cams[c]["rgb"],
            "depth": cams[c].get("depth"),
            "camera": cams[c]["camera"],
            "self_mask_polys": _masks(cams[c]["camera"], cams[c]["rgb"]),
        }
        for c in preferred
        if c != "base" and cams.get(c) and cams[c].get("camera") is not None
    ]
    if len(views) >= 2:
        fp_m = segment_towel_multi_camera(views, table_plane, params, workspace_xy=workspace_xy, diagnostics=diagnostics)
        if require_agreement:
            if fp_m is None:
                return None
            if base_fp is not None:
                delta = max(float(np.linalg.norm(base_fp.corners_base[k] - v)) for k, v in fp_m.corners_base.items())
                if delta > float(p_cfg["max_edge_error_m"]):
                    if diagnostics is not None:
                        diagnostics.update(reason="base_wrist_disagreement", max_corner_gap_m=delta)
                    return None
                return base_fp
            return replace(fp_m, rgb_corners_base=wrist_rgb_corners(fp_m, views, table_plane, params))
        if fp_m is not None:
            return fp_m
    if require_agreement:
        if base_fp is None and diagnostics is not None:
            diagnostics["reason"] = "missing_calibrated_views"
        return base_fp
    for v in views:
        fp = segment_towel_on_table(
            v["rgb"], v.get("depth"), v["camera"], table_plane, params,
            self_mask_polys=v["self_mask_polys"], workspace_xy=workspace_xy,
        )
        if fp is not None:
            return fp
    return None


def verify_handoff_lift(
    cams: Mapping[str, dict[str, Any]],
    palms: tuple[np.ndarray, np.ndarray],
    openings: tuple[float, float],
    nips: np.ndarray,
    profile: Any,
    appearance: ClothAppearance,
    table_plane: TablePlane,
    params: Mapping[str, Any],
) -> list[bool]:
    """Check whether calibrated RGB-D views confirm lifted cloth matching ``appearance`` at both hands."""
    det = WristHemDetector(profile, appearance, table_plane, params)
    nip_h = table_plane.height_above(nips)
    min_lift = float(params["verification"]["min_proof_lift_m"])
    radius = float(params["verification"]["cloth_patch_radius_m"])
    verified = [False, False]
    for cam in cams.values():
        for idx, (h, z) in enumerate(zip(det.grasp_heights(cam, palms, openings, nips, params), nip_h)):
            if h is not None and h >= min_lift and z >= min_lift and abs(h - z) <= radius:
                verified[idx] = True
        if all(verified):
            break
    return verified


def apply_pbvs_hem_reanchor(
    nom_l: np.ndarray,
    nom_r: np.ndarray,
    causal: CausalFeatureState,
    table_plane: TablePlane,
    params: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Apply bounded ``neon-v4-apex`` PBVS far-hem re-anchoring when wrist visual lock is valid."""
    f2 = params.get("fold2", {})
    if not causal.initialized or causal.x0_est is None or causal.confidence < float(f2.get("pbvs_min_confidence", 0.35)):
        return nom_l, nom_r, {"applied": False, "reason": "low_confidence_or_uninitialized"}
    max_s = float(f2.get("pbvs_max_correction_m", 0.030))
    nom_2d = table_plane.base_to_table_2d(np.vstack([nom_l, nom_r]))
    h_nom = table_plane.height_above(np.vstack([nom_l, nom_r]))
    yl, yr = float(nom_2d[0, 1]), float(nom_2d[1, 1])
    dy = (
        float(np.clip(float(causal.y_mid_est) - 0.5 * (yl + yr), -max_s, max_s))
        if (causal.y_mid_est is not None and causal.y_mid_update_count > 0)
        else 0.0
    )
    yl, yr = yl + dy, yr + dy
    dxl = float(np.clip(float(causal.x0_est) + float(causal.slope_est) * yl + float(f2.get("dx_rel_from_hem_l_m", -0.004037)) - float(nom_2d[0, 0]), -max_s, max_s))
    dxr = float(np.clip(float(causal.x0_est) + float(causal.slope_est) * yr + float(f2.get("dx_rel_from_hem_r_m", -0.005126)) - float(nom_2d[1, 0]), -max_s, max_s))
    adj_l = table_plane.table_2d_to_base(np.array([float(nom_2d[0, 0]) + dxl, yl]), height_m=float(h_nom[0]))
    adj_r = table_plane.table_2d_to_base(np.array([float(nom_2d[1, 0]) + dxr, yr]), height_m=float(h_nom[1]))
    return adj_l, adj_r, {
        "applied": True,
        "dx_l_mm": round(dxl * 1000.0, 2),
        "dx_r_mm": round(dxr * 1000.0, 2),
        "dy_mid_mm": round(dy * 1000.0, 2),
        "confidence": round(float(causal.confidence), 4),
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
