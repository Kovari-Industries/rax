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
    is_finite_number,
    pose_to_se3,
)

NEAR_M = 1e-6

# Evo v4.3 URDF camera body frames. "base" is the articulated head stream.
CAMERA_LINKS = {"base": "base_camera", "left_arm": "left_arm_camera", "right_arm": "right_arm_camera"}
# REP-103 optical (right, down, forward) vectors expressed in body (forward, left, up).
BODY_FROM_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)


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
    dist = np.asarray(distortion, dtype=np.float64).reshape(-1)
    sizes = {
        None: (0, 4, 5, 8, 12, 14),
        "none": (0,),
        "equidistant": (4,),
        "plumb_bob": (4, 5),
        "rational_polynomial": (8, 12, 14),
    }
    if dist.size not in sizes.get(distortion_model, ()) or not np.isfinite(dist).all():
        raise ValueError("Invalid OpenCV distortion coefficients")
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
    rays = cv2.undistortPoints(uv[:, None, :], k_mat, dist)[:, 0, :]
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
    k_mat = as_intrinsics(k)
    dist = np.asarray(distortion, dtype=np.float64)
    ray = cv2.undistortPoints(np.array([[[float(u), float(v)]]], dtype=np.float64), k_mat, dist)[0, 0]
    return np.array([float(ray[0]) * z_m, float(ray[1]) * z_m, z_m], dtype=np.float64)


def calibration_fields(data: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize saved intrinsics and the pinhole fields supplied by ``camera_geometry``."""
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


def camera_transform(calibration: Mapping[str, Any]) -> Any:
    """Return ``t_cam_from_world`` from calibration dict, inverting ``camera_to_base`` if present."""
    if calibration.get("t_cam_from_world") is not None:
        return calibration["t_cam_from_world"]
    pose = calibration.get("camera_to_base")
    if pose is None:
        return None
    # Evo reports the optical frame pose in base_link. Projection needs its inverse.
    return invert_se3(pose_to_se3(pose))


def _capture_fk(ctx: Any, frame: Mapping[str, Any], links: list[str], chains: list[str]) -> dict[str, Any]:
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
    if not required.issubset(joints) or not all(is_finite_number(v) for v in joints.values()):
        raise ValueError("Incomplete or invalid capture-time joint positions")
    result = ctx.value("evo_fk", joints=joints, links=links)
    if result.get("frame") != "base_link":
        raise ValueError("Expected FK poses in base_link")
    return result["poses"]


def camera_to_base(ctx: Any, observation: Mapping[str, Any], camera: str, *, source: str = "calibrated") -> dict[str, Any]:
    """Return T_base_from_optical for this exposure, in metres, with provenance.

    Calibrated mode reads only the saved Evo frame. Explicit CAD mode uses
    read-only FK at capture time for the v4.3 Waveshare mounting geometry.
    """
    if camera not in CAMERA_LINKS:
        raise ValueError("Expected the base, left_arm, or right_arm camera")
    frame = observation["cameras"][camera]
    if source == "calibrated":
        if (
            frame.get("geometry_validated") is not True
            or not frame.get("camera_to_base")
            or not frame.get("provenance")
        ):
            raise ValueError("Validated camera_to_base and its provenance are unavailable for this capture")
        transform = pose_to_se3(frame["camera_to_base"])
        provenance = frame["provenance"]
    elif source == "cad":
        if frame.get("serial") or frame.get("registered"):
            raise ValueError("The v4.3 Waveshare mount cannot be assumed for an external RGB-D camera")
        link = CAMERA_LINKS[camera]
        chain = "head" if camera == "base" else camera.split("_")[0]
        pose = _capture_fk(ctx, frame, [link], [chain])[link]
        transform = pose_to_se3(pose)
        transform[:3, :3] = transform[:3, :3] @ BODY_FROM_OPTICAL
        provenance = f"Evo v4.3 URDF {link}, nominal REP-103 optical axes"
    else:
        raise ValueError("Camera source must be calibrated or cad")
    return {
        "camera": camera,
        "capture_us": frame["capture_us"],
        "source": source,
        "provenance": provenance,
        "t_base_from_optical": transform.tolist(),
    }


def jaw_tip_fk(ctx: Any, observation: Mapping[str, Any], camera: str, side: str) -> dict[str, Any]:
    """Return the modelled jaw centre in base_link at this camera exposure, in metres."""
    if camera not in CAMERA_LINKS or side not in ("left", "right"):
        raise ValueError("Expected a head/wrist camera and left or right gripper")
    frame = observation["cameras"][camera]
    link = f"{side}_finger_tip"
    tip = as_vector(_capture_fk(ctx, frame, [link], [side])[link]["position"], 3)
    return {"link": link, "frame": "base_link", "capture_us": frame["capture_us"], "position_base_m": tip.tolist()}


def project_jaw_tip(
    ctx: Any,
    observation: Mapping[str, Any],
    camera: str,
    side: str,
    *,
    source: str = "calibrated",
) -> dict[str, Any]:
    """Project the URDF fingertip centre of the selected gripper in the raw capture.

    The fixed frame is the jaw centre at tip height. The model does not supply
    separate moving contact-pad positions. Pixels beyond the image are retained
    with ``in_bounds=False``. Behind-camera points have ``uv_px=None``.
    """
    extrinsic = camera_to_base(ctx, observation, camera, source=source)
    frame = calibration_fields(observation["cameras"][camera])
    model, distortion = frame.get("distortion_model"), frame.get("distortion")
    if frame.get("k") is None or distortion is None or model is None:
        raise ValueError("Projection needs intrinsics and a supported distortion model for the captured image")
    tip = jaw_tip_fk(ctx, observation, camera, side)
    projected = project_points_to_image(
        [tip["position_base_m"]],
        frame["k"],
        distortion=distortion,
        distortion_model=model,
        t_cam_from_world=invert_se3(extrinsic["t_base_from_optical"]),
        image_hw=(frame["height"], frame["width"]),
    )
    pixel = projected["uv_px"][0]
    return {
        **extrinsic,
        **tip,
        "depth_m": float(projected["depth_m"][0]),
        "uv_px": pixel.tolist() if np.isfinite(pixel).all() else None,
        "in_bounds": bool(projected["in_bounds"][0]),
    }
