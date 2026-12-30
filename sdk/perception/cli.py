"""Agent-facing workspace perception CLI (`python -m api.perception ...`).

Strictly communicates over ``RAX_MCP_SOCKET`` via ``..runtime.Context`` and reads
only observation files inside the agent workspace.
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import cv2
import numpy as np

from ..geometry import as_vector, pose_to_se3, triangulate, unit_vector
from .camera import (
    backproject_depth,
    backproject_pixel_window,
    calibration_fields,
    camera_transform,
    check_camera_model,
    intersect_pixels_with_plane,
    pixel_ray_in_base,
)
from .change import measure_background_compensated_change
from .overlay import render_geometry_overlay, render_table_geometry_overlay
from .plane import fit_dominant_plane, height_above_plane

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


def _confine_workspace(ws: Path) -> Path:
    resolved = ws.resolve()
    if __package__ and __package__.split(".")[0] == "api":
        # <workspace>/api/perception/cli.py -> parents[2] is <workspace>.
        resolved = _workspace_file(Path(__file__).resolve().parents[2], resolved)
    return resolved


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
    for meta_path in sorted(
        (_workspace_file(workspace, p) for p in frames_root.glob("*/meta.json")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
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
    check_camera_model(cam)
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
        from ..evo_wrist_capture import decode_evr1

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
        check_camera_model(meta)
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
                "serial",
                "evr_snapshot_path",
            )
            if k in meta
        }
    result: dict[str, Any] = {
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
                t_base_cam = pose_to_se3(cam["camera_to_base"])
                points = []
                for u, v in pixels:
                    try:
                        p_cam = backproject_pixel_window(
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


def _json_object(workspace: Path, value: str) -> dict[str, Any]:
    raw = value if value.lstrip().startswith("{") else _workspace_file(workspace, value).read_text()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def cli_overlay(args: argparse.Namespace, context_factory: Any) -> dict[str, Any]:
    """Load calibration and geometry locally. Open a session only for missing data or FK."""
    ws = _confine_workspace(args.workspace)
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

        observation: dict[str, Any] = {}
        cam: dict[str, Any] = {}
        if args.obs:
            if not args.camera:
                raise ValueError("--obs requires --camera")
            saved = _find_saved_observation(ws, args.obs)
            observation = saved if saved is not None else session().value("evo_history", observation_id=args.obs)
            cam = observation["cameras"][args.camera]
            calibration = {**calibration_fields(cam), **calibration_fields(calibration)}
            image_path = _workspace_file(ws, cam["path"])
        else:
            image_path = _workspace_file(ws, args.image)
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        wants_base = bool(args.links) or frame == "base_link"
        calibration = calibration_fields(calibration)
        need_intrinsics = calibration.get("k") is None
        need_pose = wants_base and camera_transform(calibration) is None
        if args.obs and (need_intrinsics or need_pose):
            live = session().value(
                "evo_camera_geometry",
                camera=args.camera,
                capture_us=cam["capture_us"],
                width=image.shape[1],
                height=image.shape[0],
            )
            live = calibration_fields(live)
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
            sizes = {
                "equidistant": (4,),
                "plumb_bob": (4, 5),
                "rational_polynomial": (8, 12, 14),
                "none": (0,),
            }
            if len(calibration.get("distortion", ())) not in sizes.get(model, ()):
                raise ValueError(f"Unsupported distortion model or coefficients: {model}")
        for key, size in (("width", image.shape[1]), ("height", image.shape[0])):
            if key in calibration and calibration[key] != size:
                raise ValueError(f"Image {key} differs from calibration")
        transform = None if frame == "optical" else camera_transform(calibration)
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
            image,
            calibration["k"],
            distortion=calibration.get("distortion", ()),
            distortion_model=model,
            t_cam_from_world=transform,
            brighten_alpha=args.brighten,
            brighten_beta=0 if args.brighten == 1 else 12,
            **geometry,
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


def _parse_xyz(token: str) -> list[float]:
    parts = token.split(",")
    if len(parts) != 3:
        raise ValueError(f"Expected 3D vector 'x,y,z', got {token!r}")
    vals = [float(p) for p in parts]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError(f"Non-finite 3D coordinates: {token!r}")
    return vals


def _load_calibrated_camera(
    ctx: Any | None,
    workspace: Path,
    obs_id: str,
    camera: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load validated intrinsics and ``camera_to_base`` from a saved observation (RGB-only safe)."""
    obs = _resolve_observation(ctx, workspace, obs_id)
    cameras = obs.get("cameras") or {}
    if camera not in cameras:
        raise ValueError(f"Camera {camera!r} missing from observation {obs.get('observation_id', obs_id)!r}")
    cam = calibration_fields(cameras[camera])
    if (cam.get("k") is None or cam.get("camera_to_base") is None) and ctx is not None:
        live = calibration_fields(
            ctx.value(
                "evo_camera_geometry",
                camera=camera,
                capture_us=cam["capture_us"],
                width=cam.get("width"),
                height=cam.get("height"),
            )
        )
        for key in ("k", "distortion", "distortion_model", "camera_to_base", "geometry_validated"):
            if cam.get(key) is None and live.get(key) is not None:
                cam[key] = live[key]
    if cam.get("k") is None or cam.get("camera_to_base") is None:
        raise ValueError(f"Camera {camera!r} missing intrinsics 'k' or calibrated 'camera_to_base'")
    if cam.get("geometry_validated") is False:
        raise ValueError(f"Camera {camera!r} geometry is not validated")
    return obs, cam


def cli_ray_plane(
    ctx: Any | None,
    *,
    obs_id: str,
    camera: str,
    pixels: Sequence[tuple[str, list[float]]],
    workspace: Path,
    plane_point: Sequence[float] | None = None,
    plane_normal: Sequence[float] | None = None,
    plane_z: float | None = None,
    fit_depth_plane: bool = False,
    stride: int = 4,
    z_range_m: tuple[float, float] = (0.10, 0.55),
) -> dict[str, Any]:
    """Intersect labeled camera pixels with a measured 3-D plane in ``base_link`` (RGB-only or RGB-D)."""
    if not pixels:
        raise ValueError("Provide at least one --pixels [label:]u,v entry")
    obs, cam = _load_calibrated_camera(ctx, workspace, obs_id, camera)
    plane_meta: dict[str, Any] = {}
    if fit_depth_plane:
        _, depth, rgbd_cam = _load_camera_rgbd(workspace, obs, camera)
        pts, _, _ = backproject_depth(
            depth,
            rgbd_cam["k"],
            depth_scale_m=float(rgbd_cam["depth_scale_m"]),
            distortion=rgbd_cam.get("distortion", ()),
            stride=int(stride),
            z_range_m=z_range_m,
        )
        fit = fit_dominant_plane(pts)
        t_bc = pose_to_se3(cam["camera_to_base"])
        origin_b = t_bc[:3, :3] @ np.asarray(fit["origin"], dtype=np.float64) + t_bc[:3, 3]
        normal_b = t_bc[:3, :3] @ np.asarray(fit["normal"], dtype=np.float64)
        if normal_b[2] < 0.0:
            normal_b = -normal_b
        p_pt = origin_b
        p_norm = unit_vector(normal_b, 3)
        plane_meta = {
            "source": "fitted_depth_plane",
            "mad_m": fit["mad_m"],
            "inlier_count": fit["inlier_count"],
            "broad_support": fit["broad_support"],
            "warnings": fit["warnings"],
        }
    elif plane_z is not None:
        if not math.isfinite(float(plane_z)):
            raise ValueError("plane_z must be finite")
        p_pt = np.array([0.0, 0.0, float(plane_z)], dtype=np.float64)
        p_norm = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        plane_meta = {"source": "horizontal_plane_z"}
    elif plane_point is not None and plane_normal is not None:
        p_pt = as_vector(plane_point, 3)
        p_norm = unit_vector(plane_normal, 3)
        plane_meta = {"source": "explicit_plane"}
    else:
        raise ValueError("Specify --plane-z, --plane-point with --plane-normal, or --fit-depth-plane")

    points = intersect_pixels_with_plane(
        pixels,
        cam["k"],
        cam["camera_to_base"],
        p_pt,
        p_norm,
        distortion=cam.get("distortion", ()),
        distortion_model=cam.get("distortion_model"),
        capture_us=int(cam.get("capture_us") or 1),
        verified_on_surface=True,
    )
    return {
        "ok": all(bool(pt.get("ok")) for pt in points),
        "observation_id": obs.get("observation_id", obs_id),
        "camera": camera,
        "frame": "base_link",
        "plane": {
            "point": [float(x) for x in p_pt.tolist()],
            "normal": [float(x) for x in p_norm.tolist()],
            **plane_meta,
        },
        "points": points,
    }


def cli_triangulate(
    ctx: Any | None,
    *,
    obs1: str,
    camera1: str,
    pixel1: Sequence[float],
    obs2: str,
    camera2: str,
    pixel2: Sequence[float],
    workspace: Path,
    max_skew_s: float = 0.1,
    max_residual_m: float = 0.02,
    min_angle_rad: float = 0.05,
) -> dict[str, Any]:
    """Triangulate one matching feature across two calibrated RGB views or poses in ``base_link``."""
    o1, cam1 = _load_calibrated_camera(ctx, workspace, obs1, camera1)
    o2, cam2 = _load_calibrated_camera(ctx, workspace, obs2, camera2)
    ray1 = pixel_ray_in_base(
        pixel1,
        cam1["k"],
        cam1["camera_to_base"],
        distortion=cam1.get("distortion", ()),
        distortion_model=cam1.get("distortion_model"),
        capture_us=int(cam1.get("capture_us") or 1),
    )
    ray2 = pixel_ray_in_base(
        pixel2,
        cam2["k"],
        cam2["camera_to_base"],
        distortion=cam2.get("distortion", ()),
        distortion_model=cam2.get("distortion_model"),
        capture_us=int(cam2.get("capture_us") or 1),
    )
    hit = triangulate(
        ray1,
        ray2,
        max_skew_s=float(max_skew_s),
        max_residual_m=float(max_residual_m),
        min_angle_rad=float(min_angle_rad),
    )
    return {
        "ok": True,
        "frame": "base_link",
        "obs1": o1.get("observation_id", obs1),
        "camera1": camera1,
        "pixel1": [float(pixel1[0]), float(pixel1[1])],
        "obs2": o2.get("observation_id", obs2),
        "camera2": camera2,
        "pixel2": [float(pixel2[0]), float(pixel2[1])],
        "position": list(hit["position"]),
        "residual_m": float(hit["residual_m"]),
        "capture_us": int(hit["capture_us"]),
        "geometry_source": hit["geometry_source"],
    }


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
        t_base_cam = pose_to_se3(cam["camera_to_base"])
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
    workspace = _confine_workspace(workspace)
    if not camera:
        raise ValueError("A camera is required for a saved tabletop overlay")
    output_path = _workspace_file(workspace, output_path)
    obs = _resolve_observation(ctx, workspace, obs_id)
    bgr, depth, cam = _load_camera_rgbd(workspace, obs, camera)
    if calibration_fields(cam).get("distortion_model") not in (None, "", "plumb_bob", "rational_polynomial"):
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
            cam_map[label] = backproject_pixel_window(depth, cam["k"], distortion, depth_scale, u, v, radius=radius)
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
    from ..vision import Sam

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


def cli_dynamics(
    ctx: Any,
    *,
    side: str,
    action_id: str | None = None,
    link: str | None = None,
) -> dict[str, Any]:
    from ..dynamics_impedance import (
        ActuatorImpedanceConfig,
        compute_task_impedance,
        jetson105_default,
        native_impedance_matrix,
        predict_gravity_sag,
    )
    from ..evo import arm_joints, finite_difference_jacobian

    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    caps = ctx.value("evo_capabilities")
    raw_tools = caps.get("tools", ())
    tool_names = {t["name"] if isinstance(t, dict) else t for t in raw_tools}

    summary: dict[str, Any] = {"ok": True, "side": side, "frame": "base_link"}
    if "evo_dynamics" in tool_names:
        args: dict[str, Any] = {"side": side}
        if action_id:
            args["action_id"] = action_id
        if link:
            args["link"] = link
        dyn = dict(ctx.value("evo_dynamics", **args))
        summary["source"] = "evo_dynamics"
        if dyn.get("frame"):
            summary["frame"] = dyn["frame"]
        raw_tau = dyn.get("gravity_nm") if dyn.get("gravity_nm") is not None else dyn.get("tau_gravity")
        if raw_tau is not None:
            summary["gravity_nm"] = [round(float(v), 4) for v in raw_tau]
        raw_wrench = dyn.get("wrench_base")
        if raw_wrench is None and isinstance(dyn.get("external_wrench"), dict):
            raw_wrench = dyn["external_wrench"].get("wrench_base")
        if raw_wrench is not None:
            summary["wrench_base"] = [round(float(v), 4) for v in raw_wrench]
        for extra_key in (
            "gain_source",
            "geometry_gain_source",
            "telemetry_stamp_us",
            "micro_dynamics",
            "normal_force_n",
            "force_uncertainty_n",
            "contact_detected",
        ):
            if extra_key in dyn and dyn[extra_key] is not None:
                summary[extra_key] = dyn[extra_key]

        native_source = str(dyn.get("geometry_gain_source") or dyn.get("gain_source") or "evo_dynamics")
        fallback_config = ActuatorImpedanceConfig.from_evo_dynamics(side, dyn) or jetson105_default(side)
        jac = np.asarray(dyn["jacobian_6x7"], dtype=float) if "jacobian_6x7" in dyn else None

        stiffness = native_impedance_matrix(dyn, "translational_stiffness", 3)
        if stiffness is not None:
            summary["stiffness_n_m"] = [round(float(v), 2) for v in np.diag(stiffness)]
            summary["stiffness_source"] = native_source
        elif jac is not None:
            damping = float(dyn.get("compliance_regularizer", 1e-5))
            imp = compute_task_impedance(jac, fallback_config, damping=damping)
            summary["stiffness_n_m"] = [round(float(v), 2) for v in np.diag(imp["K_trans"])]
            summary["stiffness_source"] = f"offline_estimate:{fallback_config.source}"

        native_sag = dyn.get("gravity_sag")
        if (
            isinstance(native_sag, dict)
            and isinstance(native_sag.get("cartesian_mm"), (list, tuple))
            and len(native_sag["cartesian_mm"]) >= 3
            and all(isinstance(v, (int, float)) and np.isfinite(float(v)) for v in native_sag["cartesian_mm"][:3])
        ):
            summary["sag_mm"] = [round(float(v), 3) for v in native_sag["cartesian_mm"][:3]]
            summary["sag_source"] = native_source
        elif jac is not None and raw_tau is not None:
            sag = predict_gravity_sag(jac, np.asarray(raw_tau, dtype=float), fallback_config)
            summary["sag_mm"] = [round(float(v), 3) for v in sag["sag_mm"]]
            summary["sag_source"] = f"offline_estimate:{fallback_config.source}"
        return summary

    # Fallback when native evo_dynamics is not advertised: FK finite-difference Jacobian.
    config = jetson105_default(side)
    status = ctx.value("evo_status")
    positions = status["state"]["positions"]
    target_link = link or f"{side}_palm"

    def _fk(q: dict[str, float]) -> dict[str, Any]:
        return ctx.value("evo_fk", joints=q, links=[target_link])["poses"]

    jac = finite_difference_jacobian(_fk, positions, side, link=target_link)
    imp = compute_task_impedance(jac, config)
    summary.update(
        source="finite_difference_fk",
        joint_names=list(arm_joints(side)),
        stiffness_n_m=[round(float(v), 2) for v in np.diag(imp["K_trans"])],
        stiffness_source=f"offline_estimate:{config.source}",
        gravity_nm=None,
        sag_mm=None,
        sag_source=None,
    )
    return summary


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
    overlay.add_argument("--pixels", nargs="*", default=(), help="Labeled image pixels '[label:]u,v' to back-project")
    overlay.add_argument("--points-cam", nargs="*", default=(), help="Labeled camera-frame 3D points '[label:]x,y,z'")
    overlay.add_argument("--points-base", nargs="*", default=(), help="Labeled base_link 3D points '[label:]x,y,z'")
    overlay.add_argument("--radius", type=int, default=2, help="Depth median window radius for --pixels (default 2)")
    overlay.add_argument("--stride", type=int, default=4)
    overlay.add_argument("--z-min", type=float, default=0.10)
    overlay.add_argument("--z-max", type=float, default=0.55)
    overlay.add_argument("--grid-extent-m", type=float, default=0.16)
    overlay.add_argument("--grid-step-m", type=float, default=0.04)

    p_plane = sub.add_parser("plane-fit", help="Fit dominant 3D support plane from a saved RGB-D observation.")
    p_plane.add_argument("--obs", required=True, help="Observation ID or frame_id")
    p_plane.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_plane.add_argument("--workspace", type=Path, default=Path.cwd(), help="Agent workspace directory")
    p_plane.add_argument("--stride", type=int, default=4)
    p_plane.add_argument("--z-min", type=float, default=0.10)
    p_plane.add_argument("--z-max", type=float, default=0.55)

    p_rp = sub.add_parser(
        "ray-plane",
        help="Intersect labeled calibrated RGB pixels with a known or depth-fitted 3D plane in base_link.",
    )
    p_rp.add_argument("--obs", required=True, help="Observation ID or frame_id")
    p_rp.add_argument("--camera", required=True, choices=_KNOWN_CAMERAS)
    p_rp.add_argument("--pixels", nargs="+", required=True, help="Labeled pixels '[label:]u,v'")
    p_rp.add_argument("--plane-z", type=float, help="Horizontal plane height Z in base_link (RGB-only)")
    p_rp.add_argument("--plane-point", help="Explicit 3D plane point 'x,y,z' in base_link")
    p_rp.add_argument("--plane-normal", help="Explicit 3D plane normal 'nx,ny,nz' in base_link")
    p_rp.add_argument("--fit-depth-plane", action="store_true", help="Fit dominant support plane from saved depth")
    p_rp.add_argument("--workspace", type=Path, default=Path.cwd(), help="Agent workspace directory")
    p_rp.add_argument("--stride", type=int, default=4)
    p_rp.add_argument("--z-min", type=float, default=0.10)
    p_rp.add_argument("--z-max", type=float, default=0.55)

    p_tri = sub.add_parser(
        "triangulate",
        help="Triangulate a matching feature across two calibrated RGB views or poses in base_link.",
    )
    p_tri.add_argument("--obs1", required=True, help="First observation ID or frame_id")
    p_tri.add_argument("--camera1", required=True, choices=_KNOWN_CAMERAS)
    p_tri.add_argument("--pixel1", required=True, help="First pixel 'u,v'")
    p_tri.add_argument("--obs2", required=True, help="Second observation ID or frame_id")
    p_tri.add_argument("--camera2", required=True, choices=_KNOWN_CAMERAS)
    p_tri.add_argument("--pixel2", required=True, help="Second pixel 'u,v'")
    p_tri.add_argument("--workspace", type=Path, default=Path.cwd(), help="Agent workspace directory")
    p_tri.add_argument("--max-skew-s", type=float, default=0.1, help="Max capture time difference in seconds")
    p_tri.add_argument("--max-residual-m", type=float, default=0.02, help="Max ray-to-ray residual in metres")
    p_tri.add_argument("--min-angle-rad", type=float, default=0.05, help="Min triangulation angle in radians")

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

    p_dyn = sub.add_parser("dynamics", help="Concise gravity, stiffness, wrench, and sag summary for an arm.")
    p_dyn.add_argument("--side", required=True, choices=("left", "right"))
    p_dyn.add_argument("--action-id", help="Optional action ID for action-scoped dynamics")
    p_dyn.add_argument("--link", help="Optional link name")
    return parser


def main(argv: list[str] | None = None, *, context_factory: Any | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if context_factory is None:
        from ..runtime import Context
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
    elif cmd == "ray-plane":
        labeled_pixels = [_parse_labeled_pixel(tok, f"px{i}") for i, tok in enumerate(args.pixels)]
        p_pt = _parse_xyz(args.plane_point) if args.plane_point else None
        p_norm = _parse_xyz(args.plane_normal) if args.plane_normal else None
        try:
            result = _run_with_optional_ctx(
                lambda ctx: cli_ray_plane(
                    ctx,
                    obs_id=args.obs,
                    camera=args.camera,
                    pixels=labeled_pixels,
                    workspace=args.workspace,
                    plane_point=p_pt,
                    plane_normal=p_norm,
                    plane_z=args.plane_z,
                    fit_depth_plane=args.fit_depth_plane,
                    stride=args.stride,
                    z_range_m=(args.z_min, args.z_max),
                )
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
            result = {"ok": False, "error": str(exc)}
    elif cmd == "triangulate":
        px1 = _parse_pixel(args.pixel1)
        px2 = _parse_pixel(args.pixel2)
        try:
            result = _run_with_optional_ctx(
                lambda ctx: cli_triangulate(
                    ctx,
                    obs1=args.obs1,
                    camera1=args.camera1,
                    pixel1=px1,
                    obs2=args.obs2,
                    camera2=args.camera2,
                    pixel2=px2,
                    workspace=args.workspace,
                    max_skew_s=args.max_skew_s,
                    max_residual_m=args.max_residual_m,
                    min_angle_rad=args.min_angle_rad,
                )
            )
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, cv2.error) as exc:
            result = {"ok": False, "error": str(exc)}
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
            elif cmd == "dynamics":
                result = cli_dynamics(ctx, side=args.side, action_id=args.action_id, link=args.link)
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
