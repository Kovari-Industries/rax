"""Host-side EVR1 wrist RGB-D decoding, synchronization, and frame attachment.

Reads atomic EVR1 snapshots published on the host (e.g. from RealSense wrist
producers) and attaches registered RGB JPEGs, 16-bit depth PNGs, intrinsics,
and verified EVR1 snapshots directly into the session's ``agent-workspace/``
observation directory during ``evo_observe`` — with zero Evo changes and no
agent sandbox access to host ``/dev/shm`` paths.
"""
from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
import tempfile
import time
from typing import Any

from rax.json_io import write_private_json
from sdk.evo_wrist_capture import decode_evr1, parse_evr1_header

from .camera_images import inline_jpeg

WRIST_SIDES = ("left", "right")
DEVICE_KEYS = frozenset({
    "file",
    "serial",
    "camera_in_palm",
    "palm_link",
    "fk_joint_map",
    "geometry_validated",
})
OPTION_KEYS = frozenset({
    "left",
    "right",
    "max_age_ms",
    "max_skew_ms",
    "timeout_s",
    "required",
    "include_depth_png",
    "include_evr_snapshot",
})


def _finite_in_range(value: Any, lo: float, hi: float) -> bool:
    return (
        type(value) in (int, float)
        and math.isfinite(value)
        and lo <= float(value) <= hi
    )


def _validate_pose(value: Any, label: str) -> dict[str, list[float]]:
    if not isinstance(value, dict) or set(value) != {"position", "quaternion_xyzw"}:
        raise ValueError(f"{label} must have exact keys position and quaternion_xyzw")
    pos = value["position"]
    quat = value["quaternion_xyzw"]
    if not isinstance(pos, list) or len(pos) != 3 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in pos
    ):
        raise ValueError(f"{label}.position must be 3 finite numbers")
    if not isinstance(quat, list) or len(quat) != 4 or not all(
        type(v) in (int, float) and math.isfinite(v) for v in quat
    ):
        raise ValueError(f"{label}.quaternion_xyzw must be 4 finite numbers")
    norm = math.sqrt(sum(float(v) * float(v) for v in quat))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
        raise ValueError(f"{label}.quaternion_xyzw must be a unit quaternion")
    return {
        "position": [float(v) for v in pos],
        "quaternion_xyzw": [float(v) / norm for v in quat],
    }


def _validate_fk_joint_map(value: Any, label: str) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{label} must be a nonempty object")
    out: dict[str, dict[str, float]] = {}
    for joint, rule in value.items():
        if not isinstance(joint, str) or not joint.strip():
            raise ValueError(f"{label} joint names must be nonempty strings")
        if not isinstance(rule, dict) or set(rule) - {"scale", "offset"}:
            raise ValueError(f"{label}.{joint} accepts only scale and offset")
        scale = rule.get("scale", 1.0)
        offset = rule.get("offset", 0.0)
        if type(scale) not in (int, float) or not math.isfinite(scale) or float(scale) == 0.0:
            raise ValueError(f"{label}.{joint}.scale must be a finite nonzero number")
        if type(offset) not in (int, float) or not math.isfinite(offset):
            raise ValueError(f"{label}.{joint}.offset must be a finite number")
        out[joint] = {"scale": float(scale), "offset": float(offset)}
    return out


def apply_fk_joint_map(
    positions: dict[str, Any],
    joint_map: dict[str, dict[str, float]] | None,
) -> dict[str, float]:
    """Map measured joint angles into Evo FK model coordinates without mutating input."""
    mapped = {k: float(v) for k, v in positions.items() if type(v) in (int, float) and math.isfinite(v)}
    for joint, rule in (joint_map or {}).items():
        if joint in mapped:
            mapped[joint] = float(rule["scale"]) * mapped[joint] + float(rule["offset"])
    return mapped


def compose_pose(
    parent_pose: dict[str, Any],
    child_in_parent: dict[str, Any],
) -> dict[str, list[float]]:
    """Compose ``T_base_parent @ T_parent_child`` using xyzw unit quaternions."""
    px, py, pz = (float(v) for v in parent_pose["position"])
    qx, qy, qz, qw = (float(v) for v in parent_pose["quaternion_xyzw"])
    pnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if pnorm <= 1e-8:
        raise ValueError("Invalid parent quaternion")
    qx, qy, qz, qw = qx / pnorm, qy / pnorm, qz / pnorm, qw / pnorm

    cx, cy, cz = (float(v) for v in child_in_parent["position"])
    rx, ry, rz, rw = (float(v) for v in child_in_parent["quaternion_xyzw"])
    cnorm = math.sqrt(rx * rx + ry * ry + rz * rz + rw * rw)
    if cnorm <= 1e-8:
        raise ValueError("Invalid child quaternion")
    rx, ry, rz, rw = rx / cnorm, ry / cnorm, rz / cnorm, rw / cnorm

    # Rotate child translation by parent quaternion: v' = v + qw * t + cross(q_vec, t), t = 2 * cross(q_vec, v)
    tx = 2.0 * (qy * cz - qz * cy)
    ty = 2.0 * (qz * cx - qx * cz)
    tz = 2.0 * (qx * cy - qy * cx)
    out_x = px + cx + qw * tx + (qy * tz - qz * ty)
    out_y = py + cy + qw * ty + (qz * tx - qx * tz)
    out_z = pz + cz + qw * tz + (qx * ty - qy * tx)

    # Hamilton product q_parent * q_child in xyzw order
    ox = qw * rx + qx * rw + qy * rz - qz * ry
    oy = qw * ry - qx * rz + qy * rw + qz * rx
    oz = qw * rz + qx * ry - qy * rx + qz * rw
    ow = qw * rw - qx * rx - qy * ry - qz * rz
    onorm = math.sqrt(ox * ox + oy * oy + oz * oz + ow * ow)
    return {
        "position": [out_x, out_y, out_z],
        "quaternion_xyzw": [ox / onorm, oy / onorm, oz / onorm, ow / onorm],
    }


def validate_wrist_captures(config: Any) -> dict[str, Any]:
    """Validate and normalize ``backend_options['wrist_captures']``."""
    if not isinstance(config, dict):
        raise ValueError("wrist_captures must be an object")
    unknown = set(config) - OPTION_KEYS
    if unknown:
        raise ValueError(f"unknown wrist_captures options: {sorted(unknown)}")
    devices: dict[str, dict[str, Any]] = {}
    serials: set[str] = set()
    for side in WRIST_SIDES:
        if side not in config:
            continue
        entry = config[side]
        if not isinstance(entry, dict):
            raise ValueError(f"wrist_captures.{side} must be an object")
        extra = set(entry) - DEVICE_KEYS
        if extra:
            raise ValueError(f"wrist_captures.{side} has unknown options: {sorted(extra)}")
        serial = entry.get("serial")
        path = entry.get("file")
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError(f"wrist_captures.{side}.serial must be a nonempty string")
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError(f"wrist_captures.{side}.file must be an absolute path")
        if serial in serials:
            raise ValueError("wrist_captures sides must have distinct serial numbers")
        serials.add(serial)
        dev: dict[str, Any] = {"file": path, "serial": serial}
        if "camera_in_palm" in entry and entry["camera_in_palm"] is not None:
            dev["camera_in_palm"] = _validate_pose(
                entry["camera_in_palm"], f"wrist_captures.{side}.camera_in_palm"
            )
            palm_link = entry.get("palm_link", f"{side}_palm")
            if not isinstance(palm_link, str) or not palm_link.strip():
                raise ValueError(f"wrist_captures.{side}.palm_link must be a nonempty string")
            dev["palm_link"] = palm_link
            geom_ok = entry.get("geometry_validated", True)
            if not isinstance(geom_ok, bool):
                raise ValueError(f"wrist_captures.{side}.geometry_validated must be a boolean")
            dev["geometry_validated"] = geom_ok
        elif "geometry_validated" in entry:
            if not isinstance(entry["geometry_validated"], bool):
                raise ValueError(f"wrist_captures.{side}.geometry_validated must be a boolean")
            dev["geometry_validated"] = entry["geometry_validated"]
        if "fk_joint_map" in entry and entry["fk_joint_map"] is not None:
            dev["fk_joint_map"] = _validate_fk_joint_map(
                entry["fk_joint_map"], f"wrist_captures.{side}.fk_joint_map"
            )
        devices[side] = dev
    if not devices:
        raise ValueError("wrist_captures must configure at least one wrist side (left/right)")
    max_age_ms = config.get("max_age_ms", 500.0)
    max_skew_ms = config.get("max_skew_ms", 200.0)
    timeout_s = config.get("timeout_s", 0.8)
    required = config.get("required", True)
    include_depth_png = config.get("include_depth_png", True)
    include_evr_snapshot = config.get("include_evr_snapshot", True)
    if not _finite_in_range(max_age_ms, 10.0, 5000.0):
        raise ValueError("wrist_captures.max_age_ms must be in [10, 5000]")
    if not _finite_in_range(max_skew_ms, 1.0, 5000.0):
        raise ValueError("wrist_captures.max_skew_ms must be in [1, 5000]")
    if not _finite_in_range(timeout_s, 0.01, 5.0):
        raise ValueError("wrist_captures.timeout_s must be in [0.01, 5.0]")
    for name, flag in (
        ("required", required),
        ("include_depth_png", include_depth_png),
        ("include_evr_snapshot", include_evr_snapshot),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"wrist_captures.{name} must be a boolean")
    return {
        "devices": devices,
        "max_age_ms": float(max_age_ms),
        "max_skew_ms": float(max_skew_ms),
        "timeout_s": float(timeout_s),
        "required": required,
        "include_depth_png": include_depth_png,
        "include_evr_snapshot": include_evr_snapshot,
    }


def check_wrist_captures(
    config: Any,
    *,
    clock: Any = time,
) -> dict[str, Any]:
    """Host-side readiness check for configured EVR1 wrist RGB-D snapshot files."""
    if isinstance(config, dict) and isinstance(config.get("devices"), dict):
        normalized = config
    else:
        normalized = validate_wrist_captures(config)
    max_age_ms = float(normalized["max_age_ms"])
    max_age_ns = int(max_age_ms * 1_000_000)
    devices_status: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    for side, device in normalized["devices"].items():
        path = Path(device["file"])
        entry: dict[str, Any] = {
            "ok": False,
            "file": str(path),
            "serial": device["serial"],
        }
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            err = f"{side} wrist capture snapshot missing: {path}"
            entry["error"] = err
            errors.append(err)
            devices_status[side] = entry
            continue
        except OSError as exc:
            err = f"{side} wrist capture snapshot unreadable ({path}): {exc}"
            entry["error"] = err
            errors.append(err)
            devices_status[side] = entry
            continue

        try:
            meta, _, _, _ = parse_evr1_header(raw)
        except ValueError as exc:
            err = f"{side} wrist capture snapshot invalid ({path}): {exc}"
            entry["error"] = err
            errors.append(err)
            devices_status[side] = entry
            continue

        observed_serial = meta.get("serial")
        registered = meta.get("registered")
        age_ns = clock.monotonic_ns() - meta["capture_ns"]
        age_ms = age_ns / 1_000_000.0
        entry.update(
            observed_serial=observed_serial,
            registered=bool(registered is True),
            age_ms=round(age_ms, 2),
            sequence=meta.get("sequence"),
            width=meta.get("width"),
            height=meta.get("height"),
        )
        side_errors: list[str] = []
        if observed_serial != device["serial"]:
            side_errors.append(
                f"{side} wrist capture serial mismatch ({path}): "
                f"expected {device['serial']}, got {observed_serial}"
            )
        if registered is not True:
            side_errors.append(f"{side} wrist capture is not depth-registered ({path})")
        if age_ns < 0:
            side_errors.append(
                f"{side} wrist capture timestamp is in the future ({path}): age_ms={age_ms:.1f}"
            )
        elif age_ns > max_age_ns:
            side_errors.append(
                f"{side} wrist capture is stale ({path}): "
                f"age_ms={age_ms:.1f} > max_age_ms={max_age_ms:.1f}"
            )
        if side_errors:
            entry["error"] = "; ".join(side_errors)
            errors.extend(side_errors)
        else:
            entry["ok"] = True
        devices_status[side] = entry

    return {
        "ok": not errors,
        "required": bool(normalized["required"]),
        "max_age_ms": max_age_ms,
        "devices": devices_status,
        "errors": errors,
    }


def read_paired_wrists(
    devices: dict[str, dict[str, str]],
    head_us: int,
    *,
    max_age_ms: float = 300.0,
    max_skew_ms: float = 100.0,
    timeout_s: float = 0.35,
    clock: Any = time,
) -> dict[str, tuple[dict[str, Any], int, bytes]]:
    """Read synchronized, registered EVR1 wrist frames paired to ``head_us``."""
    max_age_ns = int(max_age_ms * 1_000_000)
    max_skew_us = int(max_skew_ms * 1_000)
    deadline = clock.monotonic() + timeout_s
    while True:
        frames: dict[str, tuple[dict[str, Any], int, bytes]] = {}
        stamps = [head_us]
        missing_sides: list[str] = []
        unreadable_sides: list[str] = []
        for side, device in devices.items():
            try:
                raw = Path(device["file"]).read_bytes()
            except FileNotFoundError:
                missing_sides.append(side)
                continue
            except OSError:
                unreadable_sides.append(side)
                continue
            meta, _, _, _ = parse_evr1_header(raw)
            if meta.get("serial") != device["serial"] or meta.get("registered") is not True:
                raise ValueError(f"Need the registered {side} wrist camera")
            age = clock.monotonic_ns() - meta["capture_ns"]
            stamp = (clock.time_ns() - age) // 1000
            if not 0 <= age <= max_age_ns:
                continue
            stamps.append(stamp)
            frames[side + "_arm"] = (meta, stamp, raw)
        if len(frames) == len(devices) and max(stamps) - min(stamps) <= max_skew_us:
            return frames
        if clock.monotonic() >= deadline:
            if missing_sides:
                sides = ", ".join(missing_sides)
                raise ValueError(
                    f"Missing {sides} wrist RGB-D capture snapshot; start the host wrist capture producer"
                )
            if unreadable_sides:
                sides = ", ".join(unreadable_sides)
                raise ValueError(
                    f"Cannot read {sides} wrist RGB-D capture snapshot; check host wrist capture producer permissions"
                )
            raise ValueError("Need fresh wrist exposures synchronized with the head")
        clock.sleep(0.03)


def attach_wrist_frames(
    workspace: Path,
    frame_dir: Path,
    observation: dict[str, Any],
    images: list[dict[str, Any]] | None,
    wrists: dict[str, tuple[dict[str, Any], int, bytes]],
    *,
    handoff_dir: Path | None = None,
    inline_image_max_dim: int | None = None,
    include_depth_png: bool = True,
    include_evr_snapshot: bool = True,
    write_meta: bool = True,
    devices: dict[str, dict[str, Any]] | None = None,
    camera_to_base_by_name: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Decode and atomically write wrist RGB JPEGs, 16-bit depth PNGs, and EVR1 snapshots."""
    import cv2
    from PIL import Image

    if include_evr_snapshot:
        handoff = handoff_dir or (workspace / "runtime" / "wrist-snapshots")
        handoff.mkdir(mode=0o700, parents=True, exist_ok=True)
    else:
        handoff = None

    any_depth = False
    cameras = {}
    inline_images = []
    with tempfile.TemporaryDirectory(dir=frame_dir) as staging:
        staged_files: list[tuple[Path, Path]] = []
        for name, (meta, stamp, raw) in wrists.items():
            decoded_meta, bgr, depth_u16 = decode_evr1(raw)
            ok, jpeg_buf = cv2.imencode(".jpg", bgr)
            if not ok:
                raise ValueError(f"Cannot encode {name} wrist RGB")
            jpeg_bytes = bytes(jpeg_buf)
            rgb_target = frame_dir / f"{name}.jpg"
            rgb_stage = Path(staging) / rgb_target.name
            rgb_stage.write_bytes(jpeg_bytes)
            staged_files.append((rgb_stage, rgb_target))

            cam_entry: dict[str, Any] = {
                "width": decoded_meta["width"],
                "height": decoded_meta["height"],
                "capture_us": stamp,
                "serial": decoded_meta["serial"],
                "registered": bool(decoded_meta.get("registered", False)),
                "depth_available": include_depth_png or include_evr_snapshot,
                "geometry_validated": False,
                "path": str(rgb_target.relative_to(workspace)),
                "rgb_sha256": hashlib.sha256(jpeg_bytes).hexdigest(),
                "rgb_bytes": len(jpeg_bytes),
            }
            for optional_key in ("depth_scale_m", "k", "distortion", "sequence"):
                if optional_key in decoded_meta:
                    cam_entry[optional_key] = decoded_meta[optional_key]

            if include_depth_png:
                ok_d, depth_buf = cv2.imencode(".png", depth_u16)
                if not ok_d:
                    raise ValueError(f"Cannot encode {name} wrist depth PNG")
                depth_target = frame_dir / f"{name}_depth.png"
                depth_stage = Path(staging) / depth_target.name
                depth_stage.write_bytes(bytes(depth_buf))
                staged_files.append((depth_stage, depth_target))
                cam_entry["depth_path"] = str(depth_target.relative_to(workspace))

            if handoff is not None:
                raw_path = handoff / f"{name}.evr"
                raw_stage = Path(staging) / raw_path.name
                raw_stage.write_bytes(raw)
                staged_files.append((raw_stage, raw_path))
                cam_entry["evr_snapshot_path"] = str(raw_path.relative_to(workspace))
                cam_entry["evr_sha256"] = hashlib.sha256(raw).hexdigest()

            any_depth |= cam_entry["depth_available"]
            side = name[:-4] if name.endswith("_arm") else name
            dev_cfg = (devices or {}).get(side) or {}
            if "camera_in_palm" in dev_cfg:
                cam_entry["camera_in_palm"] = copy.deepcopy(dev_cfg["camera_in_palm"])
                cam_entry["palm_link"] = dev_cfg.get("palm_link", f"{side}_palm")
            if "fk_joint_map" in dev_cfg:
                cam_entry["fk_joint_map"] = copy.deepcopy(dev_cfg["fk_joint_map"])
            cam_to_base = (camera_to_base_by_name or {}).get(name)
            if cam_to_base is not None:
                cam_entry["camera_to_base"] = copy.deepcopy(cam_to_base)
                cam_entry["geometry_validated"] = bool(dev_cfg.get("geometry_validated", True))

            cameras[name] = cam_entry
            if images is not None:
                size = (decoded_meta["width"], decoded_meta["height"])
                with Image.frombytes("RGB", size, bgr, "raw", "BGR") as pixels:
                    inline_images.append(inline_jpeg(jpeg_bytes, pixels, inline_image_max_dim))

        for src, dst in staged_files:
            src.replace(dst)

    observation.setdefault("cameras", {}).update(cameras)
    if isinstance(observation.get("errors"), dict):
        for name in cameras:
            observation["errors"].pop(name, None)
    if images is not None:
        images.extend(inline_images)
    if any_depth and "depth_available" in observation:
        observation["depth_available"] = True
    if observation.get("ok") is False and isinstance(observation.get("errors"), dict) and not observation["errors"]:
        observation["ok"] = True

    if write_meta:
        write_private_json(frame_dir / "meta.json", observation)
