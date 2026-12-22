"""Capture reference images for a task on behalf of the operator."""
from __future__ import annotations

import argparse
import base64
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rax.json_io import write_private_json
from rax.robots.evo_v3.client import EvoReader
from rax.robots.evo_v3.contract import CAMERAS
from rax.robots.evo_v3.wrist_captures import read_paired_wrists, validate_wrist_captures
from rax.storage_root import PROJECT as PROJECT_ROOT
from sdk.evo_wrist_capture import decode_evr1


def cmd_capture(
    args: argparse.Namespace,
    *,
    client: Any | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read-only host capture saved directly to ``tasks/<task>/references/<label>.jpg`` (+ metadata)."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.task):
        raise ValueError(f"Invalid task id: {args.task!r}")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.name) or ".." in args.name:
        raise ValueError(f"Invalid reference label: {args.name!r}")

    import cv2

    selected = list(args.cameras or ["base"])
    for cam in selected:
        if cam not in CAMERAS:
            raise ValueError(f"Unknown camera: {cam!r}")

    if client is None:
        client = EvoReader({"control_socket": str(args.socket), "socket_timeout_s": float(args.timeout)})

    obs = client.read("observe")
    cams = dict(obs.get("cameras") or {})
    if "base" not in cams and "base" in selected:
        raise ValueError("Evo observation did not include 'base' camera")

    # Optionally pair host EVR1 wrist captures if requested cameras are absent from native Evo output.
    wrist_cfg = getattr(args, "station_wrists", None)
    if args.wrist_captures:
        wrist_cfg = validate_wrist_captures(json.loads(Path(args.wrist_captures).read_text()))
    if wrist_cfg is not None:
        missing = {
            side: dev
            for side, dev in wrist_cfg["devices"].items()
            if f"{side}_arm" in selected and f"{side}_arm" not in cams
        }
        if missing and "base" in cams:
            paired = read_paired_wrists(
                missing,
                cams["base"]["capture_us"],
                max_age_ms=wrist_cfg["max_age_ms"],
                max_skew_ms=wrist_cfg["max_skew_ms"],
                timeout_s=wrist_cfg["timeout_s"],
            )
            for name, (meta, stamp_us, raw) in paired.items():
                decoded_meta, bgr, depth_u16 = decode_evr1(raw)
                ok_jpg, jpg_buf = cv2.imencode(".jpg", bgr)
                ok_png, png_buf = cv2.imencode(".png", depth_u16)
                if not (ok_jpg and ok_png):
                    raise ValueError(f"Failed to encode {name} wrist capture")
                cams[name] = {
                    **decoded_meta,
                    "capture_us": stamp_us,
                    "jpeg": base64.b64encode(bytes(jpg_buf)).decode("ascii"),
                    "depth_png": base64.b64encode(bytes(png_buf)).decode("ascii"),
                }

    out_dir = Path(args.output_dir).resolve() if args.output_dir else (project_root / "tasks" / args.task / "references")
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_files: dict[str, dict[str, Any]] = {}
    stamps: list[int] = []
    primary = selected[0]
    for cam_name in selected:
        if cam_name not in cams:
            raise ValueError(f"Requested camera {cam_name!r} unavailable in capture (got {sorted(cams)})")
        cam_data = cams[cam_name]
        jpeg_bytes = base64.b64decode(cam_data["jpeg"], validate=True)
        jpg_name = f"{args.name}.jpg" if cam_name == primary else f"{args.name}_{cam_name}.jpg"
        jpg_path = out_dir / jpg_name
        jpg_path.write_bytes(jpeg_bytes)

        entry: dict[str, Any] = {
            "path": str(jpg_path),
            "width": cam_data.get("width"),
            "height": cam_data.get("height"),
            "capture_us": cam_data.get("capture_us"),
        }
        if isinstance(cam_data.get("capture_us"), int):
            stamps.append(cam_data["capture_us"])
        if cam_data.get("depth_png"):
            depth_bytes = base64.b64decode(cam_data["depth_png"], validate=True)
            depth_name = f"{args.name}_depth.png" if cam_name == primary else f"{args.name}_{cam_name}_depth.png"
            depth_path = out_dir / depth_name
            depth_path.write_bytes(depth_bytes)
            entry["depth_path"] = str(depth_path)
            if "depth_scale_m" in cam_data:
                entry["depth_scale_m"] = cam_data["depth_scale_m"]
        saved_files[cam_name] = entry

    meta_payload = {
        "schema": "rax.reference-capture/1",
        "task": args.task,
        "label": args.name,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_id": obs.get("observation_id"),
        "capture_skew_ms": ((max(stamps) - min(stamps)) / 1000.0) if len(stamps) >= 2 else 0.0,
        "cameras": saved_files,
    }
    meta_path = out_dir / f"{args.name}.meta.json"
    write_private_json(meta_path, meta_payload)
    return {"ok": True, "meta_path": str(meta_path), **meta_payload}
