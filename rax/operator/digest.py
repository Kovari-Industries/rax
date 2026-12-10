"""Build an offline evidence digest from saved session artifacts."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rax.json_io import write_private_json
from sdk.perception import measure_background_compensated_change


def _discover_frames(target: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Find saved frame ``meta.json`` records ordered chronologically."""
    roots = [
        target / "agent-workspace" / "runtime" / "frames",
        target / "runtime" / "frames",
        target,
    ]
    found: list[tuple[Path, dict[str, Any]]] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for meta_path in sorted(root.glob("**/meta.json"), key=lambda p: p.stat().st_mtime):
            rp = meta_path.resolve()
            if rp in seen:
                continue
            try:
                data = json.loads(rp.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and isinstance(data.get("cameras"), dict):
                seen.add(rp)
                found.append((rp.parent, data))
    return found


def _summarize_sensors_jsonl(path: Path) -> dict[str, Any]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    if not rows:
        return {"samples": 0}
    max_abs_effort: dict[str, float] = {}
    for row in rows:
        efforts = row.get("effort") or row.get("efforts") or {}
        if isinstance(efforts, dict):
            for joint, val in efforts.items():
                if isinstance(val, (int, float)):
                    max_abs_effort[joint] = max(max_abs_effort.get(joint, 0.0), abs(float(val)))
    return {
        "path": str(path),
        "samples": len(rows),
        "peak_abs_effort_nm": {k: round(v, 4) for k, v in sorted(max_abs_effort.items())},
    }


def build_digest(
    target_path: str | Path,
    *,
    output_dir: Path | None = None,
    mcap_path: str | Path | None = None,
    camera: str | None = None,
) -> dict[str, Any]:
    """Build a unified offline multimodal review/failure digest from a trial or session."""
    import cv2
    import numpy as np

    target = Path(target_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")
    out_dir = Path(output_dir).resolve() if output_dir else (target / "digest")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = _discover_frames(target)
    frame_summaries = []
    for folder, meta in frames:
        cams_summary = {}
        for cam_name, cam_meta in (meta.get("cameras") or {}).items():
            cams_summary[cam_name] = {
                k: cam_meta[k]
                for k in ("capture_us", "width", "height", "path", "depth_path", "depth_scale_m")
                if k in cam_meta
            }
        frame_summaries.append({
            "observation_id": meta.get("observation_id"),
            "frame_id": meta.get("frame_id", folder.name),
            "folder": str(folder),
            "cameras": cams_summary,
        })

    # Compute before/after ECC diff on first vs last observation carrying RGB-D + intrinsics.
    ecc_diff = None
    if len(frames) >= 2:
        first_folder, first_meta = frames[0]
        last_folder, last_meta = frames[-1]
        candidate_cams = [camera] if camera else ["left_arm", "right_arm", "base"]
        for cam_name in candidate_cams:
            c0 = (first_meta.get("cameras") or {}).get(cam_name)
            c1 = (last_meta.get("cameras") or {}).get(cam_name)
            if not (c0 and c1 and "k" in c0 and "depth_scale_m" in c0):
                continue
            rgb0_p, dep0_p = first_folder / f"{cam_name}.jpg", first_folder / f"{cam_name}_depth.png"
            rgb1_p, dep1_p = last_folder / f"{cam_name}.jpg", last_folder / f"{cam_name}_depth.png"
            if rgb0_p.is_file() and dep0_p.is_file() and rgb1_p.is_file() and dep1_p.is_file():
                bgr0 = cv2.imread(str(rgb0_p), cv2.IMREAD_COLOR)
                d0 = cv2.imread(str(dep0_p), cv2.IMREAD_UNCHANGED)
                bgr1 = cv2.imread(str(rgb1_p), cv2.IMREAD_COLOR)
                d1 = cv2.imread(str(dep1_p), cv2.IMREAD_UNCHANGED)
                ecc_diff = {
                    "camera": cam_name,
                    "before_observation_id": first_meta.get("observation_id"),
                    "after_observation_id": last_meta.get("observation_id"),
                    **measure_background_compensated_change(
                        bgr0, d0, bgr1, d1,
                        k=c0["k"],
                        depth_scale_m=float(c0["depth_scale_m"]),
                        distortion=c0.get("distortion", ()),
                    ),
                }
                break

    # Build a compact side-by-side preview image from the latest frame's RGB views.
    preview_path = None
    if frames:
        latest_folder, latest_meta = frames[-1]
        tiles = []
        for cam_name in ("base", "left_arm", "right_arm"):
            img_file = latest_folder / f"{cam_name}.jpg"
            if img_file.is_file():
                img = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
                if img is not None:
                    tile = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
                    cv2.putText(tile, cam_name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                    tiles.append(tile)
        if tiles:
            preview = np.hstack(tiles)
            preview_file = out_dir / "digest_preview.jpg"
            if cv2.imwrite(str(preview_file), preview):
                preview_path = str(preview_file)

    # Collect failure bundles & run receipts
    failure_bundles = [
        json.loads(p.read_text())
        for p in sorted(target.glob("**/failure.json"))
    ]
    run_results = [
        {"path": str(p), "summary": json.loads(p.read_text())}
        for p in sorted(target.glob("**/result.json"))
    ]

    # Collect telemetry from the session sensor log.
    telemetry: dict[str, Any] = {}
    sensor_files = sorted(target.glob("**/sensors.jsonl"))
    if sensor_files:
        telemetry["sensors"] = _summarize_sensors_jsonl(sensor_files[-1])

    mcap_target = Path(mcap_path).resolve() if mcap_path else None
    if mcap_target is None:
        recordings = sorted(target.rglob("*.mcap"))
        if recordings:
            mcap_target = recordings[-1]
    if mcap_target is not None and mcap_target.is_file():
        from .dynamics_audit import audit

        telemetry["mcap_audit"] = audit(mcap_target)

    payload = {
        "schema": "rax.multimodal-digest/1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(target),
        "frame_count": len(frame_summaries),
        "frames": frame_summaries,
        "ecc_diff": ecc_diff,
        "preview_image": preview_path,
        "failure_bundles": failure_bundles,
        "run_results": run_results,
        "telemetry": telemetry,
        "ok": True,
    }
    digest_file = out_dir / "digest.json"
    write_private_json(digest_file, payload)
    return {**payload, "digest_path": str(digest_file)}
