"""Build an offline multimodal evidence digest from saved session artifacts."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from rax.json_io import write_private_json
from sdk.perception import measure_background_compensated_change


def _discover_frames(
    target: Path,
    extra_roots: Sequence[Path] = (),
) -> list[tuple[Path, dict[str, Any]]]:
    """Find saved frame ``meta.json`` records ordered chronologically."""
    roots = [
        target / "agent-workspace" / "runtime" / "frames",
        target / "runtime" / "frames",
        target,
        *(Path(r).resolve() for r in extra_roots),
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


def _quat_xyzw_to_rot(q: Sequence[float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n < 1e-12:
        return np.eye(3, dtype=np.float64)
    qx, qy, qz, qw = (arr / n).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)],
            [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)],
            [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _camera_extrinsics_and_k(cam_meta: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, str | None] | None:
    """Extract ``(T_cam_base, K, dist, dist_model)`` from a frame's camera metadata."""
    c2b = cam_meta.get("camera_to_base")
    if c2b is None:
        return None
    try:
        if isinstance(c2b, Mapping) and "position" in c2b and "quaternion_xyzw" in c2b:
            t_b_c = np.eye(4, dtype=np.float64)
            t_b_c[:3, :3] = _quat_xyzw_to_rot(c2b["quaternion_xyzw"])
            t_b_c[:3, 3] = np.asarray(c2b["position"], dtype=np.float64).reshape(3)
        else:
            t_b_c = np.asarray(c2b, dtype=np.float64).reshape(4, 4)
        rot_t = t_b_c[:3, :3].T
        t_c_b = np.eye(4, dtype=np.float64)
        t_c_b[:3, :3] = rot_t
        t_c_b[:3, 3] = -(rot_t @ t_b_c[:3, 3])
    except (TypeError, ValueError):
        return None

    raw_k = cam_meta.get("k")
    raw_intr = cam_meta.get("intrinsics")
    dist_raw = cam_meta.get("distortion")
    dist_model = cam_meta.get("distortion_model")
    if raw_k is None and isinstance(raw_intr, Mapping):
        raw_k = raw_intr.get("k")
        if dist_raw is None:
            dist_raw = raw_intr.get("d")
        if dist_model is None:
            dist_model = raw_intr.get("distortion_model")
    elif raw_k is None and raw_intr is not None:
        raw_k = raw_intr
    if raw_k is None:
        return None
    try:
        k_mat = np.asarray(raw_k, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(dist_raw if dist_raw is not None else (), dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    return t_c_b, k_mat, dist, str(dist_model) if dist_model is not None else None


def _project_point_base(
    pt_base: Sequence[float],
    t_cam_base: np.ndarray,
    k_mat: np.ndarray,
    dist: np.ndarray,
    dist_model: str | None,
    img_hw: tuple[int, int],
) -> tuple[int, int] | None:
    import cv2

    p = np.asarray(pt_base, dtype=np.float64).reshape(3)
    pc = t_cam_base[:3, :3] @ p + t_cam_base[:3, 3]
    if not np.isfinite(pc).all() or pc[2] <= 0.02:
        return None
    zero = np.zeros(3, dtype=np.float64)
    if dist_model == "equidistant" and dist.size == 4:
        uv, _ = cv2.fisheye.projectPoints(pc.reshape(1, 1, 3), zero, zero, k_mat, dist)
    else:
        d_use = dist if dist.size in (0, 4, 5, 8, 12, 14) else np.zeros(5, dtype=np.float64)
        uv, _ = cv2.projectPoints(pc.reshape(1, 3), zero, zero, k_mat, d_use)
    u, v = float(uv.reshape(-1, 2)[0, 0]), float(uv.reshape(-1, 2)[0, 1])
    h, w = img_hw
    if not (math.isfinite(u) and math.isfinite(v) and -20.0 <= u < w + 20.0 and -20.0 <= v < h + 20.0):
        return None
    return int(round(np.clip(u, 0, w - 1))), int(round(np.clip(v, 0, h - 1)))


def _summarize_trace(
    trace_path: Path | None,
    run_results: Sequence[Mapping[str, Any]],
    failure_bundles: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Extract a concise diagnostic summary from ``trace.json`` (if present)."""
    raw_trace: list[dict[str, Any]] = []
    measured: dict[str, Any] = {}
    if trace_path is not None and trace_path.is_file():
        try:
            payload = json.loads(trace_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            payload = {}
        if isinstance(payload, Mapping):
            if isinstance(payload.get("trace"), list):
                raw_trace = [ev for ev in payload["trace"] if isinstance(ev, dict)]
            if isinstance(payload.get("measured"), Mapping):
                measured = dict(payload["measured"])

    if not raw_trace and not run_results and not failure_bundles:
        return None, []

    counts = Counter(str(ev.get("event", "unknown")) for ev in raw_trace)
    gate_bypassed = [
        {
            "gate": ev.get("gate", ""),
            "stage": ev.get("stage", ""),
            "reason": ev.get("reason", ""),
        }
        for ev in raw_trace
        if ev.get("event") == "gate_bypassed"
    ]

    def _delta_mm(actual: Any, planned: Any) -> list[float] | None:
        if not (isinstance(actual, (list, tuple)) and isinstance(planned, (list, tuple))
                and len(actual) == 3 and len(planned) == 3):
            return None
        try:
            vals = [(float(a) - float(p)) * 1000.0 for a, p in zip(actual, planned)]
        except (TypeError, ValueError):
            return None
        return [round(v, 2) for v in vals] if all(math.isfinite(v) for v in vals) else None

    planned_vs_actual_palms: list[dict[str, Any]] = []
    tracking_endpoints: list[dict[str, Any]] = []
    tracking_failures: list[dict[str, Any]] = []
    side_deltas: dict[str, list[list[float]]] = {"left": [], "right": []}
    max_palm_err_mm = 0.0
    max_nip_err_mm = 0.0
    max_joint_err_rad = 0.0
    worst_joint: str | None = None
    stalls_or_timeouts = 0

    for ev in raw_trace:
        etype = ev.get("event")
        if etype in ("laydown_check", "approach_fk", "approach_hover_fk", "approach_stopped_fk"):
            entry: dict[str, Any] = {"event": etype, "stage": ev.get("stage"), "reason": ev.get("reason")}
            for k in (
                "left_error_m", "right_error_m",
                "left_planned_palm", "left_actual_palm",
                "right_planned_palm", "right_actual_palm",
            ):
                if k in ev:
                    entry[k] = ev[k]
            for s in ("left", "right"):
                d_mm = _delta_mm(ev.get(f"{s}_actual_palm"), ev.get(f"{s}_planned_palm"))
                if d_mm is not None:
                    entry[f"{s}_delta_xyz_mm"] = d_mm
                    side_deltas[s].append(d_mm)
                err_m = ev.get(f"{s}_error_m")
                if isinstance(err_m, (int, float)) and math.isfinite(float(err_m)):
                    max_palm_err_mm = max(max_palm_err_mm, float(err_m) * 1000.0)
            planned_vs_actual_palms.append(entry)
            tracking_endpoints.append(entry)
        elif etype == "pickup_endpoint":
            side = str(ev.get("side", ""))
            tgt = ev.get("target") if isinstance(ev.get("target"), Mapping) else {}
            planned = tgt.get("position") if isinstance(tgt, Mapping) else None
            actual = ev.get("actual_palm")
            d_mm = ev.get("delta_xyz_mm") if isinstance(ev.get("delta_xyz_mm"), list) else _delta_mm(actual, planned)
            palm_err_m = ev.get("palm_error_m")
            nip_err_m = ev.get("nip_error_m")
            clear_m = ev.get("hand_clearance_m")
            entry = {
                "event": etype,
                "stage": ev.get("stage"),
                "side": side,
                "phase": ev.get("phase"),
                "planned_palm": planned,
                "actual_palm": actual,
                "delta_xyz_mm": d_mm,
                "palm_error_mm": round(float(palm_err_m) * 1000.0, 2) if isinstance(palm_err_m, (int, float)) and math.isfinite(float(palm_err_m)) else None,
                "nip_error_mm": round(float(nip_err_m) * 1000.0, 2) if isinstance(nip_err_m, (int, float)) and math.isfinite(float(nip_err_m)) else None,
                "hand_clearance_mm": round(float(clear_m) * 1000.0, 2) if isinstance(clear_m, (int, float)) and math.isfinite(float(clear_m)) else None,
            }
            if isinstance(ev.get("joint_errors_rad"), Mapping):
                entry["joint_errors_rad"] = dict(ev["joint_errors_rad"])
            for k in ("tracking_rms_rad", "peak_effort_nm", "max_joint_error_rad", "worst_joint"):
                if ev.get(k) is not None:
                    entry[k] = ev[k]
            if d_mm is not None and side in side_deltas:
                side_deltas[side].append(d_mm)
            if entry["palm_error_mm"] is not None:
                max_palm_err_mm = max(max_palm_err_mm, float(entry["palm_error_mm"]))
            if entry["nip_error_mm"] is not None:
                max_nip_err_mm = max(max_nip_err_mm, float(entry["nip_error_mm"]))
            if isinstance(entry.get("max_joint_error_rad"), (int, float)) and float(entry["max_joint_error_rad"]) > max_joint_err_rad:
                max_joint_err_rad = float(entry["max_joint_error_rad"])
                worst_joint = str(entry.get("worst_joint") or "") or worst_joint
            planned_vs_actual_palms.append(entry)
            tracking_endpoints.append(entry)
        elif etype in ("pickup_action_failed", "approach_action_failed", "pickup_interrupted"):
            receipt = ev.get("receipt") if isinstance(ev.get("receipt"), Mapping) else {}
            reason = str(ev.get("reason") or receipt.get("reason") or "")
            if any(tok in reason.lower() for tok in ("stall", "timeout", "tracking")):
                stalls_or_timeouts += 1
            dyn = receipt.get("dynamics") if isinstance(receipt.get("dynamics"), Mapping) else {}
            rec: dict[str, Any] = {
                "event": etype,
                "stage": ev.get("stage"),
                "reason": reason,
                "state": receipt.get("state"),
                "physical_stop_verified": receipt.get("physical_stop_verified"),
            }
            if dyn.get("tracking_rms_rad") is not None:
                rec["tracking_rms_rad"] = dyn.get("tracking_rms_rad")
            if dyn.get("peak_effort_nm") is not None:
                rec["peak_effort_nm"] = dyn.get("peak_effort_nm")
            if isinstance(ev.get("joint_errors_rad"), Mapping):
                rec["joint_errors_rad"] = dict(ev["joint_errors_rad"])
            tracking_failures.append(rec)

    mean_delta_xyz_mm = {
        s: [round(sum(v[axis] for v in rows) / len(rows), 2) for axis in range(3)]
        for s, rows in side_deltas.items()
        if rows
    }
    tracking_summary: dict[str, Any] = {
        "endpoint_count": len(tracking_endpoints),
        "max_palm_error_mm": round(max_palm_err_mm, 2) if tracking_endpoints else None,
        "max_nip_error_mm": round(max_nip_err_mm, 2) if max_nip_err_mm > 0.0 else None,
        "mean_delta_xyz_mm": mean_delta_xyz_mm,
        "max_joint_error_rad": round(max_joint_err_rad, 4) if max_joint_err_rad > 0.0 else None,
        "worst_joint": worst_joint,
        "stalls_or_timeouts": stalls_or_timeouts,
        "failures": tracking_failures,
        "endpoints": tracking_endpoints,
    }

    hover_refinements = [
        {k: ev[k] for k in ("stage", "applied", "sides") if k in ev}
        for ev in raw_trace
        if ev.get("event") == "hover_refine"
    ]
    ik_fallbacks = [
        {k: ev[k] for k in ("event", "stage", "pitch_deg", "left_pitch_deg", "right_pitch_deg", "inset", "jaw_axis_mode", "clamp_inward", "last_reason", "validated_via") if k in ev}
        for ev in raw_trace
        if ev.get("event") in ("ik_fallback_selected", "ik_fallback_exhausted")
    ]

    first_divergence: dict[str, Any] | None = None
    for ev in raw_trace:
        etype = ev.get("event")
        if etype == "view_agreement" and ev.get("ok") is False and ev.get("reason"):
            first_divergence = {"source": etype, "stage": "localize", "reason": ev["reason"]}
            break
        if etype in ("approach_action_failed", "pickup_action_failed", "pickup_interrupted"):
            receipt = ev.get("receipt") if isinstance(ev.get("receipt"), Mapping) else {}
            first_divergence = {"source": etype, "stage": ev.get("stage"), "reason": ev.get("reason") or receipt.get("reason", "")}
            break
        if etype == "gate_bypassed":
            first_divergence = {"source": "gate_bypassed", "stage": ev.get("stage") or ev.get("gate"), "reason": ev.get("reason", "")}
            break
        if etype == "ik_fallback_exhausted":
            first_divergence = {"source": etype, "stage": ev.get("stage", ""), "reason": ev.get("last_reason", "")}
            break
        if etype in ("proof_lift", "fold1_half_fold_verify", "fold2_terminal_verify") and ev.get("ok") is False:
            first_divergence = {"source": etype, "stage": ev.get("stage", etype), "reason": ev.get("reason", "")}
            break
        if etype == "laydown_check" and ev.get("reason") != "completed":
            first_divergence = {"source": etype, "stage": "laydown", "reason": str(ev.get("reason", ""))}
            break
    if first_divergence is None and failure_bundles:
        fb = failure_bundles[0]
        first_divergence = {"source": "failure_bundle", "stage": fb.get("step", ""), "reason": fb.get("error", "")}

    run_ok = all((r.get("summary") or {}).get("ok") is True for r in run_results) if run_results else True
    term_ver = measured.get("terminal_verification")
    mid_ver = measured.get("fold1_verification")
    mode = measured.get("mode")
    ver_ok = measured.get("goal_achieved") is not False and measured.get("execute") is not False
    if mode in ("fold1_only", "full_quarter_fold"):
        ver_ok = ver_ok and isinstance(mid_ver, Mapping) and mid_ver.get("ok") is True
    if mode in ("fold2_only", "full_quarter_fold"):
        ver_ok = ver_ok and isinstance(term_ver, Mapping) and term_ver.get("ok") is True
    executed = all(r.get("summary", {}).get("execute") is not False for r in run_results)
    if any(r.get("summary", {}).get("task") == "fold_towel" for r in run_results):
        ver_ok = ver_ok and measured.get("goal_achieved") is True
    goal_achieved = bool(run_results and executed and run_ok and not failure_bundles and not gate_bypassed and ver_ok)

    measured_compact = {
        k: measured[k]
        for k in (
            "mode", "execute", "gripper_profile",
            "fold1_direction", "fold2_direction", "pre_pull_executed",
            "fold1_verification", "terminal_verification",
        )
        if k in measured
    }
    summary = {
        "trace_path": str(trace_path) if trace_path is not None else None,
        "event_count": len(raw_trace),
        "event_counts": dict(sorted(counts.items())),
        "gate_bypassed": gate_bypassed,
        "goal_achieved": goal_achieved,
        "first_divergence": first_divergence,
        "planned_vs_actual_palms": planned_vs_actual_palms,
        "tracking_summary": tracking_summary,
        "view_agreement": [ev for ev in raw_trace if ev.get("event") == "view_agreement"],
        "qualified_paths": [ev for ev in raw_trace if ev.get("event") == "fold_path_qualified"],
        "hover_refinements": hover_refinements,
        "ik_fallbacks": ik_fallbacks,
        "measured": measured_compact,
    }
    return summary, raw_trace


def _render_keyframe_strip(
    folder: Path,
    meta: Mapping[str, Any],
    out_file: Path,
    *,
    title: str,
    corners_base: Mapping[str, Sequence[float]] | None = None,
    dots_base: Mapping[str, tuple[Sequence[float], tuple[int, int, int]]] | None = None,
    banner: str = "",
) -> str | None:
    import cv2

    tiles: list[np.ndarray] = []
    for cam_name in ("left_arm", "right_arm", "base"):
        img_file = folder / f"{cam_name}.jpg"
        if not img_file.is_file():
            continue
        img = cv2.imread(str(img_file), cv2.IMREAD_COLOR)
        if img is None:
            continue
        cam_meta = (meta.get("cameras") or {}).get(cam_name) or {}
        calib = _camera_extrinsics_and_k(cam_meta)
        if calib is not None:
            t_c_b, k_mat, dist, dist_model = calib
            hw = (img.shape[0], img.shape[1])
            if corners_base:
                poly_pts = []
                for cname in ("near_left", "near_right", "far_right", "far_left"):
                    if cname in corners_base:
                        uv = _project_point_base(corners_base[cname], t_c_b, k_mat, dist, dist_model, hw)
                        if uv is not None:
                            poly_pts.append(uv)
                if len(poly_pts) >= 3:
                    cv2.polylines(img, [np.asarray(poly_pts, dtype=np.int32)], True, (255, 255, 0), 3)
            if dots_base:
                for label, (pt3, bgr) in dots_base.items():
                    uv = _project_point_base(pt3, t_c_b, k_mat, dist, dist_model, hw)
                    if uv is not None:
                        cv2.circle(img, uv, 9, bgr, -1)
                        cv2.circle(img, uv, 11, (0, 0, 0), 2)
                        cv2.putText(img, label, (uv[0] + 10, max(22, uv[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, bgr, 2)
        tile = cv2.resize(img, (420, 280), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"{title} | {cam_name}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        if banner:
            cv2.putText(tile, banner[:48], (8, 268), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
        tiles.append(tile)
    if not tiles:
        return None
    out_file.parent.mkdir(parents=True, exist_ok=True)
    strip = np.hstack(tiles)
    return str(out_file) if cv2.imwrite(str(out_file), strip) else None


def _build_keyframes(
    frames: Sequence[tuple[Path, dict[str, Any]]],
    raw_trace: Sequence[dict[str, Any]],
    out_dir: Path,
) -> dict[str, str]:
    """Render compact annotated keyframe strips (observe, hover, post-lift, post-fold)."""
    if not frames:
        return {}
    by_key: dict[str, tuple[Path, dict[str, Any]]] = {}
    for folder, meta in frames:
        for key in (meta.get("observation_id"), meta.get("frame_id"), folder.name):
            if isinstance(key, str) and key:
                by_key[key] = (folder, meta)
        for cam_meta in (meta.get("cameras") or {}).values():
            if isinstance(cam_meta, Mapping) and isinstance(cam_meta.get("path"), str):
                by_key[Path(cam_meta["path"]).parent.name] = (folder, meta)
    kf_events = [ev for ev in raw_trace if ev.get("event") == "keyframe"]
    kf_dir = out_dir / "keyframes"
    saved: dict[str, str] = {}

    def _match_frame(ev: Mapping[str, Any] | None) -> tuple[Path, dict[str, Any]] | None:
        if not ev:
            return None
        oid = ev.get("observation_id")
        if isinstance(oid, str) and oid:
            return by_key.get(oid)
        for path_str in (ev.get("cameras") or {}).values():
            if isinstance(path_str, str) and (frame := by_key.get(Path(path_str).parent.name)):
                return frame
        return None

    # 1. Observe overlay (segmented towel polygon + planned grasp/receive dots).
    obs_kf = next((ev for ev in kf_events if ev.get("tag") == "observe"), None)
    if (matched := _match_frame(obs_kf)):
        obs_folder, obs_meta = matched
        corners = (obs_kf or {}).get("corners_base")
        if corners is None:
            loc_ev = next((ev for ev in raw_trace if ev.get("event") == "initial_towel_localized"), None)
            if loc_ev:
                corners = loc_ev.get("corners_base")
        dots: dict[str, tuple[Sequence[float], tuple[int, int, int]]] = {}
        if obs_kf:
            pg = obs_kf.get("planned_grasps") or {}
            pr = obs_kf.get("planned_receives") or {}
            if "left" in pg:
                dots["L_grasp"] = (pg["left"], (0, 255, 0))
            if "right" in pg:
                dots["R_grasp"] = (pg["right"], (255, 0, 255))
            if "left" in pr:
                dots["L_recv"] = (pr["left"], (0, 165, 255))
            if "right" in pr:
                dots["R_recv"] = (pr["right"], (0, 140, 255))
        path_obs = _render_keyframe_strip(
            obs_folder, obs_meta, kf_dir / "observe_overlay.jpg",
            title="observe", corners_base=corners, dots_base=dots,
        )
        if path_obs:
            saved["observe_overlay"] = path_obs

    # 2. Hover close-up overlay (planned vs refined grasp dots).
    hover_kfs = [ev for ev in kf_events if str(ev.get("tag", "")).endswith("_hover")]
    if hover_kfs and (matched := _match_frame(hover_kfs[-1])):
        hkf = hover_kfs[-1]
        h_folder, h_meta = matched
        h_dots: dict[str, tuple[Sequence[float], tuple[int, int, int]]] = {}
        pg = hkf.get("planned_grasps") or {}
        if "left" in pg:
            h_dots["L_plan"] = (pg["left"], (0, 255, 255))
        if "right" in pg:
            h_dots["R_plan"] = (pg["right"], (0, 255, 255))
        ref_evs = [ev for ev in raw_trace if ev.get("event") == "hover_refine" and ev.get("stage") == hkf.get("stage")]
        banner = ""
        if ref_evs and ref_evs[-1].get("applied"):
            sides = ref_evs[-1].get("sides") or {}
            parts = []
            for sname, label in (("left", "L_ref"), ("right", "R_ref")):
                sdata = sides.get(sname) or {}
                if sdata.get("applied") and sname in pg and "delta_base" in sdata:
                    shifted = (np.asarray(pg[sname], dtype=np.float64) + np.asarray(sdata["delta_base"], dtype=np.float64)).tolist()
                    h_dots[label] = (shifted, (0, 255, 0))
                    parts.append(f"{sname[0].upper()}:dt={sdata.get('delta_t_mm', 0)}mm,dz={sdata.get('delta_z_mm', 0)}mm")
            banner = " ".join(parts)
        path_h = _render_keyframe_strip(
            h_folder, h_meta, kf_dir / "hover_closeup.jpg",
            title="hover", dots_base=h_dots, banner=banner,
        )
        if path_h:
            saved["hover_closeup"] = path_h

    # 3. Post-lift keyframe.
    lift_kfs = [ev for ev in kf_events if str(ev.get("tag", "")).endswith("_post_lift")]
    if lift_kfs and (matched := _match_frame(lift_kfs[-1])):
        l_folder, l_meta = matched
        proof_evs = [ev for ev in raw_trace if ev.get("event") == "proof_lift"]
        banner = ""
        if proof_evs:
            p_last = proof_evs[-1]
            banner = "proof_lift:OK" if p_last.get("ok") else f"proof_lift:FAIL({p_last.get('reason', '')})"
        path_l = _render_keyframe_strip(l_folder, l_meta, kf_dir / "post_lift.jpg", title="post_lift", banner=banner)
        if path_l:
            saved["post_lift"] = path_l

    # 4. Post-fold keyframe.
    for tag, verification in (("post_fold1", "fold1_half_fold_verify"), ("post_fold", "fold2_terminal_verify")):
        event = next((ev for ev in reversed(kf_events) if ev.get("tag") == tag), None)
        if not (matched := _match_frame(event)):
            continue
        v = next((ev for ev in reversed(raw_trace) if ev.get("event") == verification), None)
        banner = f"ratio={v.get('area_ratio')} rect={v.get('rectangularity')} ok={v.get('ok')}" if v else ""
        path_f = _render_keyframe_strip(*matched, kf_dir / f"{tag}.jpg", title=tag, banner=banner)
        if path_f:
            saved[tag] = path_f

    return saved


def build_digest(
    target_path: str | Path,
    *,
    output_dir: Path | None = None,
    mcap_path: str | Path | None = None,
    camera: str | None = None,
    extra_frame_roots: Sequence[Path] = (),
) -> dict[str, Any]:
    """Build a unified offline multimodal review/failure digest from a trial or session."""
    import cv2

    target = Path(target_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Target path does not exist: {target}")
    out_dir = Path(output_dir).resolve() if output_dir else (target / "digest")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = _discover_frames(target, extra_roots=extra_frame_roots)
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
        latest_folder, _ = frames[-1]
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

    # Collect failure bundles, run receipts, and trace.json summary.
    failure_bundles = [
        json.loads(p.read_text())
        for p in sorted(target.glob("**/failure.json"))
    ]
    run_results = [
        {"path": str(p), "summary": json.loads(p.read_text())}
        for p in sorted(target.glob("**/result.json"))
    ]
    trace_files = sorted(target.glob("**/trace.json"), key=lambda p: p.stat().st_mtime)
    trace_summary, raw_trace = _summarize_trace(
        trace_files[-1] if trace_files else None, run_results, failure_bundles
    )
    keyframes = _build_keyframes(frames, raw_trace, out_dir)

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
        "keyframes": keyframes,
        "trace_summary": trace_summary,
        "failure_bundles": failure_bundles,
        "run_results": run_results,
        "telemetry": telemetry,
        "ok": True,
    }
    digest_file = out_dir / "digest.json"
    write_private_json(digest_file, payload)
    return {**payload, "digest_path": str(digest_file)}
