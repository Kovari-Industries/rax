"""Offline session review scorecard, grasp/probe breakdown, caller provenance, and contact sheet.

Reads saved session artifacts (``mcp.jsonl``, ``operator/evo-actions.jsonl``,
``agent-lifecycle.json``, ``session-runtime.json``, ``agent-workspace/code/*.py``,
``agent-workspace/runtime/frames/``) strictly read-only unless ``output_dir`` is given.
"""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

from rax.storage_root import artifact_root

ACTION_TOOLS = frozenset(
    {
        "evo_follow_path",
        "evo_set_grip",
        "evo_gripper",
        "evo_probe_surface",
        "evo_move_body",
        "evo_move_eef",
        "evo_move_pair",
        "evo_move_joints",
        "evo_move_carriage",
        "evo_move_neck",
        "evo_normal_slide",
        "evo_drive",
        "evo_hold",
    }
)
MOTION_LIFT_TOOLS = frozenset(
    {"evo_follow_path", "evo_move_eef", "evo_move_pair", "evo_move_body", "evo_move_joints"}
)


def _unwrap_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _aid_num(action_id: str) -> int:
    tail = str(action_id).rsplit("-", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def _fmt_local_time(ts: float | None) -> str:
    if not isinstance(ts, (int, float)):
        return "-"
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def resolve_session_dir(target: str | Path | None) -> Path:
    """Resolve an explicit session directory or ``'latest'`` under ``artifact_root()/sessions``."""
    if target is None or str(target).strip() in ("", "latest"):
        sessions_dir = artifact_root() / "sessions"
        if not sessions_dir.is_dir():
            raise FileNotFoundError(f"No sessions directory found at {sessions_dir}")
        candidates = sorted(
            (p for p in sessions_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise FileNotFoundError(f"No sessions found under {sessions_dir}")
        return candidates[0].resolve()
    resolved = Path(target).expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Session directory not found: {resolved}")
    return resolved


def _scan_workspace_code(workspace: Path) -> tuple[list[dict[str, Any]], list[str]]:
    scripts: list[dict[str, Any]] = []
    code_dir = workspace / "code"
    if code_dir.is_dir():
        for py in sorted(code_dir.rglob("*.py")):
            if "__pycache__" in py.parts:
                continue
            funcs: list[str] = []
            try:
                tree = ast.parse(py.read_text(encoding="utf-8", errors="replace"), filename=str(py))
                funcs = [
                    node.name
                    for node in tree.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                ]
            except (OSError, SyntaxError):
                pass
            scripts.append(
                {
                    "path": py.relative_to(workspace).as_posix(),
                    "bytes": py.stat().st_size,
                    "symbols": funcs[:20],
                }
            )
    skills: list[str] = []
    skills_dir = workspace / "skill-library" / "skills"
    if skills_dir.is_dir():
        for entry in sorted(skills_dir.iterdir()):
            if entry.is_dir() and (entry / "SKILL.md").is_file():
                skills.append(entry.name)
    return scripts, skills


def _load_evo_action_finals(session_dir: Path) -> dict[str, dict[str, Any]]:
    """Index terminal ``action_result`` records from ``operator/evo-actions.jsonl`` by action_id."""
    path = session_dir / "operator" / "evo-actions.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("event") == "action_result" and isinstance(rec.get("result"), dict):
            res = rec["result"]
            aid = res.get("action_id")
            if isinstance(aid, str):
                out[aid] = res
    return out


def _parse_iso_utc(line: str) -> float | None:
    """Parse ``[2026-12-29T20:49:03.734189Z]`` timestamps from Evo orchestrator logs."""
    idx = line.find("[20")
    if idx < 0:
        return None
    end = line.find("]", idx)
    if end < 0:
        return None
    stamp = line[idx + 1 : end]
    if not stamp.endswith("Z"):
        return None
    try:
        dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc).timestamp()
    except ValueError:
        return None


_CM_OVERRUN_RE = re.compile(r"loop took ([0-9.]+) ms \(missed cycles\s*:\s*(\d+)\)")


def _inspect_evo_log(
    evo_log: Path | None,
    *,
    first_t: float | None,
    last_t: float | None,
    evo_logs_dir: Path | None = None,
) -> dict[str, Any] | None:
    target = evo_log
    if target is None:
        base = evo_logs_dir if evo_logs_dir is not None else (Path.home() / ".local" / "evo" / "logs")
        if not base.is_dir():
            return None
        logs = sorted(base.glob("*/orchestrator.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not logs:
            return None
        if first_t is not None and last_t is not None:
            # Prefer a log whose mtime overlaps or follows the session start.
            for candidate in logs:
                st = candidate.stat()
                if st.st_mtime >= first_t - 600:
                    target = candidate
                    # Keep checking older ones in case a newer run started after this session.
                    if st.st_mtime <= last_t + 3600:
                        break
        if target is None:
            target = logs[0]
    if not target.is_file():
        return None

    deadline_aborts = 0
    deadline_holds = 0
    error_lines: list[str] = []
    warn_lines: list[str] = []
    lo = (first_t - 10.0) if first_t is not None else None
    hi = (last_t + 30.0) if last_t is not None else None

    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        if lo is not None and hi is not None:
            ts = _parse_iso_utc(line)
            if ts is not None and not (lo <= ts <= hi):
                continue
        if "force estimate missed control tick deadline" in line:
            deadline_aborts += 1
            warn_lines.append(line[:240])
        elif "holding waypoint for one retry" in line:
            deadline_holds += 1
            warn_lines.append(line[:240])
        elif "[ERROR]" in line:
            error_lines.append(line[:240])
        elif "[WARN]" in line:
            warn_lines.append(line[:240])

    cm_log = target.parent / "controller_manager.unit.log"
    cm_overruns = 0
    cm_max_overrun_ms: float | None = None
    cm_max_missed_cycles = 0
    cm_write_errors = 0
    cm_samples: list[str] = []
    if cm_log.is_file():
        for line in cm_log.read_text(encoding="utf-8", errors="replace").splitlines():
            if lo is not None and hi is not None:
                ts = _parse_iso_utc(line)
                if ts is not None and not (lo <= ts <= hi):
                    continue
            if "Overrun detected!" in line:
                cm_overruns += 1
                m = _CM_OVERRUN_RE.search(line)
                if m:
                    dur_ms = float(m.group(1))
                    missed = int(m.group(2))
                    if cm_max_overrun_ms is None or dur_ms > cm_max_overrun_ms:
                        cm_max_overrun_ms = round(dur_ms, 2)
                    if missed > cm_max_missed_cycles:
                        cm_max_missed_cycles = missed
                cm_samples.append(line[:240])
            elif "Failed to set value for joint" in line:
                cm_write_errors += 1
                cm_samples.append(line[:240])

    return {
        "path": str(target),
        "force_deadline_aborts": deadline_aborts,
        "force_deadline_holds": deadline_holds,
        "warn_count": len(warn_lines),
        "error_count": len(error_lines),
        "sample_warnings": warn_lines[:10],
        "sample_errors": error_lines[:10],
        "controller_manager_log": str(cm_log) if cm_log.is_file() else None,
        "cm_overruns": cm_overruns,
        "cm_max_overrun_ms": cm_max_overrun_ms,
        "cm_max_missed_cycles": cm_max_missed_cycles,
        "cm_write_errors": cm_write_errors,
        "cm_samples": cm_samples[:10],
    }


def _collect_head_frames(workspace: Path) -> list[tuple[float, str, Path]]:
    frames_dir = workspace / "runtime" / "frames"
    found: list[tuple[float, str, Path]] = []
    if not frames_dir.is_dir():
        return found
    for sub in frames_dir.iterdir():
        if not sub.is_dir():
            continue
        base_img = sub / "base.jpg"
        if base_img.is_file():
            found.append((base_img.stat().st_mtime, sub.name, base_img))
    found.sort(key=lambda item: item[0])
    return found


def _select_milestones(frames: list[tuple[float, str, Path]], max_frames: int = 6) -> list[dict[str, Any]]:
    if not frames:
        return []
    if len(frames) <= max_frames:
        indices = list(range(len(frames)))
    else:
        step = (len(frames) - 1) / (max_frames - 1)
        indices = sorted({round(i * step) for i in range(max_frames)})
    labels = ["start"] + [f"t{i}" for i in range(1, max(1, len(indices) - 1))] + (["latest"] if len(indices) > 1 else [])
    out: list[dict[str, Any]] = []
    for idx, label in zip(indices, labels):
        ts, fid, path = frames[idx]
        out.append({"label": label, "time": _fmt_local_time(ts), "frame_id": fid, "path": str(path)})
    return out


def _render_contact_sheet(milestones: list[dict[str, Any]], dest: Path) -> str | None:
    if not milestones:
        return None
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    tiles = []
    tile_w, tile_h = 480, 270
    banner_h = 26
    for item in milestones:
        p = Path(item["path"])
        if not p.is_file():
            continue
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((tile_w, tile_h))
        tiles.append((item, rgb))
    if not tiles:
        return None
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + banner_h)), (18, 18, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, (item, img) in enumerate(tiles):
        r, c = divmod(idx, cols)
        x0 = c * tile_w
        y0 = r * (tile_h + banner_h)
        sheet.paste(img, (x0, y0 + banner_h))
        caption = f"{item['label']} | {item['time']} | {item['frame_id'][:10]}"
        draw.text((x0 + 8, y0 + 6), caption, fill=(240, 240, 240))
    dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(dest, format="JPEG", quality=88)
    return str(dest)


def _nearest_frame(
    observations: list[tuple[float, dict[str, str]]],
    target_t: float,
    *,
    direction: str,
) -> dict[str, str] | None:
    if not observations:
        return None
    if direction == "before":
        cands = [item for item in observations if item[0] <= target_t + 0.5]
        return cands[-1][1] if cands else None
    cands = [item for item in observations if item[0] >= target_t - 0.5]
    return cands[0][1] if cands else None


def review_session(
    target: str | Path | None = None,
    *,
    evo_log: str | Path | None = None,
    include_evo_log: bool = True,
    evo_logs_dir: Path | None = None,
    output_dir: str | Path | None = None,
    include_strip: bool = True,
) -> dict[str, Any]:
    """Build a structured review scorecard for a saved or running RAX session."""
    session_dir = resolve_session_dir(target)
    workspace = session_dir / "agent-workspace"
    lifecycle = _read_json(session_dir / "agent-lifecycle.json")
    runtime_cfg = _read_json(session_dir / "session-runtime.json")
    evo_finals = _load_evo_action_finals(session_dir)

    mcp_path = session_dir / "mcp.jsonl"
    calls_by_id: dict[str, dict[str, Any]] = {}
    tool_counts: Counter[str] = Counter()
    error_ops: Counter[str] = Counter()
    preview_refusals: Counter[str] = Counter()
    ik_refusals: Counter[str] = Counter()
    other_errors: Counter[tuple[str, str]] = Counter()
    action_dispatches: dict[str, dict[str, Any]] = {}
    action_terminals: dict[str, dict[str, Any]] = {}
    probe_ids: list[str] = []
    grip_retains: list[dict[str, Any]] = []
    observations: list[tuple[float, dict[str, str]]] = []
    caller_stats: dict[str, dict[str, Any]] = {}
    impedance_calls: list[dict[str, Any]] = []
    gravity_info: dict[str, Any] | None = None
    first_t: float | None = None
    last_t: float | None = None

    if mcp_path.is_file():
        for raw_line in mcp_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not raw_line.strip():
                continue
            try:
                rec = json.loads(raw_line)
            except ValueError:
                continue
            t = rec.get("time")
            if isinstance(t, (int, float)):
                if first_t is None:
                    first_t = float(t)
                last_t = float(t)
            ev = rec.get("event")
            cid = str(rec.get("call_id") or "")
            tool = str(rec.get("tool") or "")

            if ev == "mcp_request":
                calls_by_id[cid] = rec
                if tool:
                    tool_counts[tool] += 1
                caller = rec.get("caller")
                if isinstance(caller, Mapping):
                    key = str(
                        caller.get("script")
                        or caller.get("helper")
                        or caller.get("function")
                        or "unknown"
                    )
                    fn = str(caller.get("function") or "")
                    helper = str(caller.get("helper") or "")
                    label = f"{key}:{fn}" if fn and not key.endswith(f":{fn}") else key
                    slot = caller_stats.setdefault(
                        label,
                        {"caller": label, "helper": helper or None, "calls": 0, "actions": 0, "errors": 0, "tools": Counter()},
                    )
                    slot["calls"] += 1
                    if tool:
                        slot["tools"][tool] += 1
                    if tool in ACTION_TOOLS:
                        slot["actions"] += 1
                if tool == "evo_set_impedance":
                    impedance_calls.append({"time": _fmt_local_time(t), "arguments": rec.get("arguments")})

            elif ev == "mcp_error":
                op = str(rec.get("operation") or tool or "unknown")
                rsn = str(rec.get("reason") or "")[:120]
                error_ops[op] += 1
                if op == "evo_preview":
                    preview_refusals[rsn] += 1
                elif op == "evo_ik":
                    ik_refusals[rsn] += 1
                else:
                    other_errors[(op, rsn)] += 1
                req = calls_by_id.get(cid) or {}
                caller = req.get("caller")
                if isinstance(caller, Mapping):
                    key = str(
                        caller.get("script")
                        or caller.get("helper")
                        or caller.get("function")
                        or "unknown"
                    )
                    fn = str(caller.get("function") or "")
                    label = f"{key}:{fn}" if fn and not key.endswith(f":{fn}") else key
                    if label in caller_stats:
                        caller_stats[label]["errors"] += 1

            elif ev == "mcp_result":
                req = calls_by_id.get(cid) or {}
                args = req.get("arguments") if isinstance(req.get("arguments"), dict) else {}
                res = _unwrap_json(rec.get("result"))
                if not isinstance(res, dict):
                    continue
                if tool == "evo_status" and gravity_info is None:
                    if "gravity_by_side" in res or "gravity_source" in res:
                        gravity_info = {
                            "gravity_source": res.get("gravity_source"),
                            "gravity_by_side": res.get("gravity_by_side"),
                            "base_tilt_deg": res.get("base_tilt_deg"),
                        }
                if tool == "evo_observe" and isinstance(t, (int, float)):
                    cams = res.get("cameras")
                    if isinstance(cams, dict):
                        paths = {
                            cname: str((workspace / cval["path"]).resolve())
                            for cname, cval in cams.items()
                            if isinstance(cval, dict) and isinstance(cval.get("path"), str)
                        }
                        if paths:
                            observations.append((float(t), paths))
                if tool in ACTION_TOOLS:
                    aid = res.get("action_id")
                    if isinstance(aid, str):
                        entry = {
                            "action_id": aid,
                            "action_num": _aid_num(aid),
                            "time_s": float(t) if isinstance(t, (int, float)) else None,
                            "time": _fmt_local_time(t),
                            "tool": tool,
                            "arguments": args,
                            "caller": req.get("caller"),
                        }
                        action_dispatches[aid] = entry
                        if tool == "evo_probe_surface":
                            probe_ids.append(aid)
                        if tool == "evo_set_grip" and args.get("retain") is True:
                            grip_retains.append(entry)
                if tool in ("rax_wait_action", "evo_action_status") and res.get("state") in (
                    "succeeded",
                    "failed",
                    "cancelled",
                ):
                    aid = res.get("action_id")
                    if isinstance(aid, str) and aid not in action_terminals:
                        action_terminals[aid] = {
                            "time_s": float(t) if isinstance(t, (int, float)) else None,
                            "result": res,
                        }

    # Merge terminal receipts from operator/evo-actions.jsonl if any finished without a wait log.
    for aid, res in evo_finals.items():
        if aid not in action_terminals and res.get("state") in ("succeeded", "failed", "cancelled"):
            action_terminals[aid] = {"time_s": None, "result": res}

    ordered_actions = sorted(action_dispatches.values(), key=lambda item: item["action_num"])
    state_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    failed_actions: list[dict[str, Any]] = []
    reversed_contact_guards: list[dict[str, Any]] = []
    contact_stop_hits = 0

    for item in ordered_actions:
        aid = item["action_id"]
        args = item.get("arguments") if isinstance(item.get("arguments"), Mapping) else {}
        guard_normal: Any = None
        guard_side: Any = None
        if item["tool"] == "evo_probe_surface":
            guard_normal = args.get("normal_base")
            guard_side = args.get("side")
        elif item["tool"] == "evo_follow_path" and isinstance(args.get("contact_stop"), Mapping):
            cs_arg = args["contact_stop"]
            guard_normal = cs_arg.get("normal_base")
            guard_side = cs_arg.get("side")
        if (
            isinstance(guard_normal, list)
            and len(guard_normal) == 3
            and all(isinstance(v, (int, float)) for v in guard_normal)
            and float(guard_normal[2]) > 0.5
        ):
            reversed_contact_guards.append(
                {
                    "action_num": item["action_num"],
                    "time": item["time"],
                    "tool": item["tool"],
                    "side": guard_side,
                    "normal_base": [round(float(v), 4) for v in guard_normal],
                    "caller": item.get("caller"),
                }
            )
        term = (action_terminals.get(aid) or {}).get("result") or {}
        st = str(term.get("state") or "running")
        rsn = str(term.get("reason") or "")
        if st in ("succeeded", "failed", "cancelled"):
            state_counts[st] += 1
            reason_counts[f"{st}:{rsn}"] += 1
        if st == "succeeded" and rsn == "contact_detected" and item["tool"] != "evo_probe_surface":
            contact_stop_hits += 1
        if st in ("failed", "cancelled"):
            failed_actions.append(
                {
                    "action_num": item["action_num"],
                    "time": item["time"],
                    "tool": item["tool"],
                    "state": st,
                    "reason": rsn,
                    "physical_stop_verified": term.get("physical_stop_verified"),
                    "caller": item.get("caller"),
                }
            )

    probes: list[dict[str, Any]] = []
    for aid in sorted(set(probe_ids), key=_aid_num):
        disp = action_dispatches[aid]
        args = disp["arguments"]
        term = (action_terminals.get(aid) or {}).get("result") or {}
        ps = term.get("probe_surface") if isinstance(term.get("probe_surface"), dict) else {}
        cs = term.get("contact_stop") if isinstance(term.get("contact_stop"), dict) else {}
        probes.append(
            {
                "action_num": disp["action_num"],
                "time": disp["time"],
                "side": args.get("side"),
                "max_descent_m": args.get("max_descent_m"),
                "min_z_score": args.get("min_z_score"),
                "qualified": bool(ps.get("contact_qualified") is True),
                "reason": ps.get("reason") or term.get("reason"),
                "travel_m": ps.get("travel_m"),
                "contact_z_m": ps.get("contact_z_m"),
                "z_score": ps.get("z_score") if ps.get("z_score") is not None else cs.get("z_score"),
                "uncertainty_n": ps.get("uncertainty_n")
                if ps.get("uncertainty_n") is not None
                else cs.get("uncertainty_n"),
                "detection_mode": ps.get("detection_mode"),
                "baseline_normal_force_n": ps.get("baseline_normal_force_n"),
                "peak_normal_force_n": ps.get("peak_normal_force_n"),
                "peak_z_score": ps.get("peak_z_score"),
                "uncertainty_at_peak_n": ps.get("uncertainty_at_peak_n"),
            }
        )

    # Grasp attempt scorecard: pair each retain=True close with finger telemetry + next lift.
    grasps: list[dict[str, Any]] = []
    action_by_num = {a["action_num"]: a for a in ordered_actions}
    for g in sorted(grip_retains, key=lambda item: item["action_num"]):
        aid = g["action_id"]
        side = str(g["arguments"].get("side") or "?")
        final = evo_finals.get(aid) or {}
        fstate = final.get("final_state") if isinstance(final.get("final_state"), dict) else {}
        pos_map = fstate.get("positions") if isinstance(fstate.get("positions"), dict) else {}
        eff_map = fstate.get("efforts") if isinstance(fstate.get("efforts"), dict) else {}
        sides = ("left", "right") if side == "both" else (side,)
        finger_pos = {s: round(float(pos_map[f"{s}_finger_joint1"]), 4) for s in sides if f"{s}_finger_joint1" in pos_map}
        finger_eff = {s: round(float(eff_map[f"{s}_finger_joint1"]), 3) for s in sides if f"{s}_finger_joint1" in eff_map}

        next_lift = None
        for offset in (1, 2):
            nxt = action_by_num.get(g["action_num"] + offset)
            if nxt and nxt["tool"] in MOTION_LIFT_TOOLS:
                nxt_term = (action_terminals.get(nxt["action_id"]) or {}).get("result") or {}
                next_lift = {
                    "action_num": nxt["action_num"],
                    "tool": nxt["tool"],
                    "state": nxt_term.get("state", "running"),
                    "reason": nxt_term.get("reason"),
                    "time_s": nxt["time_s"],
                }
                break

        pre_frame = _nearest_frame(observations, g["time_s"], direction="before") if g["time_s"] is not None else None
        post_t = (next_lift["time_s"] if next_lift and next_lift["time_s"] is not None else g["time_s"])
        post_frame = _nearest_frame(observations, post_t + 1.0, direction="after") if post_t is not None else None
        grasps.append(
            {
                "action_num": g["action_num"],
                "time": g["time"],
                "side": side,
                "target_rad": g["arguments"].get("position_rad"),
                "measured_rad": finger_pos or None,
                "effort_nm": finger_eff or None,
                "next_lift": {k: v for k, v in next_lift.items() if k != "time_s"} if next_lift else None,
                "pre_head": (pre_frame or {}).get("base"),
                "post_head": (post_frame or {}).get("base"),
                "caller": g.get("caller"),
            }
        )

    workspace_scripts, skill_library = _scan_workspace_code(workspace)
    head_frames = _collect_head_frames(workspace)
    milestones = _select_milestones(head_frames)

    started_at = lifecycle.get("started_at")
    finished_at = lifecycle.get("finished_at")
    log_starts = [float(v) for v in (first_t, started_at) if isinstance(v, (int, float))]
    log_first_t = min(log_starts) if log_starts else None
    evo_log_report = (
        _inspect_evo_log(
            Path(evo_log).expanduser().resolve() if evo_log else None,
            first_t=log_first_t,
            last_t=last_t,
            evo_logs_dir=evo_logs_dir,
        )
        if include_evo_log
        else None
    )

    elapsed_min = round((last_t - first_t) / 60.0, 2) if (first_t is not None and last_t is not None) else 0.0
    wall_min = (
        round((float(finished_at) - float(started_at)) / 60.0, 2)
        if isinstance(started_at, (int, float)) and isinstance(finished_at, (int, float))
        else elapsed_min
    )
    terminal_total = sum(state_counts.values())
    success_rate = round(100.0 * state_counts["succeeded"] / terminal_total, 1) if terminal_total else None

    callers_out = [
        {
            "caller": v["caller"],
            "helper": v["helper"],
            "calls": v["calls"],
            "actions": v["actions"],
            "errors": v["errors"],
            "top_tools": v["tools"].most_common(4),
        }
        for v in sorted(caller_stats.values(), key=lambda x: (-x["actions"], -x["calls"], x["caller"]))
    ]

    report: dict[str, Any] = {
        "session": {
            "id": session_dir.name,
            "path": str(session_dir),
            "status": lifecycle.get("status", "unknown"),
            "returncode": lifecycle.get("returncode"),
            "cli": runtime_cfg.get("cli") or lifecycle.get("cli"),
            "model": runtime_cfg.get("model"),
            "effort": runtime_cfg.get("effort"),
            "first_mcp_time": _fmt_local_time(first_t),
            "last_mcp_time": _fmt_local_time(last_t),
            "elapsed_min": elapsed_min,
            "wall_min": wall_min,
            "mcp_calls": sum(tool_counts.values()),
            "top_tools": tool_counts.most_common(10),
        },
        "actions": {
            "dispatched": len(action_dispatches),
            "terminal": terminal_total,
            "succeeded": state_counts["succeeded"],
            "failed": state_counts["failed"],
            "cancelled": state_counts["cancelled"],
            "success_rate_pct": success_rate,
            "contact_stop_hits": contact_stop_hits,
            "reversed_contact_guards": reversed_contact_guards,
            "reasons": dict(reason_counts),
            "failed_actions": failed_actions,
        },
        "probes": {
            "total": len(probes),
            "qualified": sum(1 for p in probes if p["qualified"]),
            "items": probes,
        },
        "grasps": {
            "retain_attempts": len(grasps),
            "items": grasps,
        },
        "refusals": {
            "total_mcp_errors": sum(error_ops.values()),
            "by_operation": dict(error_ops.most_common()),
            "top_preview_refusals": preview_refusals.most_common(6),
            "top_ik_refusals": ik_refusals.most_common(6),
            "other_errors": [(op, rsn, cnt) for (op, rsn), cnt in other_errors.most_common(6)],
        },
        "impedance_calls": len(impedance_calls),
        "gravity": gravity_info,
        "callers": {
            "recorded_callers": callers_out,
            "workspace_scripts": workspace_scripts,
            "skill_library": skill_library,
        },
        "evo_log": evo_log_report,
        "milestones": milestones,
        "artifacts": {
            "progress_md": str(workspace / "memory" / "PROGRESS.md")
            if (workspace / "memory" / "PROGRESS.md").is_file()
            else None,
            "tips_md": str(workspace / "memory" / "TIPS.md")
            if (workspace / "memory" / "TIPS.md").is_file()
            else None,
            "review_dir": None,
            "contact_sheet": None,
        },
    }

    if output_dir is not None:
        out_root = Path(output_dir).expanduser().resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        report["artifacts"]["review_dir"] = str(out_root)
        if include_strip:
            strip_path = _render_contact_sheet(milestones, out_root / "review_strip.jpg")
            report["artifacts"]["contact_sheet"] = strip_path
        (out_root / "review.json").write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        (out_root / "review.md").write_text(format_review_markdown(report), encoding="utf-8")

    return report


def format_review_markdown(report: Mapping[str, Any]) -> str:
    """Format a compact, scannable Markdown session scorecard."""
    sess = report["session"]
    acts = report["actions"]
    probes = report["probes"]
    grasps = report["grasps"]
    refs = report["refusals"]
    callers = report["callers"]
    evo_log = report.get("evo_log")
    artifacts = report.get("artifacts") or {}

    rate = f"{acts['success_rate_pct']:.1f}%" if acts["success_rate_pct"] is not None else "-"
    lines = [
        f"# Session Review: `{sess['id']}`",
        "",
        f"- **Status:** `{sess['status']}` (rc={sess['returncode']}) · **Harness:** `{sess['cli']}` / `{sess['model']}` (`{sess['effort']}`)",
        f"- **Window:** {sess['first_mcp_time']} -> {sess['last_mcp_time']} ({sess['elapsed_min']:.1f} min motion / {sess['wall_min']:.1f} min wall) · **MCP calls:** {sess['mcp_calls']}",
        f"- **Actions:** {acts['succeeded']}/{acts['terminal']} succeeded ({rate}) · failed={acts['failed']} · contact_stops={acts['contact_stop_hits']} · `evo_set_impedance`={report['impedance_calls']}",
        f"- **Probes:** {probes['qualified']}/{probes['total']} qualified · **Retained grasp attempts:** {grasps['retain_attempts']} · **MCP refusals:** {refs['total_mcp_errors']}",
    ]
    if evo_log:
        cm_suffix = ""
        if evo_log.get("controller_manager_log"):
            overrun_extra = (
                f" (max {evo_log['cm_max_overrun_ms']:.1f} ms / {evo_log['cm_max_missed_cycles']} cycles)"
                if evo_log.get("cm_overruns") and isinstance(evo_log.get("cm_max_overrun_ms"), (int, float))
                else ""
            )
            cm_suffix = f" · cm_overruns={evo_log['cm_overruns']}{overrun_extra} · cm_write_errors={evo_log['cm_write_errors']}"
        lines.append(
            f"- **Evo log:** aborts={evo_log['force_deadline_aborts']} · 1-tick holds={evo_log['force_deadline_holds']} · warns={evo_log['warn_count']} · errors={evo_log['error_count']}{cm_suffix} (`{evo_log['path']}`)"
        )
    reversed_guards = acts.get("reversed_contact_guards") or []
    if reversed_guards:
        nums = ", ".join(f"#{g['action_num']}" for g in reversed_guards[:10])
        lines.append(
            f"- **Warning — upward contact guards (`normal_base.z > 0.5`):** {len(reversed_guards)} action(s) ({nums})"
        )
    if artifacts.get("contact_sheet"):
        lines.append(f"- **Contact sheet:** `{artifacts['contact_sheet']}`")

    if acts["failed_actions"]:
        lines.extend(["", "## Failed actions", "| # | Time | Tool | State | Reason | Stop OK |", "|---:|---|---|---|---|---|"])
        for fa in acts["failed_actions"]:
            lines.append(
                f"| {fa['action_num']} | {fa['time']} | `{fa['tool']}` | {fa['state']} | {fa['reason']} | {fa['physical_stop_verified']} |"
            )

    if probes["items"]:
        lines.extend(["", "## Surface probes", "| # | Time | Side | max_d (m) | min_z | Qualified | Travel (m) | z / sigma (peak) | Mode | Reason |", "|---:|---|---|---:|---:|---|---:|---|---|---|"])
        for p in probes["items"]:
            if isinstance(p.get("z_score"), (int, float)) and isinstance(p.get("uncertainty_n"), (int, float)):
                zs = f"{p['z_score']:.2f} / {p['uncertainty_n']:.2f}"
            elif isinstance(p.get("peak_z_score"), (int, float)) and isinstance(p.get("uncertainty_at_peak_n"), (int, float)):
                pk_f = f" ({p['peak_normal_force_n']:.1f} N)" if isinstance(p.get("peak_normal_force_n"), (int, float)) else ""
                zs = f"peak {p['peak_z_score']:.2f} / {p['uncertainty_at_peak_n']:.2f}{pk_f}"
            else:
                zs = "-"
            tr = f"{p['travel_m']:.4f}" if isinstance(p.get("travel_m"), (int, float)) else "-"
            md = f"{p['max_descent_m']:.3f}" if isinstance(p.get("max_descent_m"), (int, float)) else "-"
            mode = str(p.get("detection_mode") or "-")
            lines.append(
                f"| {p['action_num']} | {p['time']} | {p['side']} | {md} | {p['min_z_score']} | {p['qualified']} | {tr} | {zs} | {mode} | {p['reason']} |"
            )

    if grasps["items"]:
        lines.extend(["", "## Retained grasp attempts", "| # | Time | Side | Measured finger (rad) | Effort (Nm) | Follow-up lift |", "|---:|---|---|---|---|---|"])
        for g in grasps["items"][-20:]:
            lift = g.get("next_lift")
            lift_s = f"#{lift['action_num']} `{lift['tool']}` ({lift['state']})" if lift else "-"
            lines.append(
                f"| {g['action_num']} | {g['time']} | {g['side']} | {g['measured_rad'] or '-'} | {g['effort_nm'] or '-'} | {lift_s} |"
            )

    if refs["top_preview_refusals"] or refs["top_ik_refusals"]:
        lines.extend(["", "## Top planner refusals"])
        for rsn, cnt in refs["top_preview_refusals"]:
            lines.append(f"- `{cnt}x evo_preview`: {rsn}")
        for rsn, cnt in refs["top_ik_refusals"]:
            lines.append(f"- `{cnt}x evo_ik`: {rsn}")

    if callers["recorded_callers"] or callers["workspace_scripts"]:
        lines.extend(["", "## Caller provenance & workspace scripts"])
        if callers["recorded_callers"]:
            lines.extend(["| Caller | Helper | Calls | Actions | Errors |", "|---|---|---:|---:|---:|"])
            for c in callers["recorded_callers"][:15]:
                lines.append(
                    f"| `{c['caller']}` | `{c['helper'] or '-'}` | {c['calls']} | {c['actions']} | {c['errors']} |"
                )
        if callers["workspace_scripts"]:
            lines.append("")
            for sc in callers["workspace_scripts"]:
                syms = ", ".join(sc["symbols"][:8]) or "-"
                lines.append(f"- `{sc['path']}` ({sc['bytes']} B): `{syms}`")

    if report["milestones"]:
        lines.extend(["", "## Milestone head frames"])
        for m in report["milestones"]:
            lines.append(f"- **{m['label']}** ({m['time']}): `{m['path']}`")

    return "\n".join(lines) + "\n"
