"""Unified host-only operator CLI (`scripts/rax`).

Composes existing RAX operator tools cleanly without duplicating logic or
touching Evo's workspace:
  - ``run``       Execute a single task (interactive AMP mode or compiled ``--policy`` mode)
  - ``learn``     Execute a bounded exploration/learning trial series (``explore`` or ``revise-between``)
  - ``capture``   Read-only host capture saved directly to ``tasks/<task>/references/<label>.jpg``
  - ``digest``    Unified offline multimodal review/failure bundle (RGB-D + ECC diff + telemetry)
  - ``health``    Multimodal stream & calibration summary table (wraps ``scripts/evo_health_check.py``)
  - ``check``     Fast ground-truth-free pre-flight validator (wraps ``sdk.check``)
  - ``arm | disarm | status | requests | reply | ship`` (delegates to ``scripts/rax-operator``)
  - ``dashboard`` (delegates to ``scripts/run_dashboard.sh``)
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

from rax.harness.launcher import start_shipper
from rax.harness.policy_sandbox import bundle_directory
from rax.json_io import write_private_json
from rax.robots.evo_v3.backend import CAMERAS, DEFAULTS, EvoReader
from rax.robots.evo_v3.wrist_captures import check_wrist_captures, read_paired_wrists, validate_wrist_captures
from rax.service.config import AGENT_HARNESS_PRESETS, DEFAULT_AGENT_PRESET, format_harness_presets
from sdk.evo_wrist_capture import decode_evr1
from sdk.perception import measure_background_compensated_change

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OPERATOR_PASSTHROUGH = ("arm", "disarm", "status", "requests", "reply", "ship")


def _default_task_file(task: str, *, project_root: Path = PROJECT_ROOT) -> Path | None:
    candidate = project_root / "tasks" / task / "TASK.md"
    return candidate if candidate.is_file() else None


def _build_configure_cmd(
    *,
    task: str,
    preset: str = DEFAULT_AGENT_PRESET,
    task_file: Path | None = None,
    task_text: str | None = None,
    robot: str = "evo-v3",
    allow_network: bool = False,
    agent_limits: dict[str, Any] | None = None,
    control_socket: Path | None = None,
    backend_options: Path | None = None,
    towel_station: Path | None = None,
    towel_profile: Path | None = None,
    task_plugin: str | None = None,
    observation_profile: str | None = None,
    session_hours: float | None = None,
    project_root: Path = PROJECT_ROOT,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [
        python_exe,
        str(project_root / "scripts" / "configure_session.py"),
        "--task",
        task,
        "--robot",
        robot,
        "--preset",
        preset,
    ]
    if task_file is not None:
        cmd.extend(["--task-file", str(task_file)])
    elif task_text is not None:
        cmd.extend(["--task-text", task_text])
    else:
        default_tf = _default_task_file(task, project_root=project_root)
        if default_tf is not None:
            cmd.extend(["--task-file", str(default_tf)])
    if allow_network:
        cmd.append("--allow-network")
    if agent_limits:
        cmd.extend(["--agent-limits", json.dumps(agent_limits, sort_keys=True)])
    if control_socket is not None:
        cmd.extend(["--control-socket", str(control_socket)])
    if backend_options is not None:
        cmd.extend(["--backend-options", str(backend_options)])
    if towel_station is not None:
        cmd.extend(["--towel-station", str(towel_station)])
    if towel_profile is not None:
        cmd.extend(["--towel-profile", str(towel_profile)])
    if task_plugin:
        cmd.extend(["--task-plugin", task_plugin])
    if observation_profile:
        cmd.extend(["--observation-profile", observation_profile])
    if session_hours is not None:
        cmd.extend(["--session-hours", str(session_hours)])
    return cmd


def _build_start_cmd(
    config_path: Path,
    *,
    policy: Path | None = None,
    policy_execute: bool = False,
    policy_episodes: int = 1,
    resume: bool = False,
    non_interactive: bool = False,
    prepare_only: bool = False,
    exec_prompt: str | None = None,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    cmd = ["bash", str(project_root / "scripts" / "start_session.sh"), "--config", str(config_path)]
    if policy is not None:
        cmd.extend(["--run-policy", str(policy)])
        if policy_execute:
            cmd.append("--policy-execute")
        if policy_episodes != 1:
            cmd.extend(["--policy-episodes", str(policy_episodes)])
    if resume:
        cmd.append("--resume")
    if non_interactive:
        cmd.append("--non-interactive")
    if prepare_only:
        cmd.append("--prepare-only")
    if exec_prompt is not None:
        cmd.extend(["--exec-prompt", exec_prompt])
    return cmd


def _default_exec(cmd: list[str], *, capture_output: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, text=True, capture_output=capture_output)


def _extract_wrist_captures_config(
    *,
    backend_options_path: Path | None = None,
    resume_path: Path | None = None,
) -> dict[str, Any] | None:
    """Load ``wrist_captures`` config from ``--backend-options`` or ``--resume`` if present."""
    if resume_path is not None and Path(resume_path).is_file():
        payload = json.loads(Path(resume_path).read_text())
        if isinstance(payload, dict):
            opts = payload.get("backend_options")
            if isinstance(opts, dict) and opts.get("wrist_captures"):
                return opts["wrist_captures"]
    if backend_options_path is not None and Path(backend_options_path).is_file():
        payload = json.loads(Path(backend_options_path).read_text())
        if isinstance(payload, dict) and payload.get("wrist_captures"):
            return payload["wrist_captures"]
    return None


def _preflight_required_wrist_captures(
    *,
    backend_options_path: Path | None = None,
    resume_path: Path | None = None,
) -> None:
    """Fail fast on the host when required wrist EVR1 producers are missing or stale."""
    wrist_cfg = _extract_wrist_captures_config(
        backend_options_path=backend_options_path,
        resume_path=resume_path,
    )
    if not wrist_cfg:
        return
    report = check_wrist_captures(wrist_cfg)
    if report["required"] and not report["ok"]:
        details = "; ".join(report["errors"])
        raise RuntimeError(
            "Required host wrist RGB-D capture preflight failed: "
            f"{details}. Start the host wrist capture producer(s) and verify with `scripts/rax health`."
        )


def cmd_run(args: argparse.Namespace, *, runner=_default_exec, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Execute one task in interactive AMP mode or compiled --policy mode."""
    if not args.dry_run and not args.prepare_only:
        _preflight_required_wrist_captures(
            backend_options_path=args.backend_options,
            resume_path=args.resume,
        )
    if args.resume is not None:
        config_path = Path(args.resume).resolve()
        configure_cmd = None
    else:
        configure_cmd = _build_configure_cmd(
            task=args.task,
            preset=args.preset,
            task_file=args.task_file,
            task_text=args.task_text,
            robot=args.robot,
            allow_network=args.allow_network,
            agent_limits=({"model_auto_compact_token_limit": args.codex_auto_compact_tokens}
                          if args.codex_auto_compact_tokens is not None else None),
            control_socket=args.control_socket,
            backend_options=args.backend_options,
            towel_station=args.towel_station,
            towel_profile=args.towel_profile,
            task_plugin=args.task_plugin,
            observation_profile=args.observation_profile,
            session_hours=args.session_hours,
            project_root=project_root,
        )
        if args.dry_run:
            config_path = Path("<configured-operator-input.json>")
        else:
            proc = runner(configure_cmd, capture_output=True)
            if proc.returncode != 0:
                raise RuntimeError(f"configure_session.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
            config_path = Path(proc.stdout.strip().splitlines()[-1]).resolve()

    start_cmd = _build_start_cmd(
        config_path,
        policy=args.policy,
        policy_execute=args.policy_execute,
        policy_episodes=args.policy_episodes,
        resume=args.resume is not None,
        non_interactive=args.non_interactive,
        prepare_only=args.prepare_only,
        exec_prompt=args.exec_prompt,
        project_root=project_root,
    )
    if args.dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "configure_cmd": configure_cmd,
            "start_cmd": start_cmd,
        }
    res = runner(start_cmd, capture_output=False)
    return {
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "config": str(config_path),
        "start_cmd": start_cmd,
    }


def _revision_prompt(task: str, trial_idx: int, total_trials: int, digest_path: Path, policy_path: Path | None) -> str:
    target = str(policy_path) if policy_path else "your policy bundle"
    return (
        f"Between-trial revision after trial {trial_idx}/{total_trials} for task '{task}' "
        "(offline revision). "
        f"Inspect the multimodal digest at {digest_path} (and any referenced failure bundle/frames). "
        f"Diagnose the first divergence, update {target} (policy.py / fit.py / parameters), "
        f"run offline api.policy_contract.replay_policy to verify the fix without commanding the robot, "
        f"and summarize your change for trial {trial_idx + 1}."
    )


def cmd_learn(
    args: argparse.Namespace,
    *,
    runner=_default_exec,
    digest_fn=None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run a bounded exploration/learning trial series (`explore` or `revise-between`)."""
    if args.trials < 1:
        raise ValueError("--trials must be >= 1")
    if args.mode == "revise-between" and args.policy is None:
        raise ValueError("--mode revise-between requires --policy <bundle>")
    if not args.dry_run:
        _preflight_required_wrist_captures(backend_options_path=args.backend_options)

    agent_limits: dict[str, Any] = {
        "max_trials": int(args.trials),
        "learn_mode": args.mode,
        "reset_mode": args.reset_mode,
    }
    if args.codex_auto_compact_tokens is not None:
        agent_limits["model_auto_compact_token_limit"] = args.codex_auto_compact_tokens
    if args.max_trial_min is not None:
        if args.max_trial_min <= 0:
            raise ValueError("--max-trial-min must be > 0")
        agent_limits["attempt_seconds"] = int(round(args.max_trial_min * 60))
    if args.thermal_trip_c is not None:
        if args.thermal_trip_c <= 0:
            raise ValueError("--thermal-trip-c must be > 0")
        agent_limits["thermal_trip_c"] = float(args.thermal_trip_c)

    configure_cmd = _build_configure_cmd(
        task=args.task,
        preset=args.preset,
        task_file=args.task_file,
        task_text=args.task_text,
        robot=args.robot,
        allow_network=args.allow_network,
        agent_limits=agent_limits,
        control_socket=args.control_socket,
        backend_options=args.backend_options,
        towel_station=args.towel_station,
        towel_profile=args.towel_profile,
        task_plugin=args.task_plugin,
        observation_profile=args.observation_profile,
        session_hours=args.session_hours,
        project_root=project_root,
    )

    if args.mode == "explore":
        if args.dry_run:
            start_cmd = _build_start_cmd(
                Path("<configured-operator-input.json>"),
                non_interactive=args.non_interactive,
                project_root=project_root,
            )
            return {
                "ok": True,
                "dry_run": True,
                "mode": "explore",
                "agent_limits": agent_limits,
                "configure_cmd": configure_cmd,
                "start_cmd": start_cmd,
            }
        proc = runner(configure_cmd, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(f"configure_session.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
        config_path = Path(proc.stdout.strip().splitlines()[-1]).resolve()
        start_cmd = _build_start_cmd(
            config_path,
            non_interactive=args.non_interactive,
            project_root=project_root,
        )
        res = runner(start_cmd, capture_output=False)
        return {
            "ok": res.returncode == 0,
            "mode": "explore",
            "returncode": res.returncode,
            "config": str(config_path),
            "agent_limits": agent_limits,
        }

    # revise-between mode: run trial -> safe-park -> multimodal digest -> wake coding agent to revise & replay
    if args.dry_run:
        sample_cfg = Path("<configured-operator-input.json>")
        return {
            "ok": True,
            "dry_run": True,
            "mode": "revise-between",
            "trials": args.trials,
            "agent_limits": agent_limits,
            "configure_cmd": configure_cmd,
            "trial_cmd_template": _build_start_cmd(
                sample_cfg,
                policy=args.policy,
                policy_execute=args.policy_execute,
                project_root=project_root,
            ) + ["--defer-shipping"],
            "revise_cmd_template": _build_start_cmd(
                sample_cfg,
                resume=True,
                non_interactive=True,
                exec_prompt=_revision_prompt(args.task, 1, args.trials, Path("<digest.json>"), args.policy),
                project_root=project_root,
            ) + ["--revision", "--defer-shipping"],
        }

    proc = runner(configure_cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"configure_session.py failed: {proc.stderr.strip() or proc.stdout.strip()}")
    config_path = Path(proc.stdout.strip().splitlines()[-1]).resolve()
    session_root = config_path.parent
    park = args.rest_targets is not None and args.policy_execute
    build_digest_impl = digest_fn or build_digest

    # Keep edits and evidence inside the managed workspace across policy attempts.
    prepared = runner(_build_start_cmd(config_path, prepare_only=True, project_root=project_root),
                      capture_output=False)
    if prepared.returncode:
        raise RuntimeError("Could not prepare the learning workspace")
    workspace = session_root / "agent-workspace"
    source = args.policy.resolve(strict=True)
    bundle_dir = bundle_directory(source, session_root)
    local_dir = workspace / "learn-policy"
    if local_dir.is_relative_to(bundle_dir):
        raise ValueError("Use a dedicated policy directory outside the new session")
    shutil.copytree(bundle_dir, local_dir, symlinks=True)
    policy = local_dir if source.is_dir() else local_dir / source.name
    runs_dir = session_root / "policy-runs"
    trial_records: list[dict[str, Any]] = []
    for k in range(1, args.trials + 1):
        if policy.resolve() != policy:
            raise ValueError("The revised policy must stay inside its workspace")
        previous_runs = {p for p in runs_dir.glob("run-*") if p.is_dir()}
        trial_cmd = _build_start_cmd(
            config_path,
            policy=policy,
            policy_execute=args.policy_execute,
            resume=k > 1,
            project_root=project_root,
        ) + ["--defer-shipping"]
        if park:
            trial_cmd.extend(["--park-after-policy", str(args.rest_targets.resolve())])
        run_res = runner(trial_cmd, capture_output=False)
        new_runs = {p for p in runs_dir.glob("run-*") if p.is_dir()} - previous_runs
        if len(new_runs) != 1:
            raise RuntimeError(f"Trial {k} did not produce a unique policy run")
        run = new_runs.pop()
        receipt = run / "result.json"
        if receipt.is_symlink() or not receipt.is_file():
            raise RuntimeError(f"Trial {k} produced no policy receipt")
        outcome = json.loads(receipt.read_text())
        if outcome.get("episodes_completed", 0) < 1:
            raise RuntimeError(f"Trial {k} did not complete an episode")
        trial_ok = run_res.returncode == 0 and outcome.get("ok") is True

        park_receipt = None
        if park:
            park_path = run.with_suffix(".park.json")
            if not park_path.is_file():
                raise RuntimeError(f"Trial {k} has no verified park receipt")
            park_receipt = json.loads(park_path.read_text())

        # Publish each receipt and its referenced frames where the revision agent can read them.
        evidence = workspace / f"learn-trial-{k:03d}"
        if any(path.is_symlink() for path in run.rglob("*")):
            raise ValueError("Policy evidence must contain regular files and directories")
        shutil.copytree(run, evidence)
        digest_out = evidence / "digest"
        build_digest_impl(evidence, output_dir=digest_out)
        digest_json_path = digest_out / "digest.json"

        record: dict[str, Any] = {
            "trial": k,
            "ok": trial_ok,
            "returncode": run_res.returncode,
            "digest": str(digest_json_path),
            "park": park_receipt,
            "revision": None,
        }

        if not trial_ok and k < args.trials:
            prompt = _revision_prompt(args.task, k, args.trials, digest_json_path, policy)
            revise_cmd = _build_start_cmd(
                config_path,
                resume=True,
                non_interactive=True,
                exec_prompt=prompt,
                project_root=project_root,
            ) + ["--revision", "--defer-shipping"]
            rev_res = runner(revise_cmd, capture_output=False)
            if rev_res.returncode:
                raise RuntimeError(f"Revision after trial {k} failed")
            record["revision"] = {"returncode": rev_res.returncode, "prompt": prompt}
        trial_records.append(record)
        if trial_ok and args.stop_on_success:
            break

    summary = {
        "schema": "rax.learn-series/1",
        "policy": str(policy),
        "ok": any(r["ok"] for r in trial_records),
        "task": args.task,
        "mode": "revise-between",
        "config": str(config_path),
        "agent_limits": agent_limits,
        "trials_completed": len(trial_records),
        "trials_passed": sum(1 for r in trial_records if r["ok"]),
        "trials": trial_records,
    }
    write_private_json(session_root / "learn-summary.json", summary)
    start_shipper(session_root)
    return summary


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
    wrist_cfg = None
    if args.wrist_captures:
        wrist_cfg = validate_wrist_captures(json.loads(Path(args.wrist_captures).read_text()))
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
    camera: str | None = None,
    mcap_path: Path | None = None,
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

    # Collect telemetry (sensors.jsonl and optional closed .mcap audit)
    telemetry: dict[str, Any] = {}
    sensor_files = sorted(target.glob("**/sensors.jsonl"))
    if sensor_files:
        telemetry["sensors"] = _summarize_sensors_jsonl(sensor_files[-1])

    mcap_target = Path(mcap_path).resolve() if mcap_path else None
    if mcap_target is None:
        mcaps = sorted(target.glob("**/*.mcap"))
        if mcaps:
            mcap_target = mcaps[-1]
    if mcap_target is not None and mcap_target.is_file():
        import importlib.util

        audit_script = PROJECT_ROOT / "scripts" / "evo_dynamics_audit.py"
        spec = importlib.util.spec_from_file_location("_evo_dynamics_audit", audit_script)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            telemetry["mcap_audit"] = mod.audit(mcap_target)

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


def format_health_table(report: dict[str, Any]) -> str:
    """Format a crisp multimodal stream & calibration table from ``evo_health_check`` JSON."""
    status = report.get("status") or {}
    caps = report.get("capabilities") or {}
    blocked_tag = " MOTION_BLOCKED(restart_evo)" if status.get("motion_blocked") is True else ""
    lines = [
        f"EVO HEALTH: {'OK' if report.get('ok') else 'FAIL'}  "
        f"robot={caps.get('robot')} simulated={caps.get('simulated')} "
        f"armed={status.get('armed')}{blocked_tag} fresh={status.get('feedback_fresh')} "
        f"recording={status.get('recording')} joints={status.get('joint_count')} "
        f"skew_ms={report.get('capture_skew_ms')}",
        f"{'Camera':<12} {'Calibrated':<11} {'Depth':<7} {'Valid%':<8} {'Median(m)':<10} {'Capture(us)'}",
        "-" * 68,
    ]
    for cam_name, cam in (report.get("cameras") or {}).items():
        valid_pct = f"{100.0 * cam['nonzero_fraction']:.1f}%" if "nonzero_fraction" in cam else "-"
        med_m = f"{cam['median_depth_m']:.3f}" if "median_depth_m" in cam else "-"
        lines.append(
            f"{cam_name:<12} {str(cam.get('geometry_validated')):<11} "
            f"{str(cam.get('depth_available')):<7} {valid_pct:<8} {med_m:<10} {cam.get('capture_us')}"
        )
    if report.get("errors"):
        lines.append("Errors: " + "; ".join(report["errors"]))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scripts/rax",
        description="Unified host-only RAX operator CLI.",
        epilog="Harness presets (for run/learn):\n" + format_harness_presets(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Run a single task (interactive AMP mode or compiled --policy mode).")
    p_run.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_run.add_argument("--preset", choices=tuple(AGENT_HARNESS_PRESETS), default=DEFAULT_AGENT_PRESET)
    p_run.add_argument("--policy", type=Path, help="Compiled PolicyBundle directory or policy.json (0 LLM latency)")
    p_run.add_argument("--policy-execute", action="store_true", help="Allow --policy to dispatch live motions")
    p_run.add_argument("--policy-episodes", type=int, default=1)
    p_run.add_argument("--allow-network", action="store_true")
    p_run.add_argument("--resume", type=Path, help="Existing operator-input.json to resume")
    p_run.add_argument("--task-file", type=Path)
    p_run.add_argument("--task-text")
    p_run.add_argument("--robot", default="evo-v3")
    p_run.add_argument("--control-socket", type=Path)
    p_run.add_argument("--backend-options", type=Path)
    p_run.add_argument("--towel-station", type=Path)
    p_run.add_argument("--towel-profile", type=Path)
    p_run.add_argument("--task-plugin")
    p_run.add_argument("--observation-profile")
    p_run.add_argument("--session-hours", type=float)
    p_run.add_argument("--non-interactive", action="store_true")
    p_run.add_argument("--prepare-only", action="store_true")
    p_run.add_argument("--exec-prompt")
    p_run.add_argument("--dry-run", action="store_true")

    # 2. learn
    p_learn = sub.add_parser("learn", help="Run a bounded series of exploration or revise-between learning trials.")
    p_learn.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_learn.add_argument("--trials", type=int, required=True, help="Number of bounded learning trials")
    p_learn.add_argument("--mode", choices=("explore", "revise-between"), default="explore")
    p_learn.add_argument("--reset-mode", choices=("auto", "operator"), default="operator")
    p_learn.add_argument("--preset", choices=tuple(AGENT_HARNESS_PRESETS), default=DEFAULT_AGENT_PRESET)
    p_learn.add_argument("--allow-network", action="store_true")
    p_learn.add_argument("--max-trial-min", type=float, help="Active time limit per trial (minutes)")
    p_learn.add_argument("--thermal-trip-c", type=float, help="Motor thermal trip threshold (deg C)")
    p_learn.add_argument("--policy", type=Path, help="Compiled PolicyBundle (required for --mode revise-between)")
    p_learn.add_argument("--policy-execute", action="store_true")
    p_learn.add_argument("--rest-targets", type=Path, help="Optional JSON joint pose map for between-trial safe-park")
    p_learn.add_argument("--stop-on-success", action="store_true")
    p_learn.add_argument("--task-file", type=Path)
    p_learn.add_argument("--task-text")
    p_learn.add_argument("--robot", default="evo-v3")
    p_learn.add_argument("--control-socket", type=Path)
    p_learn.add_argument("--backend-options", type=Path)
    p_learn.add_argument("--towel-station", type=Path)
    p_learn.add_argument("--towel-profile", type=Path)
    p_learn.add_argument("--task-plugin")
    p_learn.add_argument("--observation-profile")
    p_learn.add_argument("--session-hours", type=float)
    p_learn.add_argument("--non-interactive", action="store_true")
    p_learn.add_argument("--dry-run", action="store_true")

    for command in (p_run, p_learn):
        command.add_argument("--codex-auto-compact-tokens", type=int,
                             help="Codex auto-compaction threshold in tokens (0 omits the override)")

    # 3. capture
    p_cap = sub.add_parser("capture", help="Read-only host capture saved to tasks/<task>/references/<label>.jpg.")
    p_cap.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_cap.add_argument("--name", required=True, help="Reference image label (e.g., goal_ideal)")
    p_cap.add_argument("--cameras", nargs="+", choices=CAMERAS, default=["base"])
    p_cap.add_argument("--socket", default=DEFAULTS["control_socket"], help="Read-only Evo agent.sock path")
    p_cap.add_argument("--timeout", type=float, default=5.0)
    p_cap.add_argument("--wrist-captures", type=Path, help="Optional JSON config for host EVR1 wrist captures")
    p_cap.add_argument("--output-dir", type=Path, help="Override output directory (default tasks/<task>/references)")

    # 4. digest
    p_dig = sub.add_parser("digest", help="Build unified multimodal review/failure digest from a trial or session.")
    p_dig.add_argument("target", type=Path, help="Trial, policy-run, or session directory")
    p_dig.add_argument("--output", type=Path, help="Output directory (default <target>/digest)")
    p_dig.add_argument("--camera", choices=CAMERAS, help="Preferred camera for ECC diff")
    p_dig.add_argument("--mcap", type=Path, help="Optional closed MCAP file for dynamics audit")
    p_dig.add_argument("--json", action="store_true", help="Print full digest JSON")

    # 5. health
    p_health = sub.add_parser("health", help="Show multimodal stream & calibration table via evo_health_check.py.")
    p_health.add_argument("--socket", default=DEFAULTS["control_socket"])
    p_health.add_argument("--timeout", type=float, default=5.0)
    p_health.add_argument("--save-dir", type=Path)
    p_health.add_argument("--backend-options", type=Path, help="Optional backend-options JSON containing wrist_captures")
    p_health.add_argument("--wrist-captures", type=Path, help="Optional JSON config for host EVR1 wrist captures")
    p_health.add_argument("--json", action="store_true")
    p_health.add_argument("--supervised-motion", action="store_true")

    # 6. check
    p_check = sub.add_parser(
        "check",
        help="Run fast ground-truth-free pre-flight validator (syntax, lint/types, policy hashes, geometry, joint limits).",
    )
    p_check.add_argument("check_args", nargs=argparse.REMAINDER)

    # 7. operator passthroughs & dashboard
    for op_cmd in OPERATOR_PASSTHROUGH:
        p_op = sub.add_parser(op_cmd, help=f"Delegate to scripts/rax-operator {op_cmd}.")
        p_op.add_argument("extra", nargs=argparse.REMAINDER)

    p_dash = sub.add_parser("dashboard", help="Launch the operator dashboard via scripts/run_dashboard.sh.")
    p_dash.add_argument("extra", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None, *, runner=_default_exec, project_root: Path = PROJECT_ROOT) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if cmd == "run":
        result = cmd_run(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "learn":
        result = cmd_learn(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "capture":
        result = cmd_capture(args, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if cmd == "digest":
        result = build_digest(args.target, output_dir=args.output, camera=args.camera, mcap_path=args.mcap)
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True, default=str))
        else:
            compact = {
                "ok": result["ok"],
                "digest_path": result["digest_path"],
                "frame_count": result["frame_count"],
                "preview_image": result["preview_image"],
                "failure_bundles": len(result["failure_bundles"]),
                "ecc_change_detected": (result["ecc_diff"] or {}).get("change_detected"),
                "has_telemetry": bool(result["telemetry"]),
            }
            print(json.dumps(compact, indent=2, sort_keys=True))
        return 0

    if cmd == "health":
        health_cmd = [
            sys.executable,
            str(project_root / "scripts" / "evo_health_check.py"),
            "--socket",
            str(args.socket),
            "--timeout",
            str(args.timeout),
            "--json",
        ]
        if args.save_dir:
            health_cmd.extend(["--save-dir", str(args.save_dir)])
        if args.backend_options:
            health_cmd.extend(["--backend-options", str(args.backend_options)])
        if args.wrist_captures:
            health_cmd.extend(["--wrist-captures", str(args.wrist_captures)])
        if args.supervised_motion:
            health_cmd.append("--supervised-motion")
        proc = runner(health_cmd, capture_output=True)
        if args.json or not proc.stdout.strip():
            if proc.stdout:
                print(proc.stdout, end="")
            if proc.stderr:
                print(proc.stderr, file=sys.stderr, end="")
            return proc.returncode
        try:
            report = json.loads(proc.stdout)
            print(format_health_table(report))
        except ValueError:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")
        return proc.returncode

    if cmd == "check":
        from sdk import check as preflight_check

        return preflight_check.main(args.check_args or [], prog="scripts/rax check")

    if cmd in OPERATOR_PASSTHROUGH:
        op_cmd = ["bash", str(project_root / "scripts" / "rax-operator"), cmd, *(args.extra or [])]
        return runner(op_cmd, capture_output=False).returncode

    if cmd == "dashboard":
        dash_cmd = ["bash", str(project_root / "scripts" / "run_dashboard.sh"), *(args.extra or [])]
        return runner(dash_cmd, capture_output=False).returncode

    parser.error(f"Unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
