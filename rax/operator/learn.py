"""Coordinate bounded learning trials, evidence, and between-trial revisions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any

from rax.harness.policy_sandbox import bundle_directory
from rax.json_io import write_private_json
from rax.storage_root import PROJECT as PROJECT_ROOT

from .digest import build_digest
from .run import build_start_cmd, configure_session, default_exec, preflight_required_wrist_captures, session_command
from .shipping import start_shipper


def _revision_prompt(
    task: str,
    trial_idx: int,
    total_trials: int,
    digest_path: Path,
    policy_path: Path | None,
    *,
    snapshot_path: Path | None = None,
    gate_bypassed: list[dict[str, Any]] | None = None,
    goal_achieved: bool = False,
) -> str:
    target = str(policy_path) if policy_path else "your policy bundle"
    trigger_note = ""
    if gate_bypassed:
        gates_csv = ", ".join(str(g.get("gate") or g.get("stage") or "unknown") for g in gate_bypassed[:6])
        trigger_note = f" Qualification gate(s) bypassed in bring-up: {gates_csv}."
    elif not goal_achieved:
        trigger_note = " Trial did not achieve full task goal."
    snapshot_note = (
        f" The host will also run an offline Station Shadow Check against {snapshot_path} before trial {trial_idx + 1}."
        if snapshot_path is not None
        else ""
    )
    return (
        f"Between-trial revision after trial {trial_idx}/{total_trials} for task '{task}' "
        "(read-only revision — motion tools are disabled, while read-only model/kinematics tools "
        "such as evo_ik, evo_fk, evo_preview, evo_status, and evo_capabilities remain available)."
        f"{trigger_note} "
        f"Inspect the multimodal digest at {digest_path}, including its `trace_summary` "
        "(planned vs. actual palm FK poses, bypassed gates, first divergence) and annotated `keyframes` "
        "images (`observe_overlay.jpg`, `hover_closeup.jpg`, `post_lift.jpg`, `post_fold.jpg`). "
        f"Diagnose the first divergence, make a focused update to {target} (policy.json / policy.py), "
        f"refresh source hashes with `python -m api.policy_contract rehash {target}`, "
        f"validate with `python -m api.check {target}`, verify candidate poses/timings with read-only "
        "evo_ik/evo_preview (or offline `api.policy_contract.replay_policy` without commanding motion), "
        f"and summarize your change for trial {trial_idx + 1}.{snapshot_note}"
    )


def _learning_limits(args):
    if args.trials < 1:
        raise ValueError("--trials must be >= 1")
    if args.mode == "revise-between" and args.policy is None:
        raise ValueError("--mode revise-between requires --policy <bundle>")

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
    return agent_limits


def _explore(args, agent_limits, configure_cmd, project_root, runner):
    if args.dry_run:
        start_cmd = build_start_cmd(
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
    config_path = configure_session(configure_cmd, runner)
    start_cmd = build_start_cmd(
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


def _prepare_policy(args, config_path, project_root, runner):
    session_root = config_path.parent
    # Keep edits and evidence inside the managed workspace across policy attempts.
    prepared = runner(build_start_cmd(config_path, prepare_only=True, project_root=project_root),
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
    return workspace, policy


def _parse_mcp_result(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
    return None


def _build_trial_snapshot(
    session_root: Path,
    evidence: Path,
    frame_dirs: list[Path],
) -> Path | None:
    """Build a best-effort offline ``rax.station-snapshot/1`` from Trial k's MCP log and frames."""
    mcp_log = session_root / "mcp.jsonl"
    if not mcp_log.is_file() or not frame_dirs:
        return None
    latest: dict[str, dict[str, Any]] = {}
    try:
        for line in mcp_log.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("event") != "mcp_result":
                continue
            tool = row.get("tool") or row.get("name")
            if tool in ("evo_capabilities", "evo_status", "evo_fk"):
                parsed = _parse_mcp_result(row.get("result"))
                if parsed is not None:
                    latest[str(tool)] = parsed
    except (OSError, ValueError):
        return None
    if "evo_capabilities" not in latest or "evo_status" not in latest:
        return None

    # Prefer the observe-pose keyframe from trace.json when present; otherwise pick the latest calibrated frame
    # (on wrist-only stations the first frame is often captured before moving to the overhead observe pose).
    observe_obs_id: str | None = None
    for trace_file in sorted(evidence.glob("**/trace.json"), key=lambda p: p.stat().st_mtime):
        try:
            tr_data = json.loads(trace_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for ev in (tr_data.get("trace") or []) if isinstance(tr_data, dict) else []:
            if isinstance(ev, dict) and ev.get("event") == "keyframe" and ev.get("tag") == "observe":
                oid = ev.get("observation_id")
                if isinstance(oid, str) and oid:
                    observe_obs_id = oid
                    break

    chosen_dir = None
    chosen_meta = None
    for fdir in sorted(frame_dirs, key=lambda p: p.stat().st_mtime):
        mp = fdir / "meta.json"
        if not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(meta, dict) and isinstance(meta.get("cameras"), dict)):
            continue
        if observe_obs_id and observe_obs_id in (meta.get("observation_id"), meta.get("frame_id"), fdir.name):
            chosen_dir, chosen_meta = fdir, meta
            break
        if any((c or {}).get("geometry_validated") for c in meta["cameras"].values()):
            chosen_dir, chosen_meta = fdir, meta
        elif chosen_dir is None:
            chosen_dir, chosen_meta = fdir, meta
    if chosen_dir is None or chosen_meta is None:
        return None

    snap_dir = evidence / "snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    obs_cams: dict[str, Any] = {}
    for cam_name, cam_meta in (chosen_meta.get("cameras") or {}).items():
        if not isinstance(cam_meta, dict):
            continue
        entry = dict(cam_meta)
        jpg = chosen_dir / f"{cam_name}.jpg"
        if jpg.is_file():
            shutil.copy2(jpg, snap_dir / f"{cam_name}.jpg")
            entry["path"] = f"{cam_name}.jpg"
        dep = chosen_dir / f"{cam_name}_depth.png"
        if dep.is_file():
            shutil.copy2(dep, snap_dir / f"{cam_name}_depth.png")
            entry["depth_path"] = f"{cam_name}_depth.png"
        obs_cams[str(cam_name)] = entry

    observation = {
        "observation_id": chosen_meta.get("observation_id", chosen_dir.name),
        "ok": True,
        "cameras": obs_cams,
        "errors": {},
    }
    write_private_json(snap_dir / "capabilities.json", latest["evo_capabilities"])
    write_private_json(snap_dir / "status.json", latest["evo_status"])
    write_private_json(snap_dir / "observation.json", observation)
    if "evo_fk" in latest:
        write_private_json(snap_dir / "fk.json", latest["evo_fk"])

    op_cfg = session_root / "operator-input.json"
    if op_cfg.is_file():
        try:
            op_data = json.loads(op_cfg.read_text(encoding="utf-8"))
            if isinstance(op_data, dict) and isinstance(op_data.get("backend_options"), dict):
                write_private_json(snap_dir / "backend_options.json", op_data["backend_options"])
        except (OSError, ValueError):
            pass

    write_private_json(
        snap_dir / "snapshot.json",
        {
            "schema": "rax.station-snapshot/1",
            "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "source": str(evidence),
            "cameras": sorted(obs_cams),
        },
    )
    return snap_dir


def _validate_revised_policy(policy: Path, snapshot_dir: Path | None) -> dict[str, Any]:
    """Run offline static preflight check and optional Station Shadow Check on a revised policy."""
    manifest = policy / "policy.json" if policy.is_dir() else policy
    if not manifest.is_file():
        return {"skipped": True, "reason": "no_policy_manifest"}
    from sdk.check import run_preflight_checks

    preflight = run_preflight_checks([policy], skip_lint=True, skip_types=True)
    report: dict[str, Any] = {
        "ok": bool(preflight.get("ok")),
        "preflight_ok": bool(preflight.get("ok")),
        "preflight_failed": [c["name"] for c in preflight.get("checks", []) if not c.get("ok")],
    }
    if snapshot_dir is not None and (snapshot_dir / "capabilities.json").is_file():
        from rax.harness.shadow_check import run_station_shadow_check

        try:
            shadow = run_station_shadow_check(policy, snapshot_dir)
            report["shadow_check"] = {
                "ok": bool(shadow.get("ok")),
                "step": (shadow.get("result") or {}).get("step"),
                "why": (shadow.get("result") or {}).get("why"),
                "issues": list(shadow.get("issues") or ()),
                "previews": len(shadow.get("previews") or ()),
                "ik_checks": len(shadow.get("ik_checks") or ()),
            }
            report["ok"] = bool(report["ok"] and shadow.get("ok"))
        except Exception as exc:
            report["shadow_check"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            report["ok"] = False
    return report


def _trial_evidence(
    k,
    runs_dir,
    previous_runs,
    workspace,
    returncode,
    park,
    digest_fn,
    *,
    session_root: Path | None = None,
    previous_frames: set[Path] | None = None,
):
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
    trial_ok = returncode == 0 and outcome.get("ok") is True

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

    # Copy newly captured workspace frames from Trial k so digest & keyframes see live RGB-D data.
    frames_root = workspace / "runtime" / "frames"
    copied_frames: list[Path] = []
    if frames_root.is_dir():
        prev = previous_frames or set()
        new_frame_dirs = sorted(
            (p for p in frames_root.iterdir() if p.is_dir() and p not in prev),
            key=lambda p: p.stat().st_mtime,
        )
        for fdir in new_frame_dirs:
            if any(path.is_symlink() for path in fdir.rglob("*")):
                continue
            dst = evidence / "runtime" / "frames" / fdir.name
            if not dst.exists():
                shutil.copytree(fdir, dst)
            copied_frames.append(dst)

    snapshot_dir = (
        _build_trial_snapshot(session_root, evidence, copied_frames)
        if session_root is not None
        else None
    )

    digest_out = evidence / "digest"
    digest_result = digest_fn(evidence, output_dir=digest_out)
    digest_json_path = digest_out / "digest.json"
    digest_payload: dict[str, Any] = {}
    if isinstance(digest_result, dict):
        digest_payload = digest_result
    elif digest_json_path.is_file():
        try:
            digest_payload = json.loads(digest_json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            digest_payload = {}

    trace_summary = digest_payload.get("trace_summary") if isinstance(digest_payload.get("trace_summary"), dict) else {}
    gate_bypassed = list(trace_summary.get("gate_bypassed") or [])
    trace_goal = trace_summary.get("goal_achieved")
    goal_achieved = bool(trial_ok and not gate_bypassed and trace_goal is not False)

    return {
        "trial": k,
        "ok": trial_ok,
        "goal_achieved": goal_achieved,
        "gate_bypassed": gate_bypassed,
        "returncode": returncode,
        "digest": str(digest_json_path),
        "snapshot": str(snapshot_dir) if snapshot_dir is not None else None,
        "park": park_receipt,
        "revision": None,
    }


def cmd_learn(
    args: argparse.Namespace,
    *,
    runner=default_exec,
    digest_fn=None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run a bounded exploration/learning trial series (`explore` or `revise-between`)."""
    agent_limits = _learning_limits(args)
    if not args.dry_run:
        if args.rest_targets is not None and not args.rest_targets.is_file():
            raise ValueError(f"--rest-targets: expected a JSON file, got {str(args.rest_targets)!r}")
        preflight_required_wrist_captures(backend_options_path=args.backend_options)
    configure_cmd = session_command(args, agent_limits, project_root)
    if args.mode == "explore":
        return _explore(args, agent_limits, configure_cmd, project_root, runner)

    always_revise = bool(getattr(args, "always_revise", False))

    # revise-between mode: run trial -> safe-park -> multimodal digest -> wake coding agent to revise & replay
    if args.dry_run:
        sample_cfg = Path("<configured-operator-input.json>")
        return {
            "ok": True,
            "dry_run": True,
            "mode": "revise-between",
            "trials": args.trials,
            "always_revise": always_revise,
            "agent_limits": agent_limits,
            "configure_cmd": configure_cmd,
            "trial_cmd_template": build_start_cmd(
                sample_cfg,
                policy=args.policy,
                policy_execute=args.policy_execute,
                project_root=project_root,
            ) + ["--defer-shipping"],
            "revise_cmd_template": build_start_cmd(
                sample_cfg,
                resume=True,
                non_interactive=True,
                exec_prompt=_revision_prompt(args.task, 1, args.trials, Path("<digest.json>"), args.policy),
                project_root=project_root,
            ) + ["--revision", "--defer-shipping"],
        }

    config_path = configure_session(configure_cmd, runner)
    session_root = config_path.parent
    park = args.rest_targets is not None and args.policy_execute
    build_digest_impl = digest_fn or build_digest

    workspace, policy = _prepare_policy(args, config_path, project_root, runner)
    runs_dir = session_root / "policy-runs"
    frames_root = workspace / "runtime" / "frames"
    trial_records: list[dict[str, Any]] = []
    for k in range(1, args.trials + 1):
        if policy.resolve() != policy:
            raise ValueError("The revised policy must stay inside its workspace")
        previous_runs = {p for p in runs_dir.glob("run-*") if p.is_dir()}
        previous_frames = {p for p in frames_root.iterdir() if p.is_dir()} if frames_root.is_dir() else set()
        trial_cmd = build_start_cmd(
            config_path,
            policy=policy,
            policy_execute=args.policy_execute,
            resume=k > 1,
            project_root=project_root,
        ) + ["--defer-shipping"]
        if park:
            trial_cmd.extend(["--park-after-policy", str(args.rest_targets.resolve())])
        run_res = runner(trial_cmd, capture_output=False)
        record = _trial_evidence(
            k,
            runs_dir,
            previous_runs,
            workspace,
            run_res.returncode,
            park,
            build_digest_impl,
            session_root=session_root,
            previous_frames=previous_frames,
        )

        needs_revision = (
            always_revise
            or not record["ok"]
            or bool(record["gate_bypassed"])
            or not record["goal_achieved"]
        )
        if needs_revision and k < args.trials:
            snap_path = Path(record["snapshot"]) if record.get("snapshot") else None
            prompt = _revision_prompt(
                args.task,
                k,
                args.trials,
                Path(record["digest"]),
                policy,
                snapshot_path=snap_path,
                gate_bypassed=record["gate_bypassed"],
                goal_achieved=record["goal_achieved"],
            )
            revise_cmd = build_start_cmd(
                config_path,
                resume=True,
                non_interactive=True,
                exec_prompt=prompt,
                project_root=project_root,
            ) + ["--revision", "--defer-shipping"]
            rev_res = runner(revise_cmd, capture_output=False)
            if rev_res.returncode:
                raise RuntimeError(f"Revision after trial {k} failed")
            validation = _validate_revised_policy(policy, snap_path)
            record["revision"] = {
                "returncode": rev_res.returncode,
                "prompt": prompt,
                "validation": validation,
            }
        trial_records.append(record)
        if record["ok"] and record["goal_achieved"] and args.stop_on_success and not always_revise:
            break

    summary = {
        "schema": "rax.learn-series/1",
        "policy": str(policy),
        "ok": any(r["ok"] for r in trial_records),
        "goal_achieved": any(r["goal_achieved"] for r in trial_records),
        "task": args.task,
        "mode": "revise-between",
        "always_revise": always_revise,
        "config": str(config_path),
        "agent_limits": agent_limits,
        "trials_completed": len(trial_records),
        "trials_passed": sum(1 for r in trial_records if r["ok"]),
        "trials_goal_achieved": sum(1 for r in trial_records if r["goal_achieved"]),
        "trials": trial_records,
    }
    write_private_json(session_root / "learn-summary.json", summary)
    start_shipper(session_root)
    return summary
