"""Coordinate bounded learning trials, evidence, and between-trial revisions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from rax.harness.policy_sandbox import bundle_directory
from rax.json_io import write_private_json
from rax.storage_root import PROJECT as PROJECT_ROOT

from .digest import build_digest
from .run import (
    build_start_cmd, configure_session, default_exec, observation_report,
    preflight_required_wrist_captures, session_command,
)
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
        "(`tracking_summary` with signed `delta_xyz_mm` and per-joint errors, planned vs. actual palm FK poses, "
        "bypassed gates, first divergence) and annotated `keyframes` images for the stages actually observed. "
        "You are closing a sim-to-real gap: keep hardware safety (`evo_preview`, `joint_bounds`, `compliant_surface` "
        "impedance, CAD clearance floor, `physical_stop_verified`), and do NOT add new pre-contact blocking gates or "
        "tighten perception/qualification thresholds. When tracking error, droop, lag, or near-limit wrist posture "
        "causes misses, adjust physical strategy or control knobs in "
        f"{target} (`policy.json`, `pickup.py`, `trajectories.py`) — e.g. sample multi-branch `evo_ik` candidates "
        "(`max_candidates`, `seed_joints`, `joint_bounds`, comparing `min_limit_margin_rad` and `gravity_torque_norm_nm`), "
        "tune `speed_scale` or `evo_set_impedance` (`target_stiffness_xyz_n_m`, `kp_scale`, `kd_scale`), wrist pitch/yaw, "
        "or a bounded closed-loop FK residual trim. "
        f"Refresh source hashes with `python -m api.policy_contract rehash {target}`, "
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


def _single_preview_capture(evidence: Path) -> str | None:
    """A failed motion-free preview with exactly one capture is unambiguous."""
    receipt = evidence / "result.json"
    if not receipt.is_file() or receipt.is_symlink():
        return None
    try:
        run = json.loads(receipt.read_text(encoding="utf-8"))
        if (run["schema"] != "rax.policy-run/1" or run["task"] != "fold_towel"
                or run["execute"] is not False or run["ok"] is not False):
            return None
        outcome, = run["outcomes"]
        result = outcome["result"]
        ids = result["observation_ids"]
        if (result["measured"]["observe_preview_ok"] is True
                and isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], str)):
            return ids[0]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


def _build_trial_snapshot(
    session_root: Path,
    evidence: Path,
    frame_dirs: list[Path],
) -> Path | None:
    """Build a time-aligned offline ``rax.station-snapshot/1`` from Trial k's MCP log and frames."""
    mcp_log = session_root / "mcp.jsonl"
    if not mcp_log.is_file() or not frame_dirs:
        return None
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

    if not observe_obs_id:
        observe_obs_id = _single_preview_capture(evidence)
    chosen_dir = None
    chosen_meta = None
    for fdir in sorted(frame_dirs, key=lambda p: p.stat().st_mtime):
        mp = fdir / "meta.json"
        if fdir.is_symlink() or mp.is_symlink() or not mp.is_file():
            continue
        try:
            meta = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (isinstance(meta, dict) and isinstance(meta.get("cameras"), dict)):
            continue
        if observe_obs_id and observe_obs_id == (meta.get("observation_id") or meta.get("frame_id") or fdir.name):
            chosen_dir, chosen_meta = fdir, meta
            break
    if chosen_dir is None or chosen_meta is None or not observe_obs_id:
        return None

    # Bind status and measured FK to the observe call. Ignore hypothetical FK,
    # prior trials and every event after this observation (including a later stop).
    latest: dict[str, dict[str, Any]] = {}
    measured_fk_calls: set[str] = set()
    fk_us = 0
    try:
        with mcp_log.open(encoding="utf-8") as log:
            for line in log:
                if not line.strip():
                    continue
                row = json.loads(line)
                tool = row.get("tool")
                if row.get("event") == "mcp_request" and tool == "evo_fk":
                    if not (row.get("arguments") or {}).get("joints"):
                        measured_fk_calls.add(row["call_id"])
                if row.get("event") != "mcp_result":
                    continue
                if tool not in ("evo_capabilities", "evo_status", "evo_fk", "evo_observe"):
                    continue
                parsed = _parse_mcp_result(row.get("result"))
                if parsed is None:
                    continue
                if tool == "evo_observe":
                    if parsed.get("observation_id") == observe_obs_id:
                        break
                    latest.pop("evo_status", None)
                    latest.pop("evo_fk", None)
                    continue
                if tool == "evo_fk":
                    if row.get("call_id") not in measured_fk_calls:
                        continue
                    fk_us = int(row["time"] * 1_000_000)
                if tool == "evo_capabilities":
                    latest.clear()
                latest[tool] = parsed
            else:
                return None
        status = latest["evo_status"]
        state = status["state"]
        cameras = chosen_meta["cameras"]
        capture = next((cam["capture_time_state"] for cam in cameras.values() if cam.get("capture_time_state")), None)
        if not capture or not latest.get("evo_capabilities") or not latest.get("evo_fk", {}).get("poses"):
            return None
        # The station's 200 ms state age and 1 mrad hold bounds are upper
        # bounds for pairing asynchronously logged FK and camera evidence.
        source = capture["source_us"]
        stamps = [state["source_us"], fk_us, *(cam["capture_us"] for cam in cameras.values())]
        if not all(abs(t - source) <= 200_000 for t in stamps):
            return None
        if status.get("active_action") or not status.get("feedback_fresh") or capture.get("fault"):
            return None
        if not capture["positions"] or not all(
            abs(state["positions"][name] - q) <= 0.001 for name, q in capture["positions"].items()
        ):
            return None
        status["state"] = capture
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        return None

    snap_dir = evidence / "snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    obs_cams: dict[str, Any] = {}
    for cam_name, cam_meta in (chosen_meta.get("cameras") or {}).items():
        if not isinstance(cam_meta, dict) or not cam_name.isidentifier():
            return None
        entry = dict(cam_meta)
        jpg = chosen_dir / f"{cam_name}.jpg"
        if not jpg.is_file() or jpg.is_symlink():
            return None
        shutil.copy2(jpg, snap_dir / f"{cam_name}.jpg")
        entry["path"] = f"{cam_name}.jpg"
        dep = chosen_dir / f"{cam_name}_depth.png"
        if dep.is_symlink() or (cam_meta.get("depth_available") and not dep.is_file()):
            return None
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
            "observation_id": observe_obs_id,
            "capture_source_us": source,
            "fk_result_us": fk_us,
            "cameras": sorted(obs_cams),
        },
    )
    return snap_dir


def _isolated_shadow(policy: Path, snapshot: Path) -> dict[str, Any]:
    """Keep revised agent code inside Bubblewrap, without a socket or writable host mount."""
    from rax.harness import bwrap

    directory = policy if policy.is_dir() else policy.parent
    cmd = [*bwrap.isolation(label="Revision replays"), *bwrap.runtime_mounts(),
           "--tmpfs", "/tmp", "--setenv", "HOME", "/tmp", "--setenv", "PYTHONPATH", "/runtime",
           "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1"]
    for part in ("bin", "lib"):
        base = Path(sys.base_prefix) / part
        if not base.is_relative_to("/usr"):
            cmd.extend(["--ro-bind", str(base), str(base)])
    for src, dst in ((PROJECT_ROOT / "rax", "/runtime/rax"), (PROJECT_ROOT / "sdk", "/runtime/sdk"),
                     (Path(sys.prefix), "/venv"), (directory, "/bundle"), (snapshot, "/snapshot")):
        cmd.extend(["--ro-bind", str(src), dst])
    args = ["/venv/bin/python", "-m", "rax.harness.shadow_check", "/bundle", "--snapshot", "/snapshot", "--json"]
    # Native resources are supplied by the operator, never by the revised bundle.
    config = os.environ.get("RAX_SHADOW_MODEL_CONFIG")
    if config:
        native = json.loads(Path(config).read_text())
        for key in ("agent_model_lib", "urdf", "allowed_collisions"):
            if key in native:
                dst = f"/model/{key}"
                cmd.extend(["--ro-bind", str(Path(native[key]).resolve(strict=True)), dst])
                args.extend(["--" + key.replace("_", "-"), dst])
        libraries = []
        for i, src in enumerate(native.get("library_dirs", ())):
            dst = f"/model/lib-{i}"
            cmd.extend(["--ro-bind", str(Path(src).resolve(strict=True)), dst])
            libraries.append(dst)
        if libraries:
            cmd.extend(["--setenv", "LD_LIBRARY_PATH", ":".join(libraries)])
        if native.get("packages"):
            args.append("--packages")
            for i, src in enumerate(native["packages"]):
                dst = f"/model/packages-{i}"
                cmd.extend(["--ro-bind", str(Path(src).resolve(strict=True)), dst])
                args.append(dst)
    result = subprocess.run([*cmd, "--chdir", "/tmp", "--", *args], capture_output=True, text=True, timeout=120)
    if not result.stdout:
        raise RuntimeError(result.stderr[-500:] or "shadow check produced no result")
    report = json.loads(result.stdout)
    if result.returncode:
        report["ok"] = False
    return report


def _validate_revised_policy(policy: Path, snapshot_dir: Path | None, *, physical: bool = False, robot: str = "evo-v3") -> dict[str, Any]:
    """A failed or incomplete revision check must not authorize another trial."""
    from sdk.check import run_preflight_checks

    report: dict[str, Any] = {"ok": False, "status": "inconclusive"}
    manifest = policy / "policy.json" if policy.is_dir() else policy
    if not manifest.is_file():
        return {**report, "reason": "no_policy_manifest"}
    try:
        preflight = run_preflight_checks([policy])
        report["preflight_ok"] = preflight.get("ok") is True
        report["preflight_failed"] = [c["name"] for c in preflight.get("checks", []) if not c.get("ok")]
        if not report["preflight_ok"]:
            return {**report, "status": "failed", "reason": "preflight_failed"}
        if robot == "mock":
            # Mock policies have no Evo station or RGB-D feedback to replay.
            return {**report, "status": "passed", "ok": True, "scope": "mock_preflight"}
        if snapshot_dir is None or not (snapshot_dir / "snapshot.json").is_file():
            return {**report, "reason": "no_aligned_snapshot"}
        shadow = _isolated_shadow(policy, snapshot_dir)
        result = shadow.get("result") or {}
        why = result.get("why") or shadow.get("error") or ""
        report["shadow_check"] = {
            "ok": shadow.get("ok") is True, "step": result.get("step"), "why": why,
            "issues": list(shadow.get("issues") or ()), "previews": len(shadow.get("previews") or ()),
            "ik_checks": len(shadow.get("ik_checks") or ()), "native_model_used": shadow.get("native_model_used"),
            "view_agreement": (result.get("measured") or {}).get("view_agreement"),
        }
        if physical and not shadow.get("native_model_used"):
            return {**report, "reason": "physical_revision_requires_native_preview"}
        if "requires_execute" in why or not result:
            return {**report, "reason": why or "missing_shadow_result"}
        if shadow.get("ok") is not True or result.get("ok") is not True:
            return {**report, "status": "failed", "reason": why or "shadow_failed"}
        if physical and not any(preview.get("valid") is True for preview in shadow.get("previews", [])):
            return {**report, "reason": "physical_revision_requires_native_preview"}
        return {**report, "status": "passed", "ok": True}
    except Exception as exc:
        return {**report, "reason": f"{type(exc).__name__}: {exc}"}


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
    goal_achieved = bool(trial_ok and not gate_bypassed and trace_goal is True and outcome.get("execute") is not False)
    if outcome.get("task") == "fold_towel":
        goal_achieved = goal_achieved and bool(outcome.get("outcomes")) and all(
            ((item.get("result") or {}).get("measured") or {}).get("goal_achieved") is True
            for item in outcome["outcomes"]
        )
    errors = [str(item.get("error") or (item.get("result") or {}).get("why", "")) for item in outcome.get("outcomes", [])]
    tracking_failure = any(
        "tracking timeout" in error or "tracking stalled" in error
        for error in (value.lower().replace("_", " ") for value in errors)
    )

    return {
        **(observation_report(outcome) if outcome.get("observe_only") else {}),
        "trial": k,
        "tracking_failure": tracking_failure,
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
            "mode": "observe_only" if args.observe_only else "revise-between",
            "trials": args.trials,
            "always_revise": always_revise,
            "agent_limits": agent_limits,
            "configure_cmd": configure_cmd,
            "trial_cmd_template": build_start_cmd(
                sample_cfg,
                policy=args.policy,
                policy_execute=args.policy_execute,
                observe_only=args.observe_only,
                project_root=project_root,
            ) + ["--defer-shipping"],
            "revise_cmd_template": None if args.observe_only else build_start_cmd(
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
    stop_reason = None
    for k in range(1, args.trials + 1):
        if policy.resolve() != policy:
            raise ValueError("The revised policy must stay inside its workspace")
        previous_runs = {p for p in runs_dir.glob("run-*") if p.is_dir()}
        previous_frames = {p for p in frames_root.iterdir() if p.is_dir()} if frames_root.is_dir() else set()
        trial_cmd = build_start_cmd(
            config_path,
            policy=policy,
            policy_execute=args.policy_execute,
            observe_only=args.observe_only,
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

        trial_records.append(record)
        if args.observe_only:
            stop_reason = ("observation_failed" if not record["ok"] else
                           "observation_complete" if record["snapshot"] else "no_aligned_snapshot")
            break
        if args.policy_execute and sum(r["tracking_failure"] for r in trial_records) >= 2:
            stop_reason = "repeated_tracking_failure_requires_operator_review"
            break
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
            # Revision workspaces are writable. Validate against the original evidence.
            if snap_path is not None:
                snap_path = shutil.copytree(snap_path, session_root / f"validation-{k:03d}")
            rev_res = runner(revise_cmd, capture_output=False)
            if rev_res.returncode:
                record["revision"] = {"returncode": rev_res.returncode}
                stop_reason = "revision_failed"
                break
            validation = _validate_revised_policy(policy, snap_path, physical=args.policy_execute, robot=args.robot)
            record["revision"] = {
                "returncode": rev_res.returncode,
                "prompt": prompt,
                "validation": validation,
            }
            if validation.get("ok") is not True or validation.get("status") != "passed":
                stop_reason = "revision_validation_" + validation.get("status", "inconclusive")
                break
        if record["ok"] and record["goal_achieved"] and args.stop_on_success and not always_revise:
            break

    summary = {
        "schema": "rax.learn-series/1",
        "policy": str(policy),
        "ok": stop_reason is None and any(r["ok"] for r in trial_records),
        "stop_reason": stop_reason,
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
    if args.observe_only:
        summary.update(mode="observe_only", observe_only=True, ok=stop_reason == "observation_complete", goal_achieved=False)
    write_private_json(session_root / "learn-summary.json", summary)
    start_shipper(session_root)
    return summary
