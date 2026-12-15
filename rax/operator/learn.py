"""Coordinate bounded learning trials, evidence, and between-trial revisions."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from rax.harness.policy_sandbox import bundle_directory
from rax.json_io import write_private_json
from rax.storage_root import PROJECT as PROJECT_ROOT

from .digest import build_digest
from .run import build_start_cmd, configure_session, default_exec, preflight_required_wrist_captures, session_command
from .shipping import start_shipper


def _revision_prompt(task: str, trial_idx: int, total_trials: int, digest_path: Path, policy_path: Path | None) -> str:
    target = str(policy_path) if policy_path else "your policy bundle"
    return (
        f"Between-trial revision after trial {trial_idx}/{total_trials} for task '{task}' "
        "(read-only revision — motion tools are disabled, while read-only model/kinematics tools "
        "such as evo_ik, evo_fk, evo_preview, evo_status, and evo_capabilities remain available). "
        f"Inspect the multimodal digest at {digest_path} (and any referenced failure bundle/frames). "
        f"Diagnose the first divergence, update {target} (policy.py / fit.py / parameters), "
        f"verify candidate poses/timings with read-only evo_ik/evo_preview when relevant and run "
        f"offline api.policy_contract.replay_policy to confirm the fix without commanding robot motion, "
        f"and summarize your change for trial {trial_idx + 1}."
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


def _trial_evidence(k, runs_dir, previous_runs, workspace, returncode, park, digest_fn):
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
    digest_out = evidence / "digest"
    digest_fn(evidence, output_dir=digest_out)
    digest_json_path = digest_out / "digest.json"

    return {
        "trial": k,
        "ok": trial_ok,
        "returncode": returncode,
        "digest": str(digest_json_path),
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
        preflight_required_wrist_captures(backend_options_path=args.backend_options)
    configure_cmd = session_command(args, agent_limits, project_root)
    if args.mode == "explore":
        return _explore(args, agent_limits, configure_cmd, project_root, runner)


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
    trial_records: list[dict[str, Any]] = []
    for k in range(1, args.trials + 1):
        if policy.resolve() != policy:
            raise ValueError("The revised policy must stay inside its workspace")
        previous_runs = {p for p in runs_dir.glob("run-*") if p.is_dir()}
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
        record = _trial_evidence(k, runs_dir, previous_runs, workspace, run_res.returncode, park, build_digest_impl)

        if not record["ok"] and k < args.trials:
            prompt = _revision_prompt(args.task, k, args.trials, Path(record["digest"]), policy)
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
            record["revision"] = {"returncode": rev_res.returncode, "prompt": prompt}
        trial_records.append(record)
        if record["ok"] and args.stop_on_success:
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
