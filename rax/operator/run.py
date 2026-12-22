"""Build operator session commands and launch a single run."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from rax.robots.evo_v3.wrist_captures import check_wrist_captures
from rax.service.harnesses import (
    DEFAULT_AGENT_PRESET,
    DEFAULT_OBSERVATION_PROFILE,
)
from rax.storage_root import PROJECT as PROJECT_ROOT

from .configure import read_json_file_option


def _default_task_file(task: str, *, project_root: Path = PROJECT_ROOT) -> Path | None:
    candidate = project_root / "tasks" / task / "TASK.md"
    return candidate if candidate.is_file() else None


def build_configure_cmd(
    *,
    task: str,
    preset: str = DEFAULT_AGENT_PRESET,
    task_file: Path | None = None,
    task_text: str | None = None,
    goal: str | None = None,
    robot: str = "evo-v3",
    agent_model: str | None = None,
    agent_effort: str | None = None,
    local_model_port: int | None = None,
    allow_network: bool = False,
    agent_limits: dict[str, Any] | None = None,
    control_socket: Path | None = None,
    backend_options: Path | None = None,
    task_plugin: str | None = None,
    observation_profile: str | None = None,
    session_hours: float | None = None,
    project_root: Path = PROJECT_ROOT,
    python_exe: str = sys.executable,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "rax.operator.configure",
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
    if agent_model:
        cmd.extend(["--agent-model", agent_model])
    if agent_effort:
        cmd.extend(["--agent-effort", agent_effort])
    if local_model_port is not None:
        cmd.extend(["--local-model-port", str(local_model_port)])
    if goal:
        cmd.extend(["--goal", goal])
    if allow_network:
        cmd.append("--allow-network")
    if agent_limits:
        cmd.extend(["--agent-limits", json.dumps(agent_limits, sort_keys=True)])
    if control_socket is not None:
        cmd.extend(["--control-socket", str(control_socket)])
    if backend_options is not None:
        cmd.extend(["--backend-options", str(backend_options)])
    if task_plugin:
        cmd.extend(["--task-plugin", task_plugin])
    cmd.extend(["--observation-profile", observation_profile or DEFAULT_OBSERVATION_PROFILE])
    if session_hours is not None:
        cmd.extend(["--session-hours", str(session_hours)])
    return cmd


def build_start_cmd(
    config_path: Path,
    *,
    policy: Path | None = None,
    seed_policy: Path | None = None,
    policy_execute: bool = False,
    observe_only: bool = False,
    policy_episodes: int = 1,
    resume: bool = False,
    non_interactive: bool = False,
    prepare_only: bool = False,
    exec_prompt: str | None = None,
    effort: str | None = None,
    project_root: Path = PROJECT_ROOT,
    python_exe: str = sys.executable,
) -> list[str]:
    del project_root
    cmd = [python_exe, "-m", "rax.harness.session_launcher", "--config", str(config_path)]
    if policy is not None:
        cmd.extend(["--run-policy", str(policy)])
        if observe_only:
            cmd.append("--observe-only")
        elif policy_execute:
            cmd.append("--policy-execute")
        if policy_episodes != 1:
            cmd.extend(["--policy-episodes", str(policy_episodes)])
    elif seed_policy is not None:
        cmd.extend(["--seed-policy", str(seed_policy)])
    if resume:
        cmd.append("--resume")
    if non_interactive:
        cmd.append("--non-interactive")
    if prepare_only:
        cmd.append("--prepare-only")
    if exec_prompt is not None:
        cmd.extend(["--exec-prompt", exec_prompt])
    if effort:
        cmd.extend(["--effort", effort])
    return cmd


def default_exec(cmd: list[str], *, capture_output: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, text=True, capture_output=capture_output)


def session_command(args, agent_limits, project_root):
    return build_configure_cmd(
        task=args.task,
        preset=args.preset,
        agent_model=args.agent_model,
        agent_effort=getattr(args, "agent_effort", None),
        local_model_port=args.local_model_port,
        task_file=args.task_file,
        task_text=args.task_text,
        goal=args.goal,
        robot=args.robot,
        allow_network=args.allow_network,
        agent_limits=agent_limits,
        control_socket=args.control_socket,
        backend_options=args.backend_options,
        task_plugin=args.task_plugin,
        observation_profile=args.observation_profile,
        session_hours=args.session_hours,
        project_root=project_root,
    )


def configure_session(configure_cmd, runner):
    proc = runner(configure_cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"rax.operator.configure failed: {proc.stderr.strip() or proc.stdout.strip()}")
    return Path(proc.stdout.strip().splitlines()[-1]).resolve()


def _extract_wrist_captures_config(
    *,
    backend_options_path: Path | None = None,
    resume_path: Path | None = None,
) -> dict[str, Any] | None:
    """Load ``wrist_captures`` config from ``--backend-options`` or ``--resume`` if present."""
    if resume_path is not None:
        payload = read_json_file_option(Path(resume_path), "--resume")
        if isinstance(payload, dict):
            opts = payload.get("backend_options")
            if isinstance(opts, dict) and opts.get("wrist_captures"):
                return opts["wrist_captures"]
    if backend_options_path is not None:
        payload = read_json_file_option(Path(backend_options_path), "--backend-options")
        if isinstance(payload, dict) and payload.get("wrist_captures"):
            return payload["wrist_captures"]
    return None


def preflight_required_wrist_captures(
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


def observation_report(receipt: dict[str, Any]) -> dict[str, Any]:
    """Keep imaging success and read-only reach qualification separate in operator output."""
    outcome = receipt["outcomes"][0]
    result = outcome.get("result") or {}
    measured = result.get("measured") or {}
    return {
        "step": result.get("step", "exception"),
        "why": outcome.get("error") or result.get("why"),
        "table_plane": measured.get("table_plane"),
        "repeat_localization": measured.get("repeat_localization"),
        "reach_preview": measured.get("reach_preview"),
        "goal_achieved": False,
    }


def cmd_run(args: argparse.Namespace, *, runner=default_exec, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Execute one task in interactive AMP mode or compiled --policy mode."""
    seed_policy = getattr(args, "seed_policy", None)
    if seed_policy is not None and args.policy is not None:
        raise ValueError("--seed-policy cannot be combined with --policy")
    if not args.dry_run and not args.prepare_only:
        preflight_required_wrist_captures(
            backend_options_path=args.backend_options,
            resume_path=args.resume,
        )
    if args.resume is not None:
        config_path = Path(args.resume).resolve()
        configure_cmd = None
    else:
        limits = ({"model_auto_compact_token_limit": args.codex_auto_compact_tokens}
                  if args.codex_auto_compact_tokens is not None else None)
        configure_cmd = session_command(args, limits, project_root)
        if args.dry_run:
            config_path = Path("<configured-operator-input.json>")
        else:
            config_path = configure_session(configure_cmd, runner)

    start_cmd = build_start_cmd(
        config_path,
        policy=args.policy,
        seed_policy=seed_policy,
        policy_execute=args.policy_execute,
        observe_only=args.observe_only,
        policy_episodes=args.policy_episodes,
        resume=args.resume is not None,
        non_interactive=args.non_interactive,
        prepare_only=args.prepare_only,
        exec_prompt=args.exec_prompt,
        effort=getattr(args, "agent_effort", None) if args.resume is not None else None,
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
    observation = {}
    if args.observe_only:
        from .learn import _build_trial_snapshot

        root = config_path.parent
        frames = root / "agent-workspace" / "runtime" / "frames"
        runs = list((root / "policy-runs").glob("run-*"))
        snapshot = None
        observation = {"observe_only": True, "snapshot": None}
        if len(runs) == 1 and (runs[0] / "result.json").is_file():
            receipt = json.loads((runs[0] / "result.json").read_text())
            if receipt.get("observe_only") and receipt.get("outcomes"):
                snapshot = _build_trial_snapshot(root, runs[0], list(frames.glob("*")))
                observation.update(observation_report(receipt), snapshot=str(snapshot) if snapshot else None)
        if not snapshot and res.returncode == 0:
            return {"ok": False, "reason": "no_aligned_snapshot", "config": str(config_path), **observation}
    return {
        **observation,
        "ok": res.returncode == 0,
        "returncode": res.returncode,
        "config": str(config_path),
        "start_cmd": start_cmd,
    }
