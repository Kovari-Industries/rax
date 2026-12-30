"""Unified host-only operator CLI (`rax`, backed by `scripts/rax`).

Composes RAX operator workflows cleanly without touching Evo's workspace:
  - ``run``       Execute a single agent task session
  - ``configure`` Write a saved session configuration (``operator-input.json``) with advanced options
  - ``start``     Launch or resume a saved ``operator-input.json`` configuration
  - ``capture``   Read-only host capture saved directly to ``tasks/<task>/references/<label>.jpg``
  - ``digest``    Unified offline multimodal review/failure bundle (RGB-D + ECC diff + telemetry)
  - ``review``    Compact offline session scorecard (actions, probes, grasps, caller provenance, contact sheet)
  - ``health``    Multimodal stream & calibration summary table (``rax.operator.health``)
  - ``check``     Fast ground-truth-free pre-flight validator (``sdk.check``)
  - ``task``      Scaffold or validate reusable task packs under ``tasks/<task>/``
  - ``arm | disarm | status | requests | reply | ship`` (``rax.operator.controls``)
  - ``prune-envs`` Preview or remove Python environments from old sessions
  - ``dashboard`` Operator loopback web UI (``rax.dashboard.server``)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from rax.harness.cli_args import add_session_launcher_arguments
from rax.robots.evo_v3.contract import CAMERAS
from rax.robots.evo_v3.options import DEFAULTS
from rax.service.harnesses import (
    AGENT_EFFORTS,
    AGENT_HARNESS_PRESETS,
    DEFAULT_AGENT_PRESET,
    PROFILES,
    format_harness_presets,
)
from rax.storage_root import PROJECT as PROJECT_ROOT

from . import configure, task as task_cli
from .configure import non_empty_path
from .run import cmd_run, default_exec
from .station_defaults import apply_station_defaults

OPERATOR_PASSTHROUGH = ("arm", "disarm", "status", "requests", "reply", "ship")


def format_health_table(report: dict[str, Any]) -> str:
    """Format a crisp multimodal stream & calibration table from ``rax.operator.health`` JSON."""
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
    if caps.get("allowed_actions") is not None:
        lines.append("Allowed actions: " + ", ".join(str(a) for a in caps["allowed_actions"]))
    if report.get("errors"):
        lines.append("Errors: " + "; ".join(report["errors"]))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rax",
        description="Unified host-only RAX operator CLI.",
        epilog="Harness presets (for run/configure):\n" + format_harness_presets(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Run a single agent task session.")
    p_run.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_run.add_argument("--preset", choices=tuple(AGENT_HARNESS_PRESETS), default=DEFAULT_AGENT_PRESET)
    p_run.add_argument("--allow-network", action="store_true")
    p_run.add_argument("--resume", type=non_empty_path, help="Existing operator-input.json to resume")
    p_run.add_argument("--task-file", type=non_empty_path)
    p_run.add_argument("--task-text")
    p_run.add_argument("--goal", help="Mission goal prepended to the task's base TASK.md (e.g. for 'navigate')")
    p_run.add_argument("--robot", default="evo-v3")
    p_run.add_argument("--control-socket", type=non_empty_path)
    p_run.add_argument("--backend-options", type=non_empty_path)
    p_run.add_argument("--task-plugin")
    p_run.add_argument("--observation-profile", choices=PROFILES, help="Evo v3 defaults to rgbd")
    p_run.add_argument("--session-hours", type=float)
    p_run.add_argument("--non-interactive", action="store_true")
    p_run.add_argument("--prepare-only", action="store_true")
    p_run.add_argument("--exec-prompt")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--agent-model", help="Model ID for the selected harness")
    p_run.add_argument(
        "--agent-effort",
        choices=AGENT_EFFORTS,
        default=None,
        help="Reasoning effort override for the selected harness",
    )
    p_run.add_argument("--local-model-port", type=int, help="OpenCode model server port on 127.0.0.1")
    p_run.add_argument(
        "--codex-auto-compact-tokens",
        type=int,
        help="Codex auto-compaction threshold in tokens (0 omits the override)",
    )

    # 3. configure & start (low-level session configuration and launch)
    p_conf = sub.add_parser(
        "configure",
        help="Write a saved session configuration (operator-input.json) without launching.",
        epilog=f"Supported coding-agent harness presets (default: {DEFAULT_AGENT_PRESET}):\n" + format_harness_presets(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    configure.add_arguments(p_conf)

    p_start = sub.add_parser(
        "start",
        help="Start or resume a saved session configuration (operator-input.json).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_session_launcher_arguments(p_start)

    # 4. capture
    p_cap = sub.add_parser("capture", help="Read-only host capture saved to tasks/<task>/references/<label>.jpg.")
    p_cap.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_cap.add_argument("--name", required=True, help="Reference image label (e.g., goal_ideal)")
    p_cap.add_argument("--cameras", nargs="+", choices=CAMERAS, default=["base"])
    p_cap.add_argument("--socket", default=DEFAULTS["control_socket"], help="Read-only Evo agent.sock path")
    p_cap.add_argument("--timeout", type=float, default=5.0)
    p_cap.add_argument("--wrist-captures", type=non_empty_path, help="Optional JSON config for host EVR1 wrist captures")
    p_cap.add_argument("--output-dir", type=non_empty_path, help="Override output directory (default tasks/<task>/references)")

    # 5. digest & review
    p_dig = sub.add_parser("digest", help="Build unified multimodal review/failure digest from a trial or session.")
    p_dig.add_argument("target", type=non_empty_path, help="Trial, policy-run, or session directory")
    p_dig.add_argument("--mcap", type=non_empty_path, help="Closed MCAP to audit (defaults to a recording under target)")
    p_dig.add_argument("--output", type=non_empty_path, help="Output directory (default <target>/digest)")
    p_dig.add_argument("--camera", choices=CAMERAS, help="Preferred camera for ECC diff")
    p_dig.add_argument("--json", action="store_true", help="Print full digest JSON")

    p_rev = sub.add_parser(
        "review",
        help="Summarize a running or finished session (actions, probes, grasps, callers, Evo warnings, contact sheet).",
    )
    p_rev.add_argument("target", nargs="?", default="latest", help="Session directory or 'latest' (default: latest)")
    p_rev.add_argument("--output", type=non_empty_path, help="Optional directory to write review.md, review.json, and review_strip.jpg")
    p_rev.add_argument("--evo-log", type=non_empty_path, help="Explicit Evo orchestrator.log to cross-link")
    p_rev.add_argument("--no-evo-log", action="store_true", help="Skip auto-matching ~/.local/evo/logs/*/orchestrator.log")
    p_rev.add_argument("--no-strip", action="store_true", help="Skip rendering review_strip.jpg when --output is set")
    p_rev.add_argument("--json", action="store_true", help="Print structured JSON instead of Markdown")

    # 6. health
    p_health = sub.add_parser("health", help="Show multimodal stream & calibration table via rax.operator.health.")
    p_health.add_argument("--socket", default=DEFAULTS["control_socket"])
    p_health.add_argument("--timeout", type=float, default=5.0)
    p_health.add_argument("--save-dir", type=non_empty_path)
    p_health.add_argument("--snapshot", action="store_true", help="Also save a full rax.station-snapshot/1 into --save-dir")
    p_health.add_argument("--snapshot-dir", type=non_empty_path, help="Shorthand for --save-dir <dir> --snapshot")
    p_health.add_argument("--urdf", type=non_empty_path, help="Optional robot URDF to copy into the saved station snapshot")
    p_health.add_argument("--backend-options", type=non_empty_path, help="Optional backend-options JSON containing wrist_captures")
    p_health.add_argument("--wrist-captures", type=non_empty_path, help="Optional JSON config for host EVR1 wrist captures")
    p_health.add_argument("--json", action="store_true")
    p_health.add_argument("--supervised-motion", action="store_true")

    # 7. check & task
    p_check = sub.add_parser(
        "check",
        help="Run fast ground-truth-free pre-flight validator (syntax, confinement, hygiene, lint/types, geometry, joint limits).",
    )
    p_check.add_argument("check_args", nargs=argparse.REMAINDER)

    p_task = sub.add_parser("task", help="Scaffold or validate reusable task packs under tasks/<task>/.")
    task_cli.add_arguments(p_task)

    # 8. operator controls & dashboard
    p_arm = sub.add_parser("arm", help="Enable motion for the run bound to the newest Evo session.")
    p_arm.add_argument("minutes", nargs="?", type=float, help="Optional arming duration in minutes")
    sub.add_parser("disarm", help="Disarm every Evo session.")
    sub.add_parser("status", help="Show arming state and open requests for recent Evo sessions.")
    sub.add_parser("requests", help="List open agent requests awaiting the operator.")
    p_reply = sub.add_parser("reply", help="Answer the oldest open operator request.")
    p_reply.add_argument("text", nargs="*", help="Reply text (defaults to 'Scene reset done.' for reset requests)")
    p_ship = sub.add_parser("ship", help="Zip and ship finished sessions now (requires RAX_SHIP_DEST).")
    p_ship.add_argument("--dry-run", action="store_true", help="Report what would be shipped without modifying files")

    p_prune = sub.add_parser("prune-envs", help="Preview removal of Python environments from old sessions.")
    p_prune.add_argument("--older-than-days", type=int, default=7, help="Minimum age since session exit (default 7).")
    p_prune.add_argument("--apply", action="store_true", help="Remove the listed environments. Keep session artifacts.")

    p_dash = sub.add_parser("dashboard", help="Launch the loopback operator dashboard (rax.dashboard.server).")
    p_dash.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    p_dash.add_argument("--port", type=int, default=8770, help="First port to try (default 8770)")
    return parser


def main(argv: list[str] | None = None, *, runner=default_exec, project_root: Path = PROJECT_ROOT) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    cmd = args.command
    try:
        apply_station_defaults(args)
    except (OSError, ValueError) as exc:
        parser.error(f"Station calibration: {exc}")

    if cmd == "run":
        result = cmd_run(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "configure":
        print(configure.write_configuration(args, parser))
        return 0

    if cmd == "start":
        start_cmd = [sys.executable, "-m", "rax.harness.session_launcher", *raw_argv[1:]]
        return runner(start_cmd, capture_output=False).returncode

    if cmd == "capture":
        from .capture import cmd_capture

        result = cmd_capture(args, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if cmd == "digest":
        from .digest import build_digest

        result = build_digest(args.target, output_dir=args.output, mcap_path=args.mcap, camera=args.camera)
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

    if cmd == "review":
        from .review import format_review_markdown, review_session

        report = review_session(
            args.target,
            evo_log=args.evo_log,
            include_evo_log=not args.no_evo_log,
            output_dir=args.output,
            include_strip=not args.no_strip,
        )
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True, default=str))
        else:
            print(format_review_markdown(report), end="")
        return 0

    if cmd == "health":
        health_cmd = [
            sys.executable,
            "-m",
            "rax.operator.health",
            "--socket",
            str(args.socket),
            "--timeout",
            str(args.timeout),
            "--json",
        ]
        if args.save_dir:
            health_cmd.extend(["--save-dir", str(args.save_dir)])
        if args.snapshot:
            health_cmd.append("--snapshot")
        if args.snapshot_dir:
            health_cmd.extend(["--snapshot-dir", str(args.snapshot_dir)])
        if args.urdf:
            health_cmd.extend(["--urdf", str(args.urdf)])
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
            if report.get("snapshot_path"):
                print(f"Snapshot: {report['snapshot_path']}")
        except ValueError:
            print(proc.stdout, end="")
        if proc.stderr:
            print(proc.stderr, file=sys.stderr, end="")
        return proc.returncode

    if cmd == "check":
        check_args = list(args.check_args or [])
        from sdk import check as preflight_check

        return preflight_check.main(check_args, prog="rax check")

    if cmd == "task":
        report, rc = task_cli.cmd_task(args, project_root=project_root)
        if args.task_command == "check" and not args.json:
            print(task_cli.format_check_report(report))
        else:
            print(json.dumps(report, indent=2, sort_keys=True))
        return rc

    if cmd in OPERATOR_PASSTHROUGH:
        op_cmd = [sys.executable, "-m", "rax.operator.controls", *raw_argv]
        return runner(op_cmd, capture_output=False).returncode

    if cmd == "prune-envs":
        from .prune_envs import prune_envs

        if args.older_than_days < 1:
            parser.error("--older-than-days must be at least 1")
        return prune_envs(args.older_than_days, apply=args.apply)

    if cmd == "dashboard":
        dash_cmd = [sys.executable, "-m", "rax.dashboard.server", *raw_argv[1:]]
        return runner(dash_cmd, capture_output=False).returncode

    parser.error(f"Unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
