"""Unified host-only operator CLI (`scripts/rax`).

Composes RAX operator workflows cleanly without touching Evo's workspace:
  - ``run``       Execute a single task (interactive AMP mode or compiled ``--policy`` mode)
  - ``learn``     Execute a bounded exploration/learning trial series (``explore`` or ``revise-between``)
  - ``configure`` Write a saved session configuration (``operator-input.json``) with advanced options
  - ``start``     Launch or resume a saved ``operator-input.json`` configuration
  - ``capture``   Read-only host capture saved directly to ``tasks/<task>/references/<label>.jpg``
  - ``digest``    Unified offline multimodal review/failure bundle (RGB-D + ECC diff + telemetry)
  - ``health``    Multimodal stream & calibration summary table (``rax.operator.health``)
  - ``check``     Fast ground-truth-free pre-flight validator (``sdk.check``)
  - ``task``      Scaffold or validate reusable task packs under ``tasks/<task>/``
  - ``arm | disarm | status | requests | reply | ship`` (``rax.operator.controls``)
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
        prog="scripts/rax",
        description="Unified host-only RAX operator CLI.",
        epilog="Harness presets (for run/learn/configure):\n" + format_harness_presets(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. run
    p_run = sub.add_parser("run", help="Run a single task (interactive AMP mode or compiled --policy mode).")
    p_run.add_argument("task", help="Task ID (e.g., fold_towel)")
    p_run.add_argument("--preset", choices=tuple(AGENT_HARNESS_PRESETS), default=DEFAULT_AGENT_PRESET)
    p_run.add_argument("--policy", type=non_empty_path, help="Compiled PolicyBundle directory or policy.json (0 LLM latency)")
    p_run.add_argument("--seed-policy", type=non_empty_path, help="Seed a PolicyBundle into workspace code/<task>_policy/ for live agent handoff")
    p_run.add_argument("--policy-execute", action="store_true", help="Allow --policy to dispatch live motions")
    p_run.add_argument("--policy-episodes", type=int, default=1)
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
    p_learn.add_argument("--policy", type=non_empty_path, help="Compiled PolicyBundle (required for --mode revise-between)")
    p_learn.add_argument("--policy-execute", action="store_true")
    p_learn.add_argument("--rest-targets", type=non_empty_path, help="Optional JSON joint pose map for between-trial safe-park")
    p_learn.add_argument("--stop-on-success", action="store_true")
    p_learn.add_argument(
        "--always-revise",
        action="store_true",
        help="Run between-trial LLM revision after every trial (< --trials), even when ok=True",
    )
    p_learn.add_argument("--task-file", type=non_empty_path)
    p_learn.add_argument("--task-text")
    p_learn.add_argument("--goal", help="Mission goal prepended to the task's base TASK.md")
    p_learn.add_argument("--robot", default="evo-v3")
    p_learn.add_argument("--control-socket", type=non_empty_path)
    p_learn.add_argument("--backend-options", type=non_empty_path)
    p_learn.add_argument("--task-plugin")
    p_learn.add_argument("--observation-profile", choices=PROFILES, help="Evo v3 defaults to rgbd")
    p_learn.add_argument("--session-hours", type=float)
    p_learn.add_argument("--non-interactive", action="store_true")
    p_learn.add_argument("--dry-run", action="store_true")

    for command in (p_run, p_learn):
        command.add_argument(
            "--observe-only", action="store_true",
            help="Move only to the built-in fold_towel wrist viewing pose, capture RGB-D and preview reach",
        )
        command.add_argument("--agent-model", help="Model ID for the selected harness")
        command.add_argument(
            "--agent-effort",
            choices=AGENT_EFFORTS,
            default=None,
            help="Reasoning effort override for the selected harness",
        )
        command.add_argument("--local-model-port", type=int, help="OpenCode model server port on 127.0.0.1")
        command.add_argument(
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

    # 5. digest
    p_dig = sub.add_parser("digest", help="Build unified multimodal review/failure digest from a trial or session.")
    p_dig.add_argument("target", type=non_empty_path, help="Trial, policy-run, or session directory")
    p_dig.add_argument("--mcap", type=non_empty_path, help="Closed MCAP to audit (defaults to a recording under target)")
    p_dig.add_argument("--output", type=non_empty_path, help="Output directory (default <target>/digest)")
    p_dig.add_argument("--camera", choices=CAMERAS, help="Preferred camera for ECC diff")
    p_dig.add_argument("--json", action="store_true", help="Print full digest JSON")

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
        help="Run fast ground-truth-free pre-flight validator (syntax, lint/types, policy hashes, geometry, joint limits) and optional --shadow station replay.",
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

    p_dash = sub.add_parser("dashboard", help="Launch the loopback operator dashboard (rax.dashboard.server).")
    p_dash.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    p_dash.add_argument("--port", type=int, default=8770, help="First port to try (default 8770)")
    return parser


def _cmd_check_with_shadow(check_args: list[str]) -> int:
    """Run static ``sdk.check`` plus offline ``rax.harness.shadow_check`` against a station snapshot."""
    from rax.harness import shadow_check
    from sdk import check as preflight_check

    shadow_parser = argparse.ArgumentParser(add_help=False)
    shadow_parser.add_argument("--shadow", type=Path, required=True)
    shadow_parser.add_argument("--agent-model-lib", type=Path)
    shadow_parser.add_argument("--urdf", type=Path)
    shadow_parser.add_argument("--packages", type=Path, nargs="*", default=())
    shadow_parser.add_argument("--allowed-collisions", type=Path)
    shadow_parser.add_argument("--shadow-execute", action="store_true")
    shadow_parser.add_argument("--shadow-output-dir", type=Path)
    shadow_args, rest = shadow_parser.parse_known_args(check_args)

    static_parser = preflight_check.build_cli_parser(prog="scripts/rax check")
    parsed_static = static_parser.parse_args(rest)
    bundle_target: Path | None = parsed_static.bundle
    if bundle_target is None:
        for raw_target in parsed_static.targets:
            cand = Path(raw_target)
            if (cand.is_dir() and (cand / "policy.json").is_file()) or (
                cand.is_file() and cand.name == "policy.json"
            ):
                bundle_target = cand
                break
    if bundle_target is None:
        msg = "--shadow requires a PolicyBundle target directory or --bundle <path>"
        if parsed_static.json:
            print(json.dumps({"ok": False, "error": msg}, indent=2, sort_keys=True))
        else:
            print(f"RAX PRE-FLIGHT CHECK: FAIL\nError: {msg}", file=sys.stderr)
        return 1

    static_report = preflight_check.run_preflight_checks(
        parsed_static.targets,
        bundle=parsed_static.bundle,
        limits_path=parsed_static.limits,
        live_limits=parsed_static.live_limits,
        arm_margin_rad=parsed_static.arm_margin,
        wrist_margin_rad=parsed_static.wrist_margin_rad,
        fixed_sim_joints=parsed_static.fixed_sim_joints,
        skip_lint=parsed_static.skip_lint,
        skip_types=parsed_static.skip_types,
    )
    allowed_pairs: list[list[str]] = []
    if shadow_args.allowed_collisions is not None:
        raw_pairs = json.loads(shadow_args.allowed_collisions.read_text(encoding="utf-8"))
        if isinstance(raw_pairs, list):
            allowed_pairs = [list(p) for p in raw_pairs if isinstance(p, (list, tuple)) and len(p) == 2]

    shadow_report = shadow_check.run_station_shadow_check(
        bundle_target,
        shadow_args.shadow,
        agent_model_lib=shadow_args.agent_model_lib,
        urdf_path=shadow_args.urdf,
        packages=shadow_args.packages,
        allowed_collision_pairs=allowed_pairs,
        execute=shadow_args.shadow_execute,
        output_dir=shadow_args.shadow_output_dir,
    )
    ok = bool(static_report.get("ok") and shadow_report.get("ok"))
    if parsed_static.json:
        print(
            json.dumps(
                {"ok": ok, "preflight": static_report, "shadow_check": shadow_report},
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
        )
    else:
        print(preflight_check.format_report(static_report))
        print()
        print(shadow_check.format_shadow_report(shadow_report))
    return 0 if ok else 1


def main(argv: list[str] | None = None, *, runner=default_exec, project_root: Path = PROJECT_ROOT) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(raw_argv)
    cmd = args.command
    if cmd in ("run", "learn") and args.observe_only:
        policy = project_root / "tasks" / "fold_towel" / "policy"
        if args.task != "fold_towel" or args.robot != "evo-v3" or args.task_plugin:
            parser.error("--observe-only requires fold_towel on Evo v3 without a task plugin")
        if args.policy and args.policy.resolve() not in (policy, policy / "policy.json"):
            parser.error("--observe-only uses the installed fold_towel policy")
        if args.policy_execute or args.observation_profile == "rgb-only":
            parser.error("--observe-only requires RGB-D and cannot be combined with --policy-execute")
        if cmd == "run" and (args.resume or args.policy_episodes != 1 or args.prepare_only or args.exec_prompt):
            parser.error("--observe-only runs one fresh compiled episode")
        if cmd == "learn":
            if args.trials != 1 or args.rest_targets or args.always_revise:
                parser.error("--observe-only requires --trials 1 without parking or agent revisions")
            args.mode = "revise-between"
        args.policy = policy
        args.observation_profile = "rgbd"
    try:
        apply_station_defaults(args)
    except (OSError, ValueError) as exc:
        parser.error(f"Station calibration: {exc}")

    if cmd == "run":
        result = cmd_run(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "learn":
        from .learn import cmd_learn

        result = cmd_learn(args, runner=runner, project_root=project_root)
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
        if "--shadow" in check_args or any(a.startswith("--shadow=") for a in check_args):
            return _cmd_check_with_shadow(check_args)
        from sdk import check as preflight_check

        return preflight_check.main(check_args, prog="scripts/rax check")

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

    if cmd == "dashboard":
        dash_cmd = [sys.executable, "-m", "rax.dashboard.server", *raw_argv[1:]]
        return runner(dash_cmd, capture_output=False).returncode

    parser.error(f"Unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
