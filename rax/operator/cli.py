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
import json
import sys
from pathlib import Path
from typing import Any

from rax.robots.evo_v4.contract import CAMERAS
from rax.robots.evo_v4.options import DEFAULTS
from rax.service.config import (
    AGENT_HARNESS_PRESETS,
    DEFAULT_AGENT_PRESET,
    PROFILES,
    format_harness_presets,
)
from rax.storage_root import PROJECT as PROJECT_ROOT

from .run import cmd_run, default_exec

OPERATOR_PASSTHROUGH = ("arm", "disarm", "status", "requests", "reply", "ship")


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
    if caps.get("allowed_actions") is not None:
        lines.append("Allowed actions: " + ", ".join(str(a) for a in caps["allowed_actions"]))
    mapping = report.get("mapping")
    if isinstance(mapping, dict) and mapping.get("configured"):
        sources = ", ".join(str(s) for s in (mapping.get("sources") or ())) or "-"
        lines.append(
            f"Mapping: fresh={mapping.get('sensors_fresh')} scans={mapping.get('scan_count')} sources={sources}"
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
    p_run.add_argument("--goal", help="Mission goal prepended to the task's base TASK.md (e.g. for 'navigate')")
    p_run.add_argument("--robot", default="evo-v4")
    p_run.add_argument("--control-socket", type=Path)
    p_run.add_argument("--backend-options", type=Path)
    p_run.add_argument("--towel-station", type=Path)
    p_run.add_argument("--towel-profile", type=Path)
    p_run.add_argument("--task-plugin")
    p_run.add_argument("--observation-profile", choices=PROFILES, help="Evo v4 defaults to rgb-only")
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
    p_learn.add_argument("--goal", help="Mission goal prepended to the task's base TASK.md")
    p_learn.add_argument("--robot", default="evo-v4")
    p_learn.add_argument("--control-socket", type=Path)
    p_learn.add_argument("--backend-options", type=Path)
    p_learn.add_argument("--towel-station", type=Path)
    p_learn.add_argument("--towel-profile", type=Path)
    p_learn.add_argument("--task-plugin")
    p_learn.add_argument("--observation-profile", choices=PROFILES, help="Evo v4 defaults to rgb-only")
    p_learn.add_argument("--session-hours", type=float)
    p_learn.add_argument("--non-interactive", action="store_true")
    p_learn.add_argument("--dry-run", action="store_true")

    for command in (p_run, p_learn):
        command.add_argument("--agent-model", help="Model ID for the selected harness")
        command.add_argument("--local-model-port", type=int, help="OpenCode model server port on 127.0.0.1")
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
    p_dig.add_argument("--json", action="store_true", help="Print full digest JSON")

    # 5. health
    p_health = sub.add_parser("health", help="Show multimodal stream & calibration table via evo_health_check.py.")
    p_health.add_argument("--socket", default=DEFAULTS["control_socket"])
    p_health.add_argument("--timeout", type=float, default=5.0)
    p_health.add_argument("--save-dir", type=Path)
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


def main(argv: list[str] | None = None, *, runner=default_exec, project_root: Path = PROJECT_ROOT) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command

    if cmd == "run":
        result = cmd_run(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "learn":
        from .learn import cmd_learn

        result = cmd_learn(args, runner=runner, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else int(result.get("returncode", 1))

    if cmd == "capture":
        from .capture import cmd_capture

        result = cmd_capture(args, project_root=project_root)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if cmd == "digest":
        from .digest import build_digest

        result = build_digest(args.target, output_dir=args.output, camera=args.camera)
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
