"""Write a new session configuration under the artifact root; starts nothing.

    scripts/rax configure --task fold_towel --task-file tasks/fold_towel/TASK.md
    scripts/rax start --config <printed path>
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets

from rax.robots.registry import BACKENDS
from rax.service.config import Configuration
from rax.service.harnesses import (
    AGENT_EFFORTS,
    AGENT_HARNESS_PRESETS,
    CLIS,
    DEFAULT_AGENT_CLI,
    DEFAULT_AGENT_EFFORTS,
    DEFAULT_AGENT_PRESET,
    PROFILES,
    PROVIDERS,
    format_harness_presets,
)
from rax.storage_root import PROJECT, artifact_root


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument('--task', required=True, help='Short task id, e.g. stack_cups')
    parser.add_argument('--task-file', type=Path, help='Markdown task description (TASK.md body)')
    parser.add_argument('--task-text', help='Task description text, instead of --task-file')
    parser.add_argument('--goal', help='Specific mission goal prepended to --task-file / default TASK.md')
    parser.add_argument('--robot', choices=BACKENDS, default='evo-v4')
    parser.add_argument(
        '--preset',
        choices=tuple(AGENT_HARNESS_PRESETS),
        help=f'Named harness preset (default: {DEFAULT_AGENT_PRESET})',
    )
    parser.add_argument(
        '--cli',
        choices=CLIS,
        default=None,
        help=f'Agent CLI (default: {DEFAULT_AGENT_CLI}, or selected by --preset)',
    )
    parser.add_argument('--control-socket', type=Path, help='Absolute Evo agent socket path')
    parser.add_argument('--backend-options', type=Path, help='JSON file of backend settings')
    parser.add_argument('--agent-python', help="Python for the agent's own scripts (a venv without robot SDKs)")
    parser.add_argument('--observation-profile', choices=PROFILES, help='Evo v4 defaults to rgb-only')
    parser.add_argument('--agent-provider', choices=PROVIDERS, default=Configuration.agent_provider)
    parser.add_argument('--agent-effort', choices=AGENT_EFFORTS, default=None, help='Reasoning effort override (defaults per CLI)')
    parser.add_argument(
        '--local-model-port',
        type=int,
        default=Configuration.local_model_port,
        help='OpenCode model server port on 127.0.0.1',
    )
    parser.add_argument('--agent-model', help='Override the default model for the selected CLI')
    parser.add_argument(
        '--allow-network',
        action='store_true',
        help='Allow outbound network inside the agent sandbox (private sockets/paths remain hidden)',
    )
    parser.add_argument(
        '--agent-limits',
        help='JSON object or file of limits, including model_auto_compact_token_limit for Codex (0 omits the override)',
    )
    parser.add_argument(
        '--codex-auto-compact-tokens',
        type=int,
        help='Override the Codex auto-compaction threshold in tokens (0 omits the override)',
    )
    parser.add_argument('--task-plugin', help='Optional TaskPlugin ("module:Class") attached to the host MCP frontend')
    parser.add_argument('--towel-station', type=Path, help='Operator station JSON for the physical towel campaign')
    parser.add_argument('--towel-profile', type=Path, help='Active native Evo configuration for this station')
    parser.add_argument('--session-hours', type=float, default=Configuration.session_seconds / 3600)
    parser.add_argument('--max-model-calls', type=int, default=Configuration.max_model_calls)
    parser.add_argument(
        '--subagents',
        type=int,
        default=2,
        help='Subagents for read-only perception and analysis (0 disables subagent guidance)',
    )
    return parser


def build_parser(*, prog: str = 'scripts/rax configure') -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        epilog=f'Supported coding-agent harness presets (default: {DEFAULT_AGENT_PRESET}):\n' + format_harness_presets(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    return add_arguments(parser)


def task_description(args: argparse.Namespace) -> str:
    description = args.task_file.read_text() if args.task_file else (args.task_text or '')
    if args.goal:
        goal_text = args.goal.strip()
        if goal_text:
            description = (
                f"## Mission goal\n\n{goal_text}\n\n---\n\n{description}"
                if description.strip()
                else f"## Mission goal\n\n{goal_text}\n"
            )
    return description


def write_configuration(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Path:
    if args.task_file and args.task_text:
        parser.error('use --task-file or --task-text, not both')
    if args.preset:
        preset = AGENT_HARNESS_PRESETS[args.preset]
        if args.cli and args.cli != preset['cli']:
            parser.error(f"--preset {args.preset} requires --cli {preset['cli']}")
        cli = preset['cli']
        effort = args.agent_effort or preset['effort']
        if args.agent_model:
            model = args.agent_model
        elif cli == 'claude' and args.agent_provider == 'openrouter':
            model = None  # Use the provider's native model ID.
        else:
            model = preset['model']
    else:
        cli = args.cli or DEFAULT_AGENT_CLI
        effort = args.agent_effort or DEFAULT_AGENT_EFFORTS[cli]
        model = args.agent_model

    options = json.loads(args.backend_options.read_text()) if args.backend_options else {}
    agent_limits = {}
    if args.agent_limits:
        limit_path = Path(args.agent_limits)
        agent_limits = json.loads(limit_path.read_text()) if limit_path.is_file() else json.loads(args.agent_limits)
    if args.codex_auto_compact_tokens is not None:
        if not isinstance(agent_limits, dict):
            parser.error('--agent-limits must be a JSON object')
        agent_limits['model_auto_compact_token_limit'] = args.codex_auto_compact_tokens
    if args.control_socket:
        if args.robot != 'evo-v4' or not args.control_socket.is_absolute():
            parser.error('--control-socket requires evo-v4 and an absolute path')
        options['control_socket'] = str(args.control_socket)
    if args.towel_station:
        from importlib import import_module
        import_module('tasks.fold_towel.campaign').station_settings(args.towel_station)
        if not args.towel_profile:
            parser.error('Supply the native robot-active.yaml with --towel-profile')
        if not args.task_text and not args.task_file:
            args.task_file = PROJECT / 'tasks/fold_towel/TASK.md'
        args.subagents = 0
    if args.towel_profile:
        from importlib import import_module
        profile = import_module('tasks.fold_towel.guard').physical_profile(args.towel_profile)
        inferred_sim = []
        if profile.get('hip', {}).get('mode') != 'real':
            inferred_sim.append('hip_pitch_joint')
        if profile['carriage']['mode'] != 'real':
            inferred_sim.append('carriage_joint')
        if profile['neck']['mode'] != 'real':
            inferred_sim.extend(['neck_yaw_joint', 'neck_pitch_joint'])
        if profile['drivetrain']['mode'] != 'real':
            inferred_sim.append('drivetrain')
        if inferred_sim:
            existing = list(options.get('fixed_sim_joints') or [])
            options['fixed_sim_joints'] = sorted(set(existing) | set(inferred_sim))

    description = task_description(args)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = artifact_root() / 'sessions' / f'{stamp}_{args.task}_{secrets.token_hex(3)}'
    config = Configuration(
        root=root,
        task=args.task,
        task_description=description,
        robot=args.robot,
        agent_cli=cli,
        backend_options=options,
        local_model_port=args.local_model_port,
        agent_python=args.agent_python,
        observation_profile=args.observation_profile,
        agent_provider=args.agent_provider,
        agent_effort=effort,
        agent_model=model,
        allow_network=args.allow_network,
        agent_limits=agent_limits,
        task_plugin=args.task_plugin,
        session_seconds=int(args.session_hours * 3600),
        max_model_calls=args.max_model_calls,
        subagents=args.subagents,
        towel_profile=str(args.towel_profile.resolve()) if args.towel_profile else None,
        towel_station=str(args.towel_station.resolve()) if args.towel_station else None,
    )
    root.mkdir(parents=True, mode=0o700)
    path = root / 'operator-input.json'
    path.write_text(json.dumps(config.to_dict(), indent=2) + '\n')
    path.chmod(0o600)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    print(write_configuration(args, parser))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
