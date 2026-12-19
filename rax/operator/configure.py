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
from typing import Any

from rax.robots.registry import BACKENDS


def non_empty_path(raw: str) -> Path:
    """Parse a CLI path argument, rejecting empty/whitespace strings that Path('') turns into '.'."""
    if not raw or not raw.strip():
        raise argparse.ArgumentTypeError(
            'path cannot be empty (check for an unset shell variable, e.g. $BACKEND_OPTS)'
        )
    return Path(raw)


def read_json_file_option(
    path: Path,
    flag: str,
    parser: argparse.ArgumentParser | None = None,
) -> Any:
    """Read and parse a JSON file CLI option with actionable errors instead of IsADirectoryError."""
    if not path.exists():
        msg = f'{flag}: file not found: {path}'
    elif path.is_dir():
        msg = f'{flag}: expected a JSON file, got directory {str(path)!r} (check for an unset shell variable)'
    elif not path.is_file():
        msg = f'{flag}: expected a regular file, got {str(path)!r}'
    else:
        return json.loads(path.read_text(encoding='utf-8'))
    if parser is not None:
        parser.error(msg)
    raise ValueError(msg)
from rax.service.config import Configuration
from rax.service.harnesses import (
    AGENT_EFFORTS,
    AGENT_HARNESS_PRESETS,
    CLIS,
    DEFAULT_AGENT_CLI,
    DEFAULT_AGENT_EFFORTS,
    DEFAULT_AGENT_PRESET,
    PROFILES,
    format_harness_presets,
)
from rax.storage_root import artifact_root


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument('--task', required=True, help='Short task id, e.g. stack_cups')
    parser.add_argument('--task-file', type=non_empty_path, help='Markdown task description (TASK.md body)')
    parser.add_argument('--task-text', help='Task description text, instead of --task-file')
    parser.add_argument('--goal', help='Specific mission goal prepended to --task-file / default TASK.md')
    parser.add_argument('--robot', choices=BACKENDS, default='evo-v3')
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
    parser.add_argument('--control-socket', type=non_empty_path, help='Absolute Evo agent socket path')
    parser.add_argument('--backend-options', type=non_empty_path, help='JSON file of backend settings')
    parser.add_argument('--agent-python', help="Python for the agent's own scripts (a venv without robot SDKs)")
    parser.add_argument('--observation-profile', choices=PROFILES, help='Evo v3 defaults to rgbd')
    parser.add_argument(
        '--agent-effort',
        choices=AGENT_EFFORTS,
        default=None,
        help='Reasoning effort override (defaults per CLI)',
    )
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
        model = args.agent_model or preset['model']
    else:
        cli = args.cli or DEFAULT_AGENT_CLI
        effort = args.agent_effort or DEFAULT_AGENT_EFFORTS[cli]
        model = args.agent_model

    if args.task_file is not None:
        if args.task_file.is_dir():
            parser.error(f'--task-file: expected a markdown file, got directory {str(args.task_file)!r}')
        if not args.task_file.is_file():
            parser.error(f'--task-file: file not found: {args.task_file}')

    options: dict[str, Any] = {}
    if args.backend_options is not None:
        loaded_options = read_json_file_option(args.backend_options, '--backend-options', parser)
        if not isinstance(loaded_options, dict):
            parser.error('--backend-options must contain a JSON object')
        options = loaded_options
    agent_limits = {}
    if args.agent_limits:
        limit_path = Path(args.agent_limits)
        agent_limits = json.loads(limit_path.read_text()) if limit_path.is_file() else json.loads(args.agent_limits)
    if args.codex_auto_compact_tokens is not None:
        if not isinstance(agent_limits, dict):
            parser.error('--agent-limits must be a JSON object')
        agent_limits['model_auto_compact_token_limit'] = args.codex_auto_compact_tokens
    if args.control_socket:
        if args.robot != 'evo-v3' or not args.control_socket.is_absolute():
            parser.error('--control-socket requires evo-v3 and an absolute path')
        options['control_socket'] = str(args.control_socket)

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
        agent_effort=effort,
        agent_model=model,
        allow_network=args.allow_network,
        agent_limits=agent_limits,
        task_plugin=args.task_plugin,
        session_seconds=int(args.session_hours * 3600),
        max_model_calls=args.max_model_calls,
        subagents=args.subagents,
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
