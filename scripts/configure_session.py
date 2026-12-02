"""Write a new session configuration under the artifact root; starts nothing.

    python scripts/configure_session.py --cli codex --task fold_towel --task-file tasks/evo-v3/fold_towel_in_half.md
    bash scripts/start_session.sh --config <printed path>
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from services.backends import BACKENDS  # noqa: E402
from services.controller.config import AGENT_EFFORTS, CLIS, PROFILES, PROVIDERS, Configuration  # noqa: E402
from services.storage_root import artifact_root  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, help='Short task id, e.g. stack_cups')
    parser.add_argument('--task-file', type=Path, help='Markdown task description (TASK.md body)')
    parser.add_argument('--task-text', help='Task description text, instead of --task-file')
    parser.add_argument('--robot', choices=BACKENDS, default='evo-v3')
    parser.add_argument('--cli', choices=CLIS, default='codex')
    parser.add_argument('--control-socket', type=Path, help='Absolute Evo agent socket path')
    parser.add_argument('--backend-options', type=Path, help='JSON file of backend settings')
    parser.add_argument('--agent-python', help="Python for the agent's own scripts (a venv without robot SDKs)")
    parser.add_argument('--observation-profile', choices=PROFILES, default='rgbd')
    parser.add_argument('--agent-provider', choices=PROVIDERS, default='claude-login')
    parser.add_argument('--agent-effort', choices=AGENT_EFFORTS, default='xhigh')
    parser.add_argument('--agent-model')
    parser.add_argument('--towel-station', type=Path, help='Operator station JSON for the physical towel campaign')
    parser.add_argument('--towel-profile', type=Path, help='Active native Evo configuration for this station')
    parser.add_argument('--session-hours', type=float, default=4.0)
    parser.add_argument('--max-model-calls', type=int, default=4000)
    parser.add_argument('--subagents', type=int, default=2,
                        help='Subagents for read-only perception and analysis (0 disables subagent guidance)')
    args = parser.parse_args()
    if args.task_file and args.task_text:
        parser.error('use --task-file or --task-text, not both')
    options = json.loads(args.backend_options.read_text()) if args.backend_options else {}
    if args.control_socket:
        if args.robot != 'evo-v3' or not args.control_socket.is_absolute():
            parser.error('--control-socket requires evo-v3 and an absolute path')
        options['control_socket'] = str(args.control_socket)
    if args.towel_station:
        from services.controller.towel_campaign import station_settings
        station_settings(args.towel_station)
        if not args.towel_profile:
            parser.error('Supply the native robot-active.yaml with --towel-profile')
        from services.controller.towel_guard import physical_profile
        physical_profile(args.towel_profile)
        if not args.task_text and not args.task_file:
            args.task_file = Path(__file__).resolve().parents[1]/'tasks/evo-v3/fold_towel_in_half.md'
        args.subagents = 0
    description = args.task_file.read_text() if args.task_file else (args.task_text or '')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    root = artifact_root()/'sessions'/f'{stamp}_{args.task}_{secrets.token_hex(3)}'
    config = Configuration(
        root=root, task=args.task, task_description=description, robot=args.robot,
        agent_cli=args.cli, backend_options=options,
        agent_python=args.agent_python,
        observation_profile=args.observation_profile, agent_provider=args.agent_provider,
        agent_effort=args.agent_effort, agent_model=args.agent_model,
        session_seconds=int(args.session_hours * 3600), max_model_calls=args.max_model_calls,
        subagents=args.subagents, towel_profile=str(args.towel_profile.resolve()) if args.towel_profile else None,
        towel_station=str(args.towel_station.resolve()) if args.towel_station else None)
    root.mkdir(parents=True, mode=0o700)
    path = root/'operator-input.json'
    path.write_text(json.dumps(config.to_dict(), indent=2) + '\n')
    path.chmod(0o600)
    print(path)


if __name__ == '__main__':
    main()
