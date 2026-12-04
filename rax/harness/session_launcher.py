"""Prepare and run a managed Codex, Antigravity or Claude Code robot session."""
from importlib import import_module
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from rax.harness import environment as agent_env
from rax.harness import launcher
from rax.service.config import (
    AGENT_HARNESS_PRESETS, CLIS, CODEX_SERVICE_TIERS, DEFAULT_AGENT_EFFORTS, DEFAULT_AGENT_MODELS, Configuration,
)
from rax.json_io import write_private_json

APPROVED_CAMPAIGN_MODELS = frozenset({
    *(preset['model'] for preset in AGENT_HARNESS_PRESETS.values()),
    'anthropic/claude-opus-5.5',
})


def _towel_campaign_mod():
    return import_module('tasks.fold_towel.campaign')


def _towel_revision_mod():
    return import_module('tasks.fold_towel.revision')


def bridge_arguments(sock):
    return ['-I', str(launcher.PROJECT/'rax/harness/mcp_bridge.py'), str(sock)]


def codex_runtime_dir():
    binary = shutil.which('codex')
    if not binary:
        return None
    directory = Path(binary).resolve().parent
    if any(directory.is_relative_to(root) for root in (Path('/usr'), Path('/bin'), Path('/lib'))):
        return None
    return directory


def codex_settings(sock, campaign=None, *, allow_network=False):
    # Supply these trusted settings at invocation too. A fresh, non-Git workspace
    # can be untrusted in headless Codex, which skips project configuration.
    server = {'command': json.dumps(sys.executable), 'args': json.dumps(bridge_arguments(sock)),
              'tool_timeout_sec': '3660', 'required': 'true',
              'default_tools_approval_mode': '"approve"'}
    filesystem = {'":minimal"': '"read"', '":workspace_roots"': '"write"'}
    runtime_dir = codex_runtime_dir()
    if runtime_dir:
        filesystem[json.dumps(str(runtime_dir))] = '"read"'
    network = {'enabled': 'true'} if allow_network else {'enabled': 'false'}
    settings = {'': {'default_permissions': '"rax"'},
            'permissions.rax.filesystem': filesystem,
            'permissions.rax.network': network, 'mcp_servers.robot': server}
    if campaign:
        station = _towel_campaign_mod().station_settings(campaign)
        # Host attaches registered wrist RGB-D and EVR1 snapshots inside the workspace;
        # never expose host /dev/shm wrist directories to the agent sandbox.
        if station.get('sensors_file'):
            settings['permissions.rax.filesystem'][json.dumps(str(Path(station['sensors_file']).parent))] = '"read"'
        settings['permissions.rax.filesystem'][json.dumps(str(Path(sock).parent))] = '"write"'
        settings['permissions.rax.network'] = (
            {'enabled': 'true', 'allow_unix_sockets': json.dumps([str(sock)])}
            if allow_network else
            {'enabled': 'true', 'allow_unix_sockets': json.dumps([str(sock)]), 'domains': '{}'}
        )
        settings['features'] = {'view_image': 'false', 'image_generation': 'false', 'multi_agent': 'false',
                                'multi_agent_v2': 'false'}
    return settings


def write_mcp_configs(workspace, sock, campaign=None, *, allow_network=False):
    for name in ('.codex', '.agents'):
        directory = workspace/name
        if directory.is_symlink():
            raise ValueError(f'Unsafe workspace configuration directory: {name}')
        directory.mkdir(exist_ok=True)
    lines = []
    for section, entries in codex_settings(sock, campaign, allow_network=allow_network).items():
        if section:
            lines.extend(['', f'[{section}]'])
        lines.extend(f'{key} = {value}' for key, value in entries.items())
    path = workspace/'.codex/config.toml'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        stream.write('\n'.join(lines) + '\n')
    os.replace(stream.name, path)
    write_private_json(workspace/'.agents/mcp_config.json', {'mcpServers': {'robot': {
        'command': sys.executable, 'args': bridge_arguments(sock), 'timeoutSeconds': 3660}}})


def prepare(config, args, *, reattach=False):
    root = config.root
    workspace = root/launcher.WORKSPACE_NAME
    private = root/'session-runtime.json'
    runtime = {}
    if reattach:
        for path in (private, root/'configuration.json', root/'workspace-manifest.json', workspace/'TASK.md'):
            if not path.is_file():
                raise FileNotFoundError(f'Cannot reattach: {path} is missing')
        runtime = json.loads(private.read_text())
        if runtime['cli'] != config.agent_cli:
            raise ValueError('Session CLI does not match the prepared workspace')
    elif workspace.exists() or (root/'state.json').exists():
        raise FileExistsError('Use a fresh session root')

    gemini = launcher.gemini_options(args, runtime)
    if config.towel_station:
        gemini['gemini_key_file'] = None
    key = gemini['gemini_key_file']
    if key and Path(key).resolve().is_relative_to(workspace):
        raise ValueError('Store the Gemini credential outside the agent workspace')
    model = args.model or runtime.get('model') or config.agent_model or DEFAULT_AGENT_MODELS[config.agent_cli]
    if config.towel_station:
        station = _towel_campaign_mod().station_settings(config.towel_station)
        allowed = config.agent_limits.get('allowed_models') or station.get('allowed_models') or APPROVED_CAMPAIGN_MODELS
        if model not in allowed:
            raise ValueError(f'Towel campaign requires an allowed model ({sorted(allowed)}), got {model!r}')
    effort = args.effort or runtime.get('effort') or config.agent_effort or DEFAULT_AGENT_EFFORTS[config.agent_cli]
    runtime.update(cli=config.agent_cli, **gemini, model=model, effort=effort)
    runtime.pop('service_tier', None)
    if config.agent_cli == 'codex' and model in CODEX_SERVICE_TIERS:
        runtime['service_tier'] = CODEX_SERVICE_TIERS[model]
    if reattach:
        launcher.refresh_workspace(config, workspace, gemini=bool(key))
    else:
        workspace.mkdir(mode=0o700)
        manifest = launcher.populate_workspace(config, workspace, gemini=bool(key))
        write_private_json(root/'workspace-manifest.json', manifest)
    write_mcp_configs(workspace, launcher.socket_path(root), config.towel_station,
                      allow_network=config.allow_network)
    write_private_json(private, runtime)
    write_private_json(root/'configuration.json', config.to_dict())
    return runtime


def cli_command(config, runtime, prompt, *, interactive, resume):
    cli = config.agent_cli
    model, effort = runtime['model'], runtime['effort']
    if cli == 'agy':
        return [cli, '--sandbox', '--mode', 'accept-edits', '--log-file', str(config.root/'agy.log'),
                '--settings', '{"allowNonWorkspaceAccess":false,"toolPermission":"proceed-in-sandbox"}',
                *(['--model', model] if model else []), *(['--effort', effort] if effort else []),
                '-i' if interactive else '-p', prompt]
    command = [cli]
    if not interactive:
        command.append('exec')
    if resume:
        command.extend(['resume', '--last'])
    if not interactive:
        command.append('--skip-git-repo-check')
    if model:
        command.extend(['-m' if interactive else '--model', model])
    if effort:
        command.extend(['-c', f'model_reasoning_effort={json.dumps(effort)}'])
    service_tier = runtime.get('service_tier')
    if service_tier:
        command.extend(['-c', f'service_tier={json.dumps(service_tier)}'])
    for section, entries in codex_settings(launcher.socket_path(config.root), config.towel_station,
                                           allow_network=config.allow_network).items():
        if section:
            table = ', '.join(f'{key} = {value}' for key, value in entries.items())
            command.extend(['-c', f'{section}={{{table}}}'])
        else:
            for key, value in entries.items():
                command.extend(['-c', f'{key}={value}'])
    return [*command, '--', prompt]


def agent_environment(config, binary, workspace, sock):
    keep = ['HOME', 'TERM', 'LANG', 'LC_ALL', 'COLORTERM']
    if config.agent_cli == 'codex':
        keep.append('CODEX_HOME')
    else:
        keep.extend(['AGY_ADC_AUTH', 'GOOGLE_CLOUD_PROJECT', 'GEMINI_API_KEY', 'GOOGLE_GEMINI_BASE_URL'])
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(RAX_MCP_SOCKET=str(sock), PYTHONDONTWRITEBYTECODE='1',
               **agent_env.shell_environment(workspace, launcher.agent_python(config), [Path(binary).parent]))
    if config.towel_station:
        env['RAX_TOWEL_CAMPAIGN'] = '1'
    return env


def launch(config, runtime, command, seconds):
    binary = shutil.which(command[0])
    if not binary:
        raise FileNotFoundError(f'Install {command[0]} on the host before launch')
    workspace = config.root/launcher.WORKSPACE_NAME
    sock = launcher.socket_path(config.root)
    deployed = {'socket': sock, 'configuration': config.root/'configuration.json'}
    deadline = time.monotonic() + seconds
    if runtime.get('frozen_revision') or runtime.get('policy_bundle'):
        # The operator-approved program runs from its own environment.
        # Keep session-written executables and model credentials out of its search paths.
        env = dict(RAX_MCP_SOCKET=str(sock), PYTHONDONTWRITEBYTECODE='1',
                   PATH=f'{Path(binary).parent}:/usr/local/bin:/usr/bin:/bin')
        if runtime.get('frozen_revision'):
            env['RAX_TOWEL_CAMPAIGN'] = '1'
        if runtime.get('policy_bundle'):
            env['PYTHONPATH'] = str(launcher.PROJECT)
    else:
        env = agent_environment(config, binary, workspace, sock)
    with (config.root/'frontend.log').open('ab') as log:
        server = agent = None
        try:
            server = launcher.start_robot_service(config, deployed, log, started_at=time.time(),
                                                  timeout=min(120, seconds), runtime=runtime)
            agent = subprocess.Popen([binary, *command[1:]], env=env, cwd=workspace)
            if config.towel_station:
                tc = _towel_campaign_mod()
                ledger = tc.ledger_path(tc.station_settings(config.towel_station))
                start = time.time()
                while agent.poll() is None:
                    remaining = deadline - time.monotonic() + tc.launcher_pause(ledger, start, time.time())
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, seconds)
                    try:
                        agent.wait(timeout=min(2, remaining))
                    except subprocess.TimeoutExpired:
                        pass
                return agent.returncode
            return agent.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            try:
                launcher.stop(agent)
            finally:
                launcher.stop(server, grace=30)


def main(argv=None):
    parser = launcher.argument_parser()
    parser.description = __doc__
    parser.add_argument('--cli', choices=CLIS, help='Override the configured CLI')
    parser.add_argument('--fold-trial', choices=('practice','rehearsal','evaluation'),
                        help='Run the frozen Python controller directly on a physical placement')
    parser.add_argument('--fold-inputs', type=Path, help='Operator JSON paths: bundle, left, right, sensors')
    parser.add_argument('--cycles', type=int, help='Number of autonomous practice cycles')
    parser.add_argument('--sol-review', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--reset-mode', choices=('auto', 'operator'), help='How to stage the fold trial')
    parser.add_argument('--run-policy', type=Path,
                        help='Run a compiled PolicyBundle (policy.json or directory) directly over RAX MCP')
    parser.add_argument('--policy-execute', action='store_true',
                        help='Allow --run-policy to dispatch live robot motions')
    parser.add_argument('--policy-episodes', type=int, default=1,
                        help='Number of sequential episodes for --run-policy (default 1)')
    args = parser.parse_args(argv)
    config = Configuration.load(args.config)
    # Older lifecycle files belong to the original Claude launcher. A CLI override
    # used for preparation also selects the correct implementation on reattachment.
    record = config.root/'agent-lifecycle.json'
    cli = args.cli or (json.loads(record.read_text()).get('cli', 'claude') if record.exists() else config.agent_cli)
    if args.cli and args.cli != config.agent_cli and not args.effort and not record.exists():
        config = replace(config, agent_cli=cli, agent_effort=DEFAULT_AGENT_EFFORTS[cli])
    else:
        config = replace(config, agent_cli=cli)
    if args.run_policy and args.fold_trial:
        parser.error('--run-policy and --fold-trial cannot be combined')
    if (args.policy_execute or args.policy_episodes != 1) and not args.run_policy:
        parser.error('--policy-execute and --policy-episodes require --run-policy')
    if args.policy_episodes < 1:
        parser.error('--policy-episodes must be >= 1')
    if bool(args.fold_trial) != bool(args.fold_inputs) or (args.fold_trial and not config.towel_station):
        parser.error('--fold-trial and --fold-inputs require a towel station and must be supplied together')
    if args.reset_mode and not args.fold_trial:
        parser.error('--reset-mode requires --fold-trial')
    if args.fold_trial == 'evaluation' and args.reset_mode == 'auto':
        parser.error('Evaluation placements must be staged by the operator')
    if args.cycles is None:
        args.cycles = 2 if args.fold_trial == 'practice' and args.reset_mode != 'operator' else 1
    if args.cycles < 1 or args.cycles != 1 and (args.fold_trial != 'practice' or args.reset_mode == 'operator'):
        parser.error('--cycles requires autonomous practice')
    if args.sol_review and args.fold_trial != 'practice':
        parser.error('--sol-review requires practice')
    if cli == 'claude' and not args.fold_trial and not args.run_policy:
        return launcher.main(config=config, args=args)
    if args.key_file:
        parser.error('--key-file selects a Claude model credential; use --gemini-key-file for gemini_generate')
    with launcher.launch_attempt(config, args) as (record, lifecycle, seconds, prepared):
        runtime = prepare(config, args, reattach=prepared or args.resume)
        if args.prepare_only:
            lifecycle['status'] = 'prepared-only'
            print(config.root/launcher.WORKSPACE_NAME)
            return
        workspace = config.root/launcher.WORKSPACE_NAME
        prompt = args.exec_prompt
        if args.resume:
            prompt = launcher.RESUME_PROMPT + ('\n' + prompt if prompt else '')
        elif prompt is None:
            prompt = (workspace/'START_PROMPT.md').read_text().strip()
        interactive = not args.non_interactive and args.exec_prompt is None
        if args.fold_trial:
            freeze = _towel_revision_mod().freeze
            tc = _towel_campaign_mod()
            inputs = json.loads(args.fold_inputs.read_text())
            paths = {k: Path(inputs[k]).resolve(strict=True) for k in ('bundle','left','right','sensors')}
            ledger = tc.ledger_path(tc.station_settings(config.towel_station))
            environment = Path(inputs['environment']).resolve(strict=True) if 'environment' in inputs else None
            revision_id, snapshot = freeze(paths['bundle'], ledger.parent/'bundles', environment)
            runtime.update(frozen_revision=revision_id, frozen_kind=args.fold_trial)
            python = agent_env.sync(snapshot, config.root/'frozen-envs'/revision_id)
            command = [str(python), '-E', '-s', str(snapshot/'scripts/evo_pixel_fold.py'), 'run',
                       str(snapshot/'policy.json'), str(workspace), str(paths['left']), str(paths['right']),
                       str(config.root/'trials'/f'fold-{time.time_ns()}'),
                       '--sensors', str(paths['sensors']), '--execute', '--trial-kind', args.fold_trial,
                       '--revision', revision_id, '--cycles', str(args.cycles)]
            if args.reset_mode:
                command.extend(['--reset-mode', args.reset_mode])
        elif args.run_policy:
            bundle_path = args.run_policy.resolve(strict=True)
            runtime.update(policy_bundle=str(bundle_path))
            out_dir = config.root/'policy-runs'/f'run-{time.time_ns()}'
            command = [sys.executable, '-m', 'rax.service.policy_runner',
                       '--bundle', str(bundle_path), '--workspace', str(workspace),
                       '--output', str(out_dir), '--episodes', str(args.policy_episodes)]
            if args.policy_execute:
                command.append('--execute')
        else:
            command = cli_command(config, runtime, prompt, interactive=interactive, resume=args.resume)
        lifecycle['status'] = 'running'
        write_private_json(record, lifecycle)
        remaining = seconds - (time.time() - lifecycle['started_at'])
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command[0], seconds)
        code = launch(config, runtime, command, remaining)
        lifecycle.update(status='exited', returncode=code)
        raise SystemExit(code)


if __name__ == '__main__':
    main()
