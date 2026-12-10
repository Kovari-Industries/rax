"""Prepare and run a managed local or cloud agent session."""
from contextlib import nullcontext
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
import uuid

from rax.harness import environment as agent_env
from rax.harness import launcher, opencode, policy_sandbox
from rax.service.config import (
    AGENT_HARNESS_PRESETS, CLAUDE_API_PROVIDERS, CLIS, CODEX_SERVICE_TIERS, DEFAULT_AGENT_EFFORTS, DEFAULT_AGENT_MODELS,
    DEFAULT_CODEX_AUTO_COMPACT_TOKENS, Configuration, saved_cli,
)
from rax.json_io import write_private_json
from rax.storage_root import vision_models_dir

APPROVED_CAMPAIGN_MODELS = frozenset({
    *(preset['model'] for preset in AGENT_HARNESS_PRESETS.values()),
    *(p['default_model'] for p in CLAUDE_API_PROVIDERS.values() if 'default_model' in p),
})


def _towel_campaign_mod():
    return import_module('tasks.fold_towel.campaign')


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


def python_runtime_dir(workspace=None):
    """Use the install location recorded before the session workspace was writable."""
    base = Path(sys.executable).resolve().parents[1]
    if workspace is not None:
        manifest = Path(workspace).parent / 'workspace-manifest.json'
        if manifest.is_file():
            recorded = json.loads(manifest.read_text()).get('python_base')
            if recorded:
                base = Path(recorded)
    if not base.is_absolute() or base == Path('/') or not base.is_dir():
        return None
    if any(base.is_relative_to(root) for root in (Path('/usr'), Path('/bin'), Path('/lib'))):
        return None
    return base


GPU_LIBRARY_DIRS = (
    Path('/opt/nvidia'),
    Path('/usr/lib/aarch64-linux-gnu/nvidia'),
    Path('/usr/lib/aarch64-linux-gnu/tegra'),
    Path('/usr/local/cuda'),
)
GPU_DEVICE_PATTERNS = (
    # Jetson GPU and accelerator nodes
    '/dev/nvmap',
    '/dev/nvhost-gpu',
    '/dev/nvhost-ctrl-gpu',
    '/dev/nvhost-as-gpu',
    '/dev/nvhost-tsg-gpu',
    '/dev/nvhost-nvsched-gpu',
    '/dev/nvhost-nvsched_ctrl_fifo-gpu',
    '/dev/nvhost-power-gpu',
    '/dev/nvhost-gsp_vm_sched-gpu',
    '/dev/nvhost-ctrl-nvdla0',
    '/dev/nvhost-ctrl-nvdla1',
    '/dev/nvhost-ctrl-pva0',
    # Desktop / discrete NVIDIA GPU nodes
    '/dev/nvidiactl',
    '/dev/nvidia-uvm',
    '/dev/nvidia-uvm-tools',
    '/dev/nvidia-modeset',
    *(f'/dev/nvidia{i}' for i in range(8)),
)


def gpu_sandbox_paths():
    """Host GPU runtime directories, device nodes, and staged vision models readable by the sandbox."""
    paths = []
    seen = set()

    def add(path):
        resolved = path.resolve() if path.is_dir() else path
        key = str(resolved)
        if key not in seen and resolved.exists():
            seen.add(key)
            paths.append(resolved)

    for directory in GPU_LIBRARY_DIRS:
        if directory.exists():
            add(directory)
    for device in GPU_DEVICE_PATTERNS:
        dev_path = Path(device)
        if dev_path.exists():
            add(dev_path)
    models = vision_models_dir()
    if models.is_dir():
        add(models)
    return tuple(paths)


MCP_TOOL_TIMEOUT_SECONDS = 3660

SHELL_ENV_ALLOWLIST = (
    'PATH', 'HOME', 'USER', 'SHELL', 'TMPDIR', 'LANG', 'LC_ALL', 'TERM', 'COLORTERM',
    'RAX_MCP_SOCKET', 'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'RAX_TOWEL_CAMPAIGN',
    *agent_env.GPU_ENV_VARS, 'RAX_VISION_MODELS_DIR',
)


def codex_settings(sock, campaign=None, *, allow_network=False, workspace=None,
                   auto_compact_tokens=DEFAULT_CODEX_AUTO_COMPACT_TOKENS):
    # Supply these trusted settings at invocation too. A fresh, non-Git workspace
    # can be untrusted in headless Codex, which skips project configuration.
    server = {'command': json.dumps(sys.executable), 'args': json.dumps(bridge_arguments(sock)),
              'tool_timeout_sec': str(MCP_TOOL_TIMEOUT_SECONDS), 'required': 'true',
              'default_tools_approval_mode': '"approve"'}
    filesystem = {
        '":minimal"': '"read"',
        '":workspace_roots"': '"write"',
        # The parent directory also contains sockets for other RAX sessions.
        json.dumps(str(sock)): '"read"',
    }
    runtime_dir = codex_runtime_dir()
    if runtime_dir:
        filesystem[json.dumps(str(runtime_dir))] = '"read"'
    py_dir = python_runtime_dir(workspace)
    if py_dir:
        filesystem[json.dumps(str(py_dir))] = '"read"'
    for path in gpu_sandbox_paths():
        filesystem[json.dumps(str(path))] = '"read"'
    # Always permit the session's private RAX_MCP_SOCKET so workspace Python
    # (`api.runtime.Context`, `python -m api.perception`) works without escalation,
    # while keeping outbound web access/search disabled unless allow_network=True.
    # Host-side `sol_inspect` and `gemini_generate` run in rax.service.frontend outside
    # this sandbox and keep their own API connectivity.
    unix_sockets = '{' + f'{json.dumps(str(sock))} = "allow"' + '}'
    network = (
        {'enabled': 'true', 'unix_sockets': unix_sockets}
        if allow_network else
        {'enabled': 'true', 'unix_sockets': unix_sockets, 'domains': '{}'}
    )
    top = {'default_permissions': '"rax"'}
    if auto_compact_tokens:
        top['model_auto_compact_token_limit'] = str(auto_compact_tokens)
    if not allow_network:
        top['web_search'] = '"disabled"'
    settings = {
        '': top,
        'shell_environment_policy': {
            'inherit': '"all"',
            'include_only': json.dumps(list(SHELL_ENV_ALLOWLIST)),
        },
        'permissions.rax.filesystem': filesystem,
        'permissions.rax.network': network,
        'mcp_servers.robot': server,
    }
    if campaign:
        station = _towel_campaign_mod().station_settings(campaign)
        # Host attaches registered wrist RGB-D and EVR1 snapshots inside the workspace;
        # never expose host /dev/shm wrist directories to the agent sandbox.
        if station.get('sensors_file'):
            settings['permissions.rax.filesystem'][json.dumps(str(Path(station['sensors_file']).parent))] = '"read"'
        settings['features'] = {'view_image': 'false', 'image_generation': 'false', 'multi_agent': 'false',
                                'multi_agent_v2': 'false'}
    return settings


def write_mcp_configs(workspace, sock, campaign=None, *, allow_network=False,
                      auto_compact_tokens=DEFAULT_CODEX_AUTO_COMPACT_TOKENS):
    for name in ('.codex', '.agents'):
        directory = workspace/name
        if directory.is_symlink():
            raise ValueError(f'Unsafe workspace configuration directory: {name}')
        directory.mkdir(exist_ok=True)
    lines = []
    settings = codex_settings(sock, campaign, allow_network=allow_network, workspace=workspace,
                              auto_compact_tokens=auto_compact_tokens)
    for section, entries in settings.items():
        if section:
            lines.extend(['', f'[{section}]'])
        lines.extend(f'{key} = {value}' for key, value in entries.items())
    path = workspace/'.codex/config.toml'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        stream.write('\n'.join(lines) + '\n')
    os.replace(stream.name, path)
    write_private_json(workspace/'.agents/mcp_config.json', {'mcpServers': {'robot': {
        'command': sys.executable, 'args': bridge_arguments(sock), 'timeoutSeconds': MCP_TOOL_TIMEOUT_SECONDS}}})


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
        runtime['cli'] = saved_cli(runtime['cli'])
        if runtime['cli'] != config.agent_cli:
            raise ValueError('Session CLI does not match the prepared workspace')
    elif workspace.exists() or (root/'state.json').exists():
        raise FileExistsError('Use a fresh session root')

    # Older saved runtimes cannot distinguish explicit API keys from auto-discovered keys.
    # A Neon session uses the host subscription unless the operator opts into the extra API tool.
    subscription = config.agent_cli == 'agy'
    explicit_api = bool(args.gemini_key_file or runtime.get('gemini_api_opt_in'))
    gemini = launcher.gemini_options(args, runtime, discover_default=not subscription)
    if subscription and not explicit_api:
        gemini['gemini_key_file'] = None
    if config.towel_station or config.agent_cli == 'opencode':
        gemini['gemini_key_file'] = None
    if subscription:
        runtime['gemini_api_opt_in'] = bool(gemini['gemini_key_file'])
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
    if config.agent_cli == 'opencode':
        if effort != 'none':
            raise ValueError('OpenCode local models use effort none')
        if not runtime.get('opencode_session') or args.revision:
            runtime['opencode_session'] = 'ses_' + uuid.uuid4().hex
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
    if config.agent_cli in ('codex', 'agy'):
        write_mcp_configs(workspace, launcher.socket_path(root), config.towel_station,
                          allow_network=config.allow_network, auto_compact_tokens=config.model_auto_compact_token_limit)
    write_private_json(private, runtime)
    write_private_json(root/'configuration.json', config.to_dict())
    return runtime


def cli_command(config, runtime, prompt, *, interactive, resume):
    cli = config.agent_cli
    model, effort = runtime['model'], runtime['effort']
    if cli == 'opencode':
        runtime['opencode_web'] = interactive
        return [cli, prompt]
    if cli == 'agy':
        return [cli, '--sandbox', '--mode', 'accept-edits', '--log-file', str(config.root/'agy.log'),
                '--settings', json.dumps({'allowNonWorkspaceAccess': False, 'toolPermission': 'proceed-in-sandbox',
                                          'modelProvider': '', 'useG1Credits': False}),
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
    workspace = config.root/launcher.WORKSPACE_NAME
    settings = codex_settings(launcher.socket_path(config.root), config.towel_station,
                              allow_network=config.allow_network, workspace=workspace,
                              auto_compact_tokens=config.model_auto_compact_token_limit)
    for section, entries in settings.items():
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
    # Leave the host login in HOME. Never forward API keys or ADC overrides to the agent.
    env = {key: os.environ[key] for key in keep if key in os.environ}
    env.update(RAX_MCP_SOCKET=str(sock), PYTHONDONTWRITEBYTECODE='1',
               **agent_env.gpu_environment(),
               **agent_env.shell_environment(workspace, launcher.agent_python(config), [Path(binary).parent]))
    if config.towel_station:
        env['RAX_TOWEL_CAMPAIGN'] = '1'
    return env


def launch(config, runtime, command, seconds):
    workspace = config.root/launcher.WORKSPACE_NAME
    sock = launcher.socket_path(config.root)
    deployed = {'socket': sock, 'configuration': config.root/'configuration.json',
                'read_only': runtime.get('revision', False)}
    deadline = time.monotonic() + seconds
    local = config.agent_cli == 'opencode' and not runtime.get('policy_bundle')
    context = opencode.worker(config, runtime, command[-1]) if local else nullcontext((command, None))
    with (config.root/'frontend.log').open('ab') as log, context as (command, stdin):
        binary = shutil.which(command[0])
        if not binary:
            raise FileNotFoundError(f'Install {command[0]} on the host before launch')
        if runtime.get('policy_bundle') or local:
            env = {'PATH': '/usr/bin:/bin'}
        elif runtime.get('frozen_revision'):
            env = dict(RAX_MCP_SOCKET=str(sock), PYTHONDONTWRITEBYTECODE='1',
                       PATH=f'{Path(binary).parent}:/usr/local/bin:/usr/bin:/bin')
            env['RAX_TOWEL_CAMPAIGN'] = '1'
        else:
            env = agent_environment(config, binary, workspace, sock)
        server = agent = None
        try:
            server = launcher.start_robot_service(config, deployed, log, started_at=time.time(),
                                                  timeout=min(120, seconds), runtime=runtime)
            options = {'stdin': stdin if stdin is not None else subprocess.DEVNULL} if local or runtime.get('policy_bundle') else {}
            agent = subprocess.Popen([binary, *command[1:]], env=env, cwd=workspace, **options)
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
            else:
                agent.wait(timeout=max(0, deadline - time.monotonic()))
            if 'park_targets' in runtime and (runtime['policy_output']/'result.json').is_file():
                # Keep the same session owner, campaign monitor and motion admission checks.
                from sdk.evo import Evo
                from sdk.runtime import Context
                with Context(str(sock)) as context:
                    receipt = Evo(context).safe_park(runtime['park_targets'], release_grippers=True)
                write_private_json(runtime['park_receipt'], receipt)
            return agent.returncode
        finally:
            try:
                launcher.stop(agent)
            finally:
                launcher.stop(server, grace=30)


def build_parser():
    parser = launcher.argument_parser()
    parser.description = __doc__
    parser.add_argument('--cli', choices=CLIS, help='Override the configured CLI')
    parser.add_argument('--run-policy', type=Path,
                        help='Run a compiled PolicyBundle (policy.json or directory) directly over RAX MCP')
    parser.add_argument('--policy-execute', action='store_true',
                        help='Allow --run-policy to dispatch live robot motions')
    parser.add_argument('--policy-episodes', type=int, default=1,
                        help='Number of sequential episodes for --run-policy (default 1)')
    parser.add_argument('--park-after-policy', type=Path, help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.park_after_policy and not args.policy_execute:
        parser.error('--park-after-policy requires --policy-execute')
    config = Configuration.load(args.config)
    # Older lifecycle files belong to the original Claude launcher. A CLI override
    # used for preparation also selects the correct implementation on reattachment.
    record = config.root/'agent-lifecycle.json'
    cli = args.cli or (json.loads(record.read_text()).get('cli', 'claude') if record.exists() else config.agent_cli)
    cli = saved_cli(cli)
    if cli != config.agent_cli:
        config = replace(config, agent_cli=cli, agent_effort=args.effort or DEFAULT_AGENT_EFFORTS[cli],
                         agent_model=None)
    if (args.policy_execute or args.policy_episodes != 1) and not args.run_policy:
        parser.error('--policy-execute and --policy-episodes require --run-policy')
    if args.policy_episodes < 1:
        parser.error('--policy-episodes must be >= 1')
    if cli == 'claude' and not args.run_policy:
        return launcher.main(config=config, args=args)
    if args.key_file:
        parser.error('--key-file selects a Claude model credential; use --gemini-key-file for gemini_generate')
    with launcher.launch_attempt(config, args) as (record, lifecycle, seconds, prepared):
        if cli == 'claude' and (config.root/'model-relay.json').is_file():
            runtime = {}
        else:
            runtime = prepare(config, args, reattach=prepared or args.resume)
        runtime['revision'] = args.revision
        if args.prepare_only:
            lifecycle['status'] = 'prepared-only'
            print(config.root/launcher.WORKSPACE_NAME)
            return
        workspace = config.root/launcher.WORKSPACE_NAME
        prompt = args.exec_prompt
        resume_chat = args.resume and not args.revision
        if resume_chat:
            prompt = launcher.RESUME_PROMPT + ('\n' + prompt if prompt else '')
        elif prompt is None:
            prompt = (workspace/'START_PROMPT.md').read_text().strip()
        interactive = not args.non_interactive and args.exec_prompt is None
        if args.run_policy:
            bundle_path = args.run_policy.resolve(strict=True)
            runtime.update(policy_bundle=str(bundle_path), policy_execute=args.policy_execute)
            out_dir = config.root/'policy-runs'/f'run-{time.time_ns()}'
            if args.park_after_policy:
                from rax.robots.evo_v4.safe_park import normalize_rest_targets
                runtime['park_targets'] = normalize_rest_targets(json.loads(args.park_after_policy.read_text()))
                runtime['policy_output'] = out_dir
                runtime['park_receipt'] = out_dir.with_suffix('.park.json')
            command = policy_sandbox.command(config.root, launcher.socket_path(config.root), bundle_path,
                                             out_dir, args.policy_episodes, args.policy_execute)
        else:
            command = cli_command(config, runtime, prompt, interactive=interactive, resume=resume_chat)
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
