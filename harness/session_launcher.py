"""Prepare and run a managed Codex, Antigravity or Claude Code robot session."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from harness.claude_cli import launcher
from services.controller.config import CLIS, CODEX_SERVICE_TIERS, DEFAULT_AGENT_MODELS, Configuration
from services.json_io import write_private_json


def bridge_arguments(sock):
    return ['-I', str(launcher.PROJECT/'harness/claude_cli/mcp_bridge.py'), str(sock)]


def codex_settings(sock):
    # Supply these trusted settings at invocation too. A fresh, non-Git workspace
    # can be untrusted in headless Codex, which skips project configuration.
    server = {'command': json.dumps(sys.executable), 'args': json.dumps(bridge_arguments(sock)),
              'tool_timeout_sec': '3660', 'required': 'true'}
    return {'': {'default_permissions': '"rax"'},
            'permissions.rax.filesystem': {'":minimal"': '"read"', '":workspace_roots"': '"write"'},
            'permissions.rax.network': {'enabled': 'false'}, 'mcp_servers.robot': server}


def write_mcp_configs(workspace, sock):
    for name in ('.codex', '.agents'):
        directory = workspace/name
        if directory.is_symlink():
            raise ValueError(f'Unsafe workspace configuration directory: {name}')
        directory.mkdir(exist_ok=True)
    lines = []
    for section, entries in codex_settings(sock).items():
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
    key = gemini['gemini_key_file']
    if key and Path(key).resolve().is_relative_to(workspace):
        raise ValueError('Store the Gemini credential outside the agent workspace')
    model = args.model or runtime.get('model') or config.agent_model or DEFAULT_AGENT_MODELS[config.agent_cli]
    runtime.update(cli=config.agent_cli, **gemini, model=model,
                   effort=args.effort or runtime.get('effort', config.agent_effort))
    runtime.pop('service_tier', None)
    if config.agent_cli == 'codex' and model in CODEX_SERVICE_TIERS:
        runtime['service_tier'] = CODEX_SERVICE_TIERS[model]
    if reattach:
        launcher.refresh_workspace(config, workspace, gemini=bool(key))
    else:
        workspace.mkdir(mode=0o700)
        manifest = launcher.populate_workspace(config, workspace, gemini=bool(key))
        write_private_json(root/'workspace-manifest.json', manifest)
    write_mcp_configs(workspace, launcher.socket_path(root))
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
    for section, entries in codex_settings(launcher.socket_path(config.root)).items():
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
    env.update(RAX_MCP_SOCKET=str(sock), PYTHONPATH=f'{workspace}:{workspace}/.pylib',
               PYTHONDONTWRITEBYTECODE='1',
               PATH=f'{launcher.agent_python(config)}:{Path(binary).parent}:/usr/local/bin:/usr/bin:/bin')
    return env


def launch(config, runtime, command, seconds):
    binary = shutil.which(command[0])
    if not binary:
        raise FileNotFoundError(f'Install {command[0]} on the host before launch')
    workspace = config.root/launcher.WORKSPACE_NAME
    sock = launcher.socket_path(config.root)
    deployed = {'socket': sock, 'configuration': config.root/'configuration.json'}
    deadline = time.monotonic() + seconds
    env = agent_environment(config, binary, workspace, sock)
    with (config.root/'frontend.log').open('ab') as log:
        server = agent = None
        try:
            server = launcher.start_robot_service(config, deployed, log, started_at=time.time(),
                                                  timeout=min(120, seconds), runtime=runtime)
            agent = subprocess.Popen([binary, *command[1:]], env=env, cwd=workspace)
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
    args = parser.parse_args(argv)
    config = Configuration.load(args.config)
    # Older lifecycle files belong to the original Claude launcher. A CLI override
    # used for preparation also selects the correct implementation on reattachment.
    record = config.root/'agent-lifecycle.json'
    cli = args.cli or (json.loads(record.read_text()).get('cli', 'claude') if record.exists() else config.agent_cli)
    config = replace(config, agent_cli=cli)
    if cli == 'claude':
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
