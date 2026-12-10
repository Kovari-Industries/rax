"""Run native Claude Code with RAX workspace permissions and the session robot MCP server.

The default provider uses Claude Code's signed-in host profile. Explicit API providers use
a private CLI home and a host Messages relay that keeps their key out of the agent process.
"""
import argparse
from rax.operator.shipping import start_shipper
from rax.harness import environment as agent_env
from contextlib import contextmanager
from dataclasses import replace
import fcntl
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import uuid

from rax.harness.messages_relay import ANY_MODEL, Credential, MessagesRelay
from rax.service.config import CLAUDE_API_PROVIDERS, DEFAULT_AGENT_MODELS, Configuration, saved_cli
from rax.json_io import write_private_json
from rax.storage_root import PROJECT

HOME_NAME = 'claude-home'
WORKSPACE_NAME = 'agent-workspace'
MCP_SERVER = 'robot'
# Tools the robot agent never needs: scheduling, orchestration and worktrees. WebSearch is a
# server tool the Messages relay refuses; WebFetch runs locally and is allowed.
DENIED_TOOLS = ('WebSearch', 'Workflow', 'CronCreate', 'CronDelete', 'CronList', 'ScheduleWakeup',
                'RemoteTrigger', 'SendMessage', 'ListAgents', 'EnterWorktree', 'ExitWorktree', 'PushNotification')
SUBAGENT_TOOLS = ('Agent', 'Task')  # 'Task' is the tool's former name.
# Session files only the launcher and the robot service read.
PRIVATE_FILES = ('configuration.json', 'model-relay.json', 'state.json', 'mcp.jsonl', 'frontend.log',
                 'model-usage.jsonl', 'model-calls.json', 'agent-lifecycle.json', 'workspace-manifest.json', 'session-runtime.json')
# Credentials and the harness itself: the agent's tools never read them.
PRIVATE_HOME_PATHS = ('.config/rax', '.claude', '.claude.json', '.codex', '.ssh', '.gemini', '.aws',
                      '.google', '.config/gcloud', '.netrc', '.git-credentials')
# Paths on this host that grant direct robot access are site-specific, so the operator lists them:
# robot-controller checkouts, vendor SDK environments and other robot servers, whose code could reach
# the controller past the backend. Colon-separated absolute paths.
SITE_PROTECTED_ENVIRONMENT = 'RAX_PROTECTED_PATHS'
# On Linux the Bash sandbox can only allow all Unix sockets or none (seccomp cannot filter
# by path), and the agent's scripts need the robot service socket. These host sockets
# would bypass the robot service (docker controls robot containers) or leak the
# desktop session, so they are hidden from the sandbox.
UID = os.getuid()
HIDDEN_SOCKETS = (Path('/run/docker.sock'), Path('/var/run/docker.sock'), Path('/run/containerd'),
                  Path('/run/dbus'), Path(f'/run/user/{UID}'), Path('/tmp/.X11-unix'))
# OpenRouter key for gemini_generate, read only by the host robot service (never the agent).
DEFAULT_GEMINI_KEY = Path.home()/'.config/rax/openrouter.key'
RESUME_PROMPT = ("This session was interrupted and has now been resumed in the same workspace. The harness "
                 "may have been updated meanwhile: reread AGENTS.md and the skills it points to for your current "
                 "step (tools, subagents and procedures can have changed), then reread memory/PROGRESS.md, call "
                 "status, and continue from the live state. Do not repeat finished work.")


def claude_binary(path=None):
    binary = Path(path or shutil.which('claude') or '').resolve()
    if not binary.is_file():
        raise RuntimeError('Claude Code binary is required (install claude on the host)')
    return binary


def claude_config(config):
    if config.agent_cli == 'claude':
        return config
    return replace(config, agent_cli='claude', agent_effort=None if config.agent_effort == 'none' else config.agent_effort,
                   agent_model=None if config.agent_cli == 'opencode' else config.agent_model)


def socket_path(root):
    """Short, per-session Unix socket path (Linux limits socket paths to 107 bytes)."""
    directory = Path(f'/tmp/rax-{os.getuid()}')
    return directory/(hashlib.sha256(str(root).encode()).hexdigest()[:16] + '.sock')


def agent_python(config):
    """Interpreter directory put first on the agent's PATH: the session's agent_python, else
    RAX_AGENT_PYTHON (the operator scripts set it to the SDK-free agent environment), else this
    process's own interpreter (the robot service's, which has the robot SDK: avoid)."""
    return Path(config.agent_python or os.environ.get('RAX_AGENT_PYTHON') or sys.executable).parent


def site_protected_paths():
    """The operator's site paths that grant direct robot access (RAX_PROTECTED_PATHS)."""
    paths = [Path(part).expanduser() for part in os.environ.get(SITE_PROTECTED_ENVIRONMENT, '').split(':') if part]
    relative = [str(path) for path in paths if not path.is_absolute()]
    if relative:
        raise ValueError(f'{SITE_PROTECTED_ENVIRONMENT} takes absolute paths; got {relative}')
    return paths


def protected_paths(config):
    if config.root.resolve().is_relative_to(PROJECT.resolve()):
        raise ValueError('RAX sessions must be outside the RAX checkout')
    private = [Path.home()/'.local/evo', Path('/run/evo')]
    evo_paths = []
    if getattr(config, 'robot', None) == 'evo-v4':
        from rax.robots.evo_v4.options import DEFAULTS
        evo_socket = Path(config.backend_options.get('control_socket', DEFAULTS['control_socket']))
        runtime = evo_socket.parent.parent if evo_socket.parent.name == 'agent' else evo_socket.parent
        private.append(runtime)
        evo_paths = [evo_socket, *private, config.root/'operator', Path.home()/'evo_ws']
    if any(config.root.resolve().is_relative_to(path.resolve()) for path in private):
        raise ValueError('RAX sessions must be outside the private Evo runtime directory')
    # Explicit credential files can be outside the usual credential directories.
    relay_file = config.root/'model-relay.json'
    relay = json.loads(relay_file.read_text()) if relay_file.is_file() else {}
    runtime_file = config.root/'session-runtime.json'
    if runtime_file.is_file():
        relay.update(json.loads(runtime_file.read_text()))
    credentials = [Path(relay[key]).expanduser().resolve() for key in ('key_file', 'gemini_key_file')
                   if relay.get(key)]
    paths = [PROJECT, native_profile(), config.root/HOME_NAME, *(Path.home()/p for p in PRIVATE_HOME_PATHS),
             *site_protected_paths(), *credentials, *evo_paths, *(config.root/name for name in PRIVATE_FILES)]
    return list(dict.fromkeys(paths))


def denied_hosts(config):
    """Keep the Evo agent from reaching local services through the sandbox proxy."""
    if config.robot != 'evo-v4':
        return []
    hostname = socket.gethostname()
    hosts = {'localhost', '127.0.0.1', '::1', hostname}
    try:
        hosts.update(item[4][0] for item in socket.getaddrinfo(hostname, None))
    except OSError:
        pass
    return sorted(hosts)


def warn_unsafe_defaults(config):
    """Say so when the agent could reach robot software: no site paths listed, or no agent environment."""
    if not site_protected_paths():
        print(f'warning: {SITE_PROTECTED_ENVIRONMENT} is empty, so the agent\'s sandbox can read every robot '
              'controller checkout, vendor SDK environment and robot server on this host. List each of them '
              f'(colon-separated absolute paths) before running a session on the robot.', file=sys.stderr)


def settings(config, workspace, socket):
    """Claude Code settings: dontAsk permissions confined to the workspace, sandboxed Bash."""
    ws = f'/{workspace}'  # Permission rules spell absolute paths //like/this.
    allow = [f'Read({ws}/**)', f'Edit({ws}/**)',  # Edit rules cover every file-editing tool.
             'Bash', 'Glob', 'Grep', 'TodoWrite', f'mcp__{MCP_SERVER}']
    from rax.storage_root import vision_models_dir
    models_dir = vision_models_dir()
    if models_dir.is_dir():
        allow.append(f'Read(/{models_dir}/**)')
    if config.allow_network:
        allow.append('WebFetch')
    if config.subagents:  # Claude Code's native subagents, every type, any model
        allow.append('Agent')
    protected = protected_paths(config)
    hosts = denied_hosts(config)
    deny = [*DENIED_TOOLS]
    if config.allow_network:
        deny.extend(f'WebFetch(domain:{host})' for host in hosts)
    else:
        deny.append('WebFetch')
    for path in protected:
        for tool in ('Read', 'Edit'):
            deny.append(f'{tool}(/{path})')
            deny.append(f'{tool}(/{path}/**)')
    timeout_ms = str(config.session_seconds * 1000)
    return {
        'permissions': {'defaultMode': 'dontAsk', 'allow': allow, 'deny': deny},
        'sandbox': {
            'enabled': True, 'failIfUnavailable': True, 'autoAllowBashIfSandboxed': True,
            'allowUnsandboxedCommands': False,
            'filesystem': {'allowWrite': [str(workspace)],
                           'denyRead': [str(p) for p in (*protected, *HIDDEN_SOCKETS)]},
            # Block outbound domains unless allow_network=True; keep Unix socket access for RAX_MCP_SOCKET.
            'network': {
                'allowAllUnixSockets': True,
                'allowLocalBinding': False,
                'allowedDomains': ['*'] if config.allow_network else [],
                'deniedDomains': hosts,
            },
        },
        'disableAllHooks': True,
        'env': {
            'RAX_MCP_SOCKET': str(socket),
            **agent_env.gpu_environment(),
            **agent_env.shell_environment(workspace, agent_python(config)),
            'PYTHONDONTWRITEBYTECODE': '1',
            'API_TIMEOUT_MS': timeout_ms, 'MCP_TOOL_TIMEOUT': timeout_ms, 'BASH_MAX_TIMEOUT_MS': timeout_ms,
            'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
            # Every MCP tool stays a local tool definition (the relay refuses server tools).
            'ENABLE_TOOL_SEARCH': 'false'}}


def populate_workspace(config, workspace, *, gemini=True):
    """Template, skills, TASK.md and the contract for a new agent workspace."""
    from rax.workspace import Setup, build, recipe_for
    for name in ('code', 'memory', 'output', 'runtime/frames', 'tmp'):
        (workspace/name).mkdir(parents=True, exist_ok=True)
    built = build(recipe_for(), Setup.from_config(config, gemini=gemini), workspace)
    agent_env.prepare(workspace, config, new=True)
    (workspace/'TASK.md').write_text(f'# Task: {config.task}\n\n{config.task_description.strip()}\n')
    if config.agent_cli == 'claude':
        (workspace/'CLAUDE.md').write_text('@AGENTS.md\n')
        (workspace/'.claude').mkdir(exist_ok=True)
        (workspace/'.claude/skills').symlink_to('../.agents/skills', target_is_directory=True)
    from rax.workspace import skill_library  # the persistent, agent-written task skills (separate from .agents/skills)
    built['python_environment'] = 'uv'
    # Record the interpreter before the workspace becomes agent writable.
    built['python_base'] = str((workspace/'.venv/bin/python').resolve().parents[1])
    built['skill_library'] = skill_library.checkout(config, workspace)
    return built


def deploy(config, *, key_file=None, gemini_key_file=None, gemini_provider="openrouter", claude=None, effort=None):
    """Prepare a new session without starting the robot service or a model."""
    config = claude_config(config)
    protected_paths(config)
    binary = claude_binary(claude)
    root = config.root
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace, home = root/WORKSPACE_NAME, root/HOME_NAME
    if (root/'state.json').exists() or workspace.exists():
        raise FileExistsError('Use a fresh session root')
    provider = config.agent_provider
    spec = CLAUDE_API_PROVIDERS.get(provider)
    model = config.agent_model or (spec or {}).get('default_model') or DEFAULT_AGENT_MODELS['claude']
    runtime = dict(provider=provider, model=model, effort=effort or config.agent_effort,
                   gemini_key_file=str(gemini_key_file) if gemini_key_file else None, gemini_provider=gemini_provider)
    if spec:
        Credential(provider, key_file=key_file)
        runtime.update(base_url=spec['base_url'], models=[ANY_MODEL],
                       key_file=str(Path(key_file).resolve()) if key_file else None)
    else:
        if key_file:
            raise ValueError('--key-file requires the anthropic or openrouter API provider')
        runtime['session_id'] = str(uuid.uuid4())
    write_private_json(runtime_path(config), runtime)
    write_private_json(root/'configuration.json', config.to_dict())
    workspace.mkdir(mode=0o700)
    home.mkdir(mode=0o700)
    write_private_json(root/'workspace-manifest.json', populate_workspace(config, workspace,
                                                                          gemini=bool(gemini_key_file)))
    socket = socket_path(root)
    (home/'settings.json').write_text(json.dumps(settings(config, workspace, socket), indent=2))
    if spec:
        (home/'.claude.json').write_text(json.dumps({
            'hasCompletedOnboarding': True,
            'projects': {str(workspace): {'hasTrustDialogAccepted': True, 'hasCompletedProjectOnboarding': True}}}))
    (home/'mcp.json').write_text(json.dumps({'mcpServers': {MCP_SERVER: {
        'type': 'stdio', 'command': sys.executable,
        'args': [str(PROJECT/'rax/harness/mcp_bridge.py'), str(socket)]}}}))
    deployed = deployed_paths(config, binary, model)
    deployed.update(effort=runtime['effort'], session_id=runtime.get('session_id'))
    return deployed


def runtime_path(config):
    return config.root/('model-relay.json' if config.agent_provider in CLAUDE_API_PROVIDERS else 'session-runtime.json')


def deployed_paths(config, binary, model):
    root = config.root
    return {'root': root, 'workspace': root/WORKSPACE_NAME, 'claude_home': root/HOME_NAME, 'claude': binary,
            'model': model, 'configuration': root/'configuration.json',
            'runtime_file': runtime_path(config), 'socket': socket_path(root),
            'subagents': config.subagents, 'allow_network': config.allow_network, 'effort': config.agent_effort, 'resume_session': None}


# Files and folders of a workspace that the harness writes and the agent does not own: refreshed on
# --resume so a resumed session runs with the current instructions, skills and tool contract.
HARNESS_OWNED = ('AGENTS.md', 'CLAUDE.md', 'START_PROMPT.md', 'MCP_SESSION.md', 'MCP_CONTRACT.json', '.agents/skills',
                 'api')


def refresh_harness(config, deployed):
    """Bring a stopped session's harness up to date without touching the agent's own work.

    Rewrites the Claude Code settings from the current configuration and code, removes subagent
    definitions an older harness wrote, lets the relay forward every model, and re-renders the
    harness-owned workspace files (HARNESS_OWNED) from a fresh build. Sync the remote
    library ref while preserving the session branch, worktree and agent artifacts.
    Returns the refreshed paths.
    """
    workspace, home = deployed['workspace'], deployed['claude_home']
    (home/'settings.json').write_text(json.dumps(settings(config, workspace, deployed['socket']), indent=2))
    for stale in ('perception-check.md', 'analyst.md'):  # custom types of an earlier harness
        (home/'agents'/stale).unlink(missing_ok=True)
    relay = json.loads(deployed['runtime_file'].read_text())
    if relay['provider'] in CLAUDE_API_PROVIDERS:
        relay['models'] = [ANY_MODEL]
        write_private_json(deployed['runtime_file'], relay)
    gemini = bool(relay.get('gemini_key_file'))
    refresh_workspace(config, workspace, gemini=gemini)
    return [*HARNESS_OWNED, 'settings.json', deployed['runtime_file'].name]


def refresh_workspace(config, workspace, *, gemini):
    """Refresh the installed harness and remote library ref in a stopped workspace."""
    import tempfile
    from rax.workspace import skill_library

    if workspace.is_symlink() or (workspace/'.agents').is_symlink():
        raise ValueError('Workspace and .agents must be real directories')
    with tempfile.TemporaryDirectory(prefix='rax-refresh-', dir=config.root) as scratch:
        fresh = Path(scratch)/WORKSPACE_NAME
        fresh.mkdir()
        from rax.workspace import Setup, build, recipe_for
        built = build(recipe_for(), Setup.from_config(config, gemini=gemini), fresh)
        if config.agent_cli == 'claude':
            (fresh/'CLAUDE.md').write_text('@AGENTS.md\n')
        for name in HARNESS_OWNED:
            source, target = fresh/name, workspace/name
            if not source.exists():
                continue
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            if source.is_dir():
                shutil.copytree(source, target)
            else:
                shutil.copy2(source, target)
    agent_env.prepare(workspace, config, new=False)
    if os.path.lexists(workspace/skill_library.LIBRARY_DIR):
        skill_library.sync(config, workspace)
    else:
        skill_library.checkout(config, workspace)
    manifest = config.root/'workspace-manifest.json'
    previous = json.loads(manifest.read_text())
    write_private_json(manifest, {**previous, **built})


def redeploy(config, claude=None, *, resume=True, revision=False):
    """Reattach an existing session for a resumed launch, with its harness refreshed (refresh_harness)."""
    config = claude_config(config)
    protected_paths(config)
    relay_file = runtime_path(config)
    relay = json.loads(relay_file.read_text())
    deployed = deployed_paths(config, claude_binary(claude), relay['model'])
    deployed['effort'] = relay.get('effort', config.agent_effort)
    for key in ('workspace', 'claude_home', 'configuration', 'runtime_file'):
        if not deployed[key].exists():
            raise FileNotFoundError(f'Cannot resume: {deployed[key]} is missing')
    for path in (config.root/'workspace-manifest.json', deployed['workspace']/'TASK.md', deployed['claude_home']/'mcp.json'):
        if not path.is_file():
            raise FileNotFoundError(f'Cannot reattach: {path} is missing')
    deployed['refreshed'] = refresh_harness(config, deployed)
    if config.agent_provider == 'claude-login':
        if revision or not relay.get('session_id'):
            relay['session_id'] = str(uuid.uuid4())
            write_private_json(relay_file, relay)
        deployed['session_id'] = relay['session_id']
        if resume and native_transcript(config.root, relay['session_id']).is_file():
            deployed['resume_session'] = relay['session_id']
    elif resume:
        deployed['resume_session'] = latest_claude_session(deployed['claude_home'])
    return deployed


def native_profile():
    return Path(os.environ.get('CLAUDE_CONFIG_DIR') or Path.home()/'.claude').expanduser().resolve()


def native_project(root):
    return 'rax-' + hashlib.sha256(str(root).encode()).hexdigest()[:24]


def native_transcript(root, session_id):
    name = str(uuid.UUID(session_id)) + '.jsonl'
    projects = native_profile()/'projects'
    if os.environ.get('CLAUDE_CONFIG_DIR'):
        return projects/native_project(root)/name
    # Claude's default project folder encodes cwd and appends a hash for very long names.
    folder = re.sub(r'[^a-zA-Z0-9]', '-', str(root/WORKSPACE_NAME))
    if len(folder) > 200:
        return next(projects.glob(f'{folder[:200]}-*/{name}'), projects/folder[:200]/name)
    return projects/folder/name


def latest_claude_session(home):
    """Id of the newest top-level Claude Code conversation (subagent transcripts live below it)."""
    transcripts = sorted(Path(home, 'projects').glob('*/*.jsonl'), key=lambda p: p.stat().st_mtime)
    if not transcripts:
        raise RuntimeError('No Claude Code conversation to resume in '+str(home))
    return transcripts[-1].stem


def claude_arguments(deployed, *, prompt, interactive=False, json_output=False):
    denied = DENIED_TOOLS + (() if deployed.get('subagents') else SUBAGENT_TOOLS)
    home = deployed['claude_home']
    allowed = ['Bash', 'Read', 'Edit', 'Write', 'Glob', 'Grep', 'TodoWrite', 'Skill']
    if deployed.get('subagents'):
        allowed.append('Agent')
    if deployed.get('allow_network'):
        allowed.append('WebFetch')
    args = ['--model', deployed['model'], '--effort', deployed['effort'],
            '--restricted', '--tools', ','.join(allowed),
            '--settings', str(home/'settings.json'),
            '--mcp-config', str(home/'mcp.json'), '--strict-mcp-config',
            '--permission-mode', 'dontAsk', '--disallowedTools', *denied]
    if deployed.get('resume_session'):
        args += ['--resume', deployed['resume_session']]  # Continue the session's own conversation.
    elif deployed.get('session_id'):
        args += ['--session-id', deployed['session_id']]
    if not interactive:
        args = ['-p', *args, '--output-format', 'stream-json' if json_output else 'text', '--verbose']
    return [*args, '--', prompt]


def agent_environment(deployed, relay=None):
    """Give the CLI its native profile or a private API-relay home. Never pass host tokens."""
    env = {k: os.environ[k] for k in ('TERM', 'LANG', 'LC_ALL', 'COLORTERM') if k in os.environ}
    env.update(PATH=f'{deployed["claude"].parent}:/usr/local/bin:/usr/bin:/bin', RAX_MCP_SOCKET=str(deployed['socket']))
    if relay is None:
        env['HOME'] = str(Path.home())
        if os.environ.get('CLAUDE_CONFIG_DIR'):
            env.update(CLAUDE_CONFIG_DIR=str(native_profile()), CLAUDE_CODE_PROJECT_DIR_NAME=native_project(deployed['root']))
    else:
        home = str(deployed['claude_home'])
        env.update(HOME=home, CLAUDE_CONFIG_DIR=home, ANTHROPIC_AUTH_TOKEN=relay.client_token,
                   ANTHROPIC_BASE_URL=f'http://{relay.address[0]}:{relay.address[1]}')
    return env


def relay_credential(deployed):
    relay = json.loads(deployed['runtime_file'].read_text())
    return relay, Credential(relay['provider'], key_file=relay['key_file'])


def start_relay(config, deployed, *, max_model_calls):
    relay, credential = relay_credential(deployed)
    model = MessagesRelay(('127.0.0.1', 0), credential, base_url=relay['base_url'],
                          models=relay.get('models') or [relay['model']], max_calls=max_model_calls,
                          calls_file=config.root/'model-calls.json', client_write_timeout=config.session_seconds,
                          usage_log=config.root/'model-usage.jsonl')
    model.start()
    return model


def start_robot_service(config, deployed, log, *, started_at, timeout=120, runtime=None):
    """The robot service: sole robot owner, serving the agent CLI and the agent's scripts."""
    relay = runtime if runtime is not None else json.loads(deployed['runtime_file'].read_text())
    socket = deployed['socket']
    socket.parent.mkdir(mode=0o700, exist_ok=True)
    if socket.parent.is_symlink() or socket.parent.stat().st_uid != os.getuid():
        raise ValueError('Unsafe session socket directory')
    socket.parent.chmod(0o700)
    socket.unlink(missing_ok=True)
    args = [sys.executable, '-m', 'rax.service.frontend', '--config', str(deployed['configuration']),
            '--socket', str(socket), '--started-at', str(started_at)]
    if deployed.get('read_only') or (relay.get('policy_bundle') and not relay.get('policy_execute')):
        args.append('--read-only')
    if relay.get('gemini_key_file'):
        args += ['--key-file', relay['gemini_key_file'], '--gemini-provider', relay.get('gemini_provider', 'openrouter')]
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT)}
    for key in ('RAX_TOWEL_REVISION', 'RAX_TOWEL_KIND'):
        environment.pop(key, None)
    if config.towel_station and relay.get('frozen_revision'):
        environment.update(RAX_TOWEL_REVISION=relay['frozen_revision'], RAX_TOWEL_KIND=relay['frozen_kind'])
    server = subprocess.Popen(args, cwd=PROJECT, env=environment, stdout=log, stderr=log)
    deadline = time.monotonic() + timeout
    try:
        while not socket.exists():
            if server.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f'Robot service startup failed; inspect {config.root}/frontend.log')
            time.sleep(.1)
    except BaseException:
        stop(server)
        raise
    return server


def stop(process, grace=10):
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def launch(config, deployed, *, prompt, interactive=True, seconds=None, max_model_calls=None):
    """Run the native CLI and clean up the robot service and optional API-key relay."""
    started_at = time.time()
    deadline = time.monotonic() + (seconds or config.session_seconds)
    server = model = agent = None
    with (config.root/'frontend.log').open('ab') as log:
        try:
            if config.agent_provider in CLAUDE_API_PROVIDERS:
                model = start_relay(config, deployed, max_model_calls=max_model_calls or config.max_model_calls)
            environment = agent_environment(deployed, model)
            command = [str(deployed['claude']), *claude_arguments(deployed, prompt=prompt, interactive=interactive)]
            server = start_robot_service(config, deployed, log, started_at=started_at)
            agent = subprocess.Popen(command, cwd=deployed['workspace'], env=environment)
            return agent.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            stop(agent)
            stop(server, grace=30)
            if model:
                model.close()
            elif deployed.get('session_id'):
                transcript = native_transcript(config.root, deployed['session_id'])
                if transcript.is_file():
                    archive = deployed['claude_home']/'projects'/'rax'/transcript.name
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(transcript, archive)


def attempt_seconds(attempts):
    return sum(max(0.0, a['finished_at'] - a['started_at'] - a.get('usage_wait_seconds', 0.0)) for a in attempts
               if isinstance(a.get('started_at'), (int, float)) and isinstance(a.get('finished_at'), (int, float)))


def resumable_lifecycle(record):
    """Earlier attempts of a session, or a reason it cannot be resumed."""
    if not record.is_file():
        raise ValueError('Nothing to resume: this session was never launched')
    previous = json.loads(record.read_text())
    if previous.get('status') == 'prepared-only':
        raise ValueError('The session was only prepared; launch it instead')
    if not previous.get('finished_at'):
        # The caller holds launch.lock, so the previous launcher died without cleanup.
        logs = [p.stat().st_mtime for p in (record.parent/'frontend.log', record.parent/'state.json') if p.exists()]
        previous.update(status='crashed', finished_at=max(logs, default=previous.get('started_at', time.time())))
    return [*previous.pop('attempts', []), previous]


def _interrupt(*_):
    raise KeyboardInterrupt


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, required=True, help='Operator configuration JSON')
    parser.add_argument('--key-file', type=Path, help='Private API key file for the anthropic or openrouter provider')
    parser.add_argument('--gemini-key-file', type=Path,
                        help=f'OpenRouter key enabling gemini_generate (default: {DEFAULT_GEMINI_KEY} if present)')
    parser.add_argument('--gemini-provider', choices=('openrouter', 'google'))
    parser.add_argument('--no-gemini', action='store_true', help='Run without gemini_generate')
    parser.add_argument('--prepare-only', action='store_true', help='Build the session; start no service or model')
    parser.add_argument('--exec-prompt', help='Run non-interactively with this prompt')
    parser.add_argument('--non-interactive', action='store_true', help='Run START_PROMPT.md without a terminal UI')
    parser.add_argument('--resume', action='store_true', help="Continue a stopped session's own conversation")
    parser.add_argument('--model', help='CLI model override')
    parser.add_argument('--effort', help='CLI reasoning effort override')
    parser.add_argument('--defer-shipping', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--revision', action='store_true', help='Start a fresh read-only revision in this session')
    return parser


def gemini_options(args, previous=None, *, discover_default=True):
    """Select the credential path for this provider without copying its contents."""
    previous = previous or {}
    provider = args.gemini_provider or previous.get('gemini_provider', 'openrouter')
    key = None
    if not args.no_gemini:
        if args.gemini_key_file:
            key = str(args.gemini_key_file.expanduser().resolve())
        elif previous and provider == previous.get('gemini_provider', 'openrouter'):
            key = previous.get('gemini_key_file')
        elif discover_default and provider == 'openrouter' and DEFAULT_GEMINI_KEY.is_file():
            key = str(DEFAULT_GEMINI_KEY)
    return {'gemini_provider': provider, 'gemini_key_file': key}


@contextmanager
def launch_attempt(config, args):
    protected_paths(config)
    signal.signal(signal.SIGTERM, _interrupt)
    config.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (config.root/'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = config.root/'agent-lifecycle.json'
        previous = json.loads(record.read_text()) if record.exists() else {}
        prepared = previous.get('status') == 'prepared-only'
        attempts = []
        seconds = config.session_seconds
        if args.resume:
            try:
                attempts = resumable_lifecycle(record)
            except ValueError as exc:
                raise SystemExit(str(exc))
            if args.prepare_only:
                raise ValueError('--prepare-only and --resume cannot be combined')
            seconds -= attempt_seconds(attempts)
            if config.towel_station:
                from importlib import import_module
                tc = import_module('tasks.fold_towel.campaign')
                ledger = tc.ledger_path(tc.station_settings(config.towel_station))
                seconds += sum(tc.launcher_pause(ledger, row['started_at'], row['finished_at']) for row in attempts)
            if seconds <= 0 or (config.agent_cli == 'claude' and int(seconds) < 60):
                raise SystemExit('The session has no wall-clock budget left to resume')
        elif previous and not prepared:
            raise FileExistsError('This session was already launched; use --resume or a fresh configuration')
        if previous and saved_cli(previous.get('cli', 'claude')) != config.agent_cli:
            raise ValueError('Use the original session CLI to launch or resume')
        lifecycle = {'pid': os.getpid(), 'cli': config.agent_cli, 'started_at': time.time(),
                     'status': 'preparing', 'finished_at': None, 'returncode': None, 'resumed': args.resume,
                     'attempts': attempts}
        write_private_json(record, lifecycle)
        try:
            yield record, lifecycle, seconds, prepared
        except KeyboardInterrupt:
            lifecycle.update(status='stopped', returncode=130)
            raise SystemExit(130)
        except subprocess.TimeoutExpired:
            lifecycle.update(status='failed', returncode=124, error_type='TimeoutExpired')
            raise SystemExit(124)
        except Exception as exc:
            lifecycle.update(status='failed', returncode=1, error_type=type(exc).__name__)
            raise
        finally:
            lifecycle['finished_at'] = time.time()
            write_private_json(record, lifecycle)
            if lifecycle['status'] != 'prepared-only' and not getattr(args, 'defer_shipping', False):
                start_shipper(config.root)


def main(argv=None, *, config=None, args=None):
    args = args or argument_parser().parse_args(argv)
    config = claude_config(config or Configuration.load(args.config))
    with launch_attempt(config, args) as (record, lifecycle, seconds, prepared):
        reattach = args.resume or prepared
        relay_path = runtime_path(config)
        if config.agent_provider == 'claude-login' and args.key_file:
            raise ValueError('--key-file requires the anthropic or openrouter API provider')
        if reattach and not relay_path.exists() and config.agent_provider == 'claude-login':
            # Migrate only non-secret settings. The old dedicated login and transcript stay untouched.
            old = json.loads((config.root/'model-relay.json').read_text())
            relay = {k: old[k] for k in ('provider', 'model', 'effort', 'gemini_key_file', 'gemini_provider') if k in old}
        else:
            relay = json.loads(relay_path.read_text()) if reattach else {}
        gemini = gemini_options(args, relay)
        warn_unsafe_defaults(config)
        if reattach:
            relay.update(gemini)
            if args.model:
                relay['model'] = args.model
            if args.key_file:
                relay['key_file'] = str(args.key_file.resolve())
            if args.effort:
                relay['effort'] = args.effort
            write_private_json(relay_path, relay)
            deployed = redeploy(config, resume=args.resume and not args.revision, revision=args.revision)
        else:
            deployed = deploy(replace(config, agent_model=args.model or config.agent_model),
                              key_file=args.key_file, effort=args.effort, **gemini)
        if args.prepare_only:
            print(json.dumps({k: str(v) for k, v in deployed.items()}, indent=2))
            lifecycle['status'] = 'prepared-only'
            return
        interactive = not (args.non_interactive or args.exec_prompt)
        prompt = args.exec_prompt or (RESUME_PROMPT if args.resume else
                                      (deployed['workspace']/'START_PROMPT.md').read_text().strip())
        deployed['read_only'] = getattr(args, 'revision', False)
        lifecycle['status'] = 'running'
        write_private_json(record, lifecycle)
        returncode = launch(config, deployed, prompt=prompt, interactive=interactive, seconds=seconds)
        lifecycle.update(status='exited', returncode=returncode)
        raise SystemExit(returncode)


if __name__ == '__main__':
    main()
