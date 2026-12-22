"""Run native Claude Code with RAX workspace permissions and the session robot MCP server.

Uses Claude Code's signed-in host profile without any model relay or host API token forwarding.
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

from rax.harness.cli_args import add_launcher_arguments
from rax.service.config import Configuration
from rax.service.harnesses import DEFAULT_AGENT_MODELS, saved_cli
from rax.json_io import write_private_json
from rax.storage_root import PROJECT

HOME_NAME = 'claude-home'
WORKSPACE_NAME = 'agent-workspace'
MCP_SERVER = 'robot'
# Tools the robot agent never needs: scheduling, orchestration, web search, and worktrees.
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
NON_INTERACTIVE_PROMPT = (
    "This session is running non-interactively: no human can reply to chat messages, and ending your turn "
    "terminates the session. Do not ask questions, offer options, or wait for confirmation in your response—"
    "proceed autonomously until TASK.md is complete or an unrecoverable hardware/safety block requires "
    "stopping with a clear final report."
)


def launch_prompt(workspace: Path, *, interactive: bool, resume: bool = False, exec_prompt: str | None = None) -> str:
    """Build the launch prompt, telling headless runs explicitly not to ask chat questions."""
    parts: list[str] = []
    if resume:
        parts.append(RESUME_PROMPT)
    elif not exec_prompt:
        parts.append((workspace / 'START_PROMPT.md').read_text().strip())
    if not interactive:
        parts.append(NON_INTERACTIVE_PROMPT)
    if exec_prompt:
        parts.append(exec_prompt)
    return '\n'.join(parts)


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
    if getattr(config, 'robot', None) == 'evo-v3':
        from rax.robots.evo_v3.options import DEFAULTS
        evo_socket = Path(config.backend_options.get('control_socket', DEFAULTS['control_socket']))
        runtime = evo_socket.parent.parent if evo_socket.parent.name == 'agent' else evo_socket.parent
        private.append(runtime)
        evo_paths = [evo_socket, *private, config.root/'operator', Path.home()/'evo_ws']
    if any(config.root.resolve().is_relative_to(path.resolve()) for path in private):
        raise ValueError('RAX sessions must be outside the private Evo runtime directory')
    # Explicit credential files can be outside the usual credential directories.
    runtime_file = config.root/'session-runtime.json'
    runtime = json.loads(runtime_file.read_text()) if runtime_file.is_file() else {}
    credentials = [Path(runtime['gemini_key_file']).expanduser().resolve()] if runtime.get('gemini_key_file') else []
    legacy_file = config.root/'model-relay.json'
    if legacy_file.is_file():
        legacy = json.loads(legacy_file.read_text())
        credentials.extend(Path(legacy[k]).expanduser().resolve() for k in ('key_file', 'gemini_key_file') if legacy.get(k))
    paths = [PROJECT, native_profile(), config.root/HOME_NAME, *(Path.home()/p for p in PRIVATE_HOME_PATHS),
             *site_protected_paths(), *credentials, *evo_paths, *(config.root/name for name in PRIVATE_FILES)]
    return list(dict.fromkeys(paths))


def denied_hosts(config):
    """Keep the Evo agent from reaching local services through the sandbox proxy."""
    if config.robot != 'evo-v3':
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


def install_seed_policy(workspace: Path, seed_policy: Path, task: str) -> Path:
    """Copy a starting PolicyBundle into ``code/<task>_policy/`` and document live handoff in ``TASK.md``."""
    src = Path(seed_policy).resolve(strict=True)
    src_dir = src if src.is_dir() else src.parent
    if not (src_dir / 'policy.json').is_file():
        raise ValueError(f'--seed-policy requires a bundle directory or policy.json (missing policy.json in {src_dir})')
    dest = Path(workspace) / 'code' / f'{task}_policy'
    if not dest.exists():
        shutil.copytree(src_dir, dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    rel = f'code/{task}_policy'
    task_md = Path(workspace) / 'TASK.md'
    marker = '## Seed policy & live handoff'
    if task_md.is_file() and marker not in task_md.read_text(encoding='utf-8'):
        note = (
            f'\n{marker}\n\n'
            f'A compiled starting policy bundle is seeded at `{rel}/`. Use it as your fast execution backbone '
            'and step in live whenever it hits a task/qualification gate:\n\n'
            '1. Run the compiled policy over `RAX_MCP_SOCKET`:\n'
            f'   `python -m api.policy_contract run {rel} --execute --output-dir output/policy-run-1`\n'
            '   (Pass `--param mode=fold1_only` or other dot-path `--param key=value` overrides as needed; '
            'omit `--execute` for a read-only preview.)\n'
            '2. Whenever the policy stops at a gate or fails (`handoff_required: true`), the robot stops safely at '
            'the point of divergence and writes `handoff.json` with `step`, `why`, `tracking_summary` '
            '(signed `delta_xyz_mm`, `tracking_rms_rad`, `peak_effort_nm`, failures), and `keyframes`.\n'
            '3. **Step in immediately on the live robot:** inspect `handoff.json` and the fresh frames, diagnose '
            'tracking droop/lag/branch posture or grasp offset, sample alternative `evo_ik` branches '
            '(`Evo(ctx).sample_ik(..., max_candidates=6, joint_bounds=...)` comparing `min_limit_margin_rad` and '
            '`gravity_torque_norm_nm`), tune `evo_set_impedance` (`target_stiffness_xyz_n_m`, `kp_scale`, `kd_scale`) '
            'or `speed_scale`, recover/complete the step live, then patch `' + rel + '/`, rehash with '
            f'`python -m api.policy_contract rehash {rel}`, validate with `python -m api.check {rel}`, and re-verify.\n'
        )
        task_md.write_text(task_md.read_text(encoding='utf-8').rstrip() + '\n' + note, encoding='utf-8')
    return dest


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


def _write_claude_home(config, workspace, home, socket):
    home.mkdir(mode=0o700, exist_ok=True)
    (home/'settings.json').write_text(json.dumps(settings(config, workspace, socket), indent=2))
    (home/'mcp.json').write_text(json.dumps({'mcpServers': {MCP_SERVER: {
        'type': 'stdio', 'command': sys.executable,
        'args': [str(PROJECT/'rax/harness/mcp_bridge.py'), str(socket)]}}}))


def deploy(config, *, gemini_key_file=None, gemini_provider="openrouter", claude=None, effort=None):
    """Prepare a new session without starting the robot service or a model."""
    config = claude_config(config)
    protected_paths(config)
    binary = claude_binary(claude)
    root = config.root
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    workspace, home = root/WORKSPACE_NAME, root/HOME_NAME
    if (root/'state.json').exists() or workspace.exists():
        raise FileExistsError('Use a fresh session root')
    model = config.agent_model or DEFAULT_AGENT_MODELS['claude']
    runtime = dict(cli='claude', model=model, effort=effort or config.agent_effort,
                   gemini_key_file=str(gemini_key_file) if gemini_key_file else None,
                   gemini_provider=gemini_provider, session_id=str(uuid.uuid4()))
    write_private_json(runtime_path(config), runtime)
    write_private_json(root/'configuration.json', config.to_dict())
    workspace.mkdir(mode=0o700)
    write_private_json(root/'workspace-manifest.json', populate_workspace(config, workspace,
                                                                          gemini=bool(gemini_key_file)))
    _write_claude_home(config, workspace, home, socket_path(root))
    deployed = deployed_paths(config, binary, model)
    deployed.update(effort=runtime['effort'], session_id=runtime['session_id'])
    return deployed


def runtime_path(config):
    return config.root/'session-runtime.json'


def load_runtime(config):
    """Read saved launch settings, migrating a v3 Claude relay workspace on first reattach."""
    path = runtime_path(config)
    legacy_file = config.root/'model-relay.json'
    if path.exists() or config.agent_cli != 'claude' or not legacy_file.is_file():
        return json.loads(path.read_text())
    legacy = json.loads(legacy_file.read_text())
    model = legacy.get('model') if legacy.get('provider') in ('claude-login', 'anthropic') else None
    runtime = dict(cli='claude', model=model or DEFAULT_AGENT_MODELS['claude'],
                   effort=legacy.get('effort') or config.agent_effort, session_id=str(uuid.uuid4()),
                   gemini_key_file=legacy.get('gemini_key_file'), gemini_provider=legacy.get('gemini_provider', 'openrouter'))
    write_private_json(path, runtime)
    return runtime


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

    Rewrites Claude Code settings and MCP wiring from the current configuration and code, removes
    stale subagent definitions an older harness wrote, and re-renders the harness-owned workspace
    files (HARNESS_OWNED) from a fresh build. Sync the remote library ref while preserving the
    session branch, worktree and agent artifacts. Returns the refreshed paths.
    """
    workspace, home = deployed['workspace'], deployed['claude_home']
    _write_claude_home(config, workspace, home, deployed['socket'])
    for stale in ('perception-check.md', 'analyst.md'):  # custom types of an earlier harness
        (home/'agents'/stale).unlink(missing_ok=True)
    runtime = json.loads(deployed['runtime_file'].read_text())
    gemini = bool(runtime.get('gemini_key_file'))
    refresh_workspace(config, workspace, gemini=gemini)
    return [*HARNESS_OWNED, 'settings.json', 'mcp.json', deployed['runtime_file'].name]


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
    if config.agent_cli == 'claude':
        (workspace/'.claude').mkdir(exist_ok=True)
        skills_link = workspace/'.claude/skills'
        if not os.path.lexists(skills_link):
            skills_link.symlink_to('../.agents/skills', target_is_directory=True)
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
    runtime_file = runtime_path(config)
    runtime = load_runtime(config)
    deployed = deployed_paths(config, claude_binary(claude), runtime['model'])
    deployed['effort'] = runtime.get('effort', config.agent_effort)
    for key in ('workspace', 'configuration', 'runtime_file'):
        if not deployed[key].exists():
            raise FileNotFoundError(f'Cannot resume: {deployed[key]} is missing')
    for path in (config.root/'workspace-manifest.json', deployed['workspace']/'TASK.md'):
        if not path.is_file():
            raise FileNotFoundError(f'Cannot reattach: {path} is missing')
    deployed['refreshed'] = refresh_harness(config, deployed)
    if revision or not runtime.get('session_id'):
        runtime['session_id'] = str(uuid.uuid4())
        write_private_json(runtime_file, runtime)
    deployed['session_id'] = runtime['session_id']
    if resume and native_transcript(config.root, runtime['session_id']).is_file():
        deployed['resume_session'] = runtime['session_id']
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


def agent_environment(deployed):
    """Give native Claude Code its signed-in host profile. Never pass host API tokens."""
    env = {k: os.environ[k] for k in ('TERM', 'LANG', 'LC_ALL', 'COLORTERM') if k in os.environ}
    env.update(HOME=str(Path.home()), PATH=f'{deployed["claude"].parent}:/usr/local/bin:/usr/bin:/bin',
               RAX_MCP_SOCKET=str(deployed['socket']))
    if os.environ.get('CLAUDE_CONFIG_DIR'):
        env.update(CLAUDE_CONFIG_DIR=str(native_profile()), CLAUDE_CODE_PROJECT_DIR_NAME=native_project(deployed['root']))
    return env


def start_robot_service(config, deployed, log, *, started_at, timeout=120, runtime=None):
    """The robot service: sole robot owner, serving the agent CLI and the agent's scripts."""
    runtime = runtime if runtime is not None else json.loads(deployed['runtime_file'].read_text())
    socket = deployed['socket']
    socket.parent.mkdir(mode=0o700, exist_ok=True)
    if socket.parent.is_symlink() or socket.parent.stat().st_uid != os.getuid():
        raise ValueError('Unsafe session socket directory')
    socket.parent.chmod(0o700)
    socket.unlink(missing_ok=True)
    args = [sys.executable, '-m', 'rax.service.frontend', '--config', str(deployed['configuration']),
            '--socket', str(socket), '--started-at', str(started_at)]
    if deployed.get('read_only'):
        args.append('--read-only')
    elif runtime.get('policy_bundle') and runtime.get('observe_only'):
        args.append('--observe-only')
    elif runtime.get('policy_bundle') and not runtime.get('policy_execute'):
        args.append('--read-only')
    if runtime.get('gemini_key_file'):
        args += ['--key-file', runtime['gemini_key_file'], '--gemini-provider', runtime.get('gemini_provider', 'openrouter')]
    environment = {**os.environ, 'PYTHONPATH': str(PROJECT)}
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


def launch(config, deployed, *, prompt, interactive=True, seconds=None):
    """Run native Claude Code and clean up the robot service."""
    started_at = time.time()
    deadline = time.monotonic() + (seconds or config.session_seconds)
    server = agent = None
    with (config.root/'frontend.log').open('ab') as log:
        try:
            environment = agent_environment(deployed)
            command = [str(deployed['claude']), *claude_arguments(deployed, prompt=prompt, interactive=interactive)]
            server = start_robot_service(config, deployed, log, started_at=started_at)
            agent = subprocess.Popen(command, cwd=deployed['workspace'], env=environment)
            return agent.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            stop(agent)
            stop(server, grace=30)
            if deployed.get('session_id'):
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
    return add_launcher_arguments(parser)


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
        runtime_file = runtime_path(config)
        runtime = load_runtime(config) if reattach else {}
        gemini = gemini_options(args, runtime)
        warn_unsafe_defaults(config)
        if reattach:
            runtime.update(cli='claude', **gemini)
            if args.model:
                runtime['model'] = args.model
            if args.effort:
                runtime['effort'] = args.effort
            write_private_json(runtime_file, runtime)
            deployed = redeploy(config, resume=args.resume and not args.revision, revision=args.revision)
        else:
            deployed = deploy(replace(config, agent_model=args.model or config.agent_model),
                              effort=args.effort, **gemini)
        if getattr(args, 'seed_policy', None) is not None:
            install_seed_policy(deployed['workspace'], args.seed_policy, config.task)
        if args.prepare_only:
            print(json.dumps({k: str(v) for k, v in deployed.items()}, indent=2))
            lifecycle['status'] = 'prepared-only'
            return
        interactive = not (args.non_interactive or args.exec_prompt)
        resume_chat = args.resume and not getattr(args, 'revision', False)
        prompt = launch_prompt(
            deployed['workspace'], interactive=interactive, resume=resume_chat, exec_prompt=args.exec_prompt
        )
        deployed['read_only'] = getattr(args, 'revision', False)
        lifecycle['status'] = 'running'
        write_private_json(record, lifecycle)
        returncode = launch(config, deployed, prompt=prompt, interactive=interactive, seconds=seconds)
        lifecycle.update(status='exited', returncode=returncode)
        raise SystemExit(returncode)


if __name__ == '__main__':
    main()
