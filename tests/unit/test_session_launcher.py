"""Managed CLI preparation, saved settings, reattachment and cleanup without a robot."""
from dataclasses import replace
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib

import pytest

from conftest import configuration
from rax.harness import session_launcher as session
from rax.harness import launcher

pytestmark = pytest.mark.usefixtures('mock_uv_sync')


def input_file(tmp_path, cli):
    config = configuration(tmp_path, agent_cli=cli, subagents=2)
    config.root.mkdir()
    path = config.root/'operator-input.json'
    path.write_text(json.dumps(config.to_dict()))
    return config, path


@pytest.mark.parametrize(('cli', 'selected_model', 'model', 'effort', 'tier'), [
    ('codex', None, 'gpt-6.2-sol', 'xhigh', 'ultrafast'),
    ('codex', 'gpt-6.2-astra', 'gpt-6.2-astra', 'xhigh', 'fast'),
    ('agy', None, 'gemini-4-neon-high', 'high', None),
])
def test_autoresearch_model_selection(tmp_path, monkeypatch, cli, selected_model, model, effort, tier):
    config, path = input_file(tmp_path, cli)
    if selected_model:
        path.write_text(json.dumps(replace(config, agent_model=selected_model).to_dict()))
    monkeypatch.setenv('RAX_SHIP', '0')
    commands = []
    monkeypatch.setattr(session, 'launch', lambda config, runtime, command, seconds: commands.append(command) or 0)
    args = ['--config', str(path), '--no-gemini']
    session.main([*args, '--prepare-only'])
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    assert (runtime['model'], runtime['effort'], runtime.get('service_tier')) == (model, effort, tier)
    for flags in (['--non-interactive'], ['--resume']):
        with pytest.raises(SystemExit) as exit:
            session.main([*args, *flags])
        assert exit.value.code == 0
    for command in commands:
        model_flag = '-m' if '-m' in command else '--model'
        assert command[command.index(model_flag)+1] == model
        if cli == 'codex':
            assert f'model_reasoning_effort="{effort}"' in command and f'service_tier="{tier}"' in command
        else:
            assert command[command.index('--effort')+1] == effort


@pytest.mark.parametrize(('extra_args', 'expected'), [
    ([], ('codex', None, 'xhigh')),
    (['--preset', 'opencode'], ('opencode', 'Qwen/Qwen3.5-4B', 'none')),
    (['--preset', 'qwen'], ('opencode', 'Qwen/Qwen3.5-4B', 'none')),
    (['--preset', 'sol'], ('codex', 'gpt-6.2-sol', 'xhigh')),
    (['--preset', 'astra'], ('codex', 'gpt-6.2-astra', 'xhigh')),
    (['--preset', 'neon'], ('agy', 'gemini-4-neon-high', 'high')),
    (['--preset', 'opus'], ('claude', 'claude-opus-5-5', 'xhigh')),
    (['--preset', 'opus', '--agent-provider', 'openrouter'], ('claude', None, 'xhigh')),
])
def test_configure_session_presets(tmp_path, extra_args, expected):
    proc = subprocess.run(
        [sys.executable, str(launcher.PROJECT/'scripts/configure_session.py'),
         '--robot', 'mock', '--task', 'inspect', '--task-text', 'Read status.', *extra_args],
        cwd=launcher.PROJECT, env={**os.environ, 'RAX_ARTIFACT_ROOT': str(tmp_path)},
        capture_output=True, text=True, check=True,
    )
    config = json.loads(Path(proc.stdout.strip()).read_text())
    assert (config['agent_cli'], config['agent_model'], config['agent_effort']) == expected


def test_configure_session_auto_compact_flag_preserves_other_limits(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(launcher.PROJECT/'scripts/configure_session.py'), '--task', 'inspect',
         '--agent-limits', '{"max_trials": 2, "model_auto_compact_token_limit": 90000}',
         '--codex-auto-compact-tokens', '0'],
        env={**os.environ, 'RAX_ARTIFACT_ROOT': str(tmp_path)}, check=True, capture_output=True, text=True,
    )
    config = json.loads(Path(proc.stdout.strip()).read_text())
    assert config['agent_limits'] == {'max_trials': 2, 'model_auto_compact_token_limit': 0}
    assert (config['robot'], config['observation_profile']) == ('evo-v4', 'rgb-only')


@pytest.mark.parametrize('command', ['run', 'learn'])
@pytest.mark.parametrize('limit', [None, 72_000, 0])
def test_auto_compact_limit_from_operator_cli_to_codex(tmp_path, command, limit):
    from rax.service.config import Configuration
    from rax.operator.cli import build_parser
    from rax.operator.learn import cmd_learn
    from rax.operator.run import cmd_run

    flags = ['--trials', '2'] if command == 'learn' else []
    if limit is not None:
        flags += ['--codex-auto-compact-tokens', str(limit)]
    args = build_parser().parse_args([command, 'inspect', '--robot', 'mock', '--dry-run', *flags])
    commands = (cmd_learn if command == 'learn' else cmd_run)(args)
    proc = subprocess.run(commands['configure_cmd'], check=True, text=True, capture_output=True)
    config = Configuration.load(proc.stdout.strip())
    session.main(['--config', proc.stdout.strip(), '--no-gemini', '--prepare-only'])
    toml = tomllib.loads((config.root/'agent-workspace/.codex/config.toml').read_text())
    key = 'model_auto_compact_token_limit'
    assert toml.get(key) == (150_000 if limit is None else limit or None)
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    for resume in (False, True):
        argv = session.cli_command(config, runtime, 'inspect', interactive=resume, resume=resume)
        values = [arg for i, arg in enumerate(argv) if argv[i-1] == '-c' and arg.startswith(key + '=')]
        assert values == ([f'{key}={toml[key]}'] if key in toml else [])


@pytest.mark.parametrize('value', [True, -1, 1.5, '100', None, 2**63])
def test_invalid_codex_auto_compact_limit(tmp_path, value):
    with pytest.raises(ValueError, match='model_auto_compact_token_limit'):
        configuration(tmp_path, agent_limits={'model_auto_compact_token_limit': value})


@pytest.mark.parametrize('cli', ['codex', 'agy'])
def test_prepared_launch_and_resume(tmp_path, monkeypatch, cli):
    config, path = input_file(tmp_path, 'codex')
    workspace = config.root/'agent-workspace'
    args = ['--config', str(path)]
    key = tmp_path/'gemini.key'
    key.write_text('private-value')
    shipped = []
    monkeypatch.setattr(launcher, 'start_shipper', shipped.append)
    session.main([*args, '--cli', cli, '--prepare-only', '--gemini-key-file', str(key),
                  '--gemini-provider', 'google', '--model', 'my-model', '--effort', 'high'])
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    expected = dict(cli=cli, gemini_key_file=str(key), gemini_provider='google', model='my-model', effort='high')
    if cli == 'agy':
        expected['gemini_api_opt_in'] = True
    assert runtime == expected
    for name in ('session-runtime.json', 'agent-lifecycle.json', 'configuration.json', 'workspace-manifest.json'):
        assert (config.root/name).stat().st_mode & 0o077 == 0
    with pytest.raises(SystemExit, match='The session was only prepared; launch it instead'):
        session.main([*args, '--resume'])
    assert not shipped
    capture = []
    def run(config, runtime, command, seconds):
        capture.append((command, seconds))
        return 0
    monkeypatch.setattr(session, 'launch', run)
    for name in ('memory', 'code', 'output', 'runtime'):
        (workspace/name/'keep').write_text('agent work')
    task = (workspace/'TASK.md').read_bytes()
    for flags in (['--non-interactive'], ['--resume'], ['--resume', '--exec-prompt', 'check the cameras']):
        (workspace/'AGENTS.md').write_text('obsolete')
        (workspace/'.codex/config.toml').write_text('obsolete')
        (workspace/'.agents/mcp_config.json').write_text('obsolete')
        with pytest.raises(SystemExit) as exit:
            session.main([*args, *flags])
        assert exit.value.code == 0
        assert not (workspace/'AGENTS.md').read_text().startswith('obsolete')
        assert all((workspace/name/'keep').read_text() == 'agent work' for name in ('memory', 'code', 'output', 'runtime'))
        assert (workspace/'TASK.md').read_bytes() == task
        toml = tomllib.loads((workspace/'.codex/config.toml').read_text())
        sock = launcher.socket_path(config.root)
        expected_fs = {':minimal': 'read', ':workspace_roots': 'write', str(sock): 'read'}
        if session.codex_runtime_dir():
            expected_fs[str(session.codex_runtime_dir())] = 'read'
        if session.python_runtime_dir(workspace):
            expected_fs[str(session.python_runtime_dir(workspace))] = 'read'
        for gpu_path in session.gpu_sandbox_paths():
            expected_fs[str(gpu_path)] = 'read'
        assert toml['default_permissions'] == 'rax'
        assert toml['web_search'] == 'disabled'
        assert toml['shell_environment_policy'] == {
            'inherit': 'all', 'include_only': list(session.SHELL_ENV_ALLOWLIST)}
        assert toml['permissions']['rax'] == {
            'filesystem': expected_fs,
            'network': {'enabled': True, 'unix_sockets': {str(sock): 'allow'}, 'domains': {}}}
        bridge = session.bridge_arguments(sock)
        assert toml['mcp_servers']['robot'] == {'command': sys.executable, 'args': bridge,
                                               'tool_timeout_sec': 3660, 'required': True,
                                               'default_tools_approval_mode': 'approve'}
        assert json.loads((workspace/'.agents/mcp_config.json').read_text())['mcpServers']['robot'] == {
            'command': sys.executable, 'args': bridge, 'timeoutSeconds': 3660}
    (first, _), (second, _), (third, budget) = capture
    assert budget < config.session_seconds
    assert first[-1] == (workspace/'START_PROMPT.md').read_text().strip()
    assert second[-1] == launcher.RESUME_PROMPT and third[-1].endswith('check the cameras')
    if cli == 'codex':
        assert first[:2] == ['codex', 'exec'] and '--model' in first
        assert 'web_search="disabled"' in first
        assert second[:3] == ['codex', 'resume', '--last'] and '-m' in second
        assert third[:4] == ['codex', 'exec', 'resume', '--last']
    else:
        for command in (first, second, third):
            settings = json.loads(command[command.index('--settings') + 1])
            assert settings['useG1Credits'] is False and settings['modelProvider'] == ''
        assert json.loads((config.root/'session-runtime.json').read_text())['gemini_key_file'] == str(key)
        assert first[:4] == ['agy', '--sandbox', '--mode', 'accept-edits']
        assert first[-2] == '-p' and second[-2] == '-i' and third[-2] == '-p'
    assert 'my-model' in first
    record = json.loads((config.root/'agent-lifecycle.json').read_text())
    assert record['resumed'] and record['cli'] == cli and len(record['attempts']) == 2
    assert shipped == [config.root]*3
    with pytest.raises(FileExistsError):
        session.main(args)
    record.update(started_at=1, finished_at=config.session_seconds+2)
    (config.root/'agent-lifecycle.json').write_text(json.dumps(record))
    with pytest.raises(SystemExit, match='budget'):
        session.main([*args, '--resume'])


def test_prepared_claude_launch_without_transcript(tmp_path, monkeypatch):
    monkeypatch.setenv('RAX_SHIP', '0')
    config, path = input_file(tmp_path, 'claude')
    binary = tmp_path/'claude'
    binary.touch(mode=0o700)
    monkeypatch.setenv('PATH', str(tmp_path)+':'+os.environ['PATH'])
    key = tmp_path/'key'
    key.write_text('sk-ant-test')
    key.chmod(0o600)
    inputs = ['--config', str(path)]
    session.main([*inputs, '--key-file', str(key), '--prepare-only', '--no-gemini'])
    (config.root/'agent-workspace/CLAUDE.md').write_text('obsolete')
    launched = []
    monkeypatch.setattr(launcher, 'launch', lambda config, deployed, **kwargs: launched.append(deployed) or 0)
    with pytest.raises(SystemExit) as exit:
        session.main(inputs)
    assert exit.value.code == 0 and launched[0]['resume_session'] is None
    assert (config.root/'agent-workspace/CLAUDE.md').read_text() == '@AGENTS.md\n'


def test_launch_lock_and_protected_roots(tmp_path, monkeypatch):
    config, path = input_file(tmp_path, 'agy')
    with (config.root/'launch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            session.main(['--config', str(path), '--prepare-only'])
    monkeypatch.setattr(launcher, 'PROJECT', tmp_path)
    with pytest.raises(ValueError, match='outside the RAX checkout'):
        session.main(['--config', str(path), '--prepare-only'])
    monkeypatch.setattr(launcher, 'PROJECT', tmp_path/'repo')
    evo = replace(config, robot='evo-v4', backend_options={'control_socket': str(tmp_path/'agent/agent.sock')})
    with pytest.raises(ValueError, match='private Evo runtime'):
        launcher.protected_paths(evo)
    assert not (config.root/'agent-lifecycle.json').exists()


def test_clean_environment_and_timeout_cleanup(tmp_path, monkeypatch):
    config = configuration(tmp_path, agent_cli='codex', agent_python='/opt/agent/bin/python')
    config.root.mkdir()
    monkeypatch.setenv('SECRET_OPERATOR_ENV', 'hidden')
    workspace = config.root/'agent-workspace'
    environment = session.agent_environment(config, '/opt/codex/bin/codex', workspace, tmp_path/'s')
    assert 'SECRET_OPERATOR_ENV' not in environment
    assert environment['PATH'].startswith('/opt/agent/bin:') and environment['PYTHONDONTWRITEBYTECODE'] == '1'
    assert environment['RAX_MCP_SOCKET'] == str(tmp_path/'s')
    assert environment['PYTHONPATH'] == f'{workspace}:{workspace}/.pylib'
    monkeypatch.setattr(session.shutil, 'which', lambda cli: '/bin/false')
    server = object()
    monkeypatch.setattr(launcher, 'start_robot_service', lambda *a, **kw: server)
    class Agent:
        def wait(self, timeout):
            raise subprocess.TimeoutExpired('codex', timeout)
    agent = Agent()
    monkeypatch.setattr(subprocess, 'Popen', lambda *a, **kw: agent)
    stopped = []
    monkeypatch.setattr(launcher, 'stop', lambda process, **kw: stopped.append(process))
    with pytest.raises(subprocess.TimeoutExpired):
        session.launch(config, {}, ['codex', 'exec', 'read status'], .01)
    assert stopped == [agent, server]


def test_sigterm_reaps_cli_and_frontend_and_records_exit(tmp_path):
    import signal
    import time
    config, path = input_file(tmp_path, 'codex')
    cli = tmp_path/'codex'
    cli.write_text(f'#!{sys.executable}\nimport os, time\nfrom pathlib import Path\n'
                   "Path('code/cli.pid').write_text(str(os.getpid()))\ntime.sleep(60)\n")
    cli.chmod(0o700)
    program = """
from pathlib import Path
from shlex import quote
import subprocess
import sys
from rax.harness import environment as agent_environment, session_launcher
def sync(project, venv, python=None):
    interpreter = venv/'bin/python'
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.write_text(f'#!/bin/sh\\nexec {quote(sys.executable)} "$@"\\n')
    interpreter.chmod(0o755)
    return interpreter
def start(config, deployed, log, **options):
    server = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    (config.root/'frontend.pid').write_text(str(server.pid))
    return server
agent_environment.sync = sync
session_launcher.launcher.start_robot_service = start
session_launcher.main()
"""
    env = {**os.environ, 'PATH': str(tmp_path) + ':' + os.environ['PATH'], 'RAX_SHIP': '0'}
    process = subprocess.Popen([sys.executable, '-c', program, '--config', str(path), '--no-gemini',
                                '--exec-prompt', 'read status'], cwd=launcher.PROJECT, env=env)
    cli_pid = config.root/'agent-workspace/code/cli.pid'
    try:
        deadline = time.monotonic() + 8
        while not cli_pid.exists() and time.monotonic() < deadline and process.poll() is None:
            time.sleep(.02)
        assert cli_pid.exists()
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) == 130
        record = json.loads((config.root/'agent-lifecycle.json').read_text())
        assert record['status'] == 'stopped' and record['returncode'] == 130 and record['finished_at']
        for pid_file in (cli_pid, config.root/'frontend.pid'):
            assert not Path('/proc', pid_file.read_text()).exists()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def test_legacy_configuration_defaults_to_codex_outside_the_checkout(tmp_path, monkeypatch):
    from rax.service.config import Configuration
    from rax.storage_root import artifact_root
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('RAX_ARTIFACT_ROOT')
    assert artifact_root() == tmp_path/'.local/share/rax'
    inputs = {'root': artifact_root()/'sessions/legacy', 'task': 'inspect'}
    assert Configuration.from_dict(inputs).agent_cli == 'codex'
    with pytest.raises(ValueError, match='agent_cli'):
        Configuration.from_dict({**inputs, 'agent_cli': 'other'})


@pytest.fixture
def towel_inputs(tmp_path):
    from tasks.fold_towel.campaign import JOINTS

    config, path = input_file(tmp_path, 'codex')
    station = tmp_path/'station.json'
    wrists = {side: dict(serial=side, file=f'/dev/shm/{side}/wrist.evr') for side in ('left', 'right')}
    station.write_text(json.dumps(dict(campaign_id='launch', wrists=wrists, sensors_file='/dev/shm/joints/live.jsonl',
        temperature_file=str(tmp_path/'temperature.json'), limits_c={k: [55, 50] for k in JOINTS},
        practice=[f'p{i}' for i in range(20)], evaluation=[f'e{i}' for i in range(5)])))
    config = replace(config, robot='evo-v4', towel_station=str(station), towel_profile=str(tmp_path/'robot.yaml'),
                     agent_model='gpt-6.2-astra')
    path.write_text(json.dumps(config.to_dict()))
    return config, path


def test_towel_launcher_astra_and_parent_directory_permissions(towel_inputs, monkeypatch):
    from rax.workspace.setup import Setup

    config, path = towel_inputs
    monkeypatch.setenv('RAX_SHIP', '0')
    args = ['--config', str(path), '--no-gemini', '--prepare-only']
    session.main(args)
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    assert (runtime['model'], runtime['service_tier']) == ('gpt-6.2-astra', 'fast')
    toml = tomllib.loads((config.root/'agent-workspace/.codex/config.toml').read_text())
    fs = toml['permissions']['rax']['filesystem']
    sock = launcher.socket_path(config.root)
    expected_fs = {':minimal': 'read', ':workspace_roots': 'write',
                   '/dev/shm/joints': 'read', str(sock): 'read'}
    if session.codex_runtime_dir():
        expected_fs[str(session.codex_runtime_dir())] = 'read'
    if session.python_runtime_dir(config.root/'agent-workspace'):
        expected_fs[str(session.python_runtime_dir(config.root/'agent-workspace'))] = 'read'
    for gpu_path in session.gpu_sandbox_paths():
        expected_fs[str(gpu_path)] = 'read'
    assert fs == expected_fs
    assert '/dev/shm/left' not in fs and '/dev/shm/right' not in fs
    assert toml['permissions']['rax']['network'] == {
        'enabled': True, 'unix_sockets': {str(sock): 'allow'}, 'domains': {}}
    assert toml['web_search'] == 'disabled'
    assert toml['mcp_servers']['robot']['default_tools_approval_mode'] == 'approve'
    assert {'towel_reset_start', 'towel_reset_finish'} <= set(Setup.from_config(config).tools)


def test_towel_launcher_rejects_unknown_model(towel_inputs):
    _, path = towel_inputs
    with pytest.raises(ValueError, match='requires an allowed model'):
        session.main(['--config', str(path), '--no-gemini', '--prepare-only', '--model', 'other'])


def test_towel_launcher_supports_gemini_neon_and_allow_network(towel_inputs, monkeypatch):
    config, path = towel_inputs
    monkeypatch.setenv('RAX_SHIP', '0')
    neon_cfg = replace(config, agent_cli='agy', agent_model='gemini-4-neon-high',
                       agent_effort='high', allow_network=True)
    path.write_text(json.dumps(neon_cfg.to_dict()))
    session.main(['--config', str(path), '--no-gemini', '--prepare-only'])
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    assert (runtime['cli'], runtime['model'], runtime['effort']) == ('agy', 'gemini-4-neon-high', 'high')
    toml = tomllib.loads((config.root/'agent-workspace/.codex/config.toml').read_text())
    assert toml['permissions']['rax']['network']['enabled'] is True
    assert 'domains' not in toml['permissions']['rax']['network']
    assert 'web_search' not in toml


@pytest.mark.parametrize('profile', [None, 'robot.yaml'])
def test_station_requires_absolute_profile(towel_inputs, profile):
    config, _ = towel_inputs
    with pytest.raises(ValueError, match='absolute towel_profile'):
        replace(config, towel_profile=profile)


@pytest.mark.parametrize('args,reason', [
    (['--policy-execute'], '--policy-execute and --policy-episodes require --run-policy'),
    (['--policy-episodes', '2'], '--policy-execute and --policy-episodes require --run-policy'),
    (['--run-policy', 'bundle.json', '--policy-episodes', '0'], '--policy-episodes must be >= 1'),
])
def test_launcher_rejects_invalid_run_policy_args(towel_inputs, capsys, args, reason):
    _, path = towel_inputs
    with pytest.raises(SystemExit) as invalid:
        session.main(['--config', str(path), *args])
    assert invalid.value.code == 2
    assert reason in capsys.readouterr().err


def test_codex_gpu_sandbox_and_vision_models_paths(tmp_path, monkeypatch):
    models = tmp_path/'vision-models'
    models.mkdir()
    monkeypatch.setenv('RAX_VISION_MODELS_DIR', str(models))
    paths = session.gpu_sandbox_paths()
    assert models.resolve() in paths
    env = session.agent_env.gpu_environment()
    assert env['RAX_VISION_MODELS_DIR'] == str(models.resolve())
    for key in ('CUDA_HOME', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH', 'RAX_VISION_MODELS_DIR'):
        assert key in session.SHELL_ENV_ALLOWLIST
    settings = session.codex_settings(tmp_path/'robot.sock')
    assert settings['permissions.rax.filesystem'][json.dumps(str(models.resolve()))] == '"read"'


def test_python_sandbox_grant_uses_the_session_manifest(tmp_path):
    workspace = tmp_path / 'agent-workspace'
    workspace.mkdir()
    base = tmp_path / 'host-runtime'
    base.mkdir()
    (tmp_path / 'workspace-manifest.json').write_text(json.dumps({'python_base': str(base)}))
    assert session.python_runtime_dir(workspace) == base


def test_neon_included_quota_only_with_host_key_and_legacy_resume(tmp_path, monkeypatch):
    config, path = input_file(tmp_path, 'agy')
    args = session.build_parser().parse_args(['--config', str(path)])
    key = tmp_path/'openrouter.key'
    key.touch(mode=0o600)
    monkeypatch.setattr(launcher, 'DEFAULT_GEMINI_KEY', key)
    prohibited = ('GEMINI_API_KEY', 'AGY_ADC_AUTH', 'GOOGLE_GEMINI_BASE_URL', 'GOOGLE_CLOUD_PROJECT', 'OPENROUTER_API_KEY')
    for var in prohibited:
        monkeypatch.setenv(var, 'test-value')

    session.prepare(config, args)
    ws = config.root/'agent-workspace'
    env = session.agent_environment(config, '/bin/agy', ws, tmp_path/'mock-socket')
    assert env['HOME'] == os.environ['HOME'] and set(prohibited).isdisjoint(env)
    skill = ws/'.agents/skills/gemini'
    private = config.root/'session-runtime.json'
    for phase in ('new', 'legacy'):
        if phase == 'legacy':
            saved = json.loads(private.read_text())
            del saved['gemini_api_opt_in']
            saved['gemini_key_file'] = str(key)
            private.write_text(json.dumps(saved))
            session.prepare(config, args, reattach=True)
        saved = json.loads(private.read_text())
        assert saved['gemini_key_file'] is None and saved['gemini_api_opt_in'] is False
        assert 'gemini_generate' not in json.loads((ws/'MCP_CONTRACT.json').read_text())['tools']
        instructions = (skill/'SKILL.md').read_text()
        assert 'included quota' in instructions.lower() and 'gemini_generate' not in instructions
        assert not (skill/'scripts/vlm.py').exists() and not (skill/'references/api.md').exists()
