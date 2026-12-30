"""Host-run native Claude Code launcher: workspace confinement, sandbox, credentials and resume."""
import json
from pathlib import Path

import pytest

from conftest import configuration
from rax.harness import launcher

pytestmark = pytest.mark.usefixtures('mock_uv_sync')


@pytest.fixture
def deployed(tmp_path):
    binary = tmp_path/'bin/claude'
    binary.parent.mkdir()
    binary.write_text('')
    config = configuration(tmp_path, agent_cli='claude', subagents=0)
    return config, launcher.deploy(config, claude=binary)


def test_deploy_builds_the_workspace_and_private_session_files(deployed):
    config, d = deployed
    workspace = d['workspace']
    assert (workspace/'AGENTS.md').is_file() and (workspace/'CLAUDE.md').read_text() == '@AGENTS.md\n'
    assert (workspace/'.claude/skills').resolve() == (workspace/'.agents/skills').resolve()
    assert 'Stack the red cup' in (workspace/'TASK.md').read_text()
    assert (workspace/'api/runtime.py').is_file()
    for name in ('configuration.json', 'session-runtime.json'):
        assert (config.root/name).stat().st_mode & 0o077 == 0
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    assert runtime['cli'] == 'claude' and runtime['session_id']
    assert not list(workspace.rglob('*.key'))
    # the persistent skill library: cloned on the session's own branch, outside the read-only skills
    clone = workspace/'skill-library'
    assert (clone/'.git').is_dir() and (clone/'INDEX.md').is_file()
    manifest = json.loads((config.root/'workspace-manifest.json').read_text())
    assert manifest['skill_library']['branch'] == f'session/{config.root.name}'
    assert (workspace/'.agents/skills/continual-learning/SKILL.md').is_file()
    assert 'skill_library_merge' in (workspace/'MCP_SESSION.md').read_text()


def test_settings_confine_tools_to_the_workspace_and_sandbox_bash(deployed):
    config, d = deployed
    settings = json.loads((d['claude_home']/'settings.json').read_text())
    workspace = str(d['workspace'])
    permissions, sandbox = settings['permissions'], settings['sandbox']
    assert permissions['defaultMode'] == 'dontAsk'
    assert f'Edit(/{workspace}/**)' in permissions['allow'] and 'mcp__robot' in permissions['allow']
    assert 'Agent' not in permissions['allow'] and 'WebFetch' not in permissions['allow']
    assert 'WebFetch' in permissions['deny'] and 'WebSearch' in permissions['deny']
    assert sandbox['enabled'] and sandbox['failIfUnavailable'] and not sandbox['allowUnsandboxedCommands']
    assert sandbox['filesystem']['allowWrite'] == [workspace]
    denied = sandbox['filesystem']['denyRead']
    for protected in (launcher.PROJECT, Path.home()/'.claude', Path.home()/'.ssh', Path.home()/'.config/rax',
                      config.root/'session-runtime.json', config.root/'mcp.jsonl'):
        assert str(protected) in denied
        assert f'Read(/{protected})' in permissions['deny']
    assert sandbox['network'] == {'allowAllUnixSockets': True, 'allowLocalBinding': False, 'allowedDomains': [],
                                  'deniedDomains': []}
    net_settings = launcher.settings(
        configuration(config.root.parent, subagents=0, allow_network=True),
        d['workspace'], d['socket'],
    )
    assert 'WebFetch' in net_settings['permissions']['allow'] and 'WebFetch' not in net_settings['permissions']['deny']
    assert net_settings['sandbox']['network']['allowedDomains'] == ['*']
    for hidden in ('/run/docker.sock', '/var/run/docker.sock', f'/run/user/{launcher.UID}'):
        assert hidden in denied  # Unix sockets that would bypass the robot service.
    assert settings['env']['RAX_MCP_SOCKET'] == str(d['socket'])
    assert settings['env']['PYTHONPATH'] == str(workspace)
    assert settings['env']['VIRTUAL_ENV'] == str(Path(workspace)/'.venv')
    assert len(str(d['socket'])) < 100


def test_site_paths_that_reach_the_robot_are_protected(tmp_path, monkeypatch):
    """The operator lists robot-controller checkouts and SDK environments in RAX_PROTECTED_PATHS."""
    stacks = [tmp_path/'controller-checkout', tmp_path/'vendor-sdk-env']
    monkeypatch.setenv('RAX_PROTECTED_PATHS', ':'.join(map(str, stacks)) + ':')
    config = configuration(tmp_path)
    settings = launcher.settings(config, config.root/'agent-workspace', tmp_path/'robot.sock')
    for stack in stacks:
        assert str(stack) in settings['sandbox']['filesystem']['denyRead']
        assert f'Read(/{stack}/**)' in settings['permissions']['deny']
    monkeypatch.setenv('RAX_PROTECTED_PATHS', 'relative/sdk')
    with pytest.raises(ValueError, match='absolute paths'):
        launcher.settings(config, config.root/'agent-workspace', tmp_path/'robot.sock')


def test_unsafe_defaults_are_reported(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv('RAX_PROTECTED_PATHS', raising=False)
    monkeypatch.delenv('RAX_AGENT_PYTHON', raising=False)
    launcher.warn_unsafe_defaults(configuration(tmp_path))
    warnings = capsys.readouterr().err
    assert 'RAX_PROTECTED_PATHS is empty' in warnings
    monkeypatch.setenv('RAX_PROTECTED_PATHS', str(tmp_path/'sdk'))
    launcher.warn_unsafe_defaults(configuration(tmp_path, agent_python='/opt/agent/bin/python'))
    assert capsys.readouterr().err == ''


def test_agent_python_comes_from_the_session_configuration(tmp_path):
    default = configuration(tmp_path/'a')
    assert launcher.agent_python(default) == Path(launcher.sys.executable).parent
    chosen = configuration(tmp_path/'b', agent_python='/opt/agent-venv/bin/python')
    assert launcher.agent_python(chosen) == Path('/opt/agent-venv/bin')
    settings = launcher.settings(chosen, tmp_path/'ws', tmp_path/'s.sock')
    assert settings['env']['PATH'].startswith('/opt/agent-venv/bin:')
    with pytest.raises(ValueError, match='agent_python'):
        configuration(tmp_path/'c', agent_python='relative/python')


def test_mcp_config_bridges_to_the_robot_service_socket(deployed):
    _, d = deployed
    server = json.loads((d['claude_home']/'mcp.json').read_text())['mcpServers']['robot']
    assert server['type'] == 'stdio' and server['args'] == [
        str(launcher.PROJECT/'rax/harness/mcp_bridge.py'), str(d['socket'])]


def test_cli_arguments_and_environment_hold_no_credential(deployed, monkeypatch):
    _, d = deployed
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-do-not-forward')
    args = launcher.claude_arguments(d, prompt='go')
    assert args[:2] == ['-p', '--model'] and args[-2:] == ['--', 'go']
    assert args[args.index('--permission-mode')+1] == 'dontAsk' and 'Agent' in args
    assert args[args.index('--effort')+1] == 'xhigh'
    environment = launcher.agent_environment(d)
    assert environment['HOME'] == str(Path.home())
    assert 'sk-ant' not in json.dumps(environment) + ' '.join(args)


def test_a_used_session_root_is_refused(deployed, tmp_path):
    config, _ = deployed
    with pytest.raises(FileExistsError):
        launcher.deploy(config, claude=tmp_path/'bin/claude')


def test_resume_budget_excludes_usage_waits(tmp_path):
    record = tmp_path/'agent-lifecycle.json'
    record.write_text(json.dumps({'started_at': 100.0, 'finished_at': 400.0, 'usage_wait_seconds': 100.0,
                                  'attempts': [{'started_at': 0.0, 'finished_at': 50.0}]}))
    assert launcher.attempt_seconds(launcher.resumable_lifecycle(record)) == 250.0


def test_agent_python_prefers_the_session_then_the_operator_environment(tmp_path, monkeypatch):
    config = configuration(tmp_path)
    monkeypatch.setenv('RAX_AGENT_PYTHON', '/opt/agent/bin/python')
    assert launcher.agent_python(config) == Path('/opt/agent/bin')
    from dataclasses import replace
    assert launcher.agent_python(replace(config, agent_python='/srv/venv/bin/python')) == Path('/srv/venv/bin')


def _deploy(tmp_path, **overrides):
    binary = tmp_path/'bin/claude'
    binary.parent.mkdir(exist_ok=True)
    binary.write_text('')
    config = configuration(tmp_path, agent_cli='claude', **overrides)
    return config, launcher.deploy(config, claude=binary)


def test_native_subagents_use_provider_model_aliases(tmp_path):
    config, d = _deploy(tmp_path, subagents=2)
    allow = json.loads((d['claude_home']/'settings.json').read_text())['permissions']['allow']
    assert 'Agent' in allow and not (d['claude_home']/'agents').exists()
    env = launcher.agent_environment(d)
    assert not any(key.startswith('ANTHROPIC_DEFAULT_') for key in env)
    assert 'haiku' in (d['workspace']/'AGENTS.md').read_text()


def test_resume_refreshes_the_harness_and_keeps_the_agents_work(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)
    config, d = _deploy(tmp_path, subagents=2)
    workspace, home = d['workspace'], d['claude_home']
    (workspace/'AGENTS.md').write_text('old instructions')
    (workspace/'.agents/skills/old-skill').mkdir()
    (workspace/'memory'/'PROGRESS.md').write_text('my progress')
    (workspace/'code'/'mine.py').write_text('x = 1')
    (home/'agents').mkdir()
    (home/'agents'/'perception-check.md').write_text('stale')
    transcript = launcher.native_transcript(config.root, d['session_id'])
    transcript.parent.mkdir(parents=True)
    transcript.write_text('{}\n')
    redeployed = launcher.redeploy(config, claude=d['claude'])
    assert redeployed['resume_session'] == d['session_id']
    assert 'AGENTS.md' in redeployed['refreshed']
    assert (workspace/'AGENTS.md').read_text() != 'old instructions' and not (workspace/'.agents/skills/old-skill').exists()
    assert (workspace/'.agents/skills/continual-learning/SKILL.md').is_file()
    assert (workspace/'memory'/'PROGRESS.md').read_text() == 'my progress' and (workspace/'code'/'mine.py').is_file()
    assert not (home/'agents'/'perception-check.md').exists()
    assert 'Agent' in json.loads((home/'settings.json').read_text())['permissions']['allow']


def test_host_sign_in_needs_no_relay_or_second_login(tmp_path, monkeypatch):
    profile = tmp_path/'already-signed-in'
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(profile))
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'do-not-forward')
    monkeypatch.setenv('ANTHROPIC_AUTH_TOKEN', 'do-not-forward')
    binary = tmp_path/'claude'
    binary.write_text('')
    config = configuration(tmp_path, agent_cli='claude')
    d = launcher.deploy(config, claude=binary)
    env = launcher.agent_environment(d)
    assert env['CLAUDE_CONFIG_DIR'] == str(profile) and env['HOME'] == str(tmp_path)
    assert not profile.exists() and not any(k.startswith('ANTHROPIC_') for k in env)
    assert not (config.root/'model-relay.json').exists()
    runtime = json.loads((config.root/'session-runtime.json').read_text())
    assert runtime['cli'] == 'claude'
    assert not {'key_file', 'account', 'base_url'} & runtime.keys()
    assert str(profile) in json.loads((d['claude_home']/'settings.json').read_text())['sandbox']['filesystem']['denyRead']
    args = launcher.claude_arguments(d, prompt='offline')
    assert '--strict-mcp-config' in args and '--restricted' in args and '--session-id' in args

    # No robot service or model. Exercise the native launch path with a harmless stand-in.
    binary.write_text('#!/bin/sh\ntest -z "${ANTHROPIC_BASE_URL:-}"\n')
    binary.chmod(0o700)
    monkeypatch.setattr(launcher, 'start_robot_service', lambda *a, **kw: None)
    assert launcher.launch(config, d, prompt='offline', interactive=False) == 0


def test_native_resume_selects_only_this_conversation(tmp_path, monkeypatch):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)
    binary = tmp_path/'claude'
    binary.touch()
    config = configuration(tmp_path, agent_cli='claude')
    d = launcher.deploy(config, claude=binary)
    assert 'CLAUDE_CONFIG_DIR' not in launcher.agent_environment(d)
    transcript = launcher.native_transcript(config.root, d['session_id'])
    transcript.parent.mkdir(parents=True)
    transcript.write_text('{}')
    (transcript.parent/'other.jsonl').write_text('{}')
    resumed = launcher.redeploy(config, claude=binary)
    args = launcher.claude_arguments(resumed, prompt='go')
    assert args[args.index('--resume')+1] == d['session_id']
    revised = launcher.redeploy(config, claude=binary, resume=False, revision=True)
    assert revised['session_id'] != d['session_id'] and revised['resume_session'] is None


def test_launch_prompt_informs_non_interactive_sessions(tmp_path):
    (tmp_path / 'START_PROMPT.md').write_text('Read AGENTS.md.\n')
    assert launcher.launch_prompt(tmp_path, interactive=True) == 'Read AGENTS.md.'
    headless = launcher.launch_prompt(tmp_path, interactive=False)
    assert headless == f'Read AGENTS.md.\n{launcher.NON_INTERACTIVE_PROMPT}'
    assert 'non-interactively' in headless and 'Do not ask questions' in headless
    assert launcher.launch_prompt(tmp_path, interactive=True, resume=True) == launcher.RESUME_PROMPT
    assert launcher.launch_prompt(tmp_path, interactive=False, resume=True) == (
        f'{launcher.RESUME_PROMPT}\n{launcher.NON_INTERACTIVE_PROMPT}'
    )
    assert launcher.launch_prompt(tmp_path, interactive=False, exec_prompt='finish fold') == (
        f'{launcher.NON_INTERACTIVE_PROMPT}\nfinish fold'
    )


@pytest.mark.parametrize('interactive', [True, False])
def test_claude_launch_forwards_interactive_flag_to_robot_service(tmp_path, monkeypatch, interactive):
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)
    binary = tmp_path / 'claude'
    binary.write_text('#!/bin/sh\nexit 0\n')
    binary.chmod(0o700)
    config = configuration(tmp_path / f'run-{interactive}', agent_cli='claude')
    d = launcher.deploy(config, claude=binary)
    seen = []

    def fake_start(cfg, deployed, log, **kwargs):
        seen.append(dict(deployed))
        return None

    monkeypatch.setattr(launcher, 'start_robot_service', fake_start)
    assert launcher.launch(config, d, prompt='go', interactive=interactive) == 0
    assert seen and seen[-1]['interactive'] is interactive
