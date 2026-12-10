"""Operator dashboard against a temporary artifact root; launches are mocked."""
from contextlib import ExitStack
import fcntl
from itertools import count
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from rax.robots.evo_v4 import run_binding
import pytest

from conftest import running_http_server
from rax.dashboard import sessions as sessions_module
from rax.dashboard.server import COOKIE, make_server
from rax.dashboard.sessions import Sessions
from rax.service.config import Configuration
from rax.operator import arming

PROJECT = Path(__file__).resolve().parents[2]


@pytest.fixture
def bind_evo_run(tmp_path):
    runtime = tmp_path/'evo-runtime'
    runtime.mkdir(mode=0o700)
    run_ids = count()
    with ExitStack() as resources:
        def bind(*roots):
            run = runtime/f'motion-run-{next(run_ids):06d}'
            run.mkdir(mode=0o700)
            owner = resources.enter_context((run/'owner').open('wb'))
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for root in roots:
                run_binding.bind_evo_run(root, runtime/'evo.sock', run.name)

        yield bind


@pytest.fixture
def dashboard(artifact_root):
    # A launcher stand-in that just sleeps, so launches never start a model or a robot service.
    sleeper = [sys.executable, '-c', 'import sys, time; time.sleep(60)']
    sessions = Sessions(project=PROJECT, launcher=sleeper)
    server, token = make_server('127.0.0.1', 0, sessions=sessions, token='test-token')
    with running_http_server(server):
        yield f'http://127.0.0.1:{server.server_address[1]}', token, sessions
    for root in sessions.roots():
        record = sessions_module.read_json(root/'dashboard-launch.json')
        if record:
            try:
                os.killpg(record['pgid'], 9)
            except ProcessLookupError:
                pass


def call(base, path, body=None, token='test-token', headers=None):
    data = None if body is None else json.dumps(body).encode()
    all_headers = {'Content-Type': 'application/json', **({'X-Operator-Token': token} if token else {}),
                   **(headers or {})}
    request = Request(base + path, data=data, method='POST' if body is not None else 'GET', headers=all_headers)
    try:
        with urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read() or b'{}')
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b'{}')


def configure(base, task='fold_towel'):
    status, value = call(base, '/api/configure', {'task': task, 'task_text': 'Fold the towel in half.'})
    assert status == 200, value
    return value


def test_auth_required(dashboard):
    base, token, _ = dashboard
    assert call(base, '/api/sessions', token=None)[0] == 401
    assert call(base, '/api/sessions', token='wrong')[0] == 401
    assert call(base, '/api/disarm-all', {}, token=None)[0] == 401
    with pytest.raises(HTTPError) as error:
        urlopen(base + '/', timeout=5)
    assert error.value.code == 401


def test_token_url_sets_cookie(dashboard):
    base, token, _ = dashboard

    class NoRedirect(__import__('urllib.request').request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    opener = __import__('urllib.request').request.build_opener(NoRedirect)
    with pytest.raises(HTTPError) as error:
        opener.open(base + f'/?token={token}', timeout=5)
    assert error.value.code == 303
    cookie = error.value.headers['Set-Cookie']
    assert cookie.startswith(f'{COOKIE}={token}') and 'HttpOnly' in cookie and 'SameSite=Strict' in cookie
    with urlopen(Request(base + '/', headers={'Cookie': f'{COOKIE}={token}'}), timeout=5) as response:
        assert b'Robot Operator' in response.read()


def test_post_requires_json_content_type(dashboard):
    base, token, _ = dashboard
    status, value = call(base, '/api/disarm-all', {}, headers={'Content-Type': 'application/x-www-form-urlencoded'})
    assert status == 400 and 'application/json' in value['error']


def test_configure_and_list(dashboard, artifact_root):
    base, token, _ = dashboard
    from rax.service.harnesses import dashboard_options

    status, options = call(base, '/api/options')
    assert status == 200 and options == dashboard_options()
    index_html = (PROJECT / 'rax/dashboard/static/index.html').read_text()
    for hardcoded in ('gpt-6.2-sol', 'gpt-6.2-astra', 'gemini-4-neon-high', 'claude-opus-5-5', 'Qwen/Qwen3.5-4B'):
        assert hardcoded not in index_html

    value = configure(base)
    config = json.loads(Path(value['config_path']).read_text())
    assert config['agent_cli'] == 'codex' and config['agent_effort'] == 'xhigh' and config['agent_provider'] == 'claude-login'
    assert config['task'] == 'fold_towel' and config['observation_profile'] == 'rgb-only'
    assert config['robot'] == 'evo-v4'
    assert value['commands']['interactive'].endswith(f"--config {value['config_path']}")
    assert '--non-interactive' in value['commands']['headless']
    status, listing = call(base, '/api/sessions')
    assert status == 200 and [s['id'] for s in listing['sessions']] == [value['id']]
    session = listing['sessions'][0]
    assert session['status'] == 'configured' and session['running'] is False
    assert session['motion']['armed'] is False and session['usage']['calls'] == 0
    assert call(base, '/api/configure', {'task': '../evil'})[0] == 400


def test_arm_requires_confirmation_and_disarm_clears_arming(dashboard, bind_evo_run):
    base, token, sessions = dashboard
    session_id = configure(base)['id']
    status, value = call(base, f'/api/session/{session_id}/arm', {})
    assert status == 403 and 'emergency stop' in value['error']
    assert call(base, f'/api/session/{session_id}/arm', {'estop_confirmed': 'yes'})[0] == 403
    bind_evo_run(sessions.root(session_id))
    status, value = call(base, f'/api/session/{session_id}/arm', {'estop_confirmed': True, 'minutes': 30})
    assert status == 200 and value['armed'] is True and value['until'] is not None
    status, value = call(base, f'/api/session/{session_id}/disarm', {})
    assert status == 200 and value['motion']['armed'] is False


def test_disarm_all(dashboard, bind_evo_run):
    base, token, sessions = dashboard
    first, second = configure(base, 'a')['id'], configure(base, 'b')['id']
    bind_evo_run(sessions.root(first), sessions.root(second))
    for session_id in (first, second):
        call(base, f'/api/session/{session_id}/arm', {'estop_confirmed': True})
    status, value = call(base, '/api/disarm-all', {})
    assert status == 200 and sorted(value['disarmed']) == sorted([first, second])
    assert all(not arming.read(root)['armed'] for root in sessions.roots())


@pytest.mark.parametrize('failure', ['malformed binding', 'wrong binding shape', 'write denied'])
def test_disarm_all_continues_to_live_evo_run(dashboard, bind_evo_run, monkeypatch, failure):
    base, _, sessions = dashboard
    for task in ('a', 'b'):
        configure(base, task)
    failed, live = sessions.roots()
    if failure == 'write denied':
        bind_evo_run(failed)
        arming.write(failed, True)
        write = arming.write

        def deny_one_session(root, armed, **kwargs):
            if root == failed:
                raise PermissionError('grant write denied')
            return write(root, armed, **kwargs)

        monkeypatch.setattr(arming, 'write', deny_one_session)
    else:
        operator = failed/'operator'
        operator.mkdir(exist_ok=True)
        (operator/'evo-run.json').write_text('{' if failure == 'malformed binding' else '[]')

    bind_evo_run(live)
    arming.write(live, True)
    assert arming.read(live)['armed'] is True
    status, value = call(base, '/api/disarm-all', {})
    assert status == 200 and value['disarmed'] == [live.name]
    assert set(value['failures']) == {failed.name}
    assert arming.read(live)['armed'] is False


def test_operator_controls_in_a_mixed_session_directory(dashboard):
    base, _, sessions = dashboard
    evo = sessions.root(configure(base)['id'])
    other = sessions.base/'other'
    other.mkdir()
    (other/'operator-input.json').write_text('{"robot":"retired"}')
    future = (evo/'operator-input.json').stat().st_mtime + 60
    os.utime(other/'operator-input.json', (future, future))

    def cli(command):
        return subprocess.run([sys.executable, '-m', 'rax.operator.controls', command], capture_output=True, text=True,
                              env=dict(os.environ), start_new_session=True)

    assert sessions.roots() == [evo]
    assert call(base, '/api/session/other/arm', {'estop_confirmed': True})[0] == 404
    # With no controlling terminal, the CLI prints its selection but cannot confirm arming.
    selected = cli('arm')
    assert selected.stdout.strip() == f'session: {evo.name}'
    assert selected.returncode != 0 and not arming.arm_file(other).exists()
    (evo/'operator-input.json').write_text('{}')
    assert 'no Evo v4 sessions' in cli('arm').stderr
    with pytest.raises(PermissionError):
        arming.arm_evo_session(evo)

    for disarm in ('dashboard', 'cli'):
        arming.write(other, True)
        if disarm == 'dashboard':
            assert call(base, '/api/disarm-all', {})[0] == 200
        else:
            assert cli('disarm').returncode == 0
        assert not arming.read(other)['armed']


def test_launch_refused_while_another_runs(dashboard, monkeypatch):
    base, token, sessions = dashboard
    monkeypatch.setattr(sessions_module, 'is_launcher', lambda pid: True)  # the stand-in is not the launcher
    first, second = configure(base, 'a')['id'], configure(base, 'b')['id']
    status, value = call(base, f'/api/session/{first}/launch', {})
    assert status == 200 and value['pid'] > 0
    status, listing = call(base, '/api/sessions')
    assert listing['running'] == [first]
    status, value = call(base, f'/api/session/{second}/launch', {})
    assert status == 409 and 'one robot' in value['error']
    status, value = call(base, f'/api/session/{first}/stop', {})
    assert status == 200
    record = json.loads((sessions.root(first)/'dashboard-launch.json').read_text())
    for _ in range(100):
        if not sessions_module.pid_alive(record['pid']):
            break
        __import__('time').sleep(0.05)
    assert not sessions_module.pid_alive(record['pid'])


def test_resume_needs_a_previous_launch(dashboard):
    base, token, _ = dashboard
    session_id = configure(base)['id']
    status, value = call(base, f'/api/session/{session_id}/resume', {})
    assert status == 409 and 'never launched' in value['error']


def test_robot_reports_evo_telemetry_availability(dashboard):
    base, _, _ = dashboard
    status, value = call(base, '/api/robot')
    assert status == 200 and value['kind'] == 'evo-v4'
    assert value['ok'] is False and 'no telemetry' in value['error']


def test_frames_and_activity(dashboard):
    base, token, sessions = dashboard
    session_id = configure(base)['id']
    root = sessions.root(session_id)

    def capture(frame_id, stamp, *, missing=None, ok=True):
        frame = root/'agent-workspace/runtime/frames'/frame_id
        frame.mkdir(parents=True)
        cameras = {}
        for camera in ('base', 'left_arm', 'right_arm'):
            cameras[camera] = {'capture_us': stamp}
            if camera != missing:
                (frame/f'{camera}.jpg').write_bytes(b'\xff\xd8jpeg')
        (frame/'meta.json').write_text(json.dumps({'ok': ok, 'cameras': cameras}))
        return frame

    frame = capture('a'*32, 2_000_000)
    # A historical reading retrieved later has a newer wrist image but an older base image.
    older = capture('f'*32, 1_998_000)
    meta = json.loads((older/'meta.json').read_text())
    meta['cameras']['left_arm']['capture_us'] = 2_010_000
    (older/'meta.json').write_text(json.dumps(meta))
    capture('b'*32, 3_000_000, missing='right_arm')
    capture('c'*32, 4_000_000, ok=False)
    (capture('d'*32, 5_000_000)/'meta.json').unlink()
    status, value = call(base, f'/api/session/{session_id}/frame')
    assert status == 200 and value['frame'] == {
        'frame_id': frame.name, 'time': 2, 'cameras': ['base', 'left_arm', 'right_arm'], 'count': 2,
        'depth_cameras': [], 'complete': True}
    with urlopen(Request(base + f'/api/session/{session_id}/frame/{frame.name}/base.jpg',
                         headers={'X-Operator-Token': token}), timeout=5) as response:
        assert response.read() == b'\xff\xd8jpeg'
    assert call(base, f'/api/session/{session_id}/frame/..%2F..%2Fx/base.jpg')[0] in (400, 404)
    transcript = root/'claude-home/projects/-ws/abc.jsonl'
    transcript.parent.mkdir(parents=True)
    transcript.write_text('\n'.join(json.dumps(e) for e in [
        {'type': 'assistant', 'timestamp': 't1', 'message': {'content': [
            {'type': 'text', 'text': 'Looking at the scene.'},
            {'type': 'tool_use', 'name': 'mcp__robot__evo_observe', 'input': {}}]}},
        {'type': 'user', 'timestamp': 't2', 'message': {'content': [
            {'type': 'tool_result', 'content': [{'type': 'text', 'text': '{"frame_id": "x"}'}, {'type': 'image'}]}]}},
    ]) + '\n')
    (root/'mcp.jsonl').write_text(json.dumps({'time': 1.0, 'event': 'mcp_request', 'tool': 'evo_observe',
                                              'call_id': 'c', 'arguments': {}}) + '\n')
    status, value = call(base, f'/api/session/{session_id}/activity')
    kinds = [e['kind'] for e in value['transcript']]
    assert kinds == ['assistant', 'tool_call', 'tool_result']
    assert value['transcript'][1]['name'] == 'mcp__robot__evo_observe'
    assert '[image]' in value['transcript'][2]['text']
    assert value['mcp'][0]['tool'] == 'evo_observe'
    assert call(base, '/api/session/nope/activity')[0] == 404


def test_evo_telemetry_socket(tmp_path, monkeypatch):
    from rax.dashboard.telemetry import EvoTelemetry
    from test_evo_v4_backend import service
    from test_evo_health_check import EvoFixture
    fixture = EvoFixture()
    with service(tmp_path, lambda r: fixture.read(r['method'], **r['params'])) as (backend, received):
        monkeypatch.setenv('EVO_AGENT_SOCKET', backend.options['control_socket'])
        snapshot = EvoTelemetry().snapshot()
        assert snapshot['kind'] == 'evo-v4' and snapshot['ok'] and snapshot['joint_count'] == 1
        assert snapshot['depth_cameras'] == ['left_arm'] and not snapshot['armed']
        assert [(r['method'], r['session_id']) for r in received] == [('status', None), ('capabilities', None)]


def test_evo_telemetry_missing_socket(tmp_path):
    from rax.dashboard.telemetry import EvoTelemetry
    report = EvoTelemetry(tmp_path/'missing.sock').snapshot()
    assert report['kind'] == 'evo-v4' and report['ok'] is False and report['error']


def test_configured_cli_partial_frame_and_depth(tmp_path):
    sessions = Sessions(project=PROJECT)
    session_id = sessions.configure({'task': 'inspect', 'cli': 'agy', 'observation_profile': 'rgb-only',
                                     'control_socket': '/operator/evo.sock'})['id']
    root = sessions.root(session_id)
    config = Configuration.load(root/'operator-input.json')
    assert config.backend_options['control_socket'] == '/operator/evo.sock'
    assert config.agent_cli == 'agy' and config.observation_profile == 'rgb-only' and config.agent_effort == 'high'
    summary = sessions.summary(root)
    assert summary['cli'] == 'agy' and summary['model'] == 'gemini-4-neon-high'
    assert 'scripts/rax start --config' in sessions.commands(root)['resume'] and '--resume' in sessions.commands(root)['resume']
    for ident, stamp in [('aa', 100), ('bb', 200)]:
        frame = sessions.frames_dir(root)/ident
        frame.mkdir(parents=True)
        (frame/'base.jpg').touch()
        (frame/'base_depth.png').touch()
        (frame/'right_arm.jpg').touch()
        (frame/'meta.json').write_text(json.dumps({'ok': False, 'errors': {'left_arm': 'unavailable'},
                                                   'cameras': {'base': {'capture_us': stamp},
                                                               'right_arm': {'capture_us': True}}}))
    preview = sessions.latest_frame(session_id)
    assert preview == {'frame_id': 'bb', 'time': .0002, 'complete': False, 'count': 2,
                       'cameras': ['base'], 'missing': ['left_arm', 'right_arm'], 'depth_cameras': ['base']}
    for ident, stamps in [('cc', [90, 100, 110]), ('dd', [91, 92, 93])]:
        frame = sessions.frames_dir(root)/ident
        frame.mkdir()
        cameras = {}
        for name, stamp in zip(sessions_module.CAMERAS, stamps):
            (frame/f'{name}.jpg').touch()
            cameras[name] = {'capture_us': stamp}
        (frame/'left_arm_depth.png').touch()
        (frame/'meta.json').write_text(json.dumps({'cameras': cameras}))
    preview = sessions.latest_frame(session_id)
    assert preview['complete'] and preview['frame_id'] == 'dd' and preview['time'] == .000091
    assert preview['depth_cameras'] == ['left_arm'] and preview['count'] == 2
    (root/'agy.log').write_text('session started\n')
    assert sessions.activity(session_id)['agy_log'] == ['session started']


def test_telemetry_uses_only_read_calls(monkeypatch, tmp_path):
    from rax.dashboard import telemetry
    calls = []
    def read(client, method):
        calls.append(method)
        assert not hasattr(client, 'lease') and client.options['socket_timeout_s'] == .5
        if method == 'status':
            return {'state': {'positions': {'j': .1}}, 'armed': False, 'feedback_fresh': True,
                    'recording': True, 'owner': None, 'active_action': None}
        return {'robot': 'evo-v4', 'depth': False, 'depth_cameras': [], 'simulated': True}
    monkeypatch.setattr(telemetry.EvoReader, 'read', read)
    assert telemetry.EvoTelemetry(tmp_path/'evo.sock').snapshot()['positions'] == {'j': .1}
    assert calls == ['status', 'capabilities']
