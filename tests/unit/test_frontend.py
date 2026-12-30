"""The robot service MCP: tool listing, dispatch, audit, uncertainty and the socket transport."""
import json
from pathlib import Path
import socket
import threading

import pytest

from conftest import configuration, frontend


def text(result):
    return json.loads(result['content'][0]['text'])


def test_tools_are_status_plus_backend_tools(tmp_path):
    f = frontend(tmp_path)
    try:
        names = [t['name'] for t in f.tools()]
        assert names == ['status', 'request_operator', 'mock_observe', 'mock_move']  # No Gemini without a key.
        status = text(f.call('status', {}))
        assert status['task'] == 'stack_cups' and status['robot_status']['robot'] == 'mock'
        assert 'control_uncertain' not in status
    finally:
        f.close()


def test_stdio_recovers_from_invalid_json_and_uses_session_dispatch(tmp_path):
    from io import StringIO

    f = frontend(tmp_path)
    reader = StringIO('invalid\n{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
                      '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"status"}}\n')
    writer = StringIO()
    try:
        f.serve(reader, writer)
        invalid, status = map(json.loads, writer.getvalue().splitlines())
        assert invalid['error']['code'] == -32700
        assert status['id'] == 7 and text(status['result'])['robot_status']['robot'] == 'mock'
    finally:
        f.close()


def test_default_evo_frontend_has_no_task_plugin(tmp_path):
    from types import SimpleNamespace
    from rax.service.frontend import Frontend
    from rax.robots.evo_v3.backend import EvoV3Backend

    config = SimpleNamespace(root=tmp_path, robot='evo-v3', task='inspect', agent_cli='codex',
                             backend_options={}, observation_profile='rgbd', subagents=0)
    frontend = Frontend(SimpleNamespace(config=config, close=lambda: None), EvoV3Backend(config))
    try:
        assert frontend.plugin is None
        assert 'towel_reset_start' not in {t['name'] for t in frontend.tools()}
    finally:
        frontend.close()


def test_validation_failure_moves_nothing_and_reports_the_whole_reason(tmp_path):
    f = frontend(tmp_path)
    try:
        reply = f.call('mock_move', {'position': [5, 0, 0]})
        error = text(reply)['error']
        assert reply['isError'] and error['stage'] == 'validation' and error['reason']
        assert set(error) == {'type', 'operation', 'stage', 'reason'}  # no labels, no generic hints
        assert 'Traceback' not in error['reason']  # an expected refusal needs no traceback
        assert f.backend.position == [0.0, 0.0, 0.0]
        assert text(f.call('mock_move', {'position': [0.1, 0.2, 0.3]})) == {'position': [0.1, 0.2, 0.3]}
    finally:
        f.close()


def test_an_unexpected_error_reaches_the_agent_whole_with_its_traceback(tmp_path):
    f = frontend(tmp_path)
    original = f.backend.call
    def broken(name, arguments):
        raise RuntimeError('This stream is expired')
    try:
        f.backend.call = broken
        error = text(f.call('mock_move', {'position': [0.1, 0, 0]}))['error']
        assert error['type'] == 'RuntimeError' and error['reason'].startswith('This stream is expired')
        assert 'Traceback (innermost last)' in error['reason'] and 'in broken' in error['reason']
        assert str(Path(__file__).parent) not in error['reason'] and 'control_uncertain' not in error  # no host dirs
        f.backend.call = original  # nothing is locked afterwards
        assert 'control_uncertain' not in text(f.call('mock_observe', {}))
        assert text(f.call('mock_move', {'position': [0, 0, 0]})) == {'position': [0, 0, 0]}
    finally:
        f.close()


def test_unknown_tools_and_bad_arguments_are_refused(tmp_path):
    f = frontend(tmp_path)
    try:
        assert f.call('unknown_robot_tool', {})['isError']
        assert f.call('status', {'x': 1})['isError']
        assert f.call('mock_move', [1, 2])['isError']
        assert f.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'resources/list'})['error']
    finally:
        f.close()


def test_every_call_is_audited(tmp_path):
    f = frontend(tmp_path)
    try:
        f.call('mock_move', {'position': [0.1, 0, 0]})
        f.call('mock_move', {'position': [9, 0, 0]})
    finally:
        f.close()
    events = [json.loads(line) for line in (configuration(tmp_path).root/'mcp.jsonl').read_text().splitlines()]
    assert [e['event'] for e in events] == ['mcp_request', 'mcp_result', 'mcp_request', 'mcp_error']


@pytest.mark.parametrize('name', ['status', 'gemini_generate', 'request_operator', 'skill_library_merge'])
def test_backend_tools_may_not_shadow_harness_tools(tmp_path, name):
    from rax.service.frontend import Frontend
    from rax.service.session import Session

    class Shadow:
        def tools(self):
            return [{'name': name, 'description': '', 'inputSchema': {'type': 'object'}}]
    config = configuration(tmp_path)
    session = Session(config)
    try:
        with pytest.raises(ValueError, match='harness tool names'):
            Frontend(session, Shadow())
    finally:
        session.close()


@pytest.mark.parametrize('name', ['plugin_start', 'plugin_finish'])
def test_backend_tools_may_not_shadow_active_plugin_tools(tmp_path, name, monkeypatch):
    from rax.service.frontend import Frontend
    from rax.service.plugins import TaskPlugin
    from rax.service.session import Session

    class FakePlugin(TaskPlugin):
        def tools(self):
            return [
                {'name': 'plugin_start', 'description': '', 'inputSchema': {'type': 'object'}},
                {'name': 'plugin_finish', 'description': '', 'inputSchema': {'type': 'object'}},
            ]

    class Shadow:
        def tools(self):
            return [{'name': name, 'description': '', 'inputSchema': {'type': 'object'}}]
    monkeypatch.setattr('rax.service.frontend.load_task_plugin', lambda cfg, b: FakePlugin())
    config = configuration(tmp_path)
    session = Session(config)
    try:
        with pytest.raises(ValueError, match='harness tool names'):
            Frontend(session, Shadow())
    finally:
        session.close()


def test_socket_serves_the_agent_cli_bridge_and_python_scripts(tmp_path, monkeypatch):
    from sdk.runtime import Context
    f = frontend(tmp_path)
    path = tmp_path/'mcp.sock'
    stop = threading.Event()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        listener.listen(16)
        server = threading.Thread(target=f.serve_socket, args=(listener,), kwargs={'stop': stop}, daemon=True)
        server.start()
        try:
            monkeypatch.setenv('RAX_MCP_SOCKET', str(path))
            with Context() as first, Context() as second:
                first.call('mock_move', position=[0.2, 0, 0])
                assert second.value('mock_observe') == {'position': [0.2, 0.0, 0.0]}
                with pytest.raises(RuntimeError, match='MCP tool failed'):
                    second.call('mock_move', position=[3, 0, 0])
                tools = first.request('tools/list', {})['tools']
                assert [t['name'] for t in tools][0] == 'status'
        finally:
            stop.set()
            server.join(timeout=5)
            f.close()


def test_request_operator_waits_for_the_reply(tmp_path):
    from rax.service import requests as operator
    f = frontend(tmp_path)
    root = f.s.config.root

    def answer():
        for _ in range(100):
            waiting = operator.pending(root)
            if waiting:
                operator.reply(root, waiting[0]['id'], 'cubes are back in place')
                return
            threading.Event().wait(0.05)
    helper = threading.Thread(target=answer)
    helper.start()
    try:
        value = text(f.call('request_operator', {'kind': 'reset', 'message': 'red cube fell off', 'timeout_s': 30}))
        helper.join()
        assert value['status'] == 'answered' and value['reply'] == 'cubes are back in place'
        assert value['robot_status']['robot'] == 'mock' and operator.pending(root) == []
        error = text(f.call('request_operator', {'kind': 'coffee', 'message': 'x'}))['error']
        assert error['stage'] == 'validation'
    finally:
        f.close()


def test_request_operator_interactive_hands_off_to_chat_without_blocking(tmp_path):
    from rax.robots.mock import MockBackend
    from rax.service import requests as operator
    from rax.service.frontend import Frontend
    from rax.service.session import Session

    config = configuration(tmp_path / 'interactive')
    f = Frontend(Session(config), MockBackend(config), interactive=True)
    root = f.s.config.root
    try:
        value = text(f.call('request_operator', {'kind': 'help', 'message': 'reposition left wrist', 'timeout_s': 90}))
        assert value['status'] == 'ask_in_chat'
        assert value['reply'] is None and value['waited_s'] == 0.0
        assert 'chat' in value['note'].lower() and value['robot_status']['robot'] == 'mock'
        # Recorded for audit without leaving a phantom pending request for scripts/rax reply or dashboard.
        saved = json.loads((operator.directory(root) / f"{value['id']}.json").read_text())
        assert saved['status'] == 'interactive_chat' and saved['message'] == 'reposition left wrist'
        assert operator.pending(root) == []
        with pytest.raises(ValueError, match='interactive_chat, not pending'):
            operator.reply(root, value['id'], 'already handled in chat')
        with pytest.raises(ValueError, match='status must be one of'):
            operator.open_request(root, 'help', 'bad status', status='bogus')
        error = text(f.call('request_operator', {'kind': 'coffee', 'message': 'x'}))['error']
        assert error['stage'] == 'validation'
        f.read_only = True
        assert f.call('request_operator', {'kind': 'help', 'message': 'blocked in read-only'})['isError']
    finally:
        f.close()


def test_a_handled_stop_reports_its_reason_and_the_measured_state(tmp_path):
    f = frontend(tmp_path)

    def refuse(name, arguments):
        exc = RuntimeError('refused; the arm holds')
        exc.handled_stop = True
        exc.robot_state = {'tcp_position': [0.4, 0.0, 0.3]}
        raise exc
    f.backend.call = refuse
    try:
        error = text(f.call('mock_move', {'position': [0.1, 0.2, 0.3]}))['error']
        assert error['reason'] == 'refused; the arm holds' and error['robot_state']['tcp_position'] == [0.4, 0.0, 0.3]
        assert 'recovery' not in error and 'control_uncertain' not in error
    finally:
        f.close()


def test_skill_library_merge_is_listed_with_a_clone_and_merges_through_mcp(tmp_path):
    import subprocess
    from rax.workspace import skill_library
    from rax.service.frontend import Frontend
    from rax.service.session import Session
    from rax.robots.mock import MockBackend
    assert 'skill_library_merge' not in {t['name'] for t in frontend(tmp_path/'a').tools()}  # no clone: not listed
    config = configuration(tmp_path/'b')
    workspace = config.root/'agent-workspace'
    workspace.mkdir(parents=True)
    skill_library.checkout(config, workspace)
    f = Frontend(Session(config), MockBackend(config))
    assert 'skill_library_merge' in {t['name'] for t in f.tools()}
    reply = json.loads(f.call('skill_library_merge', {'message': 'nothing yet'})['content'][0]['text'])
    assert reply['merged'] is False and 'no committed changes' in reply['reason']
    folder = workspace/'skill-library'/'skills'/'wave'
    (folder/'code').mkdir(parents=True)
    (folder/'evidence'/'images').mkdir(parents=True)
    (folder/'evidence'/'images'/'start.jpg').write_bytes(b'\xff\xd8' + b'0' * 100)
    (folder/'code'/'run.py').write_text('def main(ctx):\n    return {"ok": True, "measured": {}, "why": ""}\n')
    sections = '\n\n'.join(f'## {s}\ntext' for s in skill_library.SECTIONS) + '\n\n### Perception checkpoints\nNone'
    (folder/'SKILL.md').write_text('---\nname: wave\ndescription: waves\nstatus: draft\nrobot: mock\n'
                                   f'entry: code/run.py\n---\n\n# Wave\n\n{sections}\n')
    index = workspace/'skill-library'/'INDEX.md'
    index.write_text(index.read_text() + '| [wave](skills/wave/SKILL.md) | draft | waves | greeting |\n')
    for args in (['add', '-A'], ['commit', '-q', '-m', 'wave']):
        subprocess.run(['git', *args], cwd=workspace/'skill-library', check=True)
    reply = json.loads(f.call('skill_library_merge', {'message': 'add wave'})['content'][0]['text'])
    assert reply['merged'] is True and reply['skills'] == ['wave']


def test_socket_keeps_ordinary_backend_calls_serial(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from sdk.runtime import Context

    f = frontend(tmp_path)
    entered = threading.Event()
    release = threading.Event()
    second_entered = threading.Event()
    original = f.backend.call

    def blocked(name, arguments):
        if arguments.get('position', [None])[0] == 0.1:
            entered.set()
            assert release.wait(3)
        else:
            second_entered.set()
        return original(name, arguments)

    f.backend.call = blocked
    stop = threading.Event()
    path = tmp_path/'serial.sock'
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        listener.listen()
        server = threading.Thread(target=f.serve_socket, args=(listener, stop), daemon=True)
        server.start()
        try:
            with Context(str(path)) as first, Context(str(path)) as second, ThreadPoolExecutor(max_workers=2) as pool:
                one = pool.submit(first.value, 'mock_move', position=[0.1, 0, 0])
                try:
                    assert entered.wait(1)
                    two = pool.submit(second.value, 'mock_move', position=[0.2, 0, 0])
                    assert not second_entered.wait(0.1)
                finally:
                    release.set()
                assert one.result(timeout=2)['position'][0] == 0.1
                assert two.result(timeout=2)['position'][0] == 0.2
        finally:
            release.set()
            stop.set()
            server.join(2)
            f.close()


def test_preview_filters_discovery_and_rejects_direct_calls(tmp_path):
    f = frontend(tmp_path)
    try:
        f.read_only = True
        assert {t['name'] for t in f.tools()} == {'status', 'mock_observe'}
        assert f.call('mock_move', {'position': [1, 0, 0]})['isError']
        assert text(f.call('mock_observe', {}))['position'] == [0, 0, 0]
    finally:
        f.close()


def test_thermal_cap_requires_monitor(tmp_path):
    with pytest.raises(ValueError, match='task_plugin'):
        configuration(tmp_path, agent_limits={'thermal_trip_c': 55})


def test_request_operator_timeout_guides_autonomous_continuation(tmp_path):
    from rax.service import requests as operator
    from rax.service.tools import OPERATOR
    assert 'strategy hints' in OPERATOR['description']
    assert 'continue autonomously' in OPERATOR['description']
    req = operator.open_request(tmp_path, 'help', 'testing timeout')
    t = [0.0]

    def fake_clock():
        return t[0]

    def fake_sleep(dt):
        t[0] += dt

    res = operator.wait(tmp_path, req, 2.0, poll_s=1.0, clock=fake_clock, sleep=fake_sleep)
    assert res['status'] == 'timeout'
    assert 'continue autonomously' in res['note']


class _FakeAsyncEvoBackend:
    priority_tools = frozenset({'evo_status', 'evo_action_status', 'evo_cancel', 'evo_hold'})
    stop_tools = frozenset({'evo_cancel', 'evo_hold'})
    cancel_tools = frozenset()

    def __init__(self, states):
        self._states = list(states)
        self.polls = 0
        self.cancelled = []
        self.observed = 0
        self.status_calls = 0
        self.first_poll = threading.Event()
        self._lock = threading.Lock()

    def tools(self):
        return [
            {'name': 'evo_action_status', 'description': '', 'inputSchema': {'type': 'object'}},
            {'name': 'evo_status', 'description': '', 'inputSchema': {'type': 'object'}},
            {'name': 'evo_observe', 'description': '', 'inputSchema': {'type': 'object'}},
            {'name': 'evo_cancel', 'description': '', 'inputSchema': {'type': 'object'}},
        ]

    def validate(self, name, arguments):
        if name == 'evo_action_status' and not arguments.get('action_id'):
            raise ValueError('missing action_id')

    def call(self, name, arguments):
        if name == 'evo_action_status':
            with self._lock:
                idx = min(self.polls, len(self._states) - 1)
                self.polls += 1
                state = self._states[idx]
            self.first_poll.set()
            return {'action_id': arguments['action_id'], 'state': state, 'physical_stop_verified': state == 'succeeded'}, []
        if name == 'evo_observe':
            self.observed += 1
            return {'observation_id': f'obs-{self.observed}'}, []
        if name == 'evo_status':
            self.status_calls += 1
            return {'armed': True, 'active_action': None}, []
        if name == 'evo_cancel':
            self.cancelled.append(arguments.get('action_id'))
            return {'state': 'stopping'}, []
        raise ValueError(f'unexpected tool {name}')

    def status(self):
        return {'robot': 'evo-v3', 'armed': True}

    def close(self):
        pass


def test_rax_wait_action_terminal_timeout_validation_and_plugin_hook(tmp_path):
    from rax.service.frontend import Frontend
    from rax.service.session import Session
    from rax.workspace.setup import Setup

    assert 'rax_wait_action' in Setup('evo-v3').tools
    assert 'rax_wait_action' not in Setup('mock').tools

    backend = _FakeAsyncEvoBackend(['running', 'running', 'succeeded'])
    cfg = configuration(tmp_path)
    f = Frontend(Session(cfg), backend)
    hook_calls = []

    class _FakePlugin:
        def tools(self):
            return ()

        def handles(self, _name):
            return False

        def after_backend_call(self, name, arguments, value, images):
            hook_calls.append((name, arguments['action_id'], value['state']))
            return value, images

        def on_robot_failure(self, *_args):
            pass

        def close(self):
            pass

    f.plugin = _FakePlugin()
    try:
        assert 'rax_wait_action' in {t['name'] for t in f.tools()}
        f.read_only = True
        assert 'rax_wait_action' in {t['name'] for t in f.tools()}
        f.read_only = False

        # Validation checks
        assert f.call('rax_wait_action', {'action_id': 'a1', 'wait_s': 20.0})['isError']
        assert f.call('rax_wait_action', {'action_id': 'a1', 'wait_s': 0.01})['isError']
        assert f.call('rax_wait_action', {'action_id': '', 'wait_s': 1.0})['isError']
        assert f.call('rax_wait_action', {'action_id': 'a1', 'extra': 1})['isError']

        # Terminal return before wait_s elapses + plugin hook notified
        res = text(f.call('rax_wait_action', {'action_id': 'a1', 'wait_s': 2.0}))
        assert res['state'] == 'succeeded'
        assert res['physical_stop_verified'] is True
        assert res['timed_out'] is False
        assert res['waited_s'] < 1.5
        assert backend.polls == 3
        assert hook_calls[-1] == ('evo_action_status', 'a1', 'succeeded')

        # Timeout returns current state with timed_out=True and never cancels
        backend_slow = _FakeAsyncEvoBackend(['running'])
        f.backend = backend_slow
        res_to = text(f.call('rax_wait_action', {'action_id': 'a2', 'wait_s': 0.2}))
        assert res_to['state'] == 'running'
        assert res_to['timed_out'] is True
        assert res_to['waited_s'] >= 0.18
        assert backend_slow.cancelled == []
    finally:
        f.close()


def test_rax_wait_action_does_not_block_other_lanes_and_wakes_on_close(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import time
    from rax.service.frontend import Frontend
    from rax.service.session import Session
    from sdk.runtime import Context

    backend = _FakeAsyncEvoBackend(['running'])
    f = Frontend(Session(configuration(tmp_path)), backend)
    stop = threading.Event()
    path = tmp_path/'wait.sock'
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(path))
        listener.listen()
        server = threading.Thread(target=f.serve_socket, args=(listener, stop), daemon=True)
        server.start()
        try:
            with Context(str(path)) as waiter, Context(str(path)) as peer, ThreadPoolExecutor(max_workers=2) as pool:
                fut = pool.submit(waiter.value, 'rax_wait_action', action_id='act-1', wait_s=1.0)
                assert backend.first_poll.wait(1.0)
                # Ordinary, priority, and stop lanes must all succeed concurrently with no 'Frontend workers busy'.
                assert peer.value('evo_observe')['observation_id'] == 'obs-1'
                assert peer.value('evo_status')['armed'] is True
                assert peer.value('evo_cancel', action_id='act-1')['state'] == 'stopping'
                res = fut.result(timeout=2.5)
                assert res['state'] == 'running' and res['timed_out'] is True
                assert backend.cancelled == ['act-1']

                # Closing frontend wakes an in-flight wait immediately instead of waiting 5s.
                backend.first_poll.clear()
                t0 = time.monotonic()
                fut_close = pool.submit(waiter.value, 'rax_wait_action', action_id='act-2', wait_s=5.0)
                assert backend.first_poll.wait(1.0)
                f.close()
                with pytest.raises((RuntimeError, ConnectionError)):
                    fut_close.result(timeout=1.5)
                assert time.monotonic() - t0 < 1.5
        finally:
            stop.set()
            server.join(2)
            f.close()


def test_sdk_evo_wait_validates_poll_s():
    from sdk.evo import Evo

    calls = []

    class _Ctx:
        def value(self, name, **args):
            calls.append((name, args))
            return {'state': 'running' if len(calls) == 1 else 'succeeded', 'physical_stop_verified': True}

    evo = Evo(_Ctx())
    with pytest.raises(ValueError, match='timeout_s'):
        evo.wait({'action_id': 'a'}, poll_s=0)
    res = evo.wait({'action_id': 'a'}, timeout_s=2.0, poll_s=0.01)
    assert res['state'] == 'succeeded' and len(calls) == 2
