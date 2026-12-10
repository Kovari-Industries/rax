"""OpenCode adapter and optional real CLI fixture. No robot service or GPU is used."""
import base64
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import socketserver
import subprocess
import time
from unittest.mock import Mock

from PIL import Image
import pytest

from conftest import configuration, running_http_server
from rax.harness import launcher, local_model, opencode, opencode_agent
from rax.harness import session_launcher as session

MODEL = 'lab/fixture'


def picture():
    buffer = io.BytesIO()
    Image.new('RGB', (3, 3), 'red').save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()


def test_chat_request_limits_and_media():
    url = 'data:image/png;base64,' + picture()
    block = {'type': 'image_url', 'image_url': {'url': url}}
    body = dict(model=MODEL, messages=[{'role': 'user', 'content': [block]}], max_tokens=9999, stream=True)
    payload = local_model.request_body(body, MODEL, 128, True)
    assert payload['messages'] == body['messages'] and payload['max_tokens'] == 128
    assert 'chat_template_kwargs' not in payload and payload['stream_options'] == {'include_usage': True}
    for invalid in ('file:///etc/hosts', 'http://example.org/', 'data:image/png;base64,YWJj'):
        block['image_url']['url'] = invalid
        with pytest.raises((ValueError, OSError)):
            local_model.request_body(body, MODEL, 128, True)
    with pytest.raises(ValueError):
        local_model.request_body(body, MODEL, 128, False)
    with pytest.raises(ValueError):
        local_model.request_body(body, 'wrong', 128, True)


def test_local_preset_resume_and_native_routing(tmp_path, monkeypatch, mock_uv_sync):
    from rax.service.harnesses import AGENT_HARNESS_PRESETS
    assert {name: p['cli'] for name, p in AGENT_HARNESS_PRESETS.items()} == {
        'sol': 'codex', 'astra': 'codex', 'opus': 'claude', 'neon': 'agy', 'qwen': 'opencode', 'opencode': 'opencode'}
    cfg = configuration(tmp_path, agent_cli='opencode', agent_model=MODEL)
    cfg.root.mkdir()
    args = session.build_parser().parse_args(['--config', str(tmp_path/'input')])
    rt = session.prepare(cfg, args)
    assert rt['model'] == MODEL and rt['gemini_key_file'] is None
    assert session.cli_command(cfg, rt, 'hello', interactive=True, resume=False) == ['opencode', 'hello']
    assert rt['opencode_web']
    rt2 = session.prepare(cfg, args, reattach=True)
    assert rt2['opencode_session'] == rt['opencode_session']
    args.revision = True
    assert session.prepare(cfg, args, reattach=True)['opencode_session'] != rt['opencode_session']
    settings = opencode.settings(cfg, MODEL)
    assert settings['mcp']['servers']['robot']['command'][-1] == '/run/robot.sock'
    assert settings['providers']['rax']['models']['local']['capabilities']['input'] == ['text']
    monkeypatch.setattr(opencode.bwrap.shutil, 'which', {'bwrap': '/fixture/bwrap'}.get)
    argv = opencode.command(cfg, '/tmp/native', tmp_path, 'hello', 'ses_test', 0)
    assert argv[0] == '/fixture/bwrap'
    assert '--unshare-all' in argv and '--share-net' not in argv and '--clearenv' in argv
    assert str(cfg.root) not in argv and str(Path.home()) not in argv


@contextmanager
def model_fixture():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            assert self.path == '/v1/models'
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'data': [{'id': MODEL}]}).encode())

        def do_POST(self):
            assert self.path == '/v1/chat/completions'
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            calls.append(body)
            delta = {'role': 'assistant', 'content': 'fixture answer'}
            finish = 'stop'
            if body.get('tools') and not any(m['role'] == 'tool' for m in body['messages']):
                name = next((t['function']['name'] for t in body['tools'] if t['function']['name'] == 'execute'), None)
                if name:
                    delta = {'role': 'assistant', 'tool_calls': [{'type': 'function', 'id': 'call_frame', 'index': 0,
                             'function': {'name': name, 'arguments': json.dumps({'code': 'return await tools.robot.inspect_fixture({})'})}}]}
                    finish = 'tool_calls'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for entry in ({'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                          {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]},
                          {'choices': [], 'usage': {'prompt_tokens': 123, 'completion_tokens': 8}}):
                item = {'id': 'chatcmpl-test', 'model': MODEL, 'created': 1, 'object': 'chat.completion.chunk', **entry}
                self.wfile.write(b'data: ' + json.dumps(item).encode() + b'\n\n')
            self.wfile.write(b'data: [DONE]\n\n')

    with running_http_server(ThreadingHTTPServer(('127.0.0.1', 0), Handler)) as server:
        yield server.server_address[1], calls


def test_relay_cap_survives_restart(tmp_path):
    with model_fixture() as (port, calls):
        cfg = configuration(tmp_path, agent_cli='opencode', local_model_port=port, max_model_calls=1)
        cfg.root.mkdir()
        for i, status in enumerate((200, 402)):
            address = tmp_path/f'relay{i}.sock'
            with local_model.relay(cfg, MODEL, address):
                conn = http.client.HTTPConnection('localhost')
                conn.sock = socket.socket(socket.AF_UNIX)
                conn.sock.connect(str(address))
                conn.request('POST', '/v1/chat/completions',
                             json.dumps({'model': MODEL, 'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True}))
                response = conn.getresponse()
                assert response.status == status
                if i == 0:
                    assert b'data: [DONE]' in response.read()
                conn.close()
        assert len(calls) == 1
        row = json.loads((cfg.root/'model-usage.jsonl').read_text())
        assert (row['input_tokens'], row['output_tokens'], row['cost_usd']) == (123, 8, 0)


def test_browser_pairing_retries_startup_but_surfaces_auth_errors(monkeypatch):
    web = Mock()
    web.poll.return_value = None
    connection = Mock()
    ready = Mock(status=200)
    ready.read.return_value = b'{"code":"fixture"}'
    connection.getresponse.side_effect = [Mock(status=503), ready, Mock(status=401)]
    monkeypatch.setattr(opencode_agent.http.client, 'HTTPConnection', lambda *a, **kw: connection)
    assert opencode_agent._pair_browser(web, 12345, 'fixture-password') == 'fixture'
    with pytest.raises(RuntimeError, match='HTTP 401'):
        opencode_agent._pair_browser(web, 12345, 'fixture-password')
    assert connection.close.call_count == 3


@pytest.mark.skipif(not os.environ.get('RAX_TEST_OPENCODE_BIN'), reason='Set RAX_TEST_OPENCODE_BIN to a native v2 executable')
def test_native_web_and_resume(tmp_path, monkeypatch):
    """Drive the real sandbox with an inert MCP image fixture and deterministic model."""
    monkeypatch.setenv('RAX_OPENCODE_BIN', os.environ['RAX_TEST_OPENCODE_BIN'])
    mcp_calls = []

    class Fixture(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                req = json.loads(line)
                method = req['method']
                if 'id' not in req:
                    continue
                if method == 'initialize':
                    value = {'protocolVersion': '2025-06-18', 'capabilities': {'tools': {}},
                             'serverInfo': {'name': 'fixture', 'version': '1'}}
                elif method == 'tools/list':
                    value = {'tools': [{'name': 'inspect_fixture', 'description': 'Return fixture pixels',
                                        'inputSchema': {'type': 'object', 'properties': {}}}]}
                elif method == 'tools/call':
                    mcp_calls.append(req['params']['name'])
                    value = {'content': [{'type': 'image', 'mimeType': 'image/png', 'data': picture()}]}
                else:
                    value = {}
                self.wfile.write(json.dumps({'jsonrpc': '2.0', 'id': req['id'], 'result': value}).encode()+b'\n')

    address = tmp_path/'fixture.sock'
    monkeypatch.setattr(launcher, 'socket_path', lambda _: address)
    with model_fixture() as (port, calls), running_http_server(socketserver.ThreadingUnixStreamServer(str(address), Fixture)):
        cfg = configuration(tmp_path, agent_cli='opencode', local_model_port=port, agent_limits={'local_vision': True})
        ws = cfg.root/launcher.WORKSPACE_NAME
        ws.mkdir(parents=True)
        (ws/'AGENTS.md').write_text('Use the fixture tool once.')
        (cfg.root/'workspace-manifest.json').write_text('{"python_base":"/usr"}')
        rt = dict(model=MODEL, opencode_web=True, opencode_session='ses_0123456789abcdef0123456789abcdef')
        with opencode.worker(cfg, rt, 'FIRST_FIXTURE_TURN') as (cmd, stdin):
            chat_file = Path(rt['chat_access_file'])
            with (tmp_path/'log').open('w') as log:
                proc = subprocess.Popen(cmd, stdin=stdin, stdout=log, stderr=log)
                try:
                    deadline = time.monotonic() + 45
                    while time.monotonic() < deadline and proc.poll() is None:
                        if chat_file.exists() and mcp_calls and 'fixture answer' in (tmp_path/'log').read_text():
                            break
                        time.sleep(.1)
                    assert proc.poll() is None and chat_file.exists(), (tmp_path/'log').read_text()
                    from urllib.parse import urlsplit
                    url = urlsplit(chat_file.read_text().splitlines()[0])
                    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=3)
                    conn.request('GET', '/api/info')
                    assert conn.getresponse().status == 401
                    conn.close()
                    conn.request('GET', url.path, headers={'Accept': 'text/html'})
                    paired = conn.getresponse()
                    assert paired.status in (200, 302, 303)
                    cookie = paired.getheader('Set-Cookie').split(';', 1)[0]
                    conn.close()
                    conn.request('GET', '/api/session', headers={'Cookie': cookie})
                    sessions = conn.getresponse()
                    assert sessions.status == 200 and rt['opencode_session'].encode() in sessions.read()
                    conn.close()
                    assert chat_file.stat().st_mode & 0o077 == 0
                    assert mcp_calls == ['inspect_fixture'], ((tmp_path/'log').read_text(), [r.get('tools', []) for r in calls][:1])
                finally:
                    launcher.stop(proc)
        rt['opencode_web'] = False
        with opencode.worker(cfg, rt, 'SECOND_FIXTURE_TURN') as (cmd, _):
            out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=45)
            assert out.returncode == 0, out.stderr
        assert any('FIRST_FIXTURE_TURN' in str(r['messages']) and 'SECOND_FIXTURE_TURN' in str(r['messages']) for r in calls)
        assert any('data:image/png;base64,' in str(r['messages']) for r in calls)


def test_existing_qwen_session_migrates_without_losing_workspace(tmp_path, mock_uv_sync):
    from rax.service.config import Configuration
    saved = configuration(tmp_path, agent_cli='opencode').to_dict()
    cfg = Configuration.from_dict({**saved, 'agent_cli': 'qwen'})
    cfg.root.mkdir()
    args = session.build_parser().parse_args(['--config', str(tmp_path/'input.json')])
    rt = session.prepare(cfg, args)
    (cfg.root/'session-runtime.json').write_text(json.dumps({**rt, 'cli': 'qwen', 'opencode_session': None}))
    progress = cfg.root/launcher.WORKSPACE_NAME/'memory/PROGRESS.md'
    progress.write_text('Keep this progress.')
    new = session.prepare(cfg, args, reattach=True)
    assert new['cli'] == 'opencode' and new['opencode_session'].startswith('ses_')
    assert progress.read_text() == 'Keep this progress.'


def test_missing_model_fails_preflight(tmp_path):
    cfg = configuration(tmp_path, agent_cli='opencode')
    cfg.root.mkdir()
    with model_fixture() as (port, _):
        from dataclasses import replace
        with pytest.raises(RuntimeError, match='Selected model is unavailable'):
            with local_model.relay(replace(cfg, local_model_port=port), 'absent', tmp_path/'relay.sock'):
                pytest.fail('unavailable model accepted')
    assert not (tmp_path/'relay.sock').exists()


def test_local_model_defaults_null_fields_and_resilient_sse_usage(tmp_path):
    from dataclasses import replace
    from rax.service.config import LOCAL_DEFAULTS

    assert LOCAL_DEFAULTS['input_tokens'] == 65536 and LOCAL_DEFAULTS['output_tokens'] == 8192
    body = {
        'model': MODEL,
        'messages': [{'role': 'assistant', 'content': 'ok', 'tool_calls': None}, {'role': 'user', 'content': 'hi'}],
        'max_tokens': None,
        'max_completion_tokens': None,
        'tools': None,
        'stream': True,
    }
    payload = local_model.request_body(body, MODEL, 512, False)
    assert payload['max_tokens'] == 512 and 'tools' not in payload
    assert 'tool_calls' not in payload['messages'][0]

    # Upstream returns an SSE chunk with a non-JSON "usage" substring; the relay must not abort streaming.
    class TrickySSE(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'data': [{'id': MODEL}]}).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: not-json "usage" chunk\n\n')
            self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}\n\n')
            self.wfile.write(b'data: [DONE]\n\n')

    with running_http_server(ThreadingHTTPServer(('127.0.0.1', 0), TrickySSE)) as server:
        cfg = replace(configuration(tmp_path, agent_cli='opencode'), local_model_port=server.server_address[1])
        cfg.root.mkdir()
        sock_path = tmp_path/'relay.sock'
        with local_model.relay(cfg, MODEL, sock_path):
            req = json.dumps(body).encode()
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.connect(str(sock_path))
                conn.sendall(
                    f'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(req)}\r\nConnection: close\r\n\r\n'.encode()
                    + req
                )
                chunks = []
                while data := conn.recv(4096):
                    chunks.append(data)
            response = b''.join(chunks)
            assert b'200 OK' in response and b'[DONE]' in response
        row = json.loads((cfg.root/'model-usage.jsonl').read_text().splitlines()[-1])
        assert row.get('error_status') is None
        assert row['input_tokens'] == 12 and row['output_tokens'] == 3


def test_opencode_agent_waits_for_bridge_listener():
    from types import SimpleNamespace
    from rax.harness import opencode_agent

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(('127.0.0.1', 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        opencode_agent._wait_listening(port, SimpleNamespace(poll=lambda: None, returncode=None), timeout=1.0)
    with pytest.raises(RuntimeError, match='exited early'):
        opencode_agent._wait_listening(port, SimpleNamespace(poll=lambda: 1, returncode=1), timeout=0.5)
