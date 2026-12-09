"""Exercise the local agent without CUDA or a robot service."""
import base64
import io
import json

import pytest
from PIL import Image

from rax.harness import bwrap, qwen, qwen_agent, qwen_engine
from rax.service.config import Configuration


def picture():
    data = io.BytesIO()
    Image.new('RGB', (48, 48), 'red').save(data, format='PNG')
    return dict(mimeType='image/png', data=base64.b64encode(data.getvalue()).decode())


def test_local_vision_accepts_only_inline_pixels():
    img = picture()
    req = dict(system='rules', prompt='what color?', images=[img])
    block = qwen_engine.messages(req)[1]['content'][0]
    assert block['image_url']['url'] == 'data:image/png;base64,' + img['data']
    for bad in [{'url': 'file:///etc/passwd'}, {**img, 'data': '/etc/passwd'},
                {**img, 'mimeType': 'image/jpeg'}]:
        with pytest.raises((KeyError, ValueError, OSError)):
            qwen_engine.messages({**req, 'images': [bad]})


def test_local_agent_uses_discovered_tools_and_sees_image(tmp_path, capsys):
    for file in ['TASK.md', 'AGENTS.md']:
        (tmp_path / file).write_text(file)
    img = picture()

    class Fake:
        def request(self, method, params):
            assert (method, params) == ('tools/list', {})
            return {'tools': [{'name': 'observe', 'inputSchema': {'type': 'object'}}]}

        def call(self, tool, **kw):
            assert (tool, kw) == ('observe', {})
            return {'content': [{'type': 'image', **img}]}

    seen = []
    answers = iter([{'schema': 'observe'}, {'tool': 'observe', 'arguments': {}}, {'done': 'red'}])

    def infer(req):
        seen.append(req)
        return 'A red square.' if req['images'] else json.dumps(next(answers))

    qwen_agent.run(Fake(), infer, 'start', tmp_path)
    assert 'inputSchema' in seen[1]['prompt'] and seen[2]['images'] == [img]
    assert 'A red square.' in seen[3]['prompt'] and not seen[3]['images']
    assert capsys.readouterr().out.strip() == 'red'


def test_sandbox_and_missing_export(tmp_path, monkeypatch):
    cfg = Configuration(root=tmp_path/'session', task='inspect', robot='mock')
    cfg.root.mkdir()
    (cfg.root/'workspace-manifest.json').write_text('{"python_base":"/usr"}')
    monkeypatch.setattr(qwen.shutil, 'which', lambda _: '/usr/bin/bwrap')
    argv = qwen.command(cfg.root, 'go')
    assert '--unshare-all' in argv and '--clearenv' in argv
    assert '/run/robot.sock' in argv and '/run/model.sock' in argv
    assert '--share-net' not in argv
    assert argv[argv.index('--bind') + 1] == str(cfg.root/'agent-workspace')
    monkeypatch.setenv('RAX_QWEN_HOME', str(tmp_path/'missing'))
    with pytest.raises(RuntimeError, match='export_qwen_thor'):
        with qwen.worker(cfg, 0, None):
            pytest.fail('started without successful export')


def test_sandbox_preflight_rejects_namespace_failure(monkeypatch):
    import subprocess
    monkeypatch.setattr(qwen.shutil, 'which', lambda _: '/usr/bin/bwrap')
    monkeypatch.setattr(bwrap, 'apparmor_hint', lambda: '')
    def failed(argv, **kwargs):
        assert '--unshare-all' in argv
        return subprocess.CompletedProcess(argv, 1, '', 'namespace denied')
    monkeypatch.setattr(subprocess, 'run', failed)
    with pytest.raises(RuntimeError, match='sandbox unavailable.*namespace denied.*Bubblewrap namespace setup'):
        qwen.preflight()


def test_bwrap_apparmor_hint_and_preflight_surface_remediation(tmp_path, monkeypatch):
    import subprocess

    sysctl = tmp_path / 'sysctl'
    src = tmp_path / 'extra-bwrap'
    dst = tmp_path / 'etc-bwrap'
    sysctl.write_text('0\n')
    assert bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst) == ''
    sysctl.write_text('1\n')
    missing_hint = bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst)
    assert 'apparmor_parser -r' in missing_hint and str(dst) in missing_hint
    dst.write_text('profile bwrap')
    present_hint = bwrap.apparmor_hint(sysctl=sysctl, profile_src=src, profile_dst=dst)
    assert 'aa-status' in present_hint and 'journalctl' in present_hint

    monkeypatch.setattr(bwrap, 'apparmor_hint', lambda: missing_hint)
    with pytest.raises(RuntimeError, match='apparmor_parser -r'):
        bwrap.preflight(
            label='Qwen',
            which=lambda _: '/usr/bin/bwrap',
            run=lambda argv, **kw: subprocess.CompletedProcess(argv, 1, '', 'uid map denied'),
        )


def test_one_action_per_turn():
    assert qwen_agent.parse_action('```json\n{"done": "red"}\n```') == {'done': 'red'}
    with pytest.raises(ValueError):
        qwen_agent.parse_action('{"tool":"a", "arguments":{}} {"tool":"b","arguments":{}}')


def test_model_call_budget_persists_across_loads(tmp_path, monkeypatch):
    from types import SimpleNamespace
    ledger = tmp_path / 'model-calls.json'
    reply = SimpleNamespace(text='red', prompt_tokens=5, token_ids=[8])
    monkeypatch.setattr(qwen_engine, 'generate', lambda *args: reply)
    assert qwen_engine.complete(None, b'{}\n', ledger, 1) == {'text': 'red'}
    assert json.loads(ledger.read_text()) == {'calls': 1}
    receipt = json.loads((tmp_path / 'model-usage.jsonl').read_text())
    assert receipt['output_tokens'] == 1 and receipt['latency_ms'] >= 0
    with pytest.raises(ValueError, match='budget exhausted'):
        qwen_engine.complete(None, b'{}\n', ledger, 1)


def test_exported_thor_model_over_private_socket(tmp_path):
    """Opt-in hardware check. Only a synthetic read-only tool can run."""
    import os
    from pathlib import Path
    import socket
    import subprocess
    import time

    if 'RAX_TEST_QWEN_EXPORT' not in os.environ:
        pytest.skip('set RAX_TEST_QWEN_EXPORT to the operator-owned export directory')
    home = Path(os.environ['RAX_TEST_QWEN_EXPORT']).resolve()
    address = tmp_path/'model.sock'
    ledger = tmp_path/'model-calls.json'
    task = 'Call inspect_fixture with no arguments once. Inspect the attached pixels. Finish with their color.'
    (tmp_path/'TASK.md').write_text(task)
    (tmp_path/'AGENTS.md').write_text('Synthetic fixture test. Use only inspect_fixture and report the result.')
    actions = []

    class Fixture:
        def request(self, method, params):
            assert method == 'tools/list'
            return {'tools': [{'name': 'inspect_fixture', 'inputSchema': {'type': 'object', 'properties': {}}}]}

        def call(self, tool, **kw):
            assert tool == 'inspect_fixture' and not kw
            return {'content': [{'type': 'image', **picture()}]}

    def predict(payload):
        with socket.socket(socket.AF_UNIX) as conn:
            conn.settimeout(60)
            conn.connect(str(address))
            conn.sendall(json.dumps(payload).encode() + b'\n')
            with conn.makefile('rb') as reader:
                text = json.loads(reader.readline(1 << 16))['text']
        if payload['images']:
            return text  # Only data for the next model turn.
        action = qwen_agent.parse_action(text)
        # Never execute model-generated code or file accesses on the host.
        assert action in ({'schema': 'inspect_fixture'}, {'tool': 'inspect_fixture', 'arguments': {}}) or (
            set(action) == {'done'} and 'red' in action['done'].lower())
        actions.append(action)
        return text

    with (tmp_path/'engine.log').open('wb') as log:
        proc = subprocess.Popen([str(home/'venv/bin/python'), '-I', qwen_engine.__file__, 'serve', str(home),
                                 '--address', str(address), '--ledger', str(ledger), '--budget', '4'],
                                cwd=home, env={'HOME': str(Path.home()), 'HF_HUB_OFFLINE': '1',
                                               'PATH': '/usr/local/cuda/bin:/usr/bin:/bin'},
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while not address.is_socket():
                assert proc.poll() is None and time.monotonic() < deadline, 'engine startup failed'
                time.sleep(0.1)
            qwen_agent.run(Fixture(), predict, 'Complete TASK.md.', tmp_path)
            assert actions.count({'tool': 'inspect_fixture', 'arguments': {}}) == 1
            assert set(actions[-1]) == {'done'}
        finally:
            proc.terminate()
            proc.wait(timeout=30)
