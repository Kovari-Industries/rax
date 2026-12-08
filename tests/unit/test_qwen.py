"""Exercise the local agent without CUDA or a robot service."""
import base64
import io
import json

import pytest
from PIL import Image

from rax.harness import qwen, qwen_agent, qwen_engine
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
        return json.dumps(next(answers))

    qwen_agent.run(Fake(), infer, 'start', tmp_path)
    assert 'inputSchema' in seen[1]['prompt'] and seen[2]['images'] == [img]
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
    def failed(argv, **kwargs):
        assert '--unshare-all' in argv
        return subprocess.CompletedProcess(argv, 1, '', 'namespace denied')
    monkeypatch.setattr(subprocess, 'run', failed)
    with pytest.raises(RuntimeError, match='sandbox unavailable.*namespace denied'):
        qwen.preflight()


def test_one_action_per_turn():
    assert qwen_agent.parse_action('```json\n{"done": "red"}\n```') == {'done': 'red'}
    with pytest.raises(ValueError):
        qwen_agent.parse_action('{"tool":"a", "arguments":{}} {"tool":"b","arguments":{}}')
