"""Unit tests for local GPU vision service, workspace confinement, and skill wiring."""
import json
from pathlib import Path

import pytest

from conftest import configuration, frontend
from rax.service.frontend import Frontend
from rax.service.session import Session
from rax.service.vision import (
    VISION_TOOL_NAMES,
    LocalVisionService,
    _workspace_path,
    staged_models_ready,
)
from rax.robots.mock import MockBackend
from rax.workspace import Setup, build, recipe_for


def _text(result):
    return json.loads(result['content'][0]['text'])


def test_staged_models_ready_requires_manifest_and_engine(tmp_path):
    models = tmp_path / 'vision-models'
    assert not staged_models_ready(models)
    (models / 'engines').mkdir(parents=True)
    manifest = {
        'schema': 'rax.vision-models/1',
        'models': {'rfdetr': {'name': 'rfdetr_small', 'engine': 'engines/rfdetr_small.engine'}},
    }
    (models / 'manifest.json').write_text(json.dumps(manifest))
    assert not staged_models_ready(models)
    (models / 'engines/rfdetr_small.engine').write_bytes(b'fake-trt-engine')
    assert staged_models_ready(models)


def test_workspace_path_confinement_blocks_escapes(tmp_path):
    ws = tmp_path / 'agent-workspace'
    (ws / 'frames').mkdir(parents=True)
    img = ws / 'frames/a.jpg'
    img.write_bytes(b'jpg')
    outside = tmp_path / 'secret.jpg'
    outside.write_bytes(b'secret')

    assert _workspace_path(ws, 'frames/a.jpg', must_exist=True) == img.resolve()
    assert _workspace_path(ws, 'output/mask.png', must_exist=False) == (ws / 'output/mask.png').resolve()
    with pytest.raises(PermissionError):
        _workspace_path(ws, '../secret.jpg', must_exist=True)
    with pytest.raises(PermissionError):
        _workspace_path(ws, str(outside), must_exist=True)
    with pytest.raises(FileNotFoundError):
        _workspace_path(ws, 'frames/missing.jpg', must_exist=True)


class _StubVision:
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.calls = []
        self.closed = False

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return {'ok': True, 'tool': name, 'args': arguments}

    def close(self):
        self.closed = True


def test_frontend_exposes_and_dispatches_vision_tools_when_present(tmp_path):
    # Without staged models, vision tools stay hidden (preserves default tool surface).
    f_no_vision = frontend(tmp_path)
    try:
        names = [t['name'] for t in f_no_vision.tools()]
        assert not any(n in names for n in VISION_TOOL_NAMES)
    finally:
        f_no_vision.close()

    # With an attached LocalVisionService, vision tools are listed and dispatched.
    config = configuration(tmp_path / 'with_vision')
    stub = _StubVision(config.root / 'agent-workspace')
    f = Frontend(Session(config), MockBackend(config), vision=stub)
    try:
        names = [t['name'] for t in f.tools()]
        for n in VISION_TOOL_NAMES:
            assert n in names
        reply = _text(f.call('vision_detect', {'image_path': 'frames/a.jpg'}))
        assert reply['tool'] == 'vision_detect'
        assert stub.calls == [('vision_detect', {'image_path': 'frames/a.jpg'})]
        # Read-only preview mode still allows read-only vision tools.
        f.read_only = True
        preview_names = [t['name'] for t in f.tools()]
        assert 'vision_status' in preview_names and 'vision_detect' in preview_names
        assert _text(f.call('vision_status', {}))['tool'] == 'vision_status'
    finally:
        f.close()
    assert stub.closed


def test_workspace_includes_local_vision_skill_and_sdk_when_enabled(tmp_path):
    ws_off = tmp_path / 'ws_off'
    build(recipe_for(), Setup('evo-v3', local_vision=False), ws_off)
    assert not (ws_off / '.agents/skills/local-vision/SKILL.md').exists()
    assert (ws_off / 'api/vision.py').is_file()
    assert 'vision_detect' not in (ws_off / 'MCP_SESSION.md').read_text()

    ws_on = tmp_path / 'ws_on'
    build(recipe_for(), Setup('evo-v3', local_vision=True), ws_on)
    assert (ws_on / '.agents/skills/local-vision/SKILL.md').is_file()
    assert 'vision_detect' in (ws_on / 'MCP_SESSION.md').read_text()
    assert 'vision_segment' in (ws_on / 'MCP_SESSION.md').read_text()
    assert 'vision_dino_match' in (ws_on / 'MCP_SESSION.md').read_text()
    assert LocalVisionService.try_create(ws_on, tmp_path / 'empty_models') is None
