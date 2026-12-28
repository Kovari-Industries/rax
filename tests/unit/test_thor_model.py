"""Verify the operator's warm-server configuration without a GPU or network."""
import json
from types import SimpleNamespace
import sys

import pytest

from rax.service.harnesses import AGENT_HARNESS_PRESETS, LOCAL_DEFAULTS
from scripts.models import thor_model


def test_serves_verified_cached_export_with_pinned_profile(tmp_path, monkeypatch):
    model = AGENT_HARNESS_PRESETS['qwen']['model']
    assert thor_model.MODEL == model
    bundle = tmp_path/'engines/fixture'
    stamp = dict(model=model, revision=thor_model.THOR['revision'], profile=thor_model.PROFILE,
                 edge=thor_model.THOR['edge_version'], tensorrt='fixture', bundle=str(bundle))
    calls = []
    monkeypatch.setattr('importlib.metadata.version', lambda _: stamp['edge'])
    for module, fake in {
        'tensorrt': SimpleNamespace(__version__='fixture'),
        'experimental.server.runtime.engine_build': SimpleNamespace(BuildOptions=dict, _is_ready=lambda *a: True,
                                                                    bundle_cache_path=lambda *a: bundle),
        'experimental.server.cli': SimpleNamespace(main=calls.append),
    }.items():
        monkeypatch.setitem(sys.modules, module, fake)
    manifest = tmp_path/'ready.json'
    manifest.write_text(json.dumps({**stamp, 'revision': 'other'}))
    with pytest.raises(RuntimeError, match='Re-export'):
        thor_model.run('serve', tmp_path, 8181)
    assert not calls
    manifest.write_text(json.dumps(stamp))
    monkeypatch.setenv('RAX_LOCAL_MODEL_API_KEY', 'fixture')
    thor_model.run('serve', tmp_path, 8181)
    args, = calls
    for key, expected in {'--port': '8181', '--host': '127.0.0.1', '--served-model-name': model,
                          '--api-key': 'fixture', '--max-input-len': str(LOCAL_DEFAULTS['input_tokens']),
                          '--tool-call-parser': thor_model.THOR['tool_call_parser']}.items():
        assert args[args.index(key) + 1] == expected
    assert '--enable-auto-tool-choice' in args
