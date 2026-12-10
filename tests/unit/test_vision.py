"""Unit tests for local GPU vision service, workspace confinement, and skill wiring."""
import json
from pathlib import Path

import pytest

from conftest import configuration, frontend
from rax.service.frontend import Frontend
from rax.service.session import Session
from rax.vision.tools import VISION_TOOL_NAMES
from rax.vision.client import LocalVisionService, _workspace_path
from rax.vision.discovery import staged_models_ready
from rax.robots.mock import MockBackend
from rax.workspace import Setup, build, recipe_for


def _text(result):
    return json.loads(result['content'][0]['text'])


def test_worker_wire_protocol_without_gpu(tmp_path, monkeypatch):
    from io import StringIO
    from unittest.mock import Mock
    from rax.vision import worker

    engine = Mock()
    engine.status.return_value = {'loaded': ['rfdetr']}
    engine.detect.return_value = {'boxes': []}
    monkeypatch.setattr(worker, 'LocalVisionEngine', lambda models, workspace: engine)

    class Stream(StringIO):
        def __iter__(self):
            return iter(['{"op":"detect","args":{"image_path":"sample.jpg"}}', '{"op":"unknown"}',
                         '{"op":"shutdown"}'])

    stream = Stream()
    worker._serve(tmp_path, tmp_path, stream)
    ready, detected, error, shutdown = map(json.loads, stream.getvalue().splitlines())
    assert ready == {'ready': True, 'status': engine.status.return_value}
    assert detected == {'ok': True, 'result': {'boxes': []}}
    assert error['ok'] is False and 'unknown' in error['error']
    assert shutdown == {'ok': True, 'result': {'stopped': True}}
    engine.detect.assert_called_once_with(image_path='sample.jpg')
    engine.close.assert_called_once()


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
    build(recipe_for(), Setup('evo-v4', local_vision=False), ws_off)
    assert not (ws_off / '.agents/skills/local-vision/SKILL.md').exists()
    assert (ws_off / 'api/vision.py').is_file()
    assert 'vision_detect' not in (ws_off / 'MCP_SESSION.md').read_text()

    ws_on = tmp_path / 'ws_on'
    build(recipe_for(), Setup('evo-v4', local_vision=True), ws_on)
    assert (ws_on / '.agents/skills/local-vision/SKILL.md').is_file()
    assert 'vision_detect' in (ws_on / 'MCP_SESSION.md').read_text()
    assert 'vision_segment' in (ws_on / 'MCP_SESSION.md').read_text()
    assert 'vision_dino_match' in (ws_on / 'MCP_SESSION.md').read_text()
    assert LocalVisionService.try_create(ws_on, tmp_path / 'empty_models') is None


def test_vision_output_is_atomic_and_nested(tmp_path):
    from rax.workspace_files import open_image, write_output

    dest = tmp_path / 'runtime' / 'vision' / 'test.png'
    with write_output(tmp_path, dest) as f:
        f.write(b'first')
    with pytest.raises(ValueError, match='encoding'):
        with write_output(tmp_path, dest) as f:
            f.write(b'partial')
            raise ValueError('encoding failed')
    with open_image(tmp_path, dest) as f:
        assert f.read() == b'first'
    assert list(dest.parent.iterdir()) == [dest]
    with pytest.raises(ValueError):
        with write_output(tmp_path, tmp_path.parent / 'invalid.png'):
            pytest.fail('outside output opened')


def test_dino_restricts_refinement_and_feature_output(tmp_path):
    import numpy as np
    from rax.vision.engine import LocalVisionEngine

    engine = LocalVisionEngine.__new__(LocalVisionEngine)
    engine.workspace = tmp_path
    engine._dino_key = 'dinov3'
    engine.manifest = {'models': {'dinov3': {}}}
    engine._runners = {'dinov3': object()}
    grid = np.ones((4, 4, 1), dtype=np.float32)
    engine._dino_grid = lambda path: ((40, 40), grid, True, 0.)
    def match(box, **kw):
        return engine.dino_match('source', 'target', [[5, 5]], target_box_xyxy_px=box, **kw)
    dest = tmp_path / 'out' / 'grid.npz'
    result = match([0, 0, 8, 8], output_npz_path=str(dest))
    assert result['matches'][0]['target_px'] == [5., 5.]
    with np.load(result['features_npz']) as data:
        np.testing.assert_array_equal(data['target_features'], grid)
    for box in ([45, 45, 50, 50], [1, 1, 2, 2], [5, 5, 0, 0]):
        with pytest.raises(ValueError, match='box'):
            match(box)


@pytest.mark.parametrize('stall', ['startup', 'reply'])
def test_vision_stalled_worker_is_reaped_and_next_call_restarts(tmp_path, monkeypatch, stall):
    import subprocess
    import sys
    from rax.vision import client as vision

    popen = subprocess.Popen
    procs = []
    def spawn(argv, **kwargs):
        mode = stall if not procs else 'healthy'
        program = """
import os, socket, sys, time
sock = socket.socket(fileno=int(sys.argv[1]))
os.write(1, b'worker diagnostic\\n')
if sys.argv[2] == 'startup':
    sock.sendall(b'{')
    time.sleep(30)
sock.sendall(b'{"ready":true}\\n')
sock.recv(1024)
if sys.argv[2] == 'reply':
    sock.sendall(b'{')
    time.sleep(30)
sock.sendall(b'{"ok":true,"result":{"healthy":true}}\\n')
"""
        proc = popen([sys.executable, '-c', program, argv[-1], mode], **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(vision.subprocess, 'Popen', spawn)
    monkeypatch.setattr(vision, 'STARTUP_TIMEOUT', 0.4 if stall == 'startup' else 5)
    monkeypatch.setattr(vision, 'REQUEST_TIMEOUT', 0.4)
    service = LocalVisionService(tmp_path, tmp_path, worker_python=sys.executable)
    try:
        with pytest.raises(RuntimeError, match='worker failed'):
            service.call('vision_status', {})
        assert procs[0].poll() is not None
        monkeypatch.setattr(vision, 'STARTUP_TIMEOUT', 5)
        assert service.call('vision_status', {}) == {'healthy': True}
    finally:
        service.close()
    assert all(p.poll() is not None for p in procs)


def test_warmup_measures_uncached_inference_preserves_staged_metrics(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rax.vision import engine as worker

    clock = [0.]
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock[0])

    class Runner:
        def __init__(self, name, durations):
            self.path = tmp_path / name
            self.path.write_bytes(bytes(30))
            self.io_buffer_bytes = 100
            self.elapsed = iter(durations)
            self.calls = 0

        def infer(self, feed):
            self.calls += 1
            if self.path.name == "sam_decoder":
                assert "image_embeddings.0" in feed and "input_boxes" in feed
            else:
                assert feed["pixel_values"].shape == (1, 3, 8, 16)
            clock[0] += next(self.elapsed) / 1000
            return {"image_embeddings.0": self.calls}

    models = {"rfdetr": {"input_hw": [8, 16], "warm_median_ms": 12, "warm_p95_ms": 14, "id2label": {}},
              "dinov3": {"input_hw": [8, 16], "build_s": 20, "warm_median_ms": None, "warm_p95_ms": None}, "sam": {"input_hw": [8, 16]}}
    engine = worker.LocalVisionEngine.__new__(worker.LocalVisionEngine)
    engine.models_dir = tmp_path
    engine.manifest = {"models": models}
    engine._trt = SimpleNamespace(__version__="fake")
    engine._dino_cache, engine._sam_cache = {}, {}
    engine._runners = {
        name: Runner(name, durations) for name, durations in {
            "rfdetr": [500], "dinov3": [500, 3, 5, 7],
            "sam_encoder": [500, 10, 8, 7], "sam_decoder": [500, 2, 2, 9]}.items()}
    engine._measurements = engine._warmup()
    result = engine.status()
    assert result["loaded"] == sorted(engine._runners)
    rf, dino, sam = (result["models"][key] for key in models)
    assert "id2label" not in rf and rf["warm_median_ms"] == 12 and engine._runners["rfdetr"].calls == 1
    assert dino["warm_median_ms"] == 5 and dino["warm_p95_ms"] == 6.8
    assert sam["warm_median_ms"] == 12 and sam["warm_p95_ms"] == 15.6
    assert sam["encoder_median_ms"] == 8 and sam["decoder_median_ms"] == 2
    assert sam["engine_mb"] == 60 / 1e6 and sam["device_io_mb"] == 200 / 1e6


def test_staging_refresh_preserves_build_metrics_and_selection(tmp_path, monkeypatch, capsys):
    from scripts.models import stage_vision_models as stage
    from rax.vision.discovery import staged_vision_menu

    engines = tmp_path / "engines"
    engines.mkdir()
    for spec in stage.MODEL_SOURCES.values():
        for key in ("engine", "encoder_engine", "decoder_engine"):
            if key in spec:
                (tmp_path / spec[key]).write_bytes(b"engine")
    manifest = stage.write_manifest(tmp_path, {"rfdetr": {"trtexec_median_ms": 7}, "dinov3": {"build_s": 30},
        "sam": {"encoder": {"trtexec_p99_ms": 8}, "decoder": {"trtexec_median_ms": 2}}})
    (tmp_path / stage.MODEL_SOURCES["sam"]["encoder_engine"]).write_bytes(b"rebuilt")
    stage.write_manifest(tmp_path, {"sam": {"encoder": {"trtexec_p99_ms": 9}}})
    before = json.loads(manifest.read_text())["models"]

    def benchmark(root, selected):
        assert root == tmp_path and selected == ["dinov3"]
        return {"host": {"machine": "fixture", "gpu_name": "mock", "memory_gib": 32, "tensorrt_version": "test"},
                "models": {"dinov3": {"warm_median_ms": 11.25, "warm_p95_ms": 12.567, "engine_mb": 62.5}}}

    monkeypatch.setattr(stage, "benchmark_staged_engines", benchmark)
    for name in ("download_sources", "build_engines", "write_manifest"):
        monkeypatch.setattr(stage, name, lambda *a, **kw: pytest.fail("benchmark-only rebuilt or downloaded"))
    argv = ["--dir", str(tmp_path), "--models", "dinov3", "--benchmark-only"]
    assert stage.main(argv) == 0
    manifest_data = json.loads(manifest.read_text())
    models = manifest_data["models"]
    assert manifest_data["host"]["gpu_name"] == "mock"
    assert models["sam"] == before["sam"] and models["rfdetr"] == before["rfdetr"]
    assert models["sam"]["decoder"]["trtexec_median_ms"] == 2 and models["sam"]["encoder"]["trtexec_p99_ms"] == 9
    assert models["rfdetr"]["trtexec_median_ms"] == 7 and models["dinov3"]["build_s"] == 30
    rows = staged_vision_menu(tmp_path)
    assert rows[1] == {"tool": "vision_dino_match", "model": "dinov3_vits16", "input_hw": [576, 576],
                       "latency_ms": 11.25, "engine_mb": 62.5, "summary": "[~11.25 ms warm, 62.5 MB engine, offline]"}
    assert rows[0]["latency_ms"] is None and "unmeasured" in rows[0]["summary"]
    monkeypatch.setattr(stage, "benchmark_staged_engines", lambda *a: {"models": {}, "warning": "TRT unavailable"})
    assert stage.main(argv) == 1
    assert "TRT unavailable" in capsys.readouterr().err and json.loads(manifest.read_text()) == manifest_data


def test_benchmark_uses_host_interpreter_and_sample_counts(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.models import stage_vision_models as stage

    monkeypatch.setattr(stage, "find_tensorrt_python", lambda: None)
    assert "warning" in stage.benchmark_staged_engines(tmp_path, ["sam"])
    with pytest.raises(ValueError):
        stage.benchmark_staged_engines(tmp_path, ["sam"], iterations=0)
    monkeypatch.setattr(stage, "find_tensorrt_python", lambda: "/host/python")
    def run(cmd, **kwargs):
        assert cmd == ["/host/python", "-m", "rax.vision.worker", "--benchmark", str(tmp_path), "2", "4", "sam"]
        return SimpleNamespace(returncode=0, stdout='TRT diagnostics\n{"models":{"sam":{"warm_median_ms":3.8}}}\n')
    monkeypatch.setattr(stage.subprocess, "run", run)
    assert stage.benchmark_staged_engines(tmp_path, ["sam"], warmup=2, iterations=4)["models"]["sam"]["warm_median_ms"] == 3.8


def test_menu_tolerates_missing_malformed_and_old_manifests(tmp_path):
    from rax.vision.discovery import staged_vision_menu

    manifest = tmp_path / "manifest.json"
    assert staged_vision_menu(tmp_path) == []
    for raw in ("{", "null", '{"models":1}', '{"models":{"sam":[]}}'):
        manifest.write_text(raw)
        assert staged_vision_menu(tmp_path) == []
    manifest.write_text(json.dumps({"models": {"dinov2": {"name": "legacy"}, "sam": {
        "encoder_bytes": 1_500_000, "decoder_bytes": 500_000, "warm_median_ms": float("nan")}}}))
    legacy, sam = staged_vision_menu(tmp_path)
    assert legacy["engine_mb"] is None and legacy["latency_ms"] is None
    assert sam["engine_mb"] == 2.0 and sam["latency_ms"] is None
    manifest.write_text(json.dumps({"models": {"rfdetr": {"input_hw": 512, "engine": [],
                                                         "warm_median_ms": 10**400}}}))
    row, = staged_vision_menu(tmp_path)
    assert row["latency_ms"] is None and row["input_hw"] is None
    assert not staged_models_ready(tmp_path)


def test_benchmark_only_selects_legacy_dino(tmp_path, monkeypatch):
    from scripts.models import stage_vision_models as stage

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"models": {"dinov2": {"name": "legacy"}}}))
    def benchmark(root, selected):
        assert root == tmp_path and selected == ["dinov2"]
        return {"host": {"gpu_name": "fixture"}, "models": {"dinov2": {"warm_median_ms": 3}}}
    monkeypatch.setattr(stage, "benchmark_staged_engines", benchmark)
    assert stage.main(["--dir", str(tmp_path), "--benchmark-only"]) == 0
    assert json.loads(manifest.read_text())["models"]["dinov2"]["warm_median_ms"] == 3


def test_host_benchmark_uses_selected_engines_excludes_cold_runs_and_closes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from rax.vision import engine as worker
    import sys

    models = {"rfdetr": {"input_hw": [4, 4], "warm_median_ms": 999, "warm_p95_ms": 999},
              "dinov3": {"input_hw": [4, 4]}}
    (tmp_path / "manifest.json").write_text(json.dumps({"models": models}))
    path = tmp_path / "fixture.engine"
    path.write_bytes(b"fixture")
    clock = [0.]
    states = []
    durations = iter([1000, 500, 1, 3, 7, 9])

    class Runner:
        io_buffer_bytes = 25

        def __init__(self):
            self.path = path

        def infer(self, feed):
            clock[0] += next(durations) / 1000
            states.append("infer")
            return {}

        def close(self):
            states.append("close")

    def load(engine, *, benchmark):
        assert benchmark
        assert list(engine.manifest["models"]) == ["rfdetr"]
        engine._runners["rfdetr"] = Runner()

    monkeypatch.setitem(sys.modules, "tensorrt", SimpleNamespace(
        Logger=type("Logger", (), {"ERROR": 0, "__init__": lambda self, level: None}),
        Runtime=lambda logger: object(), __version__="fixture"))
    monkeypatch.setattr(worker, "_load_cudart", lambda: object())
    monkeypatch.setattr(worker.LocalVisionEngine, "_load_all", load)
    monkeypatch.setattr(worker.time, "perf_counter", lambda: clock[0])
    from rax.vision import worker as worker_cli
    monkeypatch.setattr(worker_cli.ctypes, "CDLL", lambda name: object())
    report = worker_cli.benchmark_models(tmp_path, ["rfdetr"], 2, 4)
    assert states == ["infer"] * 6 + ["close"]
    rf = report["models"]["rfdetr"]
    assert rf["warm_median_ms"] == 5 and rf["warm_p95_ms"] == 8.7
    assert rf["engine_mb"] == len(b"fixture") / 1e6
    assert report["host"]["tensorrt_version"] == "fixture" and "hostname" not in report["host"]
    assert report["host"]["machine"] and report["host"]["memory_gib"] > 0
