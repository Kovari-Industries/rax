from contextlib import contextmanager
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def camera_jpeg(width, height, color=(30, 60, 90)):
    from io import BytesIO
    from PIL import Image

    stream = BytesIO()
    Image.new('RGB', (width, height), color).save(stream, format='JPEG')
    return stream.getvalue()


@pytest.fixture(autouse=True)
def artifact_root(tmp_path, monkeypatch):
    """Every test session lives under its own temporary artifact root."""
    monkeypatch.setenv('RAX_ARTIFACT_ROOT', str(tmp_path))
    monkeypatch.delenv('RAX_VISION_MODELS_DIR', raising=False)
    return tmp_path


@contextmanager
def running_http_server(server):
    """Serve local requests until the test ends."""
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.05}, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def configuration(base, *, provider='anthropic', **overrides):
    """A mock-robot session configuration under `base` (which must be in the artifact root)."""
    from rax.service.config import Configuration
    return Configuration(**{'root': Path(base)/'session', 'task': 'stack_cups', 'robot': 'mock',
                            'task_description': 'Stack the red cup on the blue cup.',
                            'agent_provider': provider, **overrides})


def frontend(base, gemini=None):
    """A mock-robot frontend with its own session ledger."""
    from rax.service.frontend import Frontend
    from rax.service.session import Session
    from rax.robots.mock import MockBackend
    config = configuration(base)
    return Frontend(Session(config), MockBackend(config), gemini)


@pytest.fixture
def mock_uv_sync(monkeypatch):
    """Unit tests for workspace layout and CLI arguments can run without a package index."""
    from rax.harness import environment
    from shlex import quote

    def create(project, venv, python=None):
        interpreter = venv/'bin/python'
        interpreter.parent.mkdir(parents=True, exist_ok=True)
        interpreter.write_text(f'#!/bin/sh\nexec {quote(sys.executable)} "$@"\n')
        interpreter.chmod(0o755)
        return interpreter

    monkeypatch.setattr(environment, 'sync', create)
