"""Check the real agent environment setup with a small offline project."""
import fcntl
import json
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from rax.harness.environment import PROJECT_FILES, prepare, sync
from rax.operator.cli import main


def test_sync_creates_environment_from_locked_project(tmp_path, monkeypatch):
    monkeypatch.setenv('UV_OFFLINE', '1')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path/'cache'))
    monkeypatch.setenv('UV_PYTHON_DOWNLOADS', 'never')
    project = tmp_path/'project'
    project.mkdir()
    (project/'.python-version').write_text(platform.python_version())
    (project/'pyproject.toml').write_text(
        '[project]\nname = "test-agent"\nversion = "0.1.0"\nrequires-python = ">=3.10"\n')
    subprocess.run(['uv', 'lock', '--project', str(project), '--python', sys.executable], check=True)
    venv = tmp_path/'agent-env'
    python = sync(project, venv, python=sys.executable)
    prefix = subprocess.check_output([python, '-I', '-c', 'import sys; print(sys.prefix)'], text=True)
    assert prefix.strip() == str(venv)


def test_prune_envs_skips_recent_resumable_active_and_symlinked_workspaces(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('RAX_ARTIFACT_ROOT', str(tmp_path))
    sessions = tmp_path/'sessions'
    now = time.time()

    def create(name, status='exited', finished_at=now - 8 * 86400):
        root = sessions/name
        workspace = root/'agent-workspace'
        interpreter = workspace/'.venv/bin/python'
        interpreter.parent.mkdir(parents=True)
        interpreter.touch()
        (root/'launch.lock').touch()
        (root/'agent-lifecycle.json').write_text(json.dumps({'status': status, 'finished_at': finished_at}))
        (root/'workspace-manifest.json').write_text('{"python_environment":"uv"}')
        for name in PROJECT_FILES:
            (workspace/name).touch()
        return workspace

    old = create('old')
    (old/'output').mkdir()
    (old/'output/result').write_text('keep this')
    recent = create('recent', finished_at=now)
    interrupted = create('interrupted', status='stopped')
    prepared = create('prepared', status='prepared-only')
    active = create('active', status='running', finished_at=None)
    locked = create('locked')
    symlinked = create('symlinked')
    external = tmp_path/'external-workspace'
    symlinked.rename(external)
    symlinked.symlink_to(external, target_is_directory=True)

    with (locked.parent/'launch.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert main(['prune-envs']) == 0
        assert 'Would remove Python environments from 1 session(s).' in capsys.readouterr().out
        assert (old/'.venv').is_dir()
        assert main(['prune-envs', '--apply']) == 0
        assert not (old/'.venv').exists()
        assert (old/'output/result').read_text() == 'keep this'
        assert (old/'uv.lock').is_file()
        assert all((ws/'.venv').is_dir() for ws in (recent, interrupted, prepared, active, locked, external))

    with pytest.raises(ValueError, match='session virtual environment is missing'):
        prepare(old, SimpleNamespace(root=old.parent), new=False)
