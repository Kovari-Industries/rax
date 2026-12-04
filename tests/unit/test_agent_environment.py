"""Check the real agent environment setup with a small offline project."""
import platform
import subprocess
import sys

from harness.agent_environment import sync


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
