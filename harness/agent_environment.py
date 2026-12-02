"""Resolve agent dependencies separately from the trusted robot service."""
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PROJECT_FILES = ('pyproject.toml', 'uv.lock', '.python-version')


def sync(project, venv, python=None):
    uv = shutil.which('uv')
    if not uv:
        raise RuntimeError('Install uv on the RAX host to prepare an agent environment')
    command = [uv, 'sync', '--project', str(project), '--locked', '--no-build',
               '--no-install-project', '--no-default-groups', '--link-mode', 'copy']
    if python:
        # An explicit interpreter must match the one frozen with the project.
        version = subprocess.check_output([str(python), '-I', '-c',
                                           'import platform; print(platform.python_version())'], text=True).strip()
        if version != (project/'.python-version').read_text().strip():
            raise ValueError(f'Agent Python {version} does not match the project .python-version')
        command.extend(['--python', str(python)])
    env = {**os.environ, 'UV_PROJECT_ENVIRONMENT': str(venv)}
    subprocess.run(command, env=env, check=True)
    return venv/'bin/python'


def prepare(workspace, config, *, new):
    if new:
        for name in PROJECT_FILES:
            shutil.copyfile(ROOT/name, workspace/name)
    else:
        manifest = json.loads((config.root/'workspace-manifest.json').read_text())
        if manifest.get('python_environment') != 'uv' and not (workspace/'uv.lock').is_file():
            # An older session can contain site-specific packages in .pylib.
            return
        if any((workspace/name).is_symlink() or not (workspace/name).is_file() for name in PROJECT_FILES):
            raise ValueError('A locked session must retain its regular uv project files')
        if (workspace/'.venv').is_symlink():
            raise ValueError('A session virtual environment must be inside its workspace')
        # Only the sandboxed agent can run or change its existing environment.
        # A workspace can contain Python startup hooks and editable dependencies.
        return
    sync(workspace, workspace/'.venv', config.agent_python or os.getenv('RAX_AGENT_PYTHON'))


def shell_environment(workspace, legacy_bin, extra_path=()):
    if (workspace/'uv.lock').is_file():
        venv = workspace/'.venv'
        paths = [venv/'bin', *extra_path]
        uv = shutil.which('uv')
        if uv:
            paths.append(Path(uv).parent)
        env = {'VIRTUAL_ENV': str(venv), 'UV_CACHE_DIR': str(workspace/'tmp/uv-cache'),
               'PYTHONNOUSERSITE': '1', 'PYTHONPATH': str(workspace)}
    else:
        paths = [legacy_bin, *extra_path]
        env = {'PYTHONPATH': f'{workspace}:{workspace}/.pylib'}
    env['PATH'] = ':'.join(map(str, [*paths, '/usr/local/bin', '/usr/bin', '/bin']))
    return env
