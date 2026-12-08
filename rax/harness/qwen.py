"""Operator-side lifecycle and sandbox for the local TensorRT VLM."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from rax.harness import launcher
from rax.storage_root import PROJECT


def isolation():
    bwrap = shutil.which('bwrap')
    if not bwrap:
        raise RuntimeError('Qwen requires Bubblewrap')
    return [bwrap, '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent',
            '--new-session', '--cap-drop', 'ALL', '--clearenv', '--proc', '/proc', '--dev', '/dev']


def preflight():
    # Check the target's namespace policy before the frontend acquires any robot lease.
    args = isolation()
    for path in ('/usr', '/bin', '/lib', '/lib64'):
        if Path(path).exists():
            args.extend(['--ro-bind', path, path])
    result = subprocess.run([*args, '--', '/usr/bin/true'], capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError(f'Qwen sandbox unavailable. {result.stderr.strip()} '
                           f'See "Bubblewrap namespace setup" in {PROJECT / "docs/AGENT_HARNESSES.md"}.')


def command(root, prompt):
    workspace = root / launcher.WORKSPACE_NAME
    sock = launcher.socket_path(root)
    base = Path(json.loads((root / 'workspace-manifest.json').read_text())['python_base'])
    args = [*isolation(),
            '--tmpfs', '/tmp', '--setenv', 'HOME', '/tmp', '--setenv', 'RAX_MCP_SOCKET', '/run/robot.sock',
            '--setenv', 'PATH', f'{workspace}/.venv/bin:/usr/bin:/bin']
    mounts = [(p, p) for p in ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache') if Path(p).exists()]
    if not base.is_relative_to('/usr'):
        mounts.extend([(base / p, base / p) for p in ('bin', 'lib')])
    mounts.extend([(sock, '/run/robot.sock'), (sock.with_suffix('.qwen.sock'), '/run/model.sock'),
                   (PROJECT / 'sdk/runtime.py', '/runtime/runtime.py'),
                   (PROJECT / 'rax/harness/qwen_agent.py', '/runtime/agent.py')])
    for src, dst in mounts:
        args.extend(['--ro-bind', str(src), str(dst)])
    return [*args, '--bind', str(workspace), str(workspace), '--chdir', str(workspace),
            '--', '/usr/bin/python3', '-I', '/runtime/agent.py', prompt]


@contextmanager
def worker(config, deadline, log):
    home = Path(os.environ.get('RAX_QWEN_HOME', Path.home() / '.cache/rax/qwen')).resolve()
    python = home / 'venv/bin/python'
    if not python.is_file() or not (home / 'ready.json').is_file():
        raise RuntimeError('Run scripts/export_qwen_thor.sh on this Thor before starting Qwen')
    if home.is_relative_to(config.root) or config.root.is_relative_to(home):
        raise ValueError('Keep the Qwen installation separate from sessions')
    preflight()
    address = launcher.socket_path(config.root).with_suffix('.qwen.sock')
    address.parent.mkdir(mode=0o700, exist_ok=True)
    st = address.parent.stat()
    if address.parent.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise RuntimeError('Unsafe socket directory')
    address.unlink(missing_ok=True)
    proc = subprocess.Popen([str(python), '-I', str(PROJECT / 'rax/harness/qwen_engine.py'), 'serve',
                             str(home), '--address', str(address), '--ledger', str(config.root / 'model-calls.json'),
                             '--budget', str(config.max_model_calls)], cwd=home, stdin=subprocess.DEVNULL,
                            stdout=log, stderr=log, env={'HOME': str(Path.home()), 'HF_HUB_OFFLINE': '1',
                                                        'PATH': '/usr/local/cuda/bin:/usr/bin:/bin'})
    try:
        while not address.is_socket():
            if proc.poll() is not None:
                raise RuntimeError('Qwen engine load failed. See frontend.log')
            if time.monotonic() >= deadline:
                raise TimeoutError('Qwen engine load exceeded session deadline')
            time.sleep(0.1)
        yield
    finally:
        launcher.stop(proc)
        address.unlink(missing_ok=True)
