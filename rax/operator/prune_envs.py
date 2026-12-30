"""Reclaim installed environments while keeping the rest of each RAX session."""
import fcntl
from pathlib import Path
import shutil
import sys
import time

from rax.json_io import read_json_object
from rax.storage_root import artifact_root


def prune_session(session: Path, cutoff: int, *, apply: bool) -> bool:
    lock_path = session/'launch.lock'
    if session.is_symlink() or lock_path.is_symlink() or not lock_path.is_file():
        return False
    try:
        with lock_path.open('rb') as lock:
            # The launcher holds this same lock through workspace preparation and execution.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lifecycle = read_json_object(session/'agent-lifecycle.json')
            status, finished_at = lifecycle.get('status'), lifecycle.get('finished_at')
            if status not in ('exited', 'failed'):
                return False
            if type(finished_at) not in (int, float) or not 0 < finished_at <= cutoff:
                return False
            workspace = session/'agent-workspace'
            venv = workspace/'.venv'
            if workspace.is_symlink() or venv.is_symlink() or not venv.is_dir() or venv.is_mount():
                return False
            if read_json_object(session/'workspace-manifest.json').get('python_environment') != 'uv':
                return False
            if apply:
                shutil.rmtree(venv)
    except (FileNotFoundError, BlockingIOError, ValueError):
        return False
    return True


def prune_envs(older_than_days: int, *, apply: bool) -> int:
    cutoff = int(time.time()) - older_than_days * 86400
    sessions = artifact_root()/'sessions'
    if sessions.is_symlink():
        print(f'Expected a real sessions directory at {sessions}', file=sys.stderr)
        return 1
    action = 'Removed' if apply else 'Would remove'
    count = failures = 0
    for record in sorted(sessions.glob('*/agent-lifecycle.json')):
        session = record.parent
        try:
            if prune_session(session, cutoff, apply=apply):
                print(f'{action} {session/"agent-workspace/.venv"}')
                count += 1
        except OSError as exc:
            print(f'{session.name}: {exc}', file=sys.stderr)
            failures += 1
    print(f'{action} Python environments from {count} session(s).')
    return int(failures > 0)
