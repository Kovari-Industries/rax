"""Identify the operator-owned arming file for a live Evo motion run."""
import fcntl
import os
import re
import stat
from pathlib import Path

from rax.json_io import read_json_object, write_private_json


def bind_evo_run(session_root, control_socket, name):
    """Publish the native owner's run directory to the host operator tools."""
    if not isinstance(name, str) or not re.fullmatch(r'motion-run-[a-zA-Z0-9]{6}', name):
        raise ValueError('Evo did not identify its motion run')
    path = Path(control_socket)
    if not path.is_absolute():
        raise ValueError('Evo requires an absolute control socket')
    _live_evo_file(path, name)
    write_private_json(Path(session_root)/'operator'/'evo-run.json',
                       {'socket': str(path), 'run': name}, directory_mode=0o700)


def bound_arm_file(session_root):
    binding = Path(session_root)/"operator"/"evo-run.json"
    value = read_json_object(binding)
    socket, name = value.get('socket'), value.get('run')
    if not isinstance(socket, str) or not isinstance(name, str):
        raise ValueError('Invalid Evo motion run binding')
    return _live_evo_file(Path(socket), name)


def _live_evo_file(socket, name):
    if not socket.is_absolute() or not re.fullmatch(r'motion-run-[a-zA-Z0-9]{6}', name):
        raise ValueError('Invalid Evo motion run')
    directory = socket.parent/name
    for item in (socket.parent, directory):
        info = item.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError('Unsafe Evo motion directory')
    # Evo holds this file locked for the life of this backend. SIGKILL releases it.
    with (directory/'owner').open('rb') as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return directory/'armed.json'
    raise FileNotFoundError('This Evo motion run has ended')


def read_evo_binding(session_root):
    binding = Path(session_root)/'operator'/'evo-run.json'
    if not binding.exists():
        return None
    value = read_json_object(binding)
    socket_path, run_name = value.get('socket'), value.get('run')
    if not isinstance(socket_path, str) or not isinstance(run_name, str):
        return None
    return socket_path, run_name


def ensure_run_binding(root, control_socket, motion_run):
    binding = root / "operator/evo-run.json"
    needs_binding = not binding.exists()
    if not needs_binding:
        try:
            bound_arm_file(root)
        except FileNotFoundError:
            needs_binding = True
    if needs_binding:
        bind_evo_run(root, control_socket, motion_run)
