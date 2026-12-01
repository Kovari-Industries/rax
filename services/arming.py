"""Operator motion arming: an operator-owned grant for an Evo run or other robot session.

The agent's sandbox cannot write outside its workspace, so it cannot arm itself. The
backend re-reads the file before and during every motion; disarming stops a running
motion within one servo period.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import time


def bind_evo_run(session_root, control_socket, name):
    """Publish the native owner's run directory to the host operator tools."""
    from services.json_io import write_private_json
    if not isinstance(name, str) or not re.fullmatch(r'motion-run-[a-zA-Z0-9]{6}', name):
        raise ValueError('Evo did not identify its motion run')
    path = Path(control_socket)
    if not path.is_absolute():
        raise ValueError('Evo requires an absolute control socket')
    _live_evo_file(path, name)
    write_private_json(Path(session_root)/'operator'/'evo-run.json',
                       {'socket': str(path), 'run': name}, directory_mode=0o700)


def _read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f'{path.name} must contain a JSON object')
    return value


def arm_file(session_root):
    root = Path(session_root)
    operator = root/'operator'
    binding = operator/'evo-run.json'
    if not binding.exists():
        for config in (root/'configuration.json', root/'operator-input.json'):
            if config.exists() and _read_object(config).get('robot', 'evo-v3') == 'evo-v3':
                raise FileNotFoundError('Awaiting a connection to the Evo motion run')
        return operator/'armed.json'
    value = _read_object(binding)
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


def read(session_root, now=None):
    """{'armed': bool, ...}; expired or unreadable arming counts as disarmed."""
    try:
        path = arm_file(session_root)
        value = _read_object(path)
    except (OSError, ValueError):
        return {'armed': False, 'reason': 'not armed by the operator'}
    now = time.time() if now is None else now
    until = value.get('until')
    if value.get('armed') is not True:
        return {'armed': False, 'reason': value.get('reason') or 'disarmed by the operator'}
    if until is not None and now >= until:
        return {'armed': False, 'reason': 'operator arming expired'}
    return {'armed': True, 'until': until, 'by': value.get('by'), 'since': value.get('since')}


def write(session_root, armed, *, minutes=None, by=None, reason=None):
    path = arm_file(session_root)
    if path.parent == Path(session_root)/'operator':
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    now = time.time()
    value = {'armed': bool(armed), 'since': now, 'by': by or os.environ.get('USER'),
             'until': now + 60 * minutes if armed and minutes else None,
             'reason': reason}
    with tempfile.NamedTemporaryFile(dir=path.parent, mode='w', delete=False) as out:
        temporary = Path(out.name)
        try:
            json.dump(value, out)
            out.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    return value
