"""Operator motion arming: an operator-owned grant for an Evo run or other robot session.

Evo checks operator arming before and during motion. Use Evo feedback to verify a stop.
"""
import fcntl
import json
import os
from pathlib import Path
import re
import stat
import time
from rax.json_io import write_private_json


def configured_robot(session_root):
    """Read the explicit robot identity. Old or unreadable configurations have no authority to arm."""
    try:
        return _read_object(Path(session_root)/'operator-input.json').get('robot')
    except (OSError, ValueError):
        return None


def arm_evo_session(session_root, *, minutes=None, by=None):
    if configured_robot(session_root) != 'evo-v3':
        raise PermissionError('Only a configured Evo v3 session can be armed')
    write(session_root, True, minutes=minutes, by=by)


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


def _read_evo_binding(session_root):
    binding = Path(session_root)/'operator'/'evo-run.json'
    if not binding.exists():
        return None
    value = _read_object(binding)
    socket_path, run_name = value.get('socket'), value.get('run')
    if not isinstance(socket_path, str) or not isinstance(run_name, str):
        return None
    return socket_path, run_name


def read_live_status(session_root, *, now=None, status_reader=None):
    """Combine operator arming file state with Evo's live ``motion_blocked`` latch when reachable."""
    state = dict(read(session_root, now=now))
    try:
        arm_file(session_root)
        binding = _read_evo_binding(session_root)
    except (OSError, ValueError):
        return state
    if binding is None:
        return state
    socket_path, run_name = binding
    try:
        if status_reader is not None:
            live = status_reader(socket_path)
        else:
            from rax.robots.evo_v3.backend import EvoReader

            live = EvoReader({'control_socket': socket_path, 'socket_timeout_s': 1.0}).read('status')
    except (OSError, ValueError, RuntimeError):
        state['evo_reachable'] = False
        return state
    if not isinstance(live, dict) or live.get('motion_run') != run_name:
        return state
    state['evo_reachable'] = True
    state['motion_blocked'] = bool(live.get('motion_blocked'))
    state['evo_armed'] = live.get('armed')
    if live.get('motion_blocked') is True:
        state['armed'] = False
        state['reason'] = 'motion blocked on Evo after unverified stop (restart Evo required)'
    return state


def format_status_line(session_root, *, now=None, status_reader=None):
    """Format one operator status line, surfacing Evo's latched ``motion_blocked`` state."""
    root = Path(session_root)
    state = read_live_status(root, now=now, status_reader=status_reader)
    if state.get('motion_blocked') is True:
        return f'MOTION_BLOCKED (restart Evo required)  {root.name}'
    extra = '' if not state.get('until') else f" until {time.strftime('%H:%M', time.localtime(state['until']))}"
    return f"{'ARMED   ' if state['armed'] else 'disarmed'}{extra}  {root.name}"


def write(session_root, armed, *, minutes=None, by=None, reason=None):
    path = arm_file(session_root)
    now = time.time()
    value = {'armed': bool(armed), 'since': now, 'by': by or os.environ.get('USER'),
             'until': now + 60 * minutes if armed and minutes else None,
             'reason': reason}
    write_private_json(path, value, directory_mode=0o700,
                       create_parent=path.parent == Path(session_root)/'operator')
    return value
