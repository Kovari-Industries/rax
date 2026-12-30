"""Agent -> operator requests (help, scene reset) answered from the dashboard or `scripts/rax reply`.

Files live in the session root, outside the agent's writable workspace:

    <session>/operator/requests/<id>.json         written by the robot service
    <session>/operator/requests/<id>.reply.json   written by the operator tools

The `request_operator` tool blocks until the reply file appears or the wait times out
(or in interactive sessions, records `status: "interactive_chat"` and returns immediately
so the agent writes its escalation directly in chat); the robot does nothing meanwhile
(the arm holds its last pose).
"""
import json
import os
from pathlib import Path
import re
import time
import uuid

from rax.json_io import write_private_json

KINDS = ('help', 'reset')
INITIAL_STATUSES = ('pending', 'interactive_chat')
REQUEST_ID = re.compile(r'[0-9a-f]{12}')


def directory(session_root):
    return Path(session_root) / 'operator' / 'requests'


def _write(path, value):
    write_private_json(path, value, directory_mode=0o700)


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def open_request(session_root, kind, message, *, status='pending'):
    if kind not in KINDS:
        raise ValueError(f'kind must be one of {KINDS}')
    if status not in INITIAL_STATUSES:
        raise ValueError(f'status must be one of {INITIAL_STATUSES}')
    if not isinstance(message, str) or not message.strip() or len(message) > 4000:
        raise ValueError('message: 1..4000 characters')
    request = {
        'id': uuid.uuid4().hex[:12],
        'kind': kind,
        'message': message.strip(),
        'created': time.time(),
        'status': status,
    }
    _write(directory(session_root) / f"{request['id']}.json", request)
    return request


def reply(session_root, request_id, text='', *, done=True, by=None):
    """Answer a pending request (operator side)."""
    if not REQUEST_ID.fullmatch(str(request_id)):
        raise ValueError('invalid request id')
    path = directory(session_root) / f'{request_id}.json'
    request = _read(path)
    if request is None:
        raise ValueError(f'unknown request {request_id}')
    if request.get('status') != 'pending':
        raise ValueError(f"request {request_id} is {request.get('status')}, not pending")
    answer = {'reply': str(text)[:4000], 'done': bool(done), 'by': by or os.environ.get('USER'), 'time': time.time()}
    _write(directory(session_root) / f'{request_id}.reply.json', answer)
    return answer


def pending(session_root):
    folder = directory(session_root)
    requests = (
        [_read(p) for p in sorted(folder.glob('*.json')) if not p.name.endswith('.reply.json')]
        if folder.is_dir()
        else []
    )
    return [
        r for r in requests
        if r and r.get('status') == 'pending' and not (folder / f"{r['id']}.reply.json").exists()
    ]


def wait(session_root, request, timeout_s, *, poll_s=1.0, clock=time.monotonic, sleep=time.sleep):
    """Block until the operator answers; returns the tool result."""
    folder = directory(session_root)
    started = clock()
    while clock() - started < timeout_s:
        answer = _read(folder / f"{request['id']}.reply.json")
        if answer is not None:
            _write(folder / f"{request['id']}.json", {**request, 'status': 'answered', 'answered': answer['time']})
            return {
                'status': 'answered',
                'reply': answer['reply'],
                'done': answer['done'],
                'waited_s': round(clock() - started, 1),
            }
        sleep(poll_s)
    _write(folder / f"{request['id']}.json", {**request, 'status': 'expired'})
    return {
        'status': 'timeout',
        'reply': None,
        'waited_s': round(clock() - started, 1),
        'note': (
            'No operator answer in time. If the robot is healthy and safe, re-observe and continue '
            'autonomously with a different approach rather than ending the session.'
        ),
    }
