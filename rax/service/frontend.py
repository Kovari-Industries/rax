"""Host-owned robot/API MCP server: the agent's only path to the robot and to Gemini.

One process per session owns the robot backend (rax.robots.registry). It speaks
newline-delimited JSON-RPC (MCP tools) on a private Unix socket, multiplexing the
agent CLI's stdio bridge (rax/harness/mcp_bridge.py) and the agent's own
Python scripts (sdk/runtime.py). Ordinary calls share one
dispatcher, so two clients never start motion at once. Backends can declare
status tools that use a separate dispatcher. Stop tools bypass both dispatchers
and frontend audit I/O; the backend records their execution. Socket reads and image
writes do not occupy a dispatcher. Without --socket it serves one client on stdin/stdout.
"""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
import uuid

from rax.robots.registry import make_backend
from rax.json_io import jsonable
from .billing import reserve_cost
from .config import Configuration
from . import operator
from .vision import VISION_TOOLS, VISION_TOOL_NAMES, LocalVisionService
from .errors import public_failure
from .gemini import GeminiRouter, MAX_REQUEST_BYTES, load_key
from .plugins import load_task_plugin
from .session import Session
from .timing import Timings

PROTOCOL_VERSION = '2025-06-18'


def tool(name, description, properties=None, required=()):
    return {'name': name, 'description': description, 'inputSchema': {'type': 'object',
            'properties': properties or {}, 'required': list(required), 'additionalProperties': False}}


STATUS = tool('status', 'Session task, wall-clock and Gemini budgets, and the live robot summary.')
WAIT_ACTION = tool(
    'rax_wait_action',
    'Wait up to wait_s seconds (default 5.0, max 10.0) for an Evo or RAX base/mapping action to reach a terminal '
    'state (succeeded, blocked, failed, cancelled), polling evo_action_status internally on a dedicated wait lane '
    'without blocking evo_observe, evo_status, or evo_cancel. Never cancels or stops the robot on timeout: '
    'returns the latest status with timed_out=true if still running so you can wait again, observe, or cancel.',
    {
        'action_id': {'type': 'string', 'minLength': 1, 'maxLength': 1024,
                      'description': 'Action ID returned by an evo_* motion tool, rax_move_base, or rax_map_move.'},
        'wait_s': {'type': 'number', 'minimum': 0.1, 'maximum': 10.0,
                   'description': 'Maximum seconds to wait before returning the latest status (default 5.0).'},
    },
    ['action_id'],
)
OPERATOR = tool('request_operator',
    'Ask the human operator for help or for a scene reset, and wait for the answer. kind "reset": the '
    'operator rearranges the scene (e.g. after a cube fell off the table or to start a new attempt) and '
    'replies when done; "help": a genuine external block you cannot solve through the tools (stuck or '
    'unreachable object, unclear task, robot fault) — do not call help for strategy hints, grasp angles, '
    'or optional calibration while the robot is healthy and session budget remains. Say exactly what you '
    'need. The robot does nothing while you wait; observe again after the answer, because the scene may '
    'have changed. If the request times out with no reply and the robot is healthy, re-observe and '
    'continue autonomously with a different approach rather than ending the session.',
    {'kind': {'type': 'string', 'enum': ['help', 'reset']},
     'message': {'type': 'string', 'maxLength': 4000},
     'timeout_s': {'type': 'number', 'minimum': 30, 'maximum': 3600,
                   'description': 'How long to wait for the answer (default 900).'}},
    ['kind', 'message'])
SKILL_MERGE = tool('skill_library_merge',
    "Merge your session branch of the skill library (the clone in skill-library/) into the library's main, so "
    'later sessions get your skills. Only committed changes count (git add, git commit first). The harness '
    'checks the format and evidence of every skill you changed (see the continual-learning skill) and merges; '
    'it returns problems to fix, or conflicts to resolve by merging origin/main, or the merged commit.',
    {'message': {'type': 'string', 'maxLength': 500,
                 'description': 'What this merge adds or changes, one line.'}}, ['message'])
GEMINI = {
    'name': 'gemini_generate',
    'description': ('OpenRouter-style chat completion via Gemini 4 Neon: text/images, JSON schema output and '
                    'client function calling. Returns the complete assistant message plus usage/cost/API budget; '
                    'Gemini spending is capped for the session. Per-request size/output limits apply. Preserve '
                    'assistant messages including reasoning_details when sending tool results. Tool calls are '
                    'data only: your script validates and executes functions. Images: {type: image, mimeType: '
                    'image/png or image/jpeg, data: base64}, or image_url with an inline data URL. No paths, '
                    'remote URLs or server tools. See the gemini skill references/api.md.'),
    'inputSchema': {'type': 'object', 'additionalProperties': False, 'required': ['messages'], 'properties': {
        'messages': {'type': 'array', 'minItems': 1, 'maxItems': 64, 'items': {'type': 'object'},
                     'description': 'Chat messages: system/user/assistant/tool. Tool results use tool_call_id '
                                    'and string content; preserve complete assistant messages.'},
        'max_tokens': {'type': 'integer', 'minimum': 1, 'maximum': 16384},
        'temperature': {'type': 'number', 'minimum': 0, 'maximum': 2},
        'response_format': {'type': 'object', 'description': 'text, json_object, or json_schema with {name, strict, schema}.'},
        'tools': {'type': 'array', 'maxItems': 64, 'items': {'type': 'object'},
                  'description': 'Client function declarations: {type: function, function: {name, description, parameters, strict?}}.'},
        'tool_choice': {'oneOf': [{'type': 'string', 'enum': ['auto', 'none', 'required']}, {'type': 'object'}],
                        'description': 'Or {type: function, function: {name: declared_name}}.'},
        'reasoning': {'type': 'object', 'description': 'OpenRouter reasoning options: effort or max_tokens, optionally enabled/exclude.'},
    }},
}


# A new backend tool needs explicit review before preview sessions can use it.
PREVIEW_TOOLS = frozenset({
    'status', 'mock_observe', 'evo_capabilities', 'evo_status', 'evo_action_status', 'rax_wait_action',
    'evo_observe', 'evo_history', 'evo_preview', 'evo_fk', 'evo_ik',
    'evo_camera_geometry', 'evo_camera_ray', 'evo_pixel_to_position', 'evo_sam_segment',
    'evo_sam_track', 'evo_sam_result', 'evo_sam_cancel', 'rax_scene', 'rax_base_preview',
    'rax_detect_buttons', 'rax_camera_ray',
    'rax_map_state', 'rax_map_plan', 'rax_map_preview', 'rax_map_export',
    *VISION_TOOL_NAMES,
})


class Frontend:
    def __init__(self, session, backend, gemini=None, *, started_at=None, read_only=False, vision=None):
        self.read_only = read_only
        self.s, self.backend, self.gemini = session, backend, gemini
        self.plugin = None
        self.started_at = started_at
        self.timings = Timings()
        # Interlocks (arming, workspace limits, holds) belong to the backend itself; errors reach
        # the agent whole (rax.service.errors), never as a label such as "control uncertain".
        self._dispatch = threading.Lock()
        self._priority_dispatch = threading.Lock()
        self._closing = threading.Event()
        self._priority_tools = frozenset(getattr(backend, "priority_tools", ()))
        self._stop_tools = frozenset(getattr(backend, "stop_tools", ()))
        self._cancel_tools = frozenset(getattr(backend, "cancel_tools", ()))
        self._interrupt_tools = self._stop_tools | self._cancel_tools
        self._backend_tools = {t['name']: t for t in backend.tools()}
        self._has_wait_action = 'evo_action_status' in self._backend_tools
        self._wait_tools = frozenset({'rax_wait_action'}) if self._has_wait_action else frozenset()
        self.plugin = load_task_plugin(session.config, backend)
        if self.plugin and self.plugin.disables_gemini:
            self.gemini = None
        plugin_tool_names = {t['name'] for t in (self.plugin.tools() if self.plugin else ())}
        reserved = {'status', 'gemini_generate', 'request_operator', 'skill_library_merge', 'rax_wait_action',
                    *VISION_TOOL_NAMES, *plugin_tool_names} & self._backend_tools.keys()
        # The persistent skill library clone, when the launcher created one for this workspace.
        self.workspace = Path(session.config.root)/'agent-workspace'
        self.library = (self.workspace/'skill-library'/'.git').is_dir()
        self.vision = vision if vision is not None else LocalVisionService.try_create(self.workspace)
        if reserved:
            raise ValueError(f'Backend tools may not reuse harness tool names: {sorted(reserved)}')

    def tools(self):
        plugin_tools = self.plugin.tools() if self.plugin else ()
        vision_tools = VISION_TOOLS if self.vision else ()
        wait_tools = (WAIT_ACTION,) if self._has_wait_action else ()
        if self.read_only:
            return [STATUS, *wait_tools, *vision_tools, *(t for n, t in self._backend_tools.items() if n in PREVIEW_TOOLS)]
        return [STATUS, OPERATOR, *wait_tools, *plugin_tools, *vision_tools,
                *self._backend_tools.values(), *([GEMINI] if self.gemini else []),
                *([SKILL_MERGE] if self.library else [])]

    def status(self):
        config = self.s.config
        value = {'task': config.task, 'robot': config.robot, 'observation_profile': config.observation_profile,
                 'api_budget': self.s.budget()}
        if self.plugin:
            value.update(self.plugin.status_fields())
        if self.started_at is not None:
            value['session_seconds'] = config.session_seconds
            value['seconds_since_launch'] = round(time.time() - self.started_at, 1)
        try:
            value['robot_status'] = self.backend.status()
        except Exception as exc:
            value['robot_status_error'] = public_failure(exc, operation='status')
        return value

    def gemini_call(self, arguments, failure):
        failure['stage'] = 'api_validation'
        payload, reservation = self.gemini.prepare(arguments)
        cost_reservation = reserve_cost(reservation, payload['max_tokens'])
        failure['stage'] = 'api_budget'
        self.s.charge(reservation, cost_reservation)  # Durable reservation before billable I/O.
        failure['stage'] = 'provider_request'
        value, used = self.gemini.execute(payload, reservation)
        failure['stage'] = 'api_accounting'
        self.s.refund(reservation - used, {**value['usage'], 'cost': value['cost_usd']}, cost_reservation)
        value['budget'] = self.s.budget()
        return value, []

    def _wait_action(self, arguments, failure, *, poll_s=0.15):
        failure['stage'] = 'validation'
        if set(arguments) - {'action_id', 'wait_s'}:
            raise ValueError('rax_wait_action accepts only action_id and wait_s')
        action_id = arguments.get('action_id')
        if not isinstance(action_id, str) or not 1 <= len(action_id) <= 1024:
            raise ValueError('action_id must be a nonempty bounded string')
        raw_wait = arguments.get('wait_s', 5.0)
        if type(raw_wait) not in (int, float) or not math.isfinite(raw_wait) or not 0.1 <= raw_wait <= 10.0:
            raise ValueError('wait_s must be a finite number in [0.1, 10.0]')
        wait_s = float(raw_wait)
        poll_args = {'action_id': action_id}
        validate = getattr(self.backend, 'validate', None)
        if validate:
            validate('evo_action_status', poll_args)

        started = time.monotonic()
        deadline = started + wait_s
        while True:
            if self._closing.is_set():
                raise RuntimeError('Frontend is closing')
            failure['stage'] = 'robot_execution'
            try:
                with self._priority_dispatch:
                    if self._closing.is_set():
                        raise RuntimeError('Frontend is closing')
                    value, images = self.backend.call('evo_action_status', poll_args)
                    if self.plugin:
                        value, images = self.plugin.after_backend_call('evo_action_status', poll_args, value, images)
            except Exception as exc:
                if self.plugin:
                    self.plugin.on_robot_failure('evo_action_status', poll_args, exc)
                raise
            failure['stage'] = 'response'
            now = time.monotonic()
            state = value.get('state') if isinstance(value, dict) else None
            if state in ('succeeded', 'blocked', 'failed', 'cancelled'):
                return {**value, 'timed_out': False, 'waited_s': round(now - started, 3)}, images
            remaining = deadline - now
            if remaining <= 0:
                return {**value, 'timed_out': True, 'waited_s': round(now - started, 3)}, images
            if self._closing.wait(min(poll_s, remaining)):
                raise RuntimeError('Frontend is closing')

    def call(self, name, arguments):
        """One tools/call; returns an MCP CallToolResult."""
        call_id = uuid.uuid4().hex
        failure = {'stage': 'request'}
        priority = isinstance(name, str) and name in self._priority_tools
        interrupt_request = isinstance(name, str) and name in self._interrupt_tools
        wait_request = isinstance(name, str) and name in self._wait_tools
        plugin_request = self.plugin is not None and isinstance(name, str) and self.plugin.handles(name)
        dispatch = (
            nullcontext()
            if (interrupt_request or wait_request)
            else (self._priority_dispatch if priority else self._dispatch)
        )
        with dispatch, self.timings.measure(name if isinstance(name, str) else 'invalid'):
            try:
                if self._closing.is_set():
                    raise RuntimeError('Frontend is closing')
                if self.read_only and (name not in PREVIEW_TOOLS or plugin_request):
                    raise PermissionError('This session permits observation and preview only')
                if plugin_request:
                    failure['stage'] = 'validation'
                if not isinstance(arguments, dict):
                    raise ValueError('Arguments must be an object')
                # Backend interruptions must not wait for frontend audit I/O.
                if not interrupt_request:
                    self.s.audit({'event': 'mcp_request', 'call_id': call_id, 'tool': name, 'arguments': arguments})
                if name == 'status':
                    if arguments:
                        raise ValueError('status takes no arguments')
                    value, images = self.status(), []
                elif wait_request and self._has_wait_action:
                    value, images = self._wait_action(arguments, failure)
                elif plugin_request:
                    value, images = self.plugin.call(self, name, arguments, failure)
                elif name == 'request_operator':
                    failure['stage'] = 'validation'
                    if set(arguments) - {'kind', 'message', 'timeout_s'}:
                        raise ValueError('request_operator takes kind, message, timeout_s')
                    timeout = float(arguments.get('timeout_s', 900))
                    if not 30 <= timeout <= 3600:
                        raise ValueError('timeout_s must be 30..3600')
                    if self.plugin:
                        self.plugin.on_operator_request()
                    request = operator.open_request(self.s.config.root, arguments.get('kind'), arguments.get('message'))
                    print(f"OPERATOR REQUEST [{request['kind']}] {request['message']}", file=sys.stderr, flush=True)
                    failure['stage'] = 'operator_wait'
                    value = operator.wait(self.s.config.root, request, timeout)
                    try:
                        value['robot_status'] = self.backend.status()
                    except Exception as exc:
                        value['robot_status_error'] = public_failure(exc, operation='status')
                    images = []
                elif name == 'skill_library_merge' and self.library:
                    failure['stage'] = 'validation'
                    if set(arguments) - {'message'} or not str(arguments.get('message', '')).strip():
                        raise ValueError('skill_library_merge takes message (one line)')
                    from rax.workspace import skill_library
                    value, images = skill_library.merge(self.s.config, self.workspace, arguments['message']), []
                elif name == 'gemini_generate' and self.gemini:
                    value, images = self.gemini_call(arguments, failure)
                elif name in VISION_TOOL_NAMES and self.vision:
                    failure['stage'] = 'vision'
                    value, images = self.vision.call(name, arguments), []
                elif name in self._backend_tools:
                    failure['stage'] = 'validation'
                    validate = getattr(self.backend, 'validate', None)
                    if validate:
                        validate(name, arguments)
                    if self.plugin and name == 'evo_preview':
                        self.plugin.before_preview(arguments['action'])
                    failure['stage'] = 'robot_execution'
                    if self.plugin and name in self.backend.mutating:
                        value, images = self.plugin.dispatch_motion(name, arguments)
                    else:
                        value, images = self.backend.call(name, arguments)
                    if name == 'evo_capabilities':
                        # The Evo backend admits only known optional contract extensions.
                        self._backend_tools = {t['name']: t for t in self.backend.tools()}
                        if self.read_only:
                            value['tools'] = [t for t in value['tools'] if t['name'] in PREVIEW_TOOLS]
                    if self.plugin:
                        value, images = self.plugin.after_backend_call(name, arguments, value, images)
                        failure['stage'] = 'response'
                else:
                    raise PermissionError('Unknown tool')
                value = jsonable(value)
                result = {'content': [{'type': 'text', 'text': json.dumps(value, allow_nan=False)}, *images]}
                if not interrupt_request:
                    self.s.audit({'event': 'mcp_result', 'call_id': call_id, 'tool': name,
                                  'result': result['content'][0]['text'][:65536], 'images': len(images)})
                return result
            except Exception as exc:
                if self.plugin and failure['stage'] == 'robot_execution' and not wait_request:
                    self.plugin.on_robot_failure(name, arguments, exc)
                # Expected refusals and handled stops carry their own complete message; anything else
                # also gets its traceback tail.
                handled = isinstance(exc, (ValueError, PermissionError)) or getattr(exc, 'handled_stop', False)
                error = jsonable(public_failure(exc, operation=name, stage=failure['stage'],
                                                traceback_tail=not handled))
                try:
                    if not interrupt_request:
                        self.s.audit({'event': 'mcp_error', 'call_id': call_id, **error})
                except Exception:
                    error['audit_recording_failed'] = True
                return {'isError': True, 'content': [{'type': 'text', 'text': json.dumps({'error': error})}]}

    def handle(self, request):
        if not isinstance(request, dict):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid request'}}
        ident = request.get('id')
        try:
            if request.get('jsonrpc') != '2.0':
                raise ValueError('Invalid JSON-RPC')
            method = request.get('method')
            if method == 'initialize':
                result = {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'robot', 'version': '1.0'}}
            elif isinstance(method, str) and method.startswith('notifications/'):
                return None
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': self.tools()}
            elif method == 'tools/call':
                params = request['params']
                result = self.call(params['name'], params.get('arguments', {}))
            else:
                raise PermissionError('Unsupported method')
            return {'jsonrpc': '2.0', 'id': ident, 'result': result}
        except Exception as exc:
            failure = public_failure(exc)
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32000, 'message': failure['reason'], 'data': failure}}

    def _respond(self, line):
        try:
            request = json.loads(line)
        except (ValueError, UnicodeError):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Invalid request'}}
        return self.handle(request)

    def serve_socket(self, listener, stop=None):
        """Bounded socket workers; stop tools bypass ordinary work and image writes."""
        listener.settimeout(0.1)
        stopping = threading.Event()
        clients = {}
        clients_lock = threading.Lock()
        # Retain admission through response transfer. Slow image readers cannot use
        # every connection slot. Each connection preserves its own request order.
        # An asynchronous action backend must not queue a new motion behind a
        # blocked observation: a stop could otherwise overtake and then precede it.
        ordinary = threading.BoundedSemaphore(1 if self._priority_tools else 4)
        priority = threading.BoundedSemaphore(4)
        waits = threading.BoundedSemaphore(2)
        stops = threading.BoundedSemaphore(4)
        # Perception cancellation must not consume robot-stop admission slots.
        cancels = threading.BoundedSemaphore(4)

        def respond(line):
            try:
                request = json.loads(line)
            except (ValueError, UnicodeError):
                request = None
                response = {'jsonrpc': '2.0', 'id': None,
                            'error': {'code': -32700, 'message': 'Invalid request'}}
            else:
                response = None
            params = request.get('params') if isinstance(request, dict) else None
            name = params.get('name') if isinstance(params, dict) else None
            urgent = (isinstance(request, dict) and (
                request.get('method') in ('initialize', 'ping', 'tools/list')
                or (request.get('method') == 'tools/call'
                    and isinstance(name, str) and name in self._priority_tools)))
            interrupt_request = (isinstance(request, dict) and request.get("method") == "tools/call"
                            and isinstance(name, str) and name in self._interrupt_tools)
            wait_request = (isinstance(request, dict) and request.get('method') == 'tools/call'
                            and isinstance(name, str) and name in self._wait_tools)
            admission = ((stops if name in self._stop_tools else cancels) if interrupt_request
                         else (waits if wait_request else (priority if urgent else ordinary)))
            if not admission.acquire(blocking=False):
                return None, {'jsonrpc': '2.0',
                              'id': request.get('id') if isinstance(request, dict) else None,
                              'error': {'code': -32000, 'message': 'Frontend workers busy'}}
            try:
                return admission, response if response is not None else self.handle(request)
            except BaseException:
                admission.release()
                raise

        def connection(client):
            pending = bytearray()
            try:
                while not stopping.is_set() and not self._closing.is_set():
                    client.settimeout(0.2)
                    try:
                        block = client.recv(65536)
                    except socket.timeout:
                        continue
                    if not block:
                        return
                    pending.extend(block)
                    if len(pending) > MAX_REQUEST_BYTES:
                        return
                    while b'\n' in pending:
                        if stopping.is_set() or self._closing.is_set():
                            return
                        line, _, tail = pending.partition(b'\n')
                        pending[:] = tail
                        admission, response = respond(line)
                        try:
                            if response is not None:
                                encoded = json.dumps(response, allow_nan=False).encode() + b'\n'
                                client.settimeout(5)
                                client.sendall(encoded)
                        finally:
                            if admission is not None:
                                admission.release()
            except (ConnectionError, OSError):
                pass
            finally:
                with clients_lock:
                    clients.pop(client, None)
                client.close()

        try:
            while not self._closing.is_set() and not (stop and stop.is_set()):
                try:
                    client, _ = listener.accept()
                except socket.timeout:
                    continue
                with clients_lock:
                    if len(clients) >= 32:
                        client.close()
                        continue
                    worker = threading.Thread(target=connection, args=(client,), daemon=True)
                    clients[client] = worker
                worker.start()
        finally:
            stopping.set()
            self._closing.set()
            with clients_lock:
                active = list(clients)
            for client in active:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def serve(self, reader, writer):
        while line := reader.readline(MAX_REQUEST_BYTES + 1):
            if len(line.encode('utf-8')) > MAX_REQUEST_BYTES:
                writer.write(json.dumps({'jsonrpc': '2.0', 'id': None,
                    'error': {'code': -32600, 'message': 'Request exceeds wire limit'}}) + '\n')
                writer.flush()
                return  # Do not interpret the remaining fragment as another request.
            response = self._respond(line)
            if response is not None:
                writer.write(json.dumps(response, allow_nan=False) + '\n')
                writer.flush()

    def close(self):
        self._closing.set()
        try:
            if self.vision:
                self.vision.close()
            if self.plugin:
                self.plugin.close()
            self.backend.close()
        finally:
            self.s.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--socket', type=Path, help='Serve this private Unix socket instead of stdio')
    parser.add_argument('--gemini-provider', choices=('openrouter', 'google'), default='openrouter')
    parser.add_argument('--key-file', type=Path, help='OpenRouter key for gemini_generate (optional)')
    parser.add_argument('--started-at', type=float, help='Launch wall-clock start (epoch seconds)')
    parser.add_argument('--read-only', action='store_true')
    args = parser.parse_args()
    config = Configuration.load(args.config)
    key = load_key(args.key_file) if args.key_file else None
    session = Session(config)
    try:
        backend = make_backend(config)
    except BaseException:
        session.close()
        raise
    from .gemini_google import GoogleGeminiRouter
    router = GoogleGeminiRouter if args.gemini_provider == 'google' else GeminiRouter
    frontend = Frontend(session, backend, router(key) if key else None,
                        started_at=args.started_at, read_only=args.read_only)
    def stop(*_):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.socket:
            args.socket.unlink(missing_ok=True)
            with socket.socket(socket.AF_UNIX) as listener:
                listener.bind(str(args.socket))
                os.chmod(args.socket, 0o600)
                listener.listen(16)
                print(f'MCP listening on {args.socket}', flush=True)
                frontend.serve_socket(listener)
        else:
            frontend.serve(sys.stdin, sys.stdout)
    finally:
        frontend.close()
        if args.socket:
            args.socket.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
