"""Session MCP tool dispatch and admission policy."""
from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import threading
import time
import uuid

from rax.json_io import jsonable
from rax.storage_root import PROJECT
from rax.vision.tools import VISION_TOOL_NAMES, VISION_TOOLS

from . import requests as operator_requests
from .errors import public_failure
from .gemini.pricing import reserve_cost
from .tools import GEMINI, OPERATOR, SKILL_MERGE, STATUS, WAIT_ACTION

# A new backend tool needs explicit review before preview sessions can use it.
PREVIEW_TOOLS = frozenset({
    'status', 'mock_observe', 'evo_capabilities', 'evo_status', 'evo_action_status', 'rax_wait_action',
    'evo_observe', 'evo_history', 'evo_preview', 'evo_fk', 'evo_ik',
    'evo_camera_geometry', 'evo_camera_ray', 'evo_pixel_to_position', 'evo_sam_segment',
    'evo_sam_track', 'evo_sam_result', 'evo_sam_cancel', 'rax_scene', 'rax_base_preview',
    'rax_detect_buttons', 'rax_camera_ray',
    'evo_dynamics',
    *VISION_TOOL_NAMES,
})

MCP_SURFACES = ('core', 'full')
TERMINAL_ACTION_STATES = frozenset({'succeeded', 'blocked', 'failed', 'cancelled'})


class ObservationPath:
    """Admit only the installed arm sequence, with a preview and verified stop per step."""

    def __init__(self, config):
        if config.robot != 'evo-v3' or config.task != 'fold_towel' or config.task_plugin:
            raise ValueError('Invalid wrist observation session')
        # Never take motion permissions from a workspace or a revised bundle.
        manifest = PROJECT / 'tasks' / 'fold_towel' / 'policy' / 'policy.json'
        spec = json.loads(manifest.read_text())['parameters']['observe']
        arms = {f'{side}_joint{i}' for side in ('left', 'right') for i in range(1, 8)}
        if not spec['enabled'] or not spec['waypoints'] or any(set(w) != arms for w in spec['waypoints']):
            raise ValueError('Observation requires complete arm-only waypoints')
        self.steps = [{'targets': w, 'speed_scale': spec['speed_scale']} for w in spec['waypoints']]
        self.previewed = False
        self.pending = None

    def admit(self, arguments):
        if self.pending or not self.previewed or not self.steps or arguments != self.steps[0]:
            raise PermissionError('Only the next previewed observation waypoint is permitted')
        # A lost reply cannot make the dispatch retryable.
        self.previewed = False
        self.pending = True

    def record(self, name, arguments, value):
        if name == 'evo_preview':
            self.previewed = bool(
                self.steps and not self.pending and value.get('valid') is True
                and arguments.get('action') == {'kind': 'move_body', **self.steps[0]}
            )
        elif name == 'evo_move_body':
            self.pending = value['action_id']
        elif name == 'evo_action_status' and self.pending and arguments.get('action_id') == self.pending:
            if value.get('state') == 'succeeded' and value.get('physical_stop_verified') is True:
                self.steps.pop(0)
                self.pending = None


class FoldPreview:
    """Require a valid pickup/proof-lift or fold preview before retaining a grip."""

    def __init__(self):
        self.ready_sides: set[str] = set()

    @staticmethod
    def complete(action):
        # Shared planner order: hover, descent, gather, proof, carry, lower, withdraw, lift.
        path = action.get('waypoints') or ()
        if action.get('kind') != 'move_pair' or action.get('frame') != 'base_link' or len(path) < 8:
            return False
        if not all(wp.get('left_contact_in_palm_m') and wp.get('right_contact_in_palm_m') for wp in path):
            return False
        points = [wp['midpoint'] for wp in path]
        hover, seat, gather, proof = points[:4]
        lower, withdraw, clear = points[-3:]
        return (hover[2] > seat[2] and proof[2] > gather[2]
                and max(p[2] for p in points[4:-3]) > lower[2]
                and math.dist(gather[:2], lower[:2]) > math.dist(seat[:2], gather[:2])
                and path[-2]['separation'] != path[-3]['separation'] and clear[2] > withdraw[2])

    @classmethod
    def covered_sides(cls, action):
        """Sides authorized for retained grip by a valid Cartesian pickup, proof-lift, or fold preview."""
        if not isinstance(action, dict) or action.get('frame') != 'base_link':
            return set()
        path = action.get('waypoints') or ()
        if not path:
            return set()
        kind = action.get('kind')
        if kind == 'move_pair':
            return {'left', 'right'}
        if kind == 'follow_path':
            return {side for side in ('left', 'right') if any(isinstance(wp, dict) and wp.get(side) for wp in path)}
        return set()

    @staticmethod
    def _grip_sides(arguments):
        side = arguments.get('side')
        if side == 'both':
            return {'left', 'right'}
        return {side} if side in ('left', 'right') else set()

    def before(self, name, arguments):
        if name in ('evo_hold', 'evo_cancel', 'evo_drive', 'evo_move_carriage', 'evo_move_neck'):
            self.ready_sides.clear()
        if name == 'evo_preview':
            self.ready_sides -= self.covered_sides(arguments.get('action'))
        if name == 'evo_set_grip' and arguments.get('retain'):
            needed = self._grip_sides(arguments)
            if not needed or not needed <= self.ready_sides:
                raise PermissionError('Preview a valid pickup, proof-lift, or fold path before retaining a grip')

    def record(self, name, arguments, result):
        if name == 'evo_preview':
            sides = self.covered_sides(arguments.get('action'))
            if sides and result.get('valid') is True:
                self.ready_sides |= sides
        elif name in ('evo_status', 'evo_action_status'):
            last = (result.get('last_action') or {}) if name == 'evo_status' else result
            if last.get('state') in ('failed', 'cancelled', 'blocked'):
                self.ready_sides.clear()


class ToolDispatcher:
    """Apply one session's tool permissions, concurrency policy, and audit hooks."""

    def __init__(
        self,
        session,
        backend,
        gemini,
        *,
        plugin=None,
        vision=None,
        started_at=None,
        read_only=False,
        observe_only=False,
        mcp_surface='core',
    ):
        if mcp_surface not in MCP_SURFACES:
            raise ValueError(f'mcp_surface must be one of {MCP_SURFACES}, got {mcp_surface!r}')
        if observe_only and (read_only or plugin):
            raise ValueError('Conflicting observation permissions')
        self.observation_path = ObservationPath(session.config) if observe_only else None
        self.fold_preview = (FoldPreview() if not (plugin or read_only or observe_only)
                             and getattr(session.config, 'robot', None) == 'evo-v3'
                             and getattr(session.config, 'task', None) == 'fold_towel' else None)
        self.read_only = read_only
        self.permitted = PREVIEW_TOOLS | {'evo_move_body', 'evo_cancel'} if observe_only else PREVIEW_TOOLS
        self.mcp_surface = mcp_surface
        self.s, self.backend, self.gemini = session, backend, gemini
        self.plugin = plugin
        self.vision = vision
        self.started_at = started_at
        # Interlocks (arming, workspace limits, holds) belong to the backend itself; errors reach
        # the agent whole (rax.service.errors), never as a label such as "control uncertain".
        self._dispatch = threading.Lock()
        self._priority_dispatch = threading.Lock()
        self.closing = threading.Event()
        self._priority_tools = frozenset(getattr(backend, 'priority_tools', ()))
        self._stop_tools = frozenset(getattr(backend, 'stop_tools', ()))
        self._cancel_tools = frozenset(getattr(backend, 'cancel_tools', ()))
        core_tools = getattr(backend, 'core_tools', None)
        self._core_backend_tools = None if core_tools is None else frozenset(core_tools)
        self._backend_tools = {t['name']: t for t in backend.tools()}
        self._has_wait_action = 'evo_action_status' in self._backend_tools
        self._wait_tools = frozenset({'rax_wait_action'}) if self._has_wait_action else frozenset()
        # The persistent skill library clone, when the launcher created one for this workspace.
        self.workspace = Path(session.config.root) / 'agent-workspace'
        self.library = (self.workspace / 'skill-library' / '.git').is_dir()
        self.check_tool_names()

    def check_tool_names(self):
        plugin_tool_names = {t['name'] for t in (self.plugin.tools() if self.plugin else ())}
        reserved = {
            'status', 'gemini_generate', 'request_operator', 'skill_library_merge', 'rax_wait_action',
            *VISION_TOOL_NAMES, *plugin_tool_names,
        } & self._backend_tools.keys()
        if reserved:
            raise ValueError(f'Backend tools may not reuse harness tool names: {sorted(reserved)}')

    @property
    def ordinary_slots(self):
        # Never queue a new motion behind a blocked observation on an asynchronous backend.
        return 1 if self._priority_tools else 4

    def tool_lane(self, name):
        if isinstance(name, str):
            if name in self._stop_tools:
                return 'stop'
            if name in self._cancel_tools:
                return 'cancel'
            if name in self._wait_tools:
                return 'wait'
            if name in self._priority_tools:
                return 'priority'
        return 'ordinary'

    def _assemble_tools(self, backend_tools, *, include_cli_only):
        plugin_tools = self.plugin.tools() if self.plugin else ()
        vision_tools = VISION_TOOLS if (self.vision and include_cli_only) else ()
        wait_tools = (WAIT_ACTION,) if self._has_wait_action else ()
        gemini_tools = (GEMINI,) if (self.gemini and include_cli_only) else ()
        skill_tools = (SKILL_MERGE,) if self.library else ()
        if self.read_only or self.observation_path:
            return [STATUS, *wait_tools, *vision_tools, *(t for t in backend_tools if t['name'] in self.permitted)]
        return [
            STATUS, OPERATOR, *wait_tools, *plugin_tools, *vision_tools,
            *backend_tools, *gemini_tools, *skill_tools,
        ]

    def tools(self):
        """All tools callable in this session (slim wire schemas)."""
        return self._assemble_tools(list(self._backend_tools.values()), include_cli_only=True)

    def full_tools(self):
        """All tools callable in this session with full un-slimmed schemas."""
        if hasattr(self.backend, 'full_tools'):
            allowed = self._backend_tools.keys()
            backend_tools = [t for t in self.backend.full_tools() if t['name'] in allowed]
        else:
            backend_tools = list(self._backend_tools.values())
        return self._assemble_tools(backend_tools, include_cli_only=True)

    def mcp_tools(self):
        """Eager MCP tools/list surface advertised to the LLM harness."""
        if self.mcp_surface == 'full':
            return self.tools()
        backend_tools = [
            t for n, t in self._backend_tools.items()
            if self._core_backend_tools is None or n in self._core_backend_tools
        ]
        return self._assemble_tools(backend_tools, include_cli_only=False)

    def status(self):
        config = self.s.config
        value = {
            'task': config.task,
            'robot': config.robot,
            'observation_profile': config.observation_profile,
            'api_budget': self.s.budget(),
        }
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

    def _call_operator(self, arguments, failure):
        failure['stage'] = 'validation'
        if set(arguments) - {'kind', 'message', 'timeout_s'}:
            raise ValueError('request_operator takes kind, message, timeout_s')
        timeout = float(arguments.get('timeout_s', 900))
        if not 30 <= timeout <= 3600:
            raise ValueError('timeout_s must be 30..3600')
        if self.plugin:
            self.plugin.on_operator_request()
        request = operator_requests.open_request(self.s.config.root, arguments.get('kind'), arguments.get('message'))
        print(f"OPERATOR REQUEST [{request['kind']}] {request['message']}", file=sys.stderr, flush=True)
        failure['stage'] = 'operator_wait'
        value = operator_requests.wait(self.s.config.root, request, timeout)
        try:
            value['robot_status'] = self.backend.status()
        except Exception as exc:
            value['robot_status_error'] = public_failure(exc, operation='status')
        return value, []

    def _call_skill_merge(self, arguments, failure):
        failure['stage'] = 'validation'
        if set(arguments) - {'message'} or not str(arguments.get('message', '')).strip():
            raise ValueError('skill_library_merge takes message (one line)')
        from rax.workspace import skill_library
        return skill_library.merge(self.s.config, self.workspace, arguments['message']), []

    def _call_backend(self, name, arguments, failure):
        failure['stage'] = 'validation'
        validate = getattr(self.backend, 'validate', None)
        if validate:
            validate(name, arguments)
        if self.observation_path:
            if name == 'evo_preview':
                self.observation_path.previewed = False
            elif name == 'evo_move_body':
                self.observation_path.admit(arguments)
        if self.fold_preview:
            self.fold_preview.before(name, arguments)
        if self.plugin and name == 'evo_preview':
            self.plugin.before_preview(arguments['action'])
        failure['stage'] = 'robot_execution'
        if self.plugin and name in self.backend.mutating:
            value, images = self.plugin.dispatch_motion(name, arguments)
        else:
            value, images = self.backend.call(name, arguments)
        if self.observation_path:
            self.observation_path.record(name, arguments, value)
        if self.fold_preview:
            self.fold_preview.record(name, arguments, value)
        if name == 'evo_capabilities':
            # The Evo backend admits only known optional contract extensions.
            self._backend_tools = {t['name']: t for t in self.backend.tools()}
            if self.read_only or self.observation_path:
                value['tools'] = [t for t in value['tools'] if t['name'] in self.permitted]
        if self.plugin:
            value, images = self.plugin.after_backend_call(name, arguments, value, images)
            failure['stage'] = 'response'
        return value, images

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
            if self.closing.is_set():
                raise RuntimeError('Frontend is closing')
            failure['stage'] = 'robot_execution'
            try:
                with self._priority_dispatch:
                    if self.closing.is_set():
                        raise RuntimeError('Frontend is closing')
                    value, images = self.backend.call('evo_action_status', poll_args)
                    if self.fold_preview:
                        self.fold_preview.record('evo_action_status', poll_args, value)
                    if self.plugin:
                        value, images = self.plugin.after_backend_call('evo_action_status', poll_args, value, images)
            except Exception as exc:
                if self.plugin:
                    self.plugin.on_robot_failure('evo_action_status', poll_args, exc)
                raise
            failure['stage'] = 'response'
            now = time.monotonic()
            state = value.get('state') if isinstance(value, dict) else None
            if state in TERMINAL_ACTION_STATES:
                return {**value, 'timed_out': False, 'waited_s': round(now - started, 3)}, images
            remaining = deadline - now
            if remaining <= 0:
                return {**value, 'timed_out': True, 'waited_s': round(now - started, 3)}, images
            if self.closing.wait(min(poll_s, remaining)):
                raise RuntimeError('Frontend is closing')

    def _dispatch_tool(self, name, arguments, failure, *, wait_request, plugin_request):
        if name == 'status':
            if arguments:
                raise ValueError('status takes no arguments')
            return self.status(), []
        if wait_request and self._has_wait_action:
            return self._wait_action(arguments, failure)
        if plugin_request:
            return self.plugin.call(self, name, arguments, failure)
        if name == 'request_operator':
            return self._call_operator(arguments, failure)
        if name == 'skill_library_merge' and self.library:
            return self._call_skill_merge(arguments, failure)
        if name == 'gemini_generate' and self.gemini:
            return self.gemini_call(arguments, failure)
        if name in VISION_TOOL_NAMES and self.vision:
            failure['stage'] = 'vision'
            return self.vision.call(name, arguments), []
        if name in self._backend_tools:
            return self._call_backend(name, arguments, failure)
        raise PermissionError('Unknown tool')

    def call(self, name, arguments):
        """One tools/call; returns an MCP CallToolResult."""
        call_id = uuid.uuid4().hex
        failure = {'stage': 'request'}
        lane = self.tool_lane(name)
        interrupt_request = lane in ('stop', 'cancel')
        wait_request = lane == 'wait'
        plugin_request = self.plugin is not None and isinstance(name, str) and self.plugin.handles(name)
        dispatch = (
            nullcontext()
            if (interrupt_request or wait_request)
            else (self._priority_dispatch if lane == 'priority' else self._dispatch)
        )
        with dispatch:
            try:
                if self.closing.is_set():
                    raise RuntimeError('Frontend is closing')
                if (self.read_only or self.observation_path) and (name not in self.permitted or plugin_request):
                    raise PermissionError('This session permits observation and preview only')
                if plugin_request:
                    failure['stage'] = 'validation'
                if not isinstance(arguments, dict):
                    raise ValueError('Arguments must be an object')
                # Backend interruptions must not wait for frontend audit I/O.
                if not interrupt_request:
                    self.s.audit({'event': 'mcp_request', 'call_id': call_id, 'tool': name, 'arguments': arguments})
                value, images = self._dispatch_tool(
                    name, arguments, failure, wait_request=wait_request, plugin_request=plugin_request
                )
                value = jsonable(value)
                result = {'content': [{'type': 'text', 'text': json.dumps(value, allow_nan=False)}, *images]}
                if not interrupt_request:
                    self.s.audit({
                        'event': 'mcp_result',
                        'call_id': call_id,
                        'tool': name,
                        'result': result['content'][0]['text'][:65536],
                        'images': len(images),
                    })
                return result
            except Exception as exc:
                if self.plugin and failure['stage'] == 'robot_execution' and not wait_request:
                    self.plugin.on_robot_failure(name, arguments, exc)
                # Expected refusals and handled stops carry their own complete message; anything else
                # also gets its traceback tail.
                handled = isinstance(exc, (ValueError, PermissionError)) or getattr(exc, 'handled_stop', False)
                error = jsonable(public_failure(
                    exc, operation=name, stage=failure['stage'], traceback_tail=not handled
                ))
                try:
                    if not interrupt_request:
                        self.s.audit({'event': 'mcp_error', 'call_id': call_id, **error})
                except Exception:
                    error['audit_recording_failed'] = True
                return {'isError': True, 'content': [{'type': 'text', 'text': json.dumps({'error': error})}]}
