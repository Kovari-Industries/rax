"""Fold-towel campaign & guard plugin for the RAX host MCP frontend."""
from __future__ import annotations

import os
import sys
from typing import Any

from rax.robots.evo_v4.contract import validate_value
from rax.service import requests as operator_requests
from rax.service.plugins import TaskPlugin, towel_inspection_enabled
from tasks.fold_towel import sol, views as towel_views
from tasks.fold_towel.campaign import placement_mode
from tasks.fold_towel.guard import TowelGuard


def _tool(name, description, properties=None, required=()):
    return {
        'name': name,
        'description': description,
        'inputSchema': {
            'type': 'object',
            'properties': properties or {},
            'required': list(required),
            'additionalProperties': False,
        },
    }


TOWEL_TOOLS = [
    _tool('towel_cycle_start', 'Record a cycle before staging or motion.',
          {'key': {'type': 'string', 'minLength': 1, 'maxLength': 160},
           'kind': {'enum': ['practice', 'rehearsal', 'evaluation']}}, ['key', 'kind']),
    _tool('towel_cycle_finish', 'Close the cycle using its physical trial and reset receipts.',
          {'ident': {'type': 'integer', 'minimum': 1}}, ['ident']),
    _tool('towel_start', 'Charge the next physical placement and return its trial ID.',
          {'kind': {'enum': ['practice', 'rehearsal', 'evaluation']}, 'bundle': {'type': 'string'},
           'reset_mode': {'enum': ['auto', 'operator']}, 'measured_placement': {'type': 'object'}}, ['kind']),
    _tool('towel_checkpoint', 'Record the phase in the active trial.',
          {'ident': {'type': 'integer', 'minimum': 1}, 'phase': {'type': 'string', 'maxLength': 159}},
          ['ident', 'phase']),
    _tool('towel_finish', 'Record the outcome and physical evidence for this trial.',
          {'ident': {'type': 'integer', 'minimum': 1},
           'outcome': {'enum': ['success', 'failure', 'indeterminate', 'blocked-before-motion']},
           'evidence': {'type': 'object', 'minProperties': 1}},
          ['ident', 'outcome', 'evidence']),
    _tool('towel_reset_start', 'Start a guarded reset between towel trials.', {'reason': {'type': 'string'}}),
    _tool('towel_reset_finish', 'Finish the active towel reset and record the evidence.',
          {'outcome': {'enum': ['ready', 'operator_needed', 'aborted']},
           'evidence': {'type': 'object', 'minProperties': 1}}, ['outcome', 'evidence']),
]
TOWEL_SCHEMAS = {t['name']: t['inputSchema'] for t in TOWEL_TOOLS}

SOL_INSPECT = _tool(
    'sol_inspect',
    'Inspect saved towel camera images with metered Sol. Supply a second observation ID to compare '
    'the same camera before and after (default right_arm).',
    {'observation_id': {'type': 'string', 'minLength': 1},
     'compare_observation_id': {'type': 'string', 'minLength': 1},
     'cameras': {'type': 'array', 'minItems': 1, 'maxItems': 3, 'uniqueItems': True,
                 'items': {'type': 'string', 'enum': ['base', 'left_arm', 'right_arm']}},
     'checks': {'type': 'array', 'minItems': 1, 'maxItems': 12, 'uniqueItems': True,
                'items': {'type': 'string', 'minLength': 1, 'maxLength': 400}}},
    ['observation_id', 'checks'],
)


class TowelTaskPlugin(TaskPlugin):
    """Attaches TowelGuard, campaign lifecycle tools, and metered Sol inspection to Frontend."""

    disables_gemini = True

    def __init__(self, config: Any, backend: Any):
        self.config = config
        self.backend = backend
        self.guard = TowelGuard(config, backend)

    @property
    def campaign(self):
        return self.guard.campaign

    @property
    def live_sol_enabled(self) -> bool:
        return towel_inspection_enabled()

    def tools(self) -> list[dict[str, Any]]:
        return [*TOWEL_TOOLS, *([SOL_INSPECT] if self.live_sol_enabled else [])]

    def handles(self, name: str) -> bool:
        return name in TOWEL_SCHEMAS or (name == 'sol_inspect' and self.live_sol_enabled)

    def status_fields(self) -> dict[str, Any]:
        return {'towel_campaign': self.guard.campaign.status()}

    def _sol_call(self, frontend: Any, arguments: dict[str, Any], failure: dict[str, Any]):
        validate_value(arguments, SOL_INSPECT['inputSchema'])
        for field in ('checks', 'cameras'):
            items = arguments.get(field, [])
            if len(set(items)) != len(items):
                raise ValueError(f'Supply distinct {field}')
        campaign = self.guard.campaign
        if campaign.active:
            self.guard.check()
        if campaign.pause:
            raise ValueError('Sol vision paused')
        if campaign.trial and campaign.trial['kind'] != 'practice':
            raise ValueError('Live Sol inspection requires a practice trial')
        roots = towel_views.inspection_roots(campaign, frontend.s.config.root)
        observation, views = towel_views.saved_views(
            roots, arguments['observation_id'], arguments.get('cameras'),
            arguments.get('compare_observation_id'),
        )
        failure['stage'] = 'sol_inspect'
        return sol.inspect(campaign, observation, views, arguments['checks']), []

    def _towel_call(self, frontend: Any, name: str, arguments: dict[str, Any]):
        guard = self.guard
        campaign = guard.campaign
        if name == 'towel_cycle_start':
            runner = os.environ.get('RAX_TOWEL_KIND') or 'practice'
            if arguments['kind'] != runner:
                raise ValueError('Cycle kind must match the session')
            return campaign.cycle_start(**arguments)
        if name == 'towel_cycle_finish':
            return campaign.cycle_finish(**arguments)
        if name == 'towel_checkpoint':
            return campaign.checkpoint(**arguments)
        if name == 'towel_start':
            kind = arguments['kind']
            mode = placement_mode(kind, arguments.get('reset_mode'))
            runner = os.environ.get('RAX_TOWEL_KIND')
            if (kind != 'practice' or runner) and (kind != runner or
                    arguments.get('bundle') != os.environ.get('RAX_TOWEL_REVISION')):
                raise ValueError('Start this run with the operator frozen runner')
            placement = campaign.next_placement(kind, arguments.get('bundle', ''))
            guard.physical()
            if mode == 'operator':
                req = operator_requests.open_request(
                    frontend.s.config.root, 'reset',
                    f'Stage {placement} relative to the marked towel center. Confirm the towel is flat and the area is clear.',
                )
                print(f"OPERATOR REQUEST [reset] {req['message']}", file=sys.stderr, flush=True)
                if operator_requests.wait(frontend.s.config.root, req, 900).get('done') is not True:
                    raise ValueError('Placement has not been confirmed')
            with guard.lock:
                guard.idle(guard.check())
                row = campaign.start(**arguments)
                guard.observed_at = 0
                return row
        if name == 'towel_reset_start':
            guard.check_reset_runner(arguments.get('reason'))
            guard.physical()
            with guard.lock:
                guard.idle(guard.check())
                revision = None
                if os.environ.get('RAX_TOWEL_KIND') in ('evaluation', 'rehearsal'):
                    revision = os.environ.get('RAX_TOWEL_REVISION')
                row = campaign.reset_start(**arguments, revision=revision)
                guard.observed_at = 0
                return row
        with guard.lock:
            guard.require_stopped(guard.check())
            if name == 'towel_reset_finish':
                guard.check_reset_runner()
                return campaign.reset_finish(**arguments)
            row = campaign.trial
            if row and row['kind'] != 'practice' and row['bundle'] != os.environ.get('RAX_TOWEL_REVISION'):
                raise ValueError('Finish the independent run with its original frozen runner')
            return campaign.finish(**arguments)

    def call(self, frontend: Any, name: str, arguments: dict[str, Any], failure: dict[str, Any]):
        failure['stage'] = 'validation'
        if name in TOWEL_SCHEMAS:
            validate_value(arguments, TOWEL_SCHEMAS[name])
            failure['stage'] = 'towel_execution'
            return self._towel_call(frontend, name, arguments), []
        if name == 'sol_inspect' and self.live_sol_enabled:
            return self._sol_call(frontend, arguments, failure)
        raise PermissionError('Unknown tool')

    def on_operator_request(self) -> None:
        self.guard.campaign.mark_intervention()

    def before_preview(self, action: dict[str, Any]) -> None:
        self.guard.check_neck('evo_' + action['kind'], action)

    def dispatch_motion(self, name: str, arguments: dict[str, Any]):
        return self.guard.dispatch(name, arguments)

    def after_backend_call(self, name: str, arguments: dict[str, Any], value: Any, images: list[dict[str, Any]]):
        if name == 'evo_observe':
            self.guard.observed_at = towel_views.capture(
                self.backend, self.guard.campaign, value, floor=self.guard.observation_floor(),
            )
        if name == 'evo_status' and self.guard.campaign.active:
            self.guard.check(value)
        if name == 'evo_hold' and self.guard.campaign.pause and value.get('action_id'):
            with self.guard.campaign.lock:
                if self.guard.campaign.pause:
                    self.guard.campaign.pause['stop_id'] = value['action_id']
                    self.guard.campaign.save()
        if name == 'evo_action_status' and value.get('action_id') == self.guard.campaign.data.get('dispatched'):
            self.guard.result(value)
        # Campaign image inspections go through the metered tool.
        return value, []

    def on_robot_failure(self, name: str, arguments: dict[str, Any], exc: Exception) -> None:
        if (self.guard.campaign.active
                and name in ('evo_observe', 'evo_action_status', 'evo_status')
                and not isinstance(exc, (ValueError, PermissionError))):
            self.guard.incident(f'{name}: {exc}', arguments.get('action_id'))

    def close(self) -> None:
        self.guard.close()
