"""Persistent operator-side ledger for one physical towel campaign."""
import copy
import fcntl
import json
import math
import re
import secrets
import sys
import threading
import time
from pathlib import Path

from rax.json_io import write_private_json
from rax.storage_root import artifact_root

ATTEMPT_SECONDS = 30 * 60
RESET_SECONDS = 10 * 60
QUERY_LIMIT = 64
TOKEN_LIMIT = 1_650_000
QUERY_RESERVE = 10
TOKEN_RESERVE = 250_000
# A timed-out login query retains this allowance. Completed calls use CLI usage.
QUERY_ALLOWANCE = 25_000
ARM_JOINTS = {side: {f'{side}_joint{i}' for i in range(1, 8)} for side in ('left', 'right')}
JOINTS = ARM_JOINTS['left'] | ARM_JOINTS['right'] | {'left_finger_joint1', 'right_finger_joint1'}


def station_settings(path):
    data = json.loads(Path(path).read_text())
    validate_station_settings(data)
    return data


def validate_station_settings(data):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}', data['campaign_id']):
        raise ValueError('Invalid campaign ID')
    if not Path(data['temperature_file']).is_absolute():
        raise ValueError('Provide an absolute temperature_file')
    if 'sensors_file' in data and not (isinstance(data['sensors_file'], str) and Path(data['sensors_file']).is_absolute()):
        raise ValueError('Provide an absolute sensors_file')
    if 'wrists' in data:
        devices = data['wrists']
        if (set(devices) != {'left', 'right'} or
                any(not d.get('serial') or not Path(d['file']).is_absolute() for d in devices.values()) or
                len({d['serial'] for d in devices.values()}) != 2):
            raise ValueError('Provide two distinct station wrist cameras with absolute EVR paths')
    if 'rest_targets' in data:
        rest = data['rest_targets']
        if not isinstance(rest, dict) or rest.keys() != ARM_JOINTS.keys():
            raise ValueError('rest_targets requires left and right arm poses')
        for side, joints in ARM_JOINTS.items():
            pose = rest[side]
            if (not isinstance(pose, dict) or pose.keys() != joints
                    or not all(type(v) in (int, float) and abs(v) <= sys.float_info.max for v in pose.values())):
                raise ValueError(f'rest_targets.{side} requires all seven named arm joints in finite radians')
    limits = data['limits_c']
    if not JOINTS <= limits.keys():
        raise ValueError('Supply heat limits for both arms and both grippers')
    for name, pair in limits.items():
        if (not isinstance(pair, list) or len(pair) != 2 or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in pair)
                or not 0 < pair[1] <= pair[0]):
            raise ValueError(f'{name} needs [trip_c, resume_c]')
    if not all(isinstance(data.get(k), list) for k in ('practice', 'evaluation')):
        raise ValueError('Supply practice and evaluation arrays')
    placements = data['practice'] + data['evaluation']
    if (len(data['practice']) != 20 or len(data['evaluation']) != 5 or
            any(not isinstance(p, str) or not p.strip() for p in placements)
            or len(set(placements)) != 25):
        raise ValueError('Supply 20 practice and 5 distinct held-out placement IDs')


def ledger_path(settings):
    return artifact_root()/'campaigns'/settings['campaign_id']/'ledger.json'


def pause_seconds(data, start, end):
    return sum(max(0, min(end, p.get('end', end)) - max(start, p['start']))
               for p in data['pauses'])


def placement_mode(kind, reset_mode):
    if reset_mode is None:
        return 'operator' if kind == 'evaluation' else 'auto'
    if kind == 'evaluation' and reset_mode != 'operator':
        raise ValueError('Evaluation placements must be staged by the operator')
    if reset_mode not in ('auto', 'operator'):
        raise ValueError('Unknown reset mode')
    return reset_mode


def launcher_pause(path, start, end):
    try:
        return pause_seconds(json.loads(path.read_text()), start, end)
    except FileNotFoundError:
        return 0


def cycle_metrics(rows, now):
    confirmed = sum(bool(r['autonomous']) for r in rows)
    span = (rows[-1].get('end', now) - rows[0]['start']) if rows else 0.
    return dict(attempted=len(rows), fold_confirmed=sum(r['fold'] == 'confirmed' for r in rows),
                reset_confirmed=sum(r['reset'] == 'confirmed' for r in rows), autonomous_confirmed=confirmed,
                elapsed_s=span, confirmed_autonomous_cycles_per_hour=3600*confirmed/span if span > 0 else 0.)


def _limit_number(limits, key, default, *, positive=True):
    if key not in limits or limits[key] is None:
        return default
    value = limits[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f'agent_limits.{key} must be a finite number')
    if positive and value <= 0 or (not positive and value < 0):
        raise ValueError(f'agent_limits.{key} is out of range')
    return value


class Campaign:
    def __init__(self, config, clock=time.time):
        self.settings = station_settings(config.towel_station)
        limits = getattr(config, 'agent_limits', None) or {}
        self.thermal_cap = _limit_number(limits, 'thermal_trip_c', math.inf)
        self.attempt_seconds = float(_limit_number(limits, 'attempt_seconds', ATTEMPT_SECONDS, positive=True))
        self.reset_seconds = float(_limit_number(limits, 'reset_seconds', RESET_SECONDS, positive=True))
        self.query_limit = int(_limit_number(limits, 'query_limit', QUERY_LIMIT, positive=False))
        self.token_limit = int(_limit_number(limits, 'token_limit', TOKEN_LIMIT, positive=False))
        self.query_reserve = int(_limit_number(limits, 'query_reserve', QUERY_RESERVE, positive=False))
        self.token_reserve = int(_limit_number(limits, 'token_reserve', TOKEN_RESERVE, positive=False))
        self.path = ledger_path(self.settings)
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.owner = self.path.with_suffix('.lock').open('a')
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.owner.close()
            raise RuntimeError('Another frontend owns this towel campaign')
        self.lock = threading.RLock()
        self.clock = clock
        self.session = config.root.name
        self.data = (json.loads(self.path.read_text()) if self.path.exists() else
                     dict(station=self.settings, trials=[], pauses=[], queries=0, tokens=0,
                          reported_input=0, reported_output=0, frozen=None))
        # REST can be measured during a campaign. Bind wrist serials before the first trial.
        station = self.data['station'].copy()
        for key in ('rest_targets', 'wrists'):
            if key in self.settings and (key != 'wrists' or not self.data['trials']):
                station.setdefault(key, self.settings[key])
        if station != self.settings:
            self.owner.close()
            raise ValueError('Station settings or placement order changed within the campaign')
        self.data['station'] = station
        self.data.setdefault('reset', None)
        self.data.setdefault('cycles', [])
        self.data.setdefault('review_seed', secrets.token_hex(16))
        if self.pause and 'stopped_at' not in self.pause:
            # Verify the stop again when resuming a ledger that used a timer.
            self.pause.pop('resume_after', None)
            self.pause['stopped_at'] = None
        if self.pause:
            self.pause.setdefault('safe_park_blocked', True)
        self.save()
        self._resume_reviews()

    @property
    def cycle(self):
        rows = self.data['cycles']
        return rows[-1] if rows and 'end' not in rows[-1] else None

    def cycle_start(self, key, kind):
        with self.lock:
            for row in self.data['cycles']:
                if row['key'] == key:
                    if row['kind'] != kind or row['session'] != self.session:
                        raise ValueError('Cycle key belongs to a different run')
                    return dict(row)
            if self.active:
                raise ValueError('Close the interrupted physical receipt before starting another cycle')
            if self.cycle:
                self.cycle.update(end=self.clock(), interrupted=True)
            row = dict(id=len(self.data['cycles']) + 1, key=key, kind=kind, start=self.clock(),
                       session=self.session, fold='unknown', reset='unknown', autonomous=False)
            self.data['cycles'].append(row)
            self.save()
            return dict(row)

    def cycle_finish(self, ident):
        from . import review as towel_review
        with self.lock:
            if not 1 <= ident <= len(self.data['cycles']):
                raise ValueError('Unknown cycle')
            row = self.data['cycles'][ident-1]
            if row['id'] != ident or (row['session'] != self.session and row is not self.cycle):
                raise ValueError('Cycle identity mismatch')
            if 'end' in row:
                return dict(row, metrics=self.cycle_metrics())
            if self.active:
                row['interrupted'] = True
                self.save()
                return dict(row, metrics=self.cycle_metrics())
            row['end'] = self.clock()
            row['autonomous'] = (row.get('auto_start') is True and not row.get('assisted')
                                 and row['fold'] == row['reset'] == 'confirmed')
            if row['kind'] == 'practice':
                spec = towel_review.question(row.get('fold_evidence', {}), row.get('reset_evidence', {}))
                if spec:
                    row['question'] = spec
            self.save()
            if row['kind'] == 'practice':
                self.schedule_review()
            return dict(row, metrics=self.cycle_metrics())

    def review_directory(self, row):
        return self.path.parent/'cycle-reviews'/str(row['id'])

    def _resume_reviews(self):
        from . import review as towel_review
        for row in self.data['cycles']:
            if 'review_slot' in row and not (self.review_directory(row)/'result.json').exists():
                self._launch_review(row, towel_review)

    def _launch_review(self, row, worker):
        try:
            directory = self.review_directory(row)
            write_private_json(directory/'job.json', row['question'])
            worker.launch(directory)
        except OSError as exc:
            row['review_launch_error'] = str(exc)
            self.save()

    def schedule_review(self):
        from . import review as towel_review
        selection = towel_review.select(self.data['cycles'], self.data['review_seed'])
        if selection is None:
            return
        if (self.data['queries'] >= self.query_limit - self.query_reserve
                or self.data['tokens'] + QUERY_ALLOWANCE > self.token_limit - self.token_reserve):
            return
        # Allocate a slot and its worst-case budget in the same durable transaction.
        slot, selected = selection
        selected['review_slot'] = slot
        self.data['queries'] += 1
        self.data['tokens'] += QUERY_ALLOWANCE
        self.save()
        self._launch_review(selected, towel_review)

    def cycle_metrics(self):
        return cycle_metrics(self.data['cycles'], self.clock())

    def collect_reviews(self):
        for row in self.data['cycles']:
            if 'review_slot' not in row or 'review_result' in row:
                continue
            path = self.review_directory(row)/'result.json'
            if path.is_file():
                result = json.loads(path.read_text())
                row['review_result'] = result
                if result.get('usage'):
                    self.settle_query(result['usage'])
                else:
                    self.save()

    def save(self):
        write_private_json(self.path, self.data)

    @property
    def trial(self):
        trials = self.data['trials']
        return trials[-1] if trials and 'end' not in trials[-1] else None

    @property
    def pause(self):
        pauses = self.data['pauses']
        return pauses[-1] if pauses and 'end' not in pauses[-1] else None

    @property
    def reset(self):
        return self.data['reset']

    @property
    def active(self):
        return self.trial or self.reset

    def next_placement(self, kind, bundle=''):
        with self.lock:
            if self.reset:
                raise ValueError('Finish towel reset before starting the trial')
            if self.trial or self.pause:
                raise ValueError('Finish the current trial or cooldown first')
            if kind not in ('practice', 'rehearsal', 'evaluation'):
                raise ValueError('Unknown trial kind')
            evaluation = kind == 'evaluation'
            if evaluation and bundle != self.data['frozen']:
                raise ValueError('Evaluation requires the successful rehearsal revision')
            if kind != 'practice' and not re.fullmatch('[0-9a-f]{64}', bundle):
                raise ValueError('Provide the SHA-256 of the frozen revision')
            if not evaluation and any(r['kind'] == 'evaluation' for r in self.data['trials']):
                raise ValueError('Evaluation has begun; exploration is closed')
            count = sum((r['kind'] == 'evaluation') == evaluation for r in self.data['trials'])
            placements = self.settings['evaluation' if evaluation else 'practice']
            if count >= len(placements):
                raise ValueError('Trial allowance exhausted')
            return placements[count]

    def start(self, kind, bundle='', reset_mode=None, measured_placement=None):
        with self.lock:
            mode = placement_mode(kind, reset_mode)
            placement = self.next_placement(kind, bundle)
            if self.cycle and (self.cycle['kind'] != kind or 'trial' in self.cycle or 'reset_evidence' in self.cycle):
                raise ValueError('Cycle does not admit another fold trial')
            row = dict(id=len(self.data['trials']) + 1, placement=placement,
                       kind=kind, bundle=bundle, start=self.clock(), session=self.session,
                       phase='observe', reset_mode=mode)
            if measured_placement is not None:
                row['measured_placement'] = measured_placement
            if self.cycle:
                self.cycle.update(trial=row['id'], auto_start=mode == 'auto', placement=placement,
                                  measured_start=measured_placement)
            self.data['trials'].append(row)
            self.save()
            return dict(row)

    def reset_start(self, reason='between_trials', *, revision=None):
        with self.lock:
            if self.active or self.pause:
                raise ValueError('Finish the current trial, reset or cooldown first')
            if self.cycle:
                expected = f"after_trial_{self.cycle['trial']}" if 'trial' in self.cycle else 'start_state_recovery'
                if reason != expected or 'reset_evidence' in self.cycle:
                    raise ValueError('Cycle does not admit this reset')
            if any(row['kind'] == 'evaluation' for row in self.data['trials']):
                last = self.data['trials'][-1]
                if not (self.cycle and self.cycle.get('trial') == last['id'] and 'end' in last
                        and revision == last['bundle'] and reason == f"after_trial_{last['id']}"
                        and 'reset_evidence' not in self.cycle):
                    raise ValueError('Evaluation has begun; autonomous resets are closed')
            row = dict(start=self.clock(), session=self.session, reason=reason)
            if revision is not None:
                row['revision'] = revision
            self.data['reset'] = row
            self.save()
            return dict(row)

    def reset_finish(self, outcome, evidence):
        with self.lock:
            row = self.reset
            if not row or self.pause:
                raise ValueError('Need an active reset outside cooldown')
            if outcome not in ('ready', 'operator_needed', 'aborted'):
                raise ValueError('Invalid reset outcome')
            if not isinstance(evidence, dict) or not evidence:
                raise ValueError('Provide physical reset evidence')
            row.update(end=self.clock(), outcome=outcome, evidence=evidence,
                       active_seconds=self.reset_seconds - self.reset_remaining())
            if self.cycle and (row['reason'] == f"after_trial_{self.cycle.get('trial')}" or
                               not self.cycle.get('trial') and row['reason'] == 'start_state_recovery'):
                confirmed = (outcome == 'ready' and evidence.get('hands_clear') is True
                             and evidence.get('measured_placement', {}).get('state') == 'flat_reachable'
                             and len({v.get('id') for v in evidence.get('observations', [])[-2:]
                                      if v.get('state') == 'flat_reachable' and v.get('id')}) == 2)
                verdict = 'confirmed' if confirmed else ('failed' if outcome != 'ready' and
                                                         evidence.get('reset_verdict') == 'failed' else 'unknown')
                self.cycle.update(reset=verdict, reset_evidence=evidence)
            self.data.setdefault('resets', []).append(row)
            self.data['reset'] = None
            self.save()
            return dict(row)

    def mark_intervention(self):
        with self.lock:
            if self.cycle:
                self.cycle['assisted'] = True
                self.save()
            if self.trial:
                self.trial['operator_intervention'] = True
                self.save()

    def finish(self, ident, outcome, evidence):
        with self.lock:
            row = self.trial
            if not row or row['id'] != ident or self.pause:
                raise ValueError('Trial identity mismatch or cooldown still active')
            if outcome not in ('success', 'failure', 'indeterminate', 'blocked-before-motion'):
                raise ValueError('Invalid trial outcome')
            if not isinstance(evidence, dict) or not evidence:
                raise ValueError('Provide physical trial evidence')
            if outcome == 'blocked-before-motion' and row.get('dispatched'):
                raise ValueError('A movement was dispatched in this trial')
            if outcome == 'success':
                if self.remaining() <= 0 or evidence.get('outcome') != 'folded':
                    raise ValueError('Successful trial requires a timely inspected fold')
                gap, overlap = evidence.get('max_corner_gap_m'), evidence.get('footprint_iou')
                if (type(gap) not in (float, int) or not 0 <= gap <= .030
                        or type(overlap) not in (float, int) or not .80 <= overlap <= 1
                        or not evidence.get('observation_id') or not evidence.get('recording')):
                    raise ValueError('Missing fold measurement, capture or recording')
                if evidence.get('settled') is not True or evidence.get('hands_clear') is not True:
                    raise ValueError('Missing released, settled fold evidence')
                if self.cycle:
                    windows = evidence.get('release_windows', {})
                    for phase in ('release', 'withdraw'):
                        window = windows.get(phase, {})
                        if (evidence.get('release_verdict') != 'clear' or window.get('samples', 0) < 2
                                or not window.get('first') or not window.get('last') or window['first'] == window['last']
                                or any(side in window.get('missing_sites', []) for side in ('left', 'right'))
                                or not all(isinstance(rise, (int, float)) and 0 <= rise <= .005 for rise in
                                           (window.get('site_peak_m', {}).get(side) for side in ('left', 'right')))):
                            raise ValueError('Missing observed release and withdrawal')
                if row['kind'] != 'practice' and (row.get('operator_intervention') or evidence.get('operator_intervention') is not False):
                    raise ValueError('Independent runs require intervention evidence')
            row.update(end=self.clock(), outcome=outcome, evidence=evidence,
                       active_seconds=self.attempt_seconds - self.remaining())
            if self.cycle and self.cycle.get('trial') == ident:
                verdict = {'success': 'confirmed', 'failure': 'failed'}.get(outcome, 'unknown')
                self.cycle.update(fold=verdict, fold_evidence=evidence, assisted=bool(row.get('operator_intervention') or self.cycle.get('assisted')))
            if row['kind'] == 'rehearsal' and outcome == 'success':
                self.data['frozen'] = row['bundle']
            self.save()
            return dict(row)

    def remaining(self):
        return self._remaining(self.trial, self.attempt_seconds)

    def reset_remaining(self):
        return self._remaining(self.reset, self.reset_seconds)

    def _remaining(self, row, budget):
        if not row:
            return 0
        now = self.clock()
        return max(0, budget - (now - row['start'] - pause_seconds(self.data, row['start'], now)))

    @property
    def thermal_limits(self):
        # Keep the stored station settings stable. A lower trip also caps restart.
        return {joint: (min(trip, self.thermal_cap), min(resume, self.thermal_cap))
                for joint, (trip, resume) in self.settings['limits_c'].items()}

    def _thermal_snapshot(self):
        try:
            readings = self.temperatures()
        except (OSError, ValueError, KeyError, TypeError):
            return None
        limits = self.thermal_limits
        hottest = max(readings, key=readings.get)
        limiting = min(readings, key=lambda k: limits[k][0] - readings[k])
        return dict(
            hottest_joint=hottest,
            max_c=readings[hottest],
            trip_c=limits[hottest][0],
            resume_c=limits[hottest][1],
            headroom_joint=limiting, headroom_c=round(limits[limiting][0] - readings[limiting], 2),
            readings_c=readings,
        )

    def status(self):
        with self.lock:
            self.collect_reviews()
            evaluation = bool(self.trial and self.trial['kind'] == 'evaluation')
            evaluations = [r for r in self.data['trials'] if r['kind'] == 'evaluation' and 'end' in r]
            successes = sum(r['outcome'] == 'success' for r in evaluations)
            cycle = {k: self.cycle[k] for k in ('id', 'kind', 'key')} if self.cycle else None
            return dict(cycle=cycle, cycle_metrics=self.cycle_metrics(), evaluations=len(evaluations), successes=successes,
                        passed=(successes >= 4 if len(evaluations) == 5 else None),
                        trial=copy.deepcopy(self.trial), cooldown=copy.deepcopy(self.pause),
                        reset=copy.deepcopy(self.reset), reset_remaining_s=self.reset_remaining(),
                        remaining_active_s=self.remaining(), frozen=self.data['frozen'],
                        queries_used=self.data['queries'], weighted_tokens=self.data['tokens'],
                        queries_available=max(0, self.query_limit - self.data['queries'] -
                                              (0 if evaluation else self.query_reserve)),
                        tokens_available=max(0, self.token_limit - self.data['tokens'] -
                                             (0 if evaluation else self.token_reserve)),
                        pauses_completed=sum('end' in p for p in self.data['pauses']),
                        practice_remaining=len(self.settings['practice']) - sum(r['kind'] != 'evaluation' for r in self.data['trials']),
                        practice_starts=sum(r['kind'] != 'evaluation' for r in self.data['trials']),
                        starts=len(self.data['trials']),
                        limits=dict(attempt_seconds=self.attempt_seconds, reset_seconds=self.reset_seconds,
                                    query_limit=self.query_limit, token_limit=self.token_limit,
                                    query_reserve=self.query_reserve, token_reserve=self.token_reserve),
                        thermal=self._thermal_snapshot())

    def reserve_query(self):
        with self.lock:
            status = self.status()
            if self.pause or status['queries_available'] < 1 or status['tokens_available'] < QUERY_ALLOWANCE:
                raise ValueError('Sol vision paused or allowance exhausted')
            self.data['queries'] += 1
            self.data['tokens'] += QUERY_ALLOWANCE
            self.save()

    def settle_query(self, usage):
        inp, out = usage['input_tokens'], usage['output_tokens']
        if any(type(v) is not int or v < 0 for v in (inp, out)):
            raise ValueError('Missing Sol token counts')
        with self.lock:
            self.data['tokens'] += inp + 5 * out - QUERY_ALLOWANCE
            self.data['reported_input'] += inp
            self.data['reported_output'] += out
            self.save()

    def temperatures(self):
        sample = json.loads(Path(self.settings['temperature_file']).read_text())
        readings = {}
        for joint in self.settings['limits_c']:
            row = sample[joint]
            age = self.clock() - row['stamp_s']
            values = [row['mos_c'], row['rotor_c']]
            if (not -.05 <= age <= .5 or row['valid'] is not True or row.get('drive_status') != 1 or
                    any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
                raise ValueError(
                    f'Missing fresh temperature for {joint} '
                    f'(age={age:.3f}s valid={row.get("valid")} drive_status={row.get("drive_status")})'
                )
            readings[joint] = max(values)
        return readings

    def incident(self, reason, action_id=None, stopped=False, temperatures=None, safe_park_blocked=True):
        with self.lock:
            pause = self.pause
            if pause is None:
                now = self.clock()
                self.data['pauses'].append(dict(start=now, reason=reason,
                    trial=self.trial['id'] if self.trial else None, action_id=action_id,
                    phase=self.trial['phase'] if self.trial else None, temperatures=temperatures,
                    stopped_at=now if stopped else None, safe_park_blocked=bool(safe_park_blocked)))
                self.save()
                return
            changed = False
            if safe_park_blocked and not pause.get('safe_park_blocked'):
                if pause.get('safe_park_action_id'):
                    pause['stopped_at'] = None
                pause.update(safe_park_blocked=True, safe_park_action_id=None)
                changed = True
            if action_id is not None and pause['action_id'] is None:
                pause['action_id'] = action_id
                changed = True
            if stopped and pause['stopped_at'] is None:
                pause['stopped_at'] = self.clock()
                changed = True
            if changed:
                self.save()

    def refresh(self, status, readings):
        """Called by the host monitor. A safety stop must have measured proof."""
        now = self.clock()
        with self.lock:
            fault = (status.get('state') or {}).get('fault') or status.get('motion_blocked')
            thresholds = self.thermal_limits
            hot = [k for k, v in (readings or {}).items() if v >= thresholds[k][0]]
            if fault:
                self.incident(str(fault), temperatures=readings, safe_park_blocked=True)
            elif hot:
                self.incident('hot joints: ' + ', '.join(hot), temperatures=readings, safe_park_blocked=False)
            pause = self.pause
            if not pause or pause['stopped_at'] is None or pause.get('safe_park_action_id'):
                return
            temperature_ready = readings is not None and all(
                readings[joint] < limits[1] for joint, limits in thresholds.items())
            if (not temperature_ready or fault or not status.get('armed')
                    or status.get('active_action') is not None
                    or status.get('feedback_fresh') is not True or not status.get('recording')):
                return
            pause.update(end=now, resume_temperatures=readings)
            self.save()

    def checkpoint(self, ident, phase):
        with self.lock:
            if not self.trial or ident != self.trial['id'] or not isinstance(phase, str) or not 0 < len(phase) < 160:
                raise ValueError('Invalid trial checkpoint')
            if self.trial['phase'] != phase:
                self.trial['phase'] = phase
                self.save()
            return self.status()
