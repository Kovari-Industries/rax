"""Physical trial admission and asynchronous monitoring for the Evo towel campaign."""
import os
import threading
from pathlib import Path

from rax.robots.evo_v4.contract import BY_NAME, validate_value
from rax.robots.evo_v4.client import EvoRefused
from rax.service import requests as operator_requests
from .campaign import ARM_JOINTS, Campaign, JOINTS

MAX_ZERO_PROGRESS_TIMEOUTS = 4
MAX_SOFT_SENSOR_STOPS = 4
SOFT_SENSOR_REASONS = (
    'stale or unsynchronized motor effort',
    'motor effort unavailable',
    'healthy arm feedback unavailable for force control',
    'normal force outside model or calibration support',
    'normal force unobservable or unavailable',
    'missing new force sample',
)
MIN_PROGRESS_RAD = .005
NECK_JOINTS = {'neck_yaw_joint', 'neck_pitch_joint'}
CARRIAGE_JOINTS = {'carriage_joint'}


def _is_soft_sensor_reason(reason):
    text = reason.lower() if isinstance(reason, str) else ''
    return any(s in text for s in SOFT_SENSOR_REASONS)


def _joint_targets(name, arguments):
    if name in ('evo_move_body', 'evo_move_joints'):
        return arguments.get('targets', {})
    return {}


def physical_profile(path):
    """Native 'simulated=false' also describes mixed profiles on this generation."""
    import yaml

    if not path:
        raise ValueError('Supply the live Evo robot profile')
    settings = yaml.safe_load(Path(path).read_text())
    allowed = {'left_arm': ('real',), 'right_arm': ('real',),
               'left_gripper': ('real',), 'right_gripper': ('real',),
               'carriage': ('real', 'disabled', 'sim'), 'drivetrain': ('real', 'disabled', 'sim'),
               'neck': ('real', 'disabled', 'sim'), 'evo_agent_backend': ('exclusive',)}
    if not isinstance(settings, dict):
        raise ValueError('Expected an Evo robot profile')
    for name, modes in allowed.items():
        component = settings.get(name)
        if not isinstance(component, dict) or component.get('mode') not in modes:
            raise ValueError(f'Towel station requires {name} mode in {modes}')
    return settings


class TowelGuard:
    def __init__(self, config, backend):
        self.profile = config.towel_profile
        self._refresh_profile()
        self.campaign = Campaign(config)
        self.root = config.root
        self.backend = backend
        self.lock = threading.RLock()
        self.observed_at = 0
        self.stop_requested = None
        self.cancelled = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True, name='towel-monitor')
        self.thread.start()

    def _refresh_profile(self):
        settings = physical_profile(self.profile)
        self.hip_simulated = settings.get('hip', {}).get('mode') != 'real'
        self.neck_simulated = settings['neck']['mode'] != 'real'
        self.carriage_simulated = settings['carriage']['mode'] != 'real'
        self.drivetrain_simulated = settings['drivetrain']['mode'] != 'real'
        return settings

    def physical(self):
        settings = self._refresh_profile()
        try:
            caps = self.backend.read('capabilities')
        except Exception as exc:
            self.incident(str(exc))
            raise
        if (caps.get('robot') != 'evo-v4' or caps.get('simulated') is not False or
                caps.get('control') != 'exclusive_agent'):
            raise ValueError('Physical exclusive Evo v4 required')
        modes = caps.get('actuator_modes') or {}
        for group in ('left_arm', 'right_arm', 'left_gripper', 'right_gripper', 'hip', 'neck', 'carriage', 'drivetrain'):
            if settings.get(group, {}).get('mode') == 'real' and modes.get(group) != 'real':
                raise ValueError(f'Towel profile requires physical {group}, live Evo reports {modes.get(group)!r}')

    def check_neck(self, name, arguments):
        """Block motion commands targeting any simulated/inactive body subsystem (hip, neck, carriage, base)."""
        targets = _joint_targets(name, arguments)
        if self.hip_simulated and (name == 'evo_move_hip' or 'hip_pitch_joint' in targets):
            raise ValueError('Hip is simulated/inactive on this station; do not command hip motion')
        if self.neck_simulated and (
                name == 'evo_move_neck' or NECK_JOINTS.intersection(targets) or
                (name in ('evo_follow_path', 'evo_move_pair') and any(p.get('neck_yaw_pitch_rad') is not None
                                                   for p in arguments.get('waypoints', ())))):
            raise ValueError('Neck is simulated/inactive on this station; do not command neck motion')
        if self.carriage_simulated and (
                name == 'evo_move_carriage' or CARRIAGE_JOINTS.intersection(targets) or
                (name in ('evo_follow_path', 'evo_move_pair') and any(p.get('carriage_position_m') is not None
                                                   for p in arguments.get('waypoints', ())))):
            raise ValueError('Carriage is simulated/inactive on this station; do not command carriage motion')
        if self.drivetrain_simulated and name in ('evo_drive', 'rax_move_base', 'rax_map_move'):
            raise ValueError('Drivetrain/base is simulated/inactive on this station; do not command base motion')

    def _check_health(self, status):
        campaign = self.campaign
        if campaign.active and (status.get('feedback_fresh') is not True or not status.get('recording')):
            self.incident('Robot feedback or recorder unavailable')
        try:
            readings = campaign.temperatures()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.incident(f'CAN temperature unavailable: {exc}')
            readings = None
        with campaign.lock:
            previous = campaign.pause
            campaign.refresh(status, readings)
            if not previous and campaign.pause:
                self.observed_at = 0
                operator_requests.open_request(self.root, 'help', campaign.pause['reason'])
            if previous and not campaign.pause:
                self.stop_requested = None
                # The verified stop and rearm close outstanding motion from the
                # previous run, even if Evo no longer has its action history.
                pending = campaign.data.get('dispatched')
                if pending and pending != campaign.data.get('last_finished'):
                    campaign.data['last_finished'] = pending
                    campaign.save()

    def _read_status(self):
        try:
            return self.backend.status()
        except Exception as exc:
            self.incident(str(exc))
            raise

    def check(self, status=None):
        with self.lock:
            if status is None:
                status = self._read_status()
            self._check_health(status)
            data = self.campaign.data
            pending = data.get('dispatched')
            if pending and pending != data.get('last_finished'):
                last = status.get('last_action') or {}
                pause = self.campaign.pause
                if last.get('action_id') == pending:
                    self.result(last, status)
                elif (status.get('armed') and status.get('active_action') is None
                      and (not pause or (not pause.get('safe_park_blocked') and pause['stopped_at'] is not None))):
                    # A hold can replace last_action before the next monitor poll.
                    try:
                        result, _ = self.backend.call('evo_action_status', {'action_id': pending})
                    except Exception as exc:
                        self.incident(str(exc), pending)
                        raise
                    self.result(result, status)
            return status

    def monitor(self):
        while not self.cancelled.wait(.1):
            if not self.campaign.active and not self.campaign.pause:
                continue
            try:
                self.poll()
            except Exception as exc:
                self.incident(str(exc))
                try:
                    self.verify_stop(self.backend.status())
                except Exception:
                    pass  # Incident remains latched for operator recovery.

    def poll(self):
        with self.lock:
            status = self.check()
            if self.campaign.pause:
                self.verify_stop(status)
            elif self.campaign.active and self.active_remaining() <= 0 and status.get('active_action'):
                self.stop_expired(status['active_action'])

    def active_remaining(self):
        return self.campaign.reset_remaining() if self.campaign.reset else self.campaign.remaining()

    def stop_expired(self, active):
        with self.campaign.lock:
            row = self.campaign.active
            if 'expired_action' in row:
                return
            ident = active.get('action_id') if isinstance(active, dict) else active
            if isinstance(ident, str) and ident:
                self.backend.call('evo_cancel', {'action_id': ident})
            else:
                self.backend.call('evo_hold', {})
                ident = self.campaign.data.get('dispatched')
            row['expired_action'] = ident
            self.campaign.save()

    def incident(self, reason, ident=None, stopped=False, safe_park_blocked=True):
        with self.lock, self.campaign.lock:
            new = not self.campaign.pause
            self.campaign.incident(reason, ident, stopped, safe_park_blocked=safe_park_blocked)
            if new:
                self.observed_at = 0
                operator_requests.open_request(self.root, 'help', f'Towel campaign paused: {reason}. Check Evo if intervention is needed.')

    def verify_stop(self, status):
        with self.lock, self.campaign.lock:
            pause = self.campaign.pause
            active = status.get('active_action')
            if not pause or (pause['stopped_at'] is not None and active is None):
                self.stop_requested = None
                return
            active_id = active.get('action_id') if isinstance(active, dict) else active
            if active is not None and pause.get('safe_park_action_id'):
                fault = (status.get('state') or {}).get('fault') or status.get('motion_blocked')
                if active_id == pause['safe_park_action_id'] and not fault and not pause.get('safe_park_blocked'):
                    return
                self.campaign.incident(str(fault or 'Unexpected active action during safe park'))
            if pause['stopped_at'] is not None:
                # Motion after the stop receipt needs a new measured stop.
                pause['stopped_at'] = None
                self.campaign.save()
            last = status.get('last_action') or {}
            verified = last.get('physical_stop_verified') is True
            last_id = last.get('action_id')
            if (last_id and last_id == pause.get('stop_id')
                    and last.get('state') in ('failed', 'cancelled', 'succeeded')):
                fault = (last.get('final_state') or {}).get('fault') or last.get('motion_blocked')
                if fault or not verified:
                    self.campaign.incident(str(fault or 'physical stop unverified'))
            data = self.campaign.data
            idle = (pause.get('action_id') is None and pause.get('stop_id') is None
                    and data.get('dispatched') == data.get('last_finished')
                    and not status.get('motion_blocked') and (not last or verified))
            matched = verified and last_id and last_id in (pause.get('action_id'), pause.get('stop_id'))
            if active is None and (idle or matched):
                self.campaign.incident(pause['reason'], stopped=True, safe_park_blocked=False)
                self.stop_requested = None
                return
            if active is None and status.get('motion_blocked'):
                return  # Wait for backend recovery before requesting another hold.
            run = status.get('motion_run') or True
            if self.stop_requested == run:
                return
            self.stop_requested = None
            try:
                result, _ = self.backend.call('evo_hold', {})
            except Exception as exc:
                self.campaign.incident(str(exc))
                operator_requests.open_request(self.root, 'help', f'Evo stop proof unavailable: {exc}. Inspect and restore the backend.')
                return
            stopped = result.get('physical_stop_verified') is True
            if not stopped and result.get('state') not in ('accepted', 'running', 'stopping'):
                self.campaign.incident('physical stop unverified')
                return
            self.stop_requested = run
            pause['stop_id'] = result.get('action_id')
            fault = (result.get('final_state') or {}).get('fault') or result.get('motion_blocked')
            self.campaign.incident(pause['reason'], stopped=stopped, safe_park_blocked=bool(fault))
            self.campaign.save()

    def result(self, value, status=None):
        ident = value.get('action_id')
        state = value.get('state')
        if state not in ('failed', 'cancelled', 'succeeded'):
            return
        with self.lock, self.campaign.lock:
            data = self.campaign.data
            if not ident or ident != data.get('dispatched') or ident == data.get('last_finished'):
                return
            reason = value.get('reason')
            stopped = value.get('physical_stop_verified') is True
            fault = (value.get('final_state') or {}).get('fault') or value.get('motion_blocked')
            if status is not None:
                fault = fault or (status.get('state') or {}).get('fault') or status.get('motion_blocked')
            expired = state == 'cancelled' and ident == (self.campaign.active or {}).get('expired_action')
            soft_stop = state == 'failed' and not fault and stopped and _is_soft_sensor_reason(reason)
            if not soft_stop:
                data['consecutive_soft_sensor_stops'] = 0
            if state == 'succeeded' or soft_stop:
                data['consecutive_zero_progress_timeouts'] = 0
            pause = self.campaign.pause
            if pause and not stopped:
                pause['stopped_at'] = None
            if pause and ident == pause.get('safe_park_action_id'):
                pause['safe_park_action_id'] = None
                if state == 'succeeded' and stopped and not fault:
                    pause['stopped_at'] = self.campaign.clock()
                else:
                    pause['safe_park_blocked'] = True
            elif fault:
                self.incident(str(fault), ident, stopped=stopped, safe_park_blocked=True)
            elif not stopped:
                self.incident(reason or 'physical stop unverified', ident)
            elif soft_stop or (state == 'failed' and reason == 'target tracking timeout'):
                if status is None:
                    status = self._read_status()
                    self._check_health(status)
                if self.campaign.pause:
                    self.campaign.incident(reason, ident, stopped=True, safe_park_blocked=False)
                elif soft_stop:
                    self.soft_sensor_stop(value)
                else:
                    self.tracking_timeout(value, status)
            elif state != 'succeeded' and not expired:
                self.incident(reason or 'action stopped without success', ident, stopped=True, safe_park_blocked=False)
            data['last_finished'] = ident
            self.campaign.save()

    def soft_sensor_stop(self, value):
        data = self.campaign.data
        streak = data.get('consecutive_soft_sensor_stops', 0) + 1
        data['consecutive_soft_sensor_stops'] = streak
        ident, reason = value['action_id'], value['reason']
        if self.campaign.active:
            self.campaign.active['soft_action_stop'] = dict(action_id=ident, reason=reason,
                consecutive_soft_sensor_stops=streak, retained_grips_cleared=True)
        if streak >= MAX_SOFT_SENSOR_STOPS:
            self.incident(f'repeated force/sensor stops: {reason}', ident, stopped=True, safe_park_blocked=False)

    def tracking_timeout(self, value, status):
        data = self.campaign.data
        before = data.get('before_positions', {})
        after = (value.get('final_state') or {}).get('positions')
        if after is None:
            after = (status.get('state') or {}).get('positions', {})
        progress = max((abs(after[k] - before[k]) for k in before.keys() & after.keys()), default=0)
        streak = 0 if progress >= MIN_PROGRESS_RAD else data.get('consecutive_zero_progress_timeouts', 0) + 1
        data['consecutive_zero_progress_timeouts'] = streak
        if self.campaign.active:
            self.campaign.active['tracking_timeout'] = dict(action_id=value['action_id'], progress_rad=progress,
                consecutive_zero_progress_timeouts=streak, retained_grips_cleared=True)
        if streak >= MAX_ZERO_PROGRESS_TIMEOUTS:
            self.incident('repeated zero-progress target tracking timeouts', value['action_id'], stopped=True,
                          safe_park_blocked=False)

    def observation_floor(self):
        with self.campaign.lock:
            floor = (self.campaign.active or {}).get('start', 0)
            pauses = self.campaign.data['pauses']
            return max(floor, pauses[-1].get('end', 0)) if pauses else floor

    def check_reset_runner(self, reason=None):
        if os.environ.get('RAX_TOWEL_KIND') == 'evaluation':
            cycle = self.campaign.cycle or {}
            trial = self.campaign.data['trials'][-1] if self.campaign.data['trials'] else {}
            requested = reason or (self.campaign.reset or {}).get('reason')
            if not (cycle.get('trial') and trial.get('id') == cycle['trial'] and 'end' in trial
                    and trial['kind'] == 'evaluation' and trial['bundle'] == os.environ.get('RAX_TOWEL_REVISION')
                    and requested == f"after_trial_{trial['id']}" and 'reset_evidence' not in cycle):
                raise ValueError('Evaluation placements must be staged by the operator')
        revision = (self.campaign.reset or {}).get('revision')
        if revision and (os.environ.get('RAX_TOWEL_KIND') not in ('rehearsal', 'evaluation') or
                         os.environ.get('RAX_TOWEL_REVISION') != revision):
            raise ValueError('Use the original frozen runner for this reset')

    def idle(self, status):
        if self.campaign.pause:
            raise ValueError('Towel campaign cooldown active')
        if not status.get('armed') or not status.get('recording') or status.get('feedback_fresh') is not True:
            raise ValueError('Need fresh, idle, armed, recording Evo feedback')
        self.require_stopped(status)

    def require_stopped(self, status):
        data = self.campaign.data
        if status.get('active_action') is not None or data.get('dispatched') != data.get('last_finished'):
            raise ValueError('Wait for the physical action to stop')

    def _is_safe_park_command(self, name, arguments) -> bool:
        rest = self.campaign.settings.get('rest_targets')
        if not rest or name not in ('evo_set_grip', 'evo_gripper', 'evo_move_body', 'evo_move_joints'):
            return False
        try:
            validate_value(arguments, BY_NAME[name]['inputSchema'])
        except (ValueError, OverflowError):
            return False
        if name in ('evo_set_grip', 'evo_gripper'):
            return not arguments.get('retain', False)
        targets = arguments['targets']
        if targets.keys() - ARM_JOINTS['left'] - ARM_JOINTS['right']:
            return False
        for side, joints in ARM_JOINTS.items():
            if joints.intersection(targets):
                if not joints <= targets.keys() or any(abs(targets[j] - rest[side][j]) > 1e-3 for j in joints):
                    return False
        return True

    def _can_safe_park(self, name, arguments, status) -> bool:
        pause = self.campaign.pause
        if (not pause or pause.get('stopped_at') is None or pause.get('safe_park_blocked', True)
                or not self._is_safe_park_command(name, arguments)
                or (status.get('state') or {}).get('fault') or status.get('motion_blocked')
                or not status.get('armed') or not status.get('recording') or status.get('feedback_fresh') is not True):
            return False
        try:
            self.require_stopped(status)
        except ValueError:
            return False
        try:
            self.campaign.temperatures()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.incident(f'CAN temperature unavailable: {exc}')
            return False
        return True

    def admit(self, name=None, arguments=None):
        self.physical()
        if name:
            self.check_neck(name, arguments)
        status = self.check()
        row = self.campaign.trial
        if not self.campaign.active or self.active_remaining() <= 0:
            raise ValueError('No active towel trial or reset with time remaining')
        if self.campaign.reset:
            self.check_reset_runner()
        elif row['kind'] != 'practice' and (row['bundle'] != os.environ.get('RAX_TOWEL_REVISION') or
                                            row['kind'] != os.environ.get('RAX_TOWEL_KIND')):
            raise ValueError('Only the frozen runner can move during an independent trial')
        if name and self._can_safe_park(name, arguments, status):
            return status
        self.idle(status)
        if self.observed_at < self.observation_floor():
            raise ValueError('Capture fresh head and wrist views after start or cooldown')
        return status

    def dispatch(self, name, arguments):
        with self.lock:
            status = self.admit(name, arguments)
            pause = self.campaign.pause
            joints = JOINTS
            if name in ('evo_move_body', 'evo_move_joints'):
                joints = _joint_targets(name, arguments).keys() - CARRIAGE_JOINTS
            elif name in ('evo_gripper', 'evo_set_grip'):
                joints = {arguments['side'] + '_finger_joint1'}
            elif name == 'evo_move_hip':
                joints = {'hip_pitch_joint'}
            elif name == 'evo_move_neck':
                joints = NECK_JOINTS
            elif any(p.get('neck_yaw_pitch_rad') is not None for p in arguments.get('waypoints', [])):
                joints = JOINTS | NECK_JOINTS
            positions = (status.get('state') or {}).get('positions', {})
            before = {k: positions[k] for k in joints & positions.keys()}
            try:
                value, images = self.backend.call(name, arguments)
                ident = value.get('action_id')
                if not isinstance(ident, str) or not ident:
                    raise RuntimeError('Missing Evo action ID after dispatch')
            except EvoRefused:
                raise
            except Exception as exc:
                # The RPC may have started motion before the connection failed.
                if pause:
                    pause['stopped_at'] = None
                self.incident(str(exc))
                raise
            with self.campaign.lock:
                self.campaign.data.update(dispatched=ident, before_positions=before)
                if pause:
                    pause.update(safe_park_action_id=ident, stop_id=None)
                    self.stop_requested = None
                self.campaign.active['dispatched'] = True
                self.campaign.save()
            return value, images

    def close(self):
        self.cancelled.set()
        self.thread.join()
        self.campaign.owner.close()
