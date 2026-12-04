"""Persistent trial, evidence, temperature, and vision accounting. No hardware calls."""
import base64
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rax.service.frontend import Frontend
from tasks.fold_towel.campaign import ATTEMPT_SECONDS, JOINTS, RESET_SECONDS, Campaign, station_settings
from tasks.fold_towel.campaign import validate_station_settings
from tasks.fold_towel.campaign import QUERY_ALLOWANCE, QUERY_LIMIT, QUERY_RESERVE, TOKEN_LIMIT, TOKEN_RESERVE
from tasks.fold_towel.guard import TowelGuard, physical_profile
from rax.robots.evo_v3.backend import EvoRefused, EvoV3Backend


def prepare_station(station, *options, check=True):
    script = Path(__file__).resolve().parents[2]/'scripts/towel_campaign_station.py'
    return subprocess.run([sys.executable, script, 'prepare', station, 'test', station.parent/'temps',
                           '--trip', '60', '--resume', '55', *options], capture_output=True, text=True, check=check)


REST = {side: {f'{side}_joint{i}': i / 10 for i in range(1, 8)} for side in ('left', 'right')}


@pytest.mark.parametrize('limits,options', [
    ((50, 60, 20), []),
    ((17, 42, 9), ['--x-mm', '17', '--y-mm', '42', '--yaw-deg', '9', '--seed', '78']),
    ((1, 1, 1), ['--x-mm', '1', '--y-mm', '1', '--yaw-deg', '1', '--seed', '0']),
])
def test_prepare_stratified_placements(tmp_path, limits, options):
    station = tmp_path/'station.json'
    prepare_station(station, *options)
    settings = station_settings(station)
    practice, evaluation = settings['practice'], settings['evaluation']
    assert (len(practice), len(evaluation), len(set(practice + evaluation))) == (20, 5, 25)
    assert 'sensors_file' not in settings

    def offsets(ident):
        match = re.fullmatch(r'x([+-]\d+)mm_y([+-]\d+)mm_yaw([+-]\d+)deg', ident)
        assert match, ident
        return tuple(map(int, match.groups()))

    poses = list(map(offsets, practice + evaluation))
    held_out = list(map(offsets, evaluation))
    for axis, limit in enumerate(limits):
        values = {pose[axis] for pose in poses}
        assert (min(values), max(values)) == (-limit, limit)
        assert {pose[axis] for pose in held_out} == values
    assert (0, 0, 0) in held_out
    assert {(x > 0, y > 0) for x, y, _ in held_out if x and y} == {
        (False, False), (False, True), (True, False), (True, True)}
    assert any(abs(x) == limits[0] and abs(y) == limits[1] for x, y, _ in held_out)
    if min(limits) >= 2:
        assert len({(x, y) for x, y, _ in poses}) == 25
        for axis in range(3):
            values = [pose[axis] for pose in poses]
            assert all(values.count(v) == 5 for v in set(values))

    repeat = tmp_path/'repeat.json'
    prepare_station(repeat, *options)
    assert station_settings(repeat) == settings


def test_prepare_custom_order_and_sensor_access(tmp_path):
    from rax.harness.session_launcher import codex_settings

    placements = tmp_path/'placements.json'
    custom = dict(practice=[f'p{i}' for i in range(20)], evaluation=[f'e{i}' for i in range(5)])
    placements.write_text(json.dumps(custom))
    station = tmp_path/'station.json'
    sensors = tmp_path/'joints'/'synchronized.jsonl'
    poses = tmp_path/'poses.json'
    poses.write_text(json.dumps(REST))
    prepare_station(station, '--placements-file', placements, '--sensors-file', sensors, '--rest-targets', poses)
    settings = station_settings(station)
    assert settings['practice'] == custom['practice'] and settings['evaluation'] == custom['evaluation']
    assert settings['sensors_file'] == str(sensors)
    assert settings['rest_targets'] == REST
    permissions = codex_settings(tmp_path/'socket', station)['permissions.rax.filesystem']
    assert permissions[json.dumps(str(sensors.parent))] == '"read"'

    custom['evaluation'][0] = custom['practice'][-1]
    placements.write_text(json.dumps(custom))
    invalid = tmp_path/'invalid.json'
    result = prepare_station(invalid, '--placements-file', placements, check=False)
    assert result.returncode and 'distinct held-out' in result.stderr and not invalid.exists()


@pytest.mark.parametrize('flag,value', [
    ('--x-mm', '0'), ('--y-mm', '-1'), ('--yaw-deg', '1.5'), ('--sensors-file', 'relative.jsonl'),
])
def test_prepare_rejects_invalid_envelope_or_sensor_path(tmp_path, flag, value):
    station = tmp_path/'station.json'
    assert prepare_station(station, flag, value, check=False).returncode
    assert not station.exists()


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv('RAX_ARTIFACT_ROOT', str(tmp_path))
    path = tmp_path/'station.json'
    path.write_text(json.dumps(dict(campaign_id='test', temperature_file=str(tmp_path/'temps'),
                        limits_c={k: [60,55] for k in JOINTS},
                        practice=[f'p{i}' for i in range(20)], evaluation=[f'e{i}' for i in range(5)])))
    now = [100.]
    config = SimpleNamespace(root=tmp_path/'session', towel_station=path)
    campaign = Campaign(config, lambda: now[0])
    yield campaign, now, config
    campaign.owner.close()


def success():
    return dict(outcome='folded', recording='run.mcap', observation_id='after', footprint_iou=.85,
                max_corner_gap_m=.021, operator_intervention=False, hands_clear=True, settled=True)


@pytest.mark.parametrize('poses', [
    None, [], {'left': REST['left']}, {**REST, 'other': {}}, {**REST, 'left': list(REST['left'].values())},
    {**REST, 'right': REST['left']}, {**REST, 'right': dict(REST['right'], right_joint8=.3)},
    *({**REST, 'left': dict(REST['left'], left_joint2=v)} for v in (True, '0', float('inf'), float('nan'), 10**400)),
])
def test_invalid_rest_targets(ledger, poses):
    with pytest.raises(ValueError, match='rest_targets'):
        validate_station_settings(dict(ledger[0].settings, rest_targets=poses))


def test_add_rest_targets_after_start_preserves_ledger(ledger):
    c, now, config = ledger
    trial = c.start('practice')
    c.incident('legacy incident', stopped=True)
    del c.pause['safe_park_blocked']
    c.save()
    c.owner.close()
    settings = dict(c.settings, rest_targets=REST)
    config.towel_station.write_text(json.dumps(dict(settings, practice=settings['practice'][::-1])))
    with pytest.raises(ValueError, match='Station settings'):
        Campaign(config)
    config.towel_station.write_text(json.dumps(settings))
    reopened = Campaign(config, lambda: now[0])
    try:
        assert reopened.trial == trial and reopened.pause['safe_park_blocked'] is True
        assert json.loads(reopened.path.read_text())['station'] == settings
    finally:
        reopened.owner.close()
    settings['rest_targets'] = {**REST, 'left': dict(REST['left'], left_joint1=.7)}
    config.towel_station.write_text(json.dumps(settings))
    with pytest.raises(ValueError, match='Station settings'):
        Campaign(config)


@pytest.mark.parametrize('legacy_timer', [False, True])
def test_pause_survives_restart_and_resumes_when_ready(ledger, legacy_timer):
    c, now, config = ledger
    row = c.start('practice')
    now[0] += 20
    cold = {k: 49 for k in JOINTS}
    hot = {**cold,'left_joint4': 61}
    ready = dict(feedback_fresh=True, recording=True, armed=True)
    c.refresh(ready, hot)
    assert c.pause['stopped_at'] is None
    now[0] += 100
    if legacy_timer:
        del c.pause['stopped_at']
        c.pause['resume_after'] = now[0] + 60
        c.save()
    else:
        c.incident('stopped', stopped=True)
    c.owner.close()
    new = Campaign(config, lambda: now[0])
    try:
        if legacy_timer:
            new.refresh(ready, cold)
            assert new.pause['stopped_at'] is None
            new.incident('stopped', stopped=True)
        assert new.pause['stopped_at'] == now[0]
        for status, readings in (
            (ready, {**cold, 'left_joint4': 55}),
            (ready, None),
            (dict(ready, armed=False), cold),
        ):
            new.refresh(status, readings)
            assert new.pause['stopped_at'] == now[0]
        new.refresh(ready, cold)
        assert new.pause is None and new.remaining() == ATTEMPT_SECONDS - 20
        assert new.trial['id'] == row['id']
    finally:
        new.owner.close()


def test_trips_with_stale_or_faulted_single_motor(ledger):
    c, now, _ = ledger
    readings = {k: dict(valid=True, drive_status=1, stamp_s=now[0], mos_c=24, rotor_c=25) for k in JOINTS}
    path = Path(c.settings['temperature_file'])
    for offset in (-.05, 0, .26, .5):
        readings['right_finger_joint1']['stamp_s'] = now[0] - offset
        path.write_text(json.dumps(readings))
        assert max(c.temperatures().values()) == 25
    for changes in [dict(valid=False), dict(drive_status=2), dict(stamp_s=now[0]-.51), dict(stamp_s=now[0]+.06)]:
        path.write_text(json.dumps({**readings,'right_finger_joint1':{**readings['right_finger_joint1'], **changes}}))
        with pytest.raises(ValueError, match='right_finger'):
            c.temperatures()


def test_freeze_score_and_no_retry(ledger):
    c, _, _ = ledger
    revision = 'a'*64
    with pytest.raises(ValueError, match='rehearsal'):
        c.start('evaluation', revision)
    rehearsal = c.start('rehearsal', revision)
    with pytest.raises(ValueError, match='settled'):
        c.finish(rehearsal['id'], 'success', dict(success(), settled=False))
    c.finish(rehearsal['id'], 'success', success())
    with pytest.raises(ValueError, match='rehearsal'):
        c.start('evaluation','b'*64)
    for i in range(5):
        row = c.start('evaluation', revision)
        assert row['placement'] == f'e{i}'
        c.finish(row['id'], 'success' if i < 4 else 'failure', success() if i < 4 else {'phase':'lift'})
    assert c.status()['passed'] is True
    with pytest.raises(ValueError, match='exhausted'):
        c.start('evaluation',revision)
    with pytest.raises(ValueError, match='closed'):
        c.start('practice')


def test_query_reserve_and_concurrent_owner(ledger):
    c, now, config = ledger
    with pytest.raises(RuntimeError, match='owns'):
        Campaign(config, lambda: now[0])
    for _ in range(54):
        c.reserve_query()
        c.settle_query(dict(input_tokens=100, output_tokens=3))
    assert c.status()['weighted_tokens'] == 54*115
    with pytest.raises(ValueError, match='allowance'):
        c.reserve_query()
    c.start('rehearsal','c'*64)
    c.finish(1,'success',success())
    c.start('evaluation','c'*64)
    assert c.status()['queries_available'] == 10


def profile():
    body = {k: {'mode':'real'} for k in ('left_arm','right_arm','left_gripper','right_gripper','carriage','neck','drivetrain')}
    body['evo_agent_backend'] = {'mode':'exclusive'}
    return body


@pytest.mark.parametrize('component', ['left_arm', 'right_arm', 'left_gripper', 'right_gripper'])
def test_reject_mixed_profile(tmp_path, component):
    path = tmp_path/'robot.yaml'
    body = profile()
    for sim_part in ('neck', 'carriage', 'drivetrain'):
        body[sim_part]['mode'] = 'sim'
    path.write_text(json.dumps(body))
    parsed = physical_profile(path)
    assert parsed['neck']['mode'] == parsed['carriage']['mode'] == parsed['drivetrain']['mode'] == 'sim'
    body[component]['mode'] = 'sim'
    path.write_text(json.dumps(body))
    with pytest.raises(ValueError, match=component):
        physical_profile(path)


def test_snapshot_preserves_executable_and_detects_change(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import evo_pixel_fold as runner
    from tasks.fold_towel.revision import freeze
    bundle = tmp_path/'input.json'
    bundle.write_text('{}')
    ident, snapshot = freeze(bundle, tmp_path/'bundles')
    assert freeze(bundle, tmp_path/'bundles') == (ident, snapshot)
    hashes = runner.signature()
    assert "towel_reset.py" in hashes
    for name, digest in hashes.items():
        path, = snapshot.rglob(name)
        assert runner.digest(path) == digest
    (snapshot/'tasks/fold_towel/helpers/towel_reset.py').write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        freeze(bundle, tmp_path/'bundles')


@pytest.fixture
def station(ledger, monkeypatch):
    monkeypatch.delenv('RAX_TOWEL_KIND', raising=False)
    campaign, now, config = ledger
    campaign.owner.close()
    config.towel_profile = config.root.parent/'profile.yaml'
    config.towel_profile.write_text(json.dumps({**profile(), 'neck': {'mode': 'sim'}}))
    config.backend_options = {}
    backend = EvoV3Backend(config)
    backend.read = Mock(return_value=dict(robot='evo-v3', simulated=False, control='exclusive_agent'))
    backend.status = Mock(return_value=dict(armed=True, recording=True, feedback_fresh=True, active_action=None,
                                           state=dict(positions={'left_joint1': 0., 'carriage_joint': .1})))
    backend.call = Mock()

    # Drive each monitor poll explicitly with the same clock as the ledger.
    monkeypatch.setattr(TowelGuard, 'monitor', lambda self: None)
    frontend = Frontend(SimpleNamespace(config=config, audit=Mock(), close=Mock()), backend)
    frontend.plugin.guard.campaign.clock = lambda: now[0]
    path = Path(campaign.settings['temperature_file'])
    path.write_text(json.dumps({k: dict(stamp_s=now[0], mos_c=25, rotor_c=24, drive_status=1, valid=True)
                                for k in JOINTS}))
    try:
        yield frontend
    finally:
        frontend.close()


def call(frontend, name, **arguments):
    response = frontend.call(name, arguments)
    value = json.loads(response['content'][0]['text'])
    assert not response.get('isError'), value
    return value


def refusal(frontend, name, arguments):
    response = frontend.call(name, arguments)
    assert response['isError']
    return json.loads(response['content'][0]['text'])['error']


def capture_views(station, ident, index):
    stamp = time.time_ns() // 1000
    cameras = {name: dict(width=80 + index, height=60 + index, capture_us=stamp)
               for name in ('base', 'left_arm', 'right_arm')}
    images = [dict(type='image', mimeType='image/jpeg',
                   data=base64.b64encode(b'\xff\xd8' + f'{ident}-{name}'.encode() + b'\xff\xd9').decode())
              for name in cameras]
    station.backend.call.return_value = dict(observation_id=ident, cameras=cameras), images
    call(station, 'evo_observe')


@pytest.fixture
def saved_captures(station):
    capture_views(station, 'first', 0)
    capture_views(station, 'later', 1)


@pytest.fixture
def no_sol(monkeypatch):
    from tasks.fold_towel import sol

    inspect = Mock(side_effect=AssertionError('Unexpected Sol inspection'))
    monkeypatch.setattr(sol, 'inspect', inspect)
    yield
    inspect.assert_not_called()


@pytest.mark.parametrize('kind', [None, 'practice', 'rehearsal', 'evaluation'])
def test_live_sol_available_only_in_practice(station, monkeypatch, no_sol, kind):
    if kind:
        monkeypatch.setenv('RAX_TOWEL_KIND', kind)
    names = {tool['name'] for tool in station.tools()}
    assert 'gemini_generate' not in names
    if kind in ('rehearsal', 'evaluation'):
        assert 'sol_inspect' not in names
        error = refusal(station, 'sol_inspect', dict(observation_id='first', checks=['edge']))
        assert error['reason'] == 'Unknown tool'
    else:
        assert 'sol_inspect' in names


@pytest.mark.parametrize('arguments', [
    [], {}, {'checks': ['edge']}, {'observation_id': 'first'},
    *[dict(observation_id='first', checks=checks) for checks in
      ([], [''], ['edge', 'edge'], ['x' * 401], [str(i) for i in range(13)])],
    *[dict(observation_id='first', checks=['edge'], cameras=cameras) for cameras in
      ([], ['base', 'base'], ['base'] * 4)],
    dict(observation_id='', checks=['edge']), dict(observation_id='first', compare_observation_id='', checks=['edge']),
    dict(observation_id='first', checks=['edge'], path='image.jpg'),
])
def test_live_sol_validates_arguments(station, no_sol, arguments):
    station.plugin.guard.campaign.start('practice')
    error = refusal(station, 'sol_inspect', arguments)
    assert error['stage'] == 'validation' and error['type'] == 'ValueError'
    station.backend.status.assert_not_called()
    assert station.plugin.guard.campaign.status()['queries_used'] == 0


@pytest.mark.parametrize('arguments,labels,close_cycle', [
    ({'observation_id': 'first'}, ['base', 'left_arm', 'right_arm'], False),
    ({'observation_id': 'later', 'cameras': ['right_arm', 'base']}, ['right_arm', 'base'], False),
    ({'observation_id': 'first', 'compare_observation_id': 'later'}, ['before:right_arm', 'after:right_arm'], False),
    ({'observation_id': 'later', 'compare_observation_id': 'first', 'cameras': ['base']},
     ['before:base', 'after:base'], True),
])
def test_live_sol_inspects_saved_images_in_order(station, monkeypatch, arguments, labels, close_cycle):
    from tasks.fold_towel import sol

    capture_views(station, 'first', 0)
    cycle = call(station, 'towel_cycle_start', kind='practice', key='capture')
    capture_views(station, 'later', 1)
    if close_cycle:
        call(station, 'towel_cycle_finish', ident=cycle['id'])
        call(station, 'towel_cycle_start', kind='practice', key='next')
    call(station, 'towel_start', kind='practice')
    station.backend.status.reset_mock()
    campaign = station.plugin.guard.campaign
    paired = 'compare_observation_id' in arguments
    ident = arguments['observation_id']
    if paired:
        ident += '/' + arguments['compare_observation_id']
    check = 'Does the edge follow the gripper?'
    usage = dict(input_tokens=71, output_tokens=5)

    def run(command, *, cwd, input, **kwargs):
        reserved = json.loads(campaign.path.read_text())
        assert (reserved['queries'], reserved['tokens']) == (1, QUERY_ALLOWANCE)
        assert command[command.index('-m')+1] == 'gpt-6.2-sol'
        assert 'model_reasoning_effort="low"' in command and 'service_tier="ultrafast"' in command
        assert 0 < kwargs['timeout'] <= 20
        question = json.loads(input.splitlines()[-1])
        assert question['observation_id'] == ident and question['checks'] == [check]
        assert [c['camera'] for c in question['cameras']] == labels
        images = [Path(command[i+1]).read_bytes() for i, arg in enumerate(command) if arg == '--image']
        assert len(images) == len(labels)
        for label, detail, image in zip(labels, question['cameras'], images):
            capture = arguments['compare_observation_id'] if label.startswith('after:') else arguments['observation_id']
            camera = label.split(':')[-1]
            assert detail['width'] == (81 if capture == 'later' else 80)
            assert image == b'\xff\xd8' + f'{capture}-{camera}'.encode() + b'\xff\xd9'
        candidates = [dict(id='edge', feature='edge', confidence=.8, note='visible hem',
                           views=[dict(camera=c['camera'], pixel=[c['width']-1, c['height']-1])
                                  for c in question['cameras'][-2:]])]
        data = dict(observation_id=ident, checks=[dict(name=check, verdict='verified', evidence='edge moved')],
                    candidates=candidates, state='spread')
        (cwd/'answer.json').write_text(json.dumps(data))
        event = json.dumps(dict(type='turn.completed', usage=usage, **({'service_tier':'priority'} if paired else {})))
        return SimpleNamespace(returncode=0, stdout=f'warning: CLI startup\n\nnull\n{event}\ntrailing log\n', stderr='')

    monkeypatch.setattr(sol.shutil, 'which', lambda name: '/test/codex')
    monkeypatch.setattr(sol.subprocess, 'run', run)
    response = station.call('sol_inspect', dict(arguments, checks=[check]))
    content, = response['content']
    assert content['type'] == 'text' and not response.get('isError'), content
    result = json.loads(content['text'])
    station.backend.status.assert_called_once_with()
    assert result['requested_service_tier'] == 'ultrafast'
    assert result['provider_service_tier'] == ('priority' if paired else None)
    assert result['data']['observation_id'] == ident and result['usage'] == usage
    assert result['budget']['queries_used'] == 1 and result['budget']['weighted_tokens'] == 96
    settled = json.loads(campaign.path.read_text())
    assert (settled['queries'], settled['tokens'], settled['reported_input'], settled['reported_output']) == (1, 96, 71, 5)


@pytest.mark.parametrize('second,cameras,reason', [
    ('first', ['right_arm'], 'distinct observations'),
    ('later', ['right_arm', 'left_arm'], 'one camera'),
    ('missing', ['right_arm'], 'Unknown saved observation'),
    ('later', ['other'], 'allowed choice'),
])
def test_frontend_rejects_invalid_comparison_before_inspection(station, saved_captures, no_sol, second, cameras, reason):
    error = refusal(station, 'sol_inspect', dict(observation_id='first', compare_observation_id=second,
                                                 cameras=cameras, checks=['edge']))
    assert error['stage'] == 'validation' and reason in error['reason']
    assert station.plugin.guard.campaign.status()['queries_used'] == 0


def test_comparison_requires_selected_camera_in_later_capture(station, saved_captures):
    from tasks.fold_towel.views import view_folder

    path = view_folder(station.s.config.root, 'later')/'capture.json'
    observation = json.loads(path.read_text())
    del observation['cameras']['right_arm']
    path.write_text(json.dumps(observation))
    from tasks.fold_towel.views import saved_views
    with pytest.raises(ValueError, match='mismatched capture or cameras'):
        saved_views(station.s.config.root, 'first', ['right_arm'], 'later')
    assert station.plugin.guard.campaign.status()['queries_used'] == 0


def test_live_sol_excludes_other_sessions_completed_cycles(station, monkeypatch, no_sol):
    campaign = station.plugin.guard.campaign
    with monkeypatch.context() as other:
        other.setattr(campaign, 'session', 'previous')
        cycle = call(station, 'towel_cycle_start', kind='practice', key='previous')
        capture_views(station, 'previous-capture', 0)
        call(station, 'towel_cycle_finish', ident=cycle['id'])
    capture_views(station, 'first', 1)
    error = refusal(station, 'sol_inspect', dict(observation_id='first', compare_observation_id='previous-capture',
                                                 checks=['edge']))
    assert 'Unknown saved observation: previous-capture' in error['reason']
    assert campaign.status()['queries_used'] == 0


@pytest.mark.parametrize('active', [False, True])
def test_live_sol_refuses_cooldown(station, saved_captures, no_sol, active):
    campaign = station.plugin.guard.campaign
    if active:
        campaign.start('practice')
        station.backend.status.return_value['recording'] = False
    else:
        campaign.incident('stopped', stopped=True)
    error = refusal(station, 'sol_inspect', dict(observation_id='first', checks=['edge']))
    assert 'paused' in error['reason'] and campaign.pause
    assert campaign.status()['queries_used'] == 0


def test_live_sol_preserves_reserve_with_unfinished_evaluation_trial(station, saved_captures, no_sol):
    campaign = station.plugin.guard.campaign
    revision = 'a' * 64
    rehearsal = campaign.start('rehearsal', revision)
    campaign.finish(rehearsal['id'], 'success', success())
    campaign.start('evaluation', revision)
    assert 'practice trial' in refusal(station, 'sol_inspect', dict(observation_id='first', checks=['edge']))['reason']
    assert campaign.status()['queries_used'] == 0


@pytest.mark.parametrize('queries,tokens', [
    (QUERY_LIMIT - QUERY_RESERVE, 0), (0, TOKEN_LIMIT - TOKEN_RESERVE - QUERY_ALLOWANCE + 1),
])
def test_live_sol_preserves_evaluation_reserve(station, saved_captures, monkeypatch, queries, tokens):
    from tasks.fold_towel import sol

    campaign = station.plugin.guard.campaign
    campaign.data.update(queries=queries, tokens=tokens)
    campaign.save()
    monkeypatch.setattr(sol.shutil, 'which', lambda name: '/test/codex')
    run = Mock()
    monkeypatch.setattr(sol.subprocess, 'run', run)
    error = refusal(station, 'sol_inspect', dict(observation_id='first', checks=['edge']))
    assert error['stage'] == 'sol_inspect' and 'allowance exhausted' in error['reason']
    assert (campaign.data['queries'], campaign.data['tokens']) == (queries, tokens)
    run.assert_not_called()


def test_sol_cli_failure_reports_stderr_and_retains_reservation(station, saved_captures, monkeypatch):
    from tasks.fold_towel import sol

    monkeypatch.setattr(sol.shutil, 'which', lambda name: '/test/codex')
    result = SimpleNamespace(returncode=3, stdout='warning: retrying\n\n', stderr='login expired')
    monkeypatch.setattr(sol.subprocess, 'run', Mock(return_value=result))
    from tasks.fold_towel.views import saved_views
    obs, views = saved_views(station.s.config.root, 'first', ['base'])
    with pytest.raises(RuntimeError, match='login expired'):
        sol.inspect(station.plugin.guard.campaign, obs, views, ['edge'])
    assert station.plugin.guard.campaign.status()['weighted_tokens'] == QUERY_ALLOWANCE


MOVE = dict(waypoints=[dict(targets={'left_joint1': .1}, duration_s=1)])


def dispatch(guard, ident):
    guard.backend.call.return_value = (dict(action_id=ident, state='accepted'), [])
    guard.dispatch('evo_move_body', MOVE)


def start_observed(guard):
    row = guard.campaign.start('practice')
    guard.observed_at = row['start']


def timeout(ident, **fields):
    return dict(action_id=ident, state='failed', reason='target tracking timeout',
                physical_stop_verified=True, **fields)


@pytest.mark.parametrize(('name', 'arguments'), [
    ('evo_move_neck', dict(yaw_rad=0., pitch_rad=0.)),
    ('evo_move_joints', dict(targets={'neck_yaw_joint': 0.})),
    ('evo_follow_path', dict(frame='base_link', waypoints=[{'duration_s': 1},
                              {'duration_s': 1, 'neck_yaw_pitch_rad': [0., 0.]}])),
])
def test_simulated_neck_refuses_dispatch_and_preview(station, name, arguments):
    start_observed(station.plugin.guard)
    for tool, args in [(name, arguments), ('evo_preview', {'action': {'kind': name[4:], **arguments}})]:
        assert 'Neck is simulated/inactive' in refusal(station, tool, args)['reason']
    station.backend.call.assert_not_called()
    assert station.plugin.guard.campaign.pause is None


@pytest.mark.parametrize('joint,subsystem', [('neck_yaw_joint', 'Neck'), ('neck_pitch_joint', 'Neck'),
                                              ('carriage_joint', 'Carriage')])
@pytest.mark.parametrize('index', [0, 1, 2])
def test_inactive_joint_in_any_body_waypoint(station, joint, subsystem, index):
    guard = station.plugin.guard
    path = Path(guard.profile)
    path.write_text(json.dumps({**json.loads(path.read_text()), 'carriage': {'mode': 'sim'}}))
    guard._refresh_profile()
    start_observed(guard)
    points = MOVE['waypoints'] * 3
    points[index] = dict(targets={joint: .1}, duration_s=1)
    for name, args in [('evo_preview', dict(action=dict(kind='move_body', waypoints=points))),
                       ('evo_move_body', dict(waypoints=points))]:
        assert subsystem + ' is simulated/inactive' in refusal(station, name, args)['reason']
    station.backend.call.assert_not_called()


def test_body_records_before_positions_from_all_segments(station):
    guard = station.plugin.guard
    start_observed(guard)
    station.backend.status.return_value['state']['positions'].update(right_joint2=.4, right_joint3=.5)
    station.backend.call.return_value = (dict(action_id='move', state='accepted'), [])
    guard.dispatch('evo_move_body', dict(waypoints=[*MOVE['waypoints'],
                        dict(targets={'right_joint2': .3, 'carriage_joint': .2}, duration_s=1)]))
    assert guard.campaign.data['before_positions'] == {'left_joint1': 0., 'right_joint2': .4}


def test_timeout_progress_streak_and_duplicate_results(station):
    guard = station.plugin.guard
    start_observed(guard)
    status = station.backend.status.return_value
    for ident in ('zero', 'partial', 'fallback', 'zero-again', 'success', '1', '2', '3', '4'):
        dispatch(guard, ident)
        before = status['state']['positions']['left_joint1']
        after = dict(left_joint1=before, carriage_joint=.4)
        value = timeout(ident, final_state=dict(positions=after))
        if ident == 'partial':
            after['left_joint1'] += .005
        if ident == 'fallback':
            value.pop('final_state')
            status['state']['positions']['left_joint1'] += .02
        if ident == 'success':
            value = dict(action_id=ident, state='succeeded', physical_stop_verified=True)
        status['last_action'] = value
        guard.poll()
        guard.result(value)
        streak = guard.campaign.data['consecutive_zero_progress_timeouts']
        if ident in ('zero', 'zero-again', '1', '2', '3'):
            assert streak == (int(ident) if ident.isdigit() else 1)
            note = guard.campaign.trial['tracking_timeout']
            assert note['action_id'] == ident and note['retained_grips_cleared'] is True
        elif ident != '4':
            assert streak == 0
        if ident != '4':
            assert guard.campaign.pause is None
    assert guard.campaign.pause['reason'] == 'repeated zero-progress target tracking timeouts'
    assert guard.campaign.pause['safe_park_blocked'] is False
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()


@pytest.mark.parametrize('fault', ['hot', 'missing_can', 'stale_can', 'drive_fault', 'fault', 'final_fault', 'blocked',
                                   'feedback', 'recorder', 'unverified', 'cancelled', 'other_failure'])
def test_faults_override_partial_progress(station, fault):
    guard = station.plugin.guard
    start_observed(guard)
    dispatch(guard, 'move')
    status = station.backend.status.return_value
    value = timeout('move', final_state=dict(positions={'left_joint1': .02}))
    path = Path(guard.campaign.settings['temperature_file'])
    if fault in ('hot', 'missing_can', 'stale_can', 'drive_fault'):
        readings = json.loads(path.read_text())
        joint = 'right_finger_joint1'
        if fault == 'hot':
            readings[joint]['rotor_c'] = guard.campaign.settings['limits_c'][joint][0]
        elif fault == 'missing_can':
            del readings[joint]
        elif fault == 'stale_can':
            readings[joint]['stamp_s'] -= .51
        else:
            readings[joint]['drive_status'] = 4
        path.write_text(json.dumps(readings))
    elif fault == 'fault':
        status['state']['fault'] = 'drive fault'
    elif fault == 'final_fault':
        value['final_state']['fault'] = 'drive fault'
    elif fault == 'blocked':
        status['motion_blocked'] = True
    elif fault in ('feedback', 'recorder'):
        status['feedback_fresh' if fault == 'feedback' else 'recording'] = False
    elif fault == 'unverified':
        value['physical_stop_verified'] = False
    elif fault == 'cancelled':
        value.update(state='cancelled', reason='cancelled')
    else:
        value['reason'] = 'drive stopped'
    guard.result(value)
    assert guard.campaign.pause
    expected = None if fault == 'unverified' else guard.campaign.clock()
    assert guard.campaign.pause['stopped_at'] == expected
    assert guard.campaign.pause['safe_park_blocked'] is (fault not in ('hot', 'cancelled', 'other_failure'))


def test_clean_refusal_preserves_grips_and_transport_failure_pauses(station):
    guard = station.plugin.guard
    start_observed(guard)
    station.backend.call.side_effect = EvoRefused('preview limit')
    with pytest.raises(EvoRefused):
        guard.dispatch('evo_move_body', MOVE)
    station.backend.call.assert_called_once_with('evo_move_body', MOVE)
    assert not guard.campaign.trial.get('dispatched') and guard.campaign.pause is None
    station.backend.call.side_effect = ConnectionError('lost connection')
    with pytest.raises(ConnectionError):
        guard.dispatch('evo_move_body', MOVE)
    assert 'lost connection' in guard.campaign.pause['reason']
    assert guard.campaign.pause['safe_park_blocked'] is True


def test_verified_sensor_stops_reset_on_success_and_pause_on_fourth(station):
    guard = station.plugin.guard
    start_observed(guard)
    events = [('Stale or unsynchronized motor effort', 1), ('motor effort unavailable for left', 2),
              ('healthy arm feedback unavailable for force control', 3), ('success', 0),
              ('normal force outside range_n', 1), ('slide: normal force uncertainty exceeds max_uncertainty_n', 2),
              ('normal force unobservable or unavailable', 3), ('missing new force sample', 4)]
    for i, (reason, streak) in enumerate(events):
        ident = f'move-{i}'
        dispatch(guard, ident)
        state = 'succeeded' if reason == 'success' else 'failed'
        result = dict(action_id=ident, reason=reason, state=state, physical_stop_verified=True)
        guard.result(result)
        guard.result(result)
        assert guard.campaign.data['consecutive_soft_sensor_stops'] == streak
        if state == 'failed':
            assert guard.campaign.trial['soft_action_stop'] == dict(action_id=ident, reason=reason,
                    consecutive_soft_sensor_stops=streak, retained_grips_cleared=True)
        if streak < 4:
            assert guard.campaign.pause is None
    assert guard.campaign.pause['reason'] == 'repeated force/sensor stops: missing new force sample'
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()
    assert guard.campaign.pause['safe_park_blocked'] is False


@pytest.mark.parametrize('change', ['cancelled', 'unverified', 'receipt_fault', 'feedback', 'hot', 'transport'])
def test_sensor_stop_with_fault_or_unverified_health(station, change):
    guard = station.plugin.guard
    start_observed(guard)
    dispatch(guard, 'move')
    result = dict(action_id='move', reason='missing new force sample',
                  state='cancelled' if change == 'cancelled' else 'failed',
                  physical_stop_verified=change != 'unverified')
    if change == 'receipt_fault':
        result['final_state'] = {'fault': 'drive fault'}
    elif change == 'feedback':
        station.backend.status.return_value['feedback_fresh'] = False
    elif change == 'hot':
        guard.campaign.temperatures = Mock(return_value=dict.fromkeys(JOINTS, 60))
    if change == 'transport':
        station.backend.status.side_effect = ConnectionError('status unavailable')
        with pytest.raises(ConnectionError):
            guard.result(result)
    else:
        guard.result(result)
    assert guard.campaign.pause['safe_park_blocked'] is (change not in ('cancelled', 'hot'))
    assert 'soft_action_stop' not in guard.campaign.active


@pytest.fixture
def cooling(station):
    guard = station.plugin.guard
    c = guard.campaign
    start_observed(guard)
    c.settings['rest_targets'] = REST
    c.temperatures = Mock(return_value=dict.fromkeys(JOINTS, 61))
    guard.poll()
    assert c.pause['stopped_at'] == c.clock() and c.pause['safe_park_blocked'] is False
    assert guard.observed_at == 0
    return guard


PARK = dict(waypoints=[dict(targets={'left_joint1': -.2, 'left_joint2': REST['left']['left_joint2']}, duration_s=1),
                       dict(targets={k: v for k, v in REST['left'].items() if k != 'left_joint2'}, duration_s=2)],
            sag_compensation=True)


@pytest.mark.parametrize('tool,args', [
    ('evo_move_body', PARK), ('evo_move_joints', dict(targets={**REST['left'], **REST['right']})),
    ('evo_set_grip', dict(side='left', position_rad=-.8, retain=False)),
    ('evo_gripper', dict(side='right', position_rad=-.75)),
])
def test_monitor_allows_only_authorized_park_and_verifies_completion(cooling, ledger, tool, args):
    guard = cooling
    c = guard.campaign
    status = guard.backend.status.return_value
    guard.backend.call.return_value = (dict(action_id='park', state='accepted'), [])
    guard.dispatch(tool, args)
    assert json.loads(c.path.read_text())['pauses'][-1]['safe_park_action_id'] == 'park'
    for active in ('park', {'action_id': 'park'}):
        status['active_action'] = active
        guard.poll()
        with pytest.raises(ValueError, match='cooldown active'):
            guard.dispatch(tool, args)
    guard.backend.call.assert_called_once_with(tool, args)
    ledger[1][0] += 2
    status.update(active_action=None, last_action=dict(action_id='park', state='succeeded', physical_stop_verified=True))
    guard.poll()
    assert c.pause['stopped_at'] == c.clock() and c.pause['safe_park_action_id'] is None
    assert c.data['last_finished'] == 'park'
    c.temperatures.return_value = dict.fromkeys(JOINTS, 55)
    guard.poll()
    assert c.pause
    c.temperatures.return_value = dict.fromkeys(JOINTS, 54)
    guard.poll()
    assert c.pause is None
    with pytest.raises(ValueError, match='fresh head'):
        guard.admit(tool, args)


@pytest.mark.parametrize('tool,args', [
    ('evo_move_body', MOVE), ('evo_move_joints', dict(targets=dict(REST['right'], right_joint5=.502))),
    ('evo_move_body', dict(waypoints=[dict(targets={'right_joint1': .1}, duration_s=1), *PARK['waypoints']])),
    ('evo_move_body', dict(waypoints=[dict(targets={'left_finger_joint1': 0}, duration_s=1), *PARK['waypoints']])),
    ('evo_move_body', dict(waypoints=[dict(targets={'carriage_joint': .2}, duration_s=1), *PARK['waypoints']])),
    ('evo_move_body', dict(PARK, contact_stop=dict(side='left', normal_base=[0, 0, -1], min_z_score=2,
                                                   max_normal_n=3, debounce_ticks=2))),
    ('evo_set_grip', dict(side='left', position_rad=0, retain=True)), ('evo_drive', dict(velocity=[0, .1, 0])),
])
def test_cooldown_refuses_other_motion(cooling, tool, args):
    with pytest.raises(ValueError, match='cooldown active'):
        cooling.dispatch(tool, args)
    cooling.backend.call.assert_not_called()


def test_verified_nonfault_reset_can_park_without_post_pause_observation(station):
    guard = station.plugin.guard
    c = guard.campaign
    c.settings['rest_targets'] = REST
    c.reset_start()
    guard.observed_at = c.clock()
    dispatch(guard, 'original')
    c.temperatures = Mock(return_value=dict.fromkeys(JOINTS, 56))  # Between resume and trip.
    guard.result(dict(action_id='original', state='failed', reason='drive stopped', physical_stop_verified=True))
    assert c.pause['safe_park_blocked'] is False and guard.observed_at == 0
    station.backend.call.return_value = (dict(action_id='park'), [])
    receipt = call(station, 'evo_move_body', **PARK)
    assert receipt['action_id'] == c.pause['safe_park_action_id'] == 'park'


def test_failed_park_transport_requires_a_new_verified_stop(cooling):
    cooling.backend.call.side_effect = ConnectionError('lost dispatch receipt')
    with pytest.raises(ConnectionError):
        cooling.dispatch('evo_move_body', PARK)
    assert cooling.campaign.pause['safe_park_blocked'] is True
    assert cooling.campaign.pause['stopped_at'] is None


@pytest.mark.parametrize('condition', ['no_rest', 'no_proof', 'drive_fault', 'missing_can', 'unverified',
                                       'feedback_fresh', 'recording', 'disarmed', 'wrong_runner'])
def test_cooldown_keeps_station_and_health_requirements(cooling, condition):
    c = cooling.campaign
    status = cooling.backend.status.return_value
    if condition == 'no_rest':
        del c.settings['rest_targets']
    elif condition == 'no_proof':
        c.pause['stopped_at'] = None
    elif condition == 'drive_fault':
        status['state']['fault'] = 'drive fault'
    elif condition == 'missing_can':
        c.temperatures.side_effect = OSError('CAN offline')
    elif condition == 'unverified':
        cooling.incident('physical stop unverified')
    elif condition == 'wrong_runner':
        c.trial.update(kind='rehearsal', bundle='a' * 64)
    else:
        status['armed' if condition == 'disarmed' else condition] = False
    with pytest.raises(ValueError, match='frozen runner' if condition == 'wrong_runner' else 'cooldown active'):
        cooling.dispatch('evo_move_body', PARK)
    if condition in ('drive_fault', 'missing_can', 'unverified', 'feedback_fresh', 'recording'):
        assert c.pause['safe_park_blocked'] is True
        status.update(feedback_fresh=True, recording=True, state={})
        c.temperatures.side_effect = None
        with pytest.raises(ValueError, match='cooldown active'):
            cooling.dispatch('evo_move_body', PARK)
    cooling.backend.call.assert_not_called()


@pytest.mark.parametrize('loss', ['fault', 'blocked', 'CAN', 'feedback', 'recorder'])
def test_fault_during_park_revokes_permission_and_sends_hold(cooling, loss):
    c = cooling.campaign
    status = cooling.backend.status.return_value
    cooling.backend.call.side_effect = [(dict(action_id='park'), []), (dict(action_id='hold', state='stopping'), [])]
    cooling.dispatch('evo_move_body', PARK)
    status['active_action'] = dict(action_id='park')
    if loss == 'fault':
        status['state']['fault'] = 'drive fault'
    elif loss == 'blocked':
        status['motion_blocked'] = True
    elif loss == 'CAN':
        c.temperatures.side_effect = ValueError('stale CAN')
    else:
        status['recording' if loss == 'recorder' else 'feedback_fresh'] = False
    cooling.poll()
    cooling.backend.call.assert_called_with('evo_hold', {})
    assert c.pause['safe_park_blocked'] is True and c.pause['safe_park_action_id'] is None
    assert c.pause['stopped_at'] is None


@pytest.mark.parametrize('stopped', [True, False])
def test_failed_park_receipt_cannot_be_lost_when_temperatures_fall(cooling, stopped):
    c = cooling.campaign
    cooling.backend.call.return_value = dict(action_id='park'), []
    cooling.dispatch('evo_move_body', PARK)
    c.temperatures.return_value = dict.fromkeys(JOINTS, 54)
    cooling.backend.status.return_value['last_action'] = dict(action_id='park', state='failed',
        reason='missing new force sample', physical_stop_verified=stopped)
    cooling.check()
    assert c.pause['safe_park_action_id'] is None and c.pause['safe_park_blocked'] is True
    assert (c.pause['stopped_at'] is not None) is stopped
    assert c.data['last_finished'] == 'park'


@pytest.mark.parametrize('status', [
    {'armed': True},
    {'armed': True, 'last_action': dict(action_id='old', physical_stop_verified=True)},
    {'armed': False},
])
def test_idle_status_can_confirm_stop_without_hold(station, status):
    guard = station.plugin.guard
    guard.incident('trip')
    guard.verify_stop(dict(status, active_action=None))
    station.backend.call.assert_not_called()
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()


def test_disarm_and_restart_require_new_stop_proof(station):
    guard = station.plugin.guard
    guard.incident('heat trip')
    guard.incident('physical stop unverified', 'unverified')
    guard.verify_stop(dict(armed=False, motion_blocked=True, active_action=None,
                           last_action=dict(action_id='unverified', physical_stop_verified=False)))
    assert guard.campaign.pause['stopped_at'] is None
    station.backend.call.assert_not_called()

    station.backend.call.return_value = (dict(state='stopping', action_id='hold'), [])
    status = dict(armed=True, active_action=None, motion_run='restarted')
    guard.verify_stop(status)
    assert guard.campaign.pause['stopped_at'] is None
    station.backend.call.assert_called_once_with('evo_hold', {})
    guard.verify_stop(dict(status, last_action=dict(action_id='hold', physical_stop_verified=True)))
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()


def test_unverified_hold_receipt_latches_thermal_lockout(station):
    guard = station.plugin.guard
    start_observed(guard)
    guard.campaign.settings['rest_targets'] = REST
    guard.campaign.temperatures = Mock(return_value=dict.fromkeys(JOINTS, 61))
    status = station.backend.status.return_value
    status['active_action'] = 'move'
    station.backend.call.return_value = (dict(action_id='hold', state='stopping'), [])
    guard.poll()
    assert guard.campaign.pause['stop_id'] == 'hold'
    status.update(active_action=None, last_action=dict(action_id='hold', state='failed', physical_stop_verified=False))
    guard.poll()
    assert guard.campaign.pause['safe_park_blocked'] is True
    assert guard.campaign.pause['stopped_at'] is None


def test_verify_stop_retries_refusal_and_latches_only_for_accepted_run(station):
    guard = station.plugin.guard
    guard.incident('trip', 'a')
    status = dict(armed=True, active_action={'action_id': 'a'}, motion_run='first')
    station.backend.call.side_effect = [EvoRefused('no lease'), (dict(action_id='hold1', state='stopping'), []),
                                      (dict(action_id='hold2', state='stopping'), [])]
    guard.verify_stop(status)
    assert not guard.stop_requested and guard.campaign.pause['stopped_at'] is None
    guard.verify_stop(status)
    guard.verify_stop(status)
    assert station.backend.call.call_count == 2
    guard.verify_stop(dict(status, motion_run='second'))
    assert station.backend.call.call_count == 3
    guard.verify_stop(dict(status, active_action=None, last_action=dict(action_id='hold2', physical_stop_verified=True)))
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()


@pytest.mark.parametrize('kind', ['practice', 'rehearsal'])
@pytest.mark.parametrize('mode', [{}, {'reset_mode': 'auto'}])
def test_reset_motion_and_auto_start(station, monkeypatch, kind, mode):
    guard = station.plugin.guard
    campaign = guard.campaign
    args = dict(kind=kind, **mode)
    if kind == 'rehearsal':
        args['bundle'] = 'a'*64
        monkeypatch.setenv('RAX_TOWEL_KIND', kind)
        monkeypatch.setenv('RAX_TOWEL_REVISION', args['bundle'])
    row = call(station, 'towel_reset_start')
    assert row['reason'] == 'between_trials' and campaign.status()['reset_remaining_s'] == RESET_SECONDS
    assert refusal(station, 'towel_start', args)['reason'] == 'Finish towel reset before starting the trial'
    assert 'fresh head' in refusal(station, 'evo_move_body', MOVE)['reason']
    guard.observed_at = row['start']
    if kind == 'rehearsal':
        monkeypatch.setenv('RAX_TOWEL_REVISION', 'b'*64)
        assert 'original frozen runner' in refusal(station, 'evo_move_body', MOVE)['reason']
        monkeypatch.setenv('RAX_TOWEL_REVISION', args['bundle'])
    dispatch(guard, 'staging')
    station.backend.status.return_value['last_action'] = dict(action_id='staging', state='succeeded', physical_stop_verified=True)
    finished = call(station, 'towel_reset_finish', outcome='ready', evidence={'observation_id': 'staged'})
    assert campaign.status()['reset'] is None and campaign.status()['practice_starts'] == 0
    assert campaign.data['resets'] == [finished]
    trial = call(station, 'towel_start', **args, measured_placement={'yaw_deg': 5})
    assert trial['reset_mode'] == 'auto' and trial['measured_placement'] == {'yaw_deg': 5}
    assert campaign.status()['practice_starts'] == 1
    assert 'fresh head' in refusal(station, 'evo_move_body', MOVE)['reason']
    assert refusal(station, 'towel_reset_start', {})['type'] == 'ValueError'


def test_operator_staging_and_evaluation_closes_resets(station, monkeypatch, capsys):
    from rax.service import operator

    revision = 'c'*64
    guard = station.plugin.guard
    monkeypatch.setenv('RAX_TOWEL_KIND', 'rehearsal')
    monkeypatch.setenv('RAX_TOWEL_REVISION', revision)
    wait = Mock(side_effect=[{'done': False}, {'done': True}, {'done': True}])
    monkeypatch.setattr(operator, 'wait', wait)
    args = dict(kind='rehearsal', bundle=revision, reset_mode='operator')
    assert 'not been confirmed' in refusal(station, 'towel_start', args)['reason']
    assert not guard.campaign.trial
    call(station, 'towel_start', **args)
    call(station, 'towel_finish', ident=1, outcome='success', evidence=success())
    monkeypatch.setenv('RAX_TOWEL_KIND', 'evaluation')
    assert 'staged by the operator' in refusal(station, 'towel_reset_start', {})['reason']
    args = dict(kind='evaluation', bundle=revision)
    assert 'staged by the operator' in refusal(station, 'towel_start', dict(args, reset_mode='auto'))['reason']
    assert call(station, 'towel_start', **args)['reset_mode'] == 'operator'
    assert 'OPERATOR REQUEST [reset] Stage e0' in capsys.readouterr().err
    assert all(c.args[2] == 900 for c in wait.call_args_list)
    call(station, 'towel_finish', ident=2, outcome='failure', evidence={'note': 'released'})
    monkeypatch.delenv('RAX_TOWEL_KIND')
    assert 'closed' in refusal(station, 'towel_reset_start', {})['reason']


@pytest.mark.parametrize('reset', [False, True])
@pytest.mark.parametrize('active', [{'action_id': 'move'}, {'state': 'running'}])
def test_expiration_stops_once_with_no_cooldown(station, ledger, reset, active):
    guard = station.plugin.guard
    campaign = guard.campaign
    row = campaign.reset_start() if reset else campaign.start('practice')
    guard.observed_at = row['start']
    dispatch(guard, 'move')
    ledger[1][0] += RESET_SECONDS if reset else ATTEMPT_SECONDS
    campaign.temperatures = Mock(return_value={k: 30 for k in JOINTS})
    status = station.backend.status.return_value
    status['active_action'] = active
    station.backend.call.reset_mock()
    station.backend.call.return_value = (dict(state='stopping'), [])
    guard.poll()
    guard.poll()
    if 'action_id' in active:
        station.backend.call.assert_called_once_with('evo_cancel', {'action_id': 'move'})
    else:
        station.backend.call.assert_called_once_with('evo_hold', {})
    status.update(active_action=None, last_action=dict(action_id='move', state='cancelled', physical_stop_verified=True))
    guard.poll()
    assert campaign.pause is None
    assert 'time remaining' in refusal(station, 'evo_move_body', MOVE)['reason']


def test_reset_pause_and_fresh_observation_after_resume(station, ledger):
    guard = station.plugin.guard
    row = call(station, 'towel_reset_start', reason='straighten towel')
    guard.observed_at = row['start']
    now = ledger[1]
    now[0] += 12
    campaign = guard.campaign
    campaign.temperatures = Mock(return_value={k: 30 for k in JOINTS})
    status = station.backend.status.return_value
    status['feedback_fresh'] = False
    guard.poll()
    assert campaign.pause['stopped_at'] == now[0]
    status['feedback_fresh'] = True
    guard.poll()
    assert campaign.pause is None and campaign.reset_remaining() == RESET_SECONDS - 12
    assert 'fresh head' in refusal(station, 'evo_move_body', MOVE)['reason']
    guard.observed_at = now[0]
    guard.admit()


def test_read_refusals_and_skew_leave_reset_open(station, monkeypatch):
    from tasks.fold_towel import views as towel_views

    call(station, 'towel_reset_start')
    for name in ('evo_observe', 'evo_action_status', 'evo_status'):
        assert refusal(station, name, {'invalid': 1})['stage'] == 'validation'
    station.backend.call.return_value = ({}, [])
    monkeypatch.setattr(towel_views, 'capture', Mock(side_effect=ValueError('Camera exposures are stale or unsynchronized')))
    assert 'unsynchronized' in refusal(station, 'evo_observe', {})['reason']
    assert station.plugin.guard.campaign.pause is None
    station.backend.call.side_effect = ConnectionError('transport unavailable')
    assert refusal(station, 'evo_status', {})['stage'] == 'robot_execution'
    assert station.plugin.guard.campaign.pause


@pytest.mark.parametrize('name,arguments', [
    ('towel_cycle_start', {}), ('towel_cycle_start', {'key': 'test', 'kind': 'invalid'}),
    ('towel_cycle_finish', {'ident': 0}),
    ('towel_start', []), ('towel_start', {'kind': 'practice', 'bundle': 1}),
    ('towel_checkpoint', {'ident': True, 'phase': 'test'}), ('towel_finish', {'outcome': 'failure'}),
    ('towel_reset_start', {'revision': 'injected'}), ('towel_reset_start', {'reason': 1}),
    ('towel_reset_finish', {'outcome': 'ready', 'evidence': {}}),
])
def test_towel_schema_failures_precede_execution(station, name, arguments):
    error = refusal(station, name, arguments)
    assert (error['stage'], error['type']) == ('validation', 'ValueError')
    station.backend.call.assert_not_called()
    station.backend.status.assert_not_called()


@pytest.mark.parametrize('age', [.06, .4])
def test_capture_retries_prestart_head_and_skewed_wrists_in_one_frame_folder(tmp_path, monkeypatch, age):
    import base64
    import struct
    from tasks.fold_towel import views as towel_views

    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    clock = SimpleNamespace(now=20., sleeps=[])
    devices = {side: dict(file=str(tmp_path/side), serial=side) for side in ('left', 'right')}

    def publish(age):
        for side, device in devices.items():
            meta = json.dumps(dict(serial=side, registered=True, width=2, height=2, depth_scale_m=.001,
                                   capture_ns=round((clock.now - age)*1e9), sequence=1, color_us=1, depth_us=1)).encode()
            raw = struct.pack('<4I', 0x31525645, len(meta), 8, 8) + meta + b'\x80'*16
            Path(device['file']).write_bytes(raw)

    def sleep(seconds):
        clock.sleeps.append(seconds)
        clock.now += seconds
        if seconds == .03:
            publish(.02)

    monkeypatch.setattr(towel_views, 'time', SimpleNamespace(time=lambda: clock.now, monotonic=lambda: clock.now,
        time_ns=lambda: round(clock.now*1e9), monotonic_ns=lambda: round(clock.now*1e9), sleep=sleep))
    jpeg = b'\xff\xd8head\xff\xd9'
    def head(ident, stamp):
        return backend._save_observation(dict(observation_id=ident, cameras={'base': dict(width=2, height=2,
            capture_us=round(stamp*1e6), jpeg=base64.b64encode(jpeg).decode())}))

    observation, images = head('old', clock.now - .025)
    publish(age)
    backend.call = Mock(side_effect=lambda name, args: head('new', clock.now))
    floor = clock.now
    stamp = towel_views.capture(backend, SimpleNamespace(settings={'wrists': devices}), observation, images, floor)
    backend.call.assert_called_once_with('evo_observe', {})
    assert stamp >= floor and clock.sleeps == [.08, .03]
    assert observation['observation_id'] == 'new' and len(images) == 3
    workspace = tmp_path/'agent-workspace'
    folder = workspace/'runtime'/'frames'/observation['frame_id']
    assert set(folder.iterdir()) == {folder/name for name in ('base.jpg', 'left_arm.jpg', 'right_arm.jpg', 'meta.json')}
    assert len(list(folder.parent.iterdir())) == 2  # One folder for each native head capture.
    assert json.loads((folder/'meta.json').read_text()) == observation
    for name, meta in observation['cameras'].items():
        assert workspace/meta['path'] == folder/(name+'.jpg')
    saved, views = towel_views.saved_views(tmp_path, 'new', ['right_arm', 'base'])
    assert list(saved['cameras']) == ['right_arm', 'base']
    assert base64.b64decode(views[1]['data']) == jpeg
    assert base64.b64decode(views[0]['data']) == (folder/'right_arm.jpg').read_bytes()

    # The live stream can advance while the head response travels to the controller.
    from sdk.evo_wrist_capture import record_wrist_pair
    publish(.01)
    journal = SimpleNamespace(directory=tmp_path, workspace=workspace, annotate=Mock())
    options = dict(head_observation_id='new', head_cameras=observation['cameras'],
                   left=devices['left']['file'], right=devices['right']['file'])
    refs = record_wrist_pair(journal, 'before', **options)
    for side, ref in refs.items():
        assert ref['sha256'] == observation['cameras'][side+'_arm']['evr_sha256']
        assert (tmp_path/ref['path']).read_bytes() != Path(devices[side]['file']).read_bytes()
    (workspace/observation['cameras']['left_arm']['evr_snapshot_path']).write_bytes(b'replaced')
    with pytest.raises(ValueError, match='Stale wrist snapshot'):
        record_wrist_pair(journal, 'after', **options)



def test_reset_survives_restart_without_charging_placement(ledger):
    campaign, now, config = ledger
    row = campaign.reset_start()
    campaign.owner.close()
    resumed = Campaign(config, lambda: now[0])
    try:
        assert resumed.reset == row
        now[0] += 17
        assert resumed.reset_remaining() == RESET_SECONDS - 17
        for outcome, evidence in [('folded', {'why': 'test'}), ('ready', {})]:
            with pytest.raises(ValueError):
                resumed.reset_finish(outcome, evidence)
        assert resumed.reset_finish('operator_needed', {'why': 'towel off table'})['active_seconds'] == 17
        assert resumed.next_placement('practice') == 'p0'
    finally:
        resumed.owner.close()


@pytest.mark.parametrize('change', [{'armed': False}, {'feedback_fresh': False}, {'recording': False},
                                    {'active_action': {'action_id': 'busy'}}])
def test_auto_start_requires_healthy_idle_hardware(station, change):
    station.backend.status.return_value.update(change)
    error = refusal(station, 'towel_start', {'kind': 'practice', 'reset_mode': 'auto'})
    assert error['type'] == 'ValueError' and station.plugin.guard.campaign.status()['starts'] == 0


def test_motion_during_cooldown_requires_a_new_stop_receipt(station):
    guard = station.plugin.guard
    guard.incident('heat', stopped=True)
    station.backend.call.return_value = (dict(state='stopping', action_id='hold'), [])
    guard.verify_stop(dict(armed=True, active_action={'action_id': 'unexpected'}, motion_run='new'))
    assert guard.campaign.pause['stopped_at'] is None
    station.backend.call.assert_called_once_with('evo_hold', {})
    guard.verify_stop(dict(armed=True, active_action=None,
                           last_action=dict(action_id='hold', physical_stop_verified=True)))
    assert guard.campaign.pause['stopped_at'] == guard.campaign.clock()


def reset_frame(state="flat_reachable"):
    points = {"table": [0.30, 0, 0.70], "left_tip": [0.38, 0.12, 0.75],
              "right_tip": [0.38, -0.12, 0.75]}
    outline = [[0, 100], [120, 100], [120, 0], [0, 0]]
    for side, y in (("left", 0.12), ("right", -0.12)):
        x = 0.34 if state == "flat_out_of_bounds" else 0.40
        points["near_" + side] = [0.60 if state == "folded" else x, y, 0.70]
        points["far_" + side] = [x + 0.20, y, 0.70]
    if state == "absent":
        points = {k: v for k, v in points.items() if k == "table" or "tip" in k}
        outline = None
    elif state == "folded":
        outline = [[0, 50], [120, 50], [120, 0], [0, 0]]
    elif state == "crumpled":
        points["near_right"][2] += 0.024
        outline = None
    return dict(points=points, outline=outline, positions={s + "_finger_joint1": -0.45
                                                          for s in ("left", "right")})


@pytest.mark.parametrize("guarded", [False, True])
@pytest.mark.parametrize("state", ["flat_reachable", "flat_out_of_bounds", "folded", "crumpled", "absent"])
def test_reset_acts_on_measured_state_and_closes_its_own_receipt(ledger, monkeypatch, guarded, state):
    from tasks.fold_towel.helpers import towel_reset as reset
    campaign, _, _ = ledger
    if not guarded:
        campaign.start("practice")
    tools = []
    def value(name, **kw):
        tools.append(name)
        if name == "status":
            return dict(towel_campaign=campaign.status())
        if name == "towel_reset_start":
            return campaign.reset_start(**kw)
        if name == "towel_reset_finish":
            return campaign.reset_finish(**kw)
        pytest.fail(name)
    initial = measured = state
    views = []
    def observe():
        views.append(measured)
        return dict(reset_frame(measured), id=str(len(views)), capture_us=len(views))
    actions = []
    def move(name, *args, **kw):
        nonlocal measured
        actions.append(name)
        if name == "nudge_towel_in_bounds":
            assert args[3] == pytest.approx([0.055, 0])
        measured = "flat_reachable"
    for name in ("unfold_folded", "nudge_towel_in_bounds", "flatten_crumpled"):
        monkeypatch.setattr(reset, name, lambda *args, tool=name, **kw: move(tool, *args, **kw))
    result = reset.autonomous_reset(SimpleNamespace(value=value), observe, None, jaws={},
                                    guarded=guarded, reach_bounds={"x": (0.35, 0.75), "y": (-0.3, 0.3)})
    assert result["observations"][0]["state"] == initial
    assert result["outcome"] == ("operator_needed" if initial == "absent" else "ready")
    assert len(views) >= 2
    expected = {"folded": ["unfold_folded"], "flat_out_of_bounds": ["nudge_towel_in_bounds"],
                "crumpled": ["flatten_crumpled"]}
    assert actions == expected.get(initial, [])
    assert tools.count("towel_reset_start") == tools.count("towel_reset_finish") == int(guarded)
    assert campaign.reset is None
    if guarded:
        assert campaign.data["resets"][-1]["outcome"] == result["outcome"]
        assert not campaign.data["trials"]
    else:
        assert campaign.trial["id"] == 1


def test_reset_footprint_reference_and_visibility():
    from tasks.fold_towel.helpers.towel_reset import assess_towel
    outline = [[0, 50], [100, 50], [100, 0], [0, 0]]
    obs = dict(points={}, outline=outline)
    assert assess_towel(dict(obs, reference_outline=[[0, 100], [100, 100], [100, 0], [0, 0]]))["state"] == "folded"
    assert assess_towel(obs, expected_aspect=1)["state"] == "folded"
    assert assess_towel(dict(obs, visual_verdict="folded"))["state"] == "folded"
    assert assess_towel(dict(obs, outline=None, cloth_visible=True))["state"] == "crumpled"
    report = assess_towel(dict(reset_frame(), bare_front_margin_m=0.010))
    assert report["state"] == "flat_out_of_bounds"
    assert report["out_of_bounds_vector_xy"] == pytest.approx([0.035, 0])


@pytest.mark.parametrize("failure", ["repeated_frame", "no_effect", "expired"])
def test_guarded_reset_budgets_and_distinct_exposures(ledger, monkeypatch, failure):
    from tasks.fold_towel.helpers import towel_reset as reset
    campaign, now, _ = ledger
    def value(name, **kw):
        if name == "status":
            return dict(towel_campaign=campaign.status())
        if name == "towel_reset_start":
            campaign.reset_start(**kw)
            if failure == "expired":
                now[0] += RESET_SECONDS
            return
        return campaign.reset_finish(**kw)
    views = []
    def observe():
        views.append(True)
        stamp = 1 if failure == "repeated_frame" else len(views)
        return dict(reset_frame("crumpled" if failure == "no_effect" else "flat_reachable"),
                    id=str(stamp), capture_us=stamp)
    no_effect = Mock()
    monkeypatch.setattr(reset, "flatten_crumpled", no_effect)
    result = reset.autonomous_reset(SimpleNamespace(value=value), observe, None, jaws={}, max_attempts=2)
    assert result["outcome"] == "operator_needed"
    assert no_effect.call_count == (2 if failure == "no_effect" else 0)
    assert not campaign.reset and len(views) <= 4


def test_reset_waits_for_host_cooldown_before_opening(ledger, monkeypatch):
    from tasks.fold_towel.helpers import towel_reset as reset
    c, _, _ = ledger
    c.incident("hot", stopped=True)
    def rearm(_):
        c.refresh(dict(armed=True, recording=True, feedback_fresh=True), dict.fromkeys(JOINTS, 24))
    monkeypatch.setattr(reset.time, "sleep", rearm)
    count = iter(range(2))
    def observe():
        i = next(count)
        return dict(reset_frame(), capture_us=i, id=str(i))
    def value(name, **kw):
        if name == "status":
            return dict(towel_campaign=c.status())
        return (c.reset_start if name == "towel_reset_start" else c.reset_finish)(**kw)
    assert reset.autonomous_reset(SimpleNamespace(value=value), observe, None, jaws={})["outcome"] == "ready"
    assert c.data["resets"][0]["start"] >= c.data["pauses"][0]["end"]


def test_preview_scales_from_measured_pose_and_returns_verified_timeout():
    from tasks.fold_towel.helpers.towel_reset import preview_and_execute
    previews, dispatched = [], []
    def value(name, **kw):
        if name == "evo_status":
            return dict(state=dict(positions={"left_joint1": 0.8}))
        if name == "evo_preview":
            target = kw["action"]["targets"]["left_joint1"]
            previews.append(target)
            return dict(valid=target < 0.86)
        if name == "evo_move_joints":
            dispatched.append(kw)
            return dict(action_id="one")
        assert name == "evo_action_status"
        return dict(action_id="one", state="failed", reason="target tracking timeout", physical_stop_verified=True)
    ok, result, reason = preview_and_execute(SimpleNamespace(value=value), "evo_move_joints",
                                              dict(deltas_rad=dict(left_joint1=0.2)))
    assert previews == pytest.approx([1, 0.9, 0.85])
    assert len(dispatched) == 1 and not ok and result["physical_stop_verified"] and reason == "target tracking timeout"


@pytest.mark.parametrize(("kind", "requested", "reset_outcome", "expected"), [
    ("evaluation", "auto", None, "operator"), ("practice", "operator", None, "operator"),
    ("practice", None, "ready", "auto"), ("rehearsal", None, "ready", "auto"),
    ("rehearsal", "auto", "operator_needed", None)])
def test_campaign_stages_before_charging_trial(tmp_path, monkeypatch, kind, requested, reset_outcome, expected):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import evo_pixel_fold as runner
    bundle = tmp_path / "policy.json"
    bundle.write_text("{}")
    args = SimpleNamespace(bundle=bundle, output=tmp_path/"out", workspace=tmp_path, trial_kind=kind,
                           reset_mode=requested, revision=None, execute=True, approach_only=False, sensors=True)
    from contextlib import nullcontext
    calls = []
    def value(name, **kw):
        calls.append((name, kw))
        if name == "status":
            return dict(towel_campaign=dict(trial=None, remaining_active_s=0))
        return dict(id=42)
    monkeypatch.setattr(runner, "Context", lambda: nullcontext(SimpleNamespace(value=value)))
    monkeypatch.setattr(runner, "load", lambda *_: (dict(station=dict(metric=True)), None))
    def reset(*args, guarded, observe_only):
        assert observe_only and not guarded and not any(name == "towel_start" for name, _ in calls)
        calls.append(("reset", {}))
        return dict(outcome=reset_outcome, measured_placement={"centroid_xy": [0.5, 0]})
    monkeypatch.setattr(runner, "reset_placement", reset)
    monkeypatch.setattr(runner, "live", lambda args, ctx, ident: dict(outcome="attempt_ended"))
    result = runner.campaign_run(args)
    starts = [kw for name, kw in calls if name == "towel_start"]
    assert sum(name == "reset" for name, _ in calls) == int(reset_outcome is not None)
    if expected is None:
        assert not starts and result["outcome"] == "operator_needed"
    else:
        assert starts[0]["reset_mode"] == expected
        assert ("measured_placement" in starts[0]) == (expected == "auto")


@pytest.mark.parametrize("mode", ["unfold", "flatten", "nudge"])
def test_reset_primitives_preview_contact_support_release_and_withdraw(mode):
    from tasks.fold_towel.helpers import towel_reset as reset
    import numpy as np
    obs = reset_frame({"unfold": "folded", "flatten": "crumpled", "nudge": "flat_out_of_bounds"}[mode])
    obs["flat_depth_m"] = 0.20
    jaws = {s: dict(open=-0.45, close=-0.025) for s in ("left", "right")}
    pts = obs["points"]
    table_z = pts["table"][2]
    tools, stops = [], []
    def fk(q):
        return {s + "_palm": dict(position=pts[s + "_tip"], quaternion_xyzw=[0, 0, 0, 1]) for s in jaws}
    previewed = None
    held = {}
    def value(name, **kw):
        nonlocal previewed
        if name == "evo_preview":
            previewed = kw["action"]
            return {"valid": True}
        if name == "evo_action_status":
            return dict(state="succeeded", action_id=kw["action_id"], physical_stop_verified=True)
        assert previewed == {"kind": name[4:], **kw}
        previewed = None
        tools.append(name)
        if name == "evo_follow_path":
            waypoint, = kw["waypoints"]
            arm = next(k for k in jaws if k in waypoint)
            old = pts[arm + "_tip"]
            point = waypoint[arm]["position"]
            pts[arm + "_tip"] = point
            if arm in held:
                mark = held[arm]
                pts[mark] = (np.array(pts[mark]) + np.subtract(point, old)).tolist()
            stops.append(point)
        else:
            assert name == "evo_set_grip"
            arm = kw["side"]
            if kw["retain"]:
                candidates = [k for k in reset.CORNERS if mode != "unfold" or k.startswith("near_")]
                held[arm] = min(candidates, key=lambda k: np.linalg.norm(np.subtract(pts[k], pts[arm + "_tip"])))
            else:
                assert abs(pts[held.pop(arm)][2] - table_z) <= 0.009
        return dict(action_id=str(len(tools)))
    ctx = SimpleNamespace(value=value)
    if mode == "unfold":
        reset.unfold_folded(ctx, obs, fk, jaws=jaws, observe_fn=lambda: obs)
        assert stops[-1][0] == pytest.approx(0.40)
    elif mode == "flatten":
        reset.flatten_crumpled(ctx, obs, fk, jaws=jaws, observe_fn=lambda: obs)
    else:
        reset.nudge_towel_in_bounds(ctx, obs, fk, [0.5, 0], jaws=jaws)
        sweep = np.subtract(stops[-2], stops[-3])
        assert sweep[0] == pytest.approx(0.06)
        assert stops[-2][2] - table_z < 0.003
    assert tools.count("evo_set_grip") == (0 if mode == "nudge" else 2)
    assert stops[-1][2] - table_z >= 0.045 and not held


def test_cooldown_with_no_rearm_yields_without_moving_or_closing_receipt(monkeypatch):
    from tasks.fold_towel.helpers import towel_reset as reset
    monkeypatch.setattr(reset, "COOLDOWN_WAIT_S", 0)
    ctx = Mock()
    ctx.value.return_value = dict(towel_campaign=dict(cooldown={"reason": "hot"}, reset={"start": 1}))
    result = reset.autonomous_reset(ctx, None, None, jaws={})
    assert result["outcome"] == "cooldown"
    ctx.value.assert_called_once_with("status")


def test_ensure_robot_ready_backs_resting_elbow_into_nominal_interior():
    from tasks.fold_towel.helpers import towel_reset as reset
    positions = {
        "left_joint1": 0.036, "left_joint2": -0.039, "left_joint3": -0.167,
        "left_joint4": -0.099, "left_joint5": -0.178, "left_joint6": -0.014, "left_joint7": 0.172,
        "right_joint1": 0.017, "right_joint2": -0.038, "right_joint3": -0.092,
        "right_joint4": -0.014, "right_joint5": 0.018, "right_joint6": 0.065, "right_joint7": -0.291,
    }
    moved = []

    def value(name, **kw):
        if name == "evo_capabilities":
            return {"model": {"limits": {"left_joint4": {"lower": -0.114, "upper": 1.8326}}}}
        if name == "evo_status":
            return {"state": {"positions": dict(positions)}}
        if name == "evo_preview":
            return {"valid": True}
        if name == "evo_move_joints":
            moved.append(kw["targets"])
            positions.update(kw["targets"])
            return {"action_id": "adj-1"}
        if name == "evo_action_status":
            return {"action_id": "adj-1", "state": "succeeded", "physical_stop_verified": True}
        raise AssertionError(name)

    ctx = SimpleNamespace(value=value)
    out = reset.ensure_robot_ready(ctx, obs={"positions": dict(positions)})
    assert out["adjusted"] is True
    assert list(out["moved_joints"]) == ["left_joint4"]
    assert out["moved_joints"]["left_joint4"] == pytest.approx(-0.087266 + 0.12, abs=1e-5)
    assert len(moved) == 1
    # Second call with adjusted positions must be a zero-RPC no-op.
    out2 = reset.ensure_robot_ready(ctx, obs={"positions": dict(positions)})
    assert out2["adjusted"] is False and out2["moved_joints"] == {}


def test_autonomous_reset_runs_robot_adjustment_on_first_observation(ledger):
    from tasks.fold_towel.helpers import towel_reset as reset
    campaign, _, _ = ledger
    q = {"left_joint4": -0.099, "right_joint4": -0.014}
    moved = []

    def value(name, **kw):
        if name == "status":
            return dict(towel_campaign=campaign.status())
        if name == "towel_reset_start":
            return campaign.reset_start(**kw)
        if name == "towel_reset_finish":
            return campaign.reset_finish(**kw)
        if name == "evo_capabilities":
            return {"model": {"limits": {"left_joint4": {"lower": -0.114, "upper": 1.8326}}}}
        if name == "evo_status":
            return {"state": {"positions": dict(q)}, "feedback_fresh": True, "recording": True}
        if name == "evo_preview":
            return {"valid": True}
        if name == "evo_move_joints":
            moved.append(kw["targets"])
            q.update(kw["targets"])
            return {"action_id": "adj-reset"}
        if name == "evo_action_status":
            return {"action_id": "adj-reset", "state": "succeeded", "physical_stop_verified": True}
        raise AssertionError(name)

    views = []

    def observe():
        views.append(dict(q))
        frame = dict(reset_frame("flat_reachable"), id=str(len(views)), capture_us=time.time_ns() // 1000,
                     wrists={s: {"capture_ns": time.monotonic_ns()} for s in reset.SIDES})
        frame["body_positions"] = dict(q)
        return frame

    res = reset.autonomous_reset(SimpleNamespace(value=value), observe, None, jaws={})
    assert res["outcome"] == "ready"
    assert len(moved) == 1 and "left_joint4" in moved[0]
    assert res["robot_adjustments"][0]["left_joint4"] == pytest.approx(moved[0]["left_joint4"])
    # 1 initial resting frame + 2 post-adjustment confirmation frames.
    assert len(views) == 3 and views[0]["left_joint4"] < -0.087 and views[1]["left_joint4"] > 0.0


def test_towel_guard_allows_sim_carriage_and_drivetrain_and_blocks_their_motion(tmp_path):
    from tasks.fold_towel.guard import TowelGuard, physical_profile
    profile = tmp_path / "robot-active.yaml"
    profile.write_text(
        "left_arm: {mode: real}\nright_arm: {mode: real}\n"
        "left_gripper: {mode: real}\nright_gripper: {mode: real}\n"
        "carriage: {mode: sim}\ndrivetrain: {mode: sim}\nneck: {mode: sim}\n"
        "evo_agent_backend: {mode: exclusive}\n"
    )
    settings = physical_profile(profile)
    assert settings["carriage"]["mode"] == "sim" and settings["drivetrain"]["mode"] == "sim"

    # Arms must still remain real.
    bad = tmp_path / "bad.yaml"
    bad.write_text(profile.read_text().replace("left_arm: {mode: real}", "left_arm: {mode: sim}"))
    with pytest.raises(ValueError, match="left_arm"):
        physical_profile(bad)

    guard = object.__new__(TowelGuard)
    guard.profile = str(profile)
    guard._refresh_profile()
    assert guard.neck_simulated and guard.carriage_simulated and guard.drivetrain_simulated

    for tool, args in [
        ("evo_move_carriage", {"position_m": 0.25}),
        ("evo_move_body", {"waypoints": [{"targets": {"carriage_joint": 0.25}, "duration_s": 1}]}),
        ("evo_move_joints", {"targets": {"carriage_joint": 0.25}}),
        ("evo_follow_path", {"waypoints": [{"carriage_position_m": 0.25, "duration_s": 2.0}]}),
        ("evo_drive", {"velocity": [0.01, 0.0, 0.0], "duration_s": 1.0}),
        ("rax_move_base", {"dx": 0.1}),
    ]:
        with pytest.raises(ValueError, match="simulated/inactive"):
            guard.check_neck(tool, args)

    # Pure arm motion remains permitted.
    guard.check_neck("evo_move_joints", {"targets": {"left_joint4": 0.05}})
    guard.check_neck("evo_follow_path", {"waypoints": [{"left": {"position": [0.5, 0.2, 0.9]}, "duration_s": 2.0}]})


def test_campaign_status_exposes_live_thermal_snapshot(ledger):
    campaign, now, _ = ledger
    temps = Path(campaign.settings["temperature_file"])
    sample = {j: {"mos_c": 24.0, "rotor_c": 24.0, "stamp_s": now[0], "valid": True, "drive_status": 1} for j in JOINTS}
    sample["left_joint1"]["rotor_c"] = 58.0
    temps.write_text(json.dumps(sample))

    thermal = campaign.status()["thermal"]
    assert thermal["hottest_joint"] == "left_joint1"
    assert thermal["max_c"] == 58.0
    assert thermal["trip_c"] == 60.0
    assert thermal["resume_c"] == 55.0
    assert thermal["headroom_c"] == 2.0
    assert thermal["readings_c"]["left_joint1"] == 58.0

    campaign.settings["limits_c"]["left_joint1"] = [80., 65.]
    sample["right_joint3"]["rotor_c"] = 44.
    temps.write_text(json.dumps(sample))
    thermal = campaign.status()["thermal"]
    assert (thermal["hottest_joint"], thermal["max_c"]) == ("left_joint1", 58.)
    assert (thermal["headroom_joint"], thermal["headroom_c"]) == ("right_joint3", 16.)

    # Missing or stale temperature file degrades cleanly to None in status().
    temps.unlink()
    assert campaign.status()["thermal"] is None


def measured_windows():
    return {phase: dict(samples=2, first=phase+'-a', last=phase+'-b', site_peak_m=dict(left=.001, right=.002))
            for phase in ('release', 'withdraw')}


@pytest.mark.parametrize("kind", ["practice", "rehearsal", "evaluation"])
def test_cycle_records_physical_receipts_without_sol(ledger, tmp_path, monkeypatch, kind):
    from contextlib import nullcontext
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import evo_pixel_fold as runner
    from tasks.fold_towel import sol
    spy = Mock(side_effect=AssertionError('Sol unavailable'))
    monkeypatch.setattr(sol, 'inspect', spy)
    campaign, now, _ = ledger
    def value(name, **kwargs):
        if name == 'status':
            return dict(towel_campaign=campaign.status())
        if name == 'evo_history':
            return dict(recording='recording')
        return {'towel_start': campaign.start, 'towel_finish': campaign.finish,
                'towel_cycle_start': campaign.cycle_start, 'towel_cycle_finish': campaign.cycle_finish}[name](**kwargs)
    def reset(trial, args, data, **options):
        n = options['placement_index']
        if options.get('observe_only'):
            return dict(outcome='ready', measured_placement=dict(state='flat_reachable', centroid_xy=[.5, 0.]))
        campaign.reset_start(reason=options['reason'], revision=runner.digest(args.bundle))
        placement = dict(state='flat_reachable', centroid_xy=[.5, .02*n])
        failed = n == 2
        proof = dict(reset_verdict='failed' if failed else 'confirmed', measured_placement=placement,
                     hands_clear=True, observations=[dict(id=k, state='flat_reachable') for k in ('a','b')])
        outcome = 'operator_needed' if failed else 'ready'
        campaign.reset_finish(outcome, proof)
        return dict(outcome=outcome, **proof)
    def live(args, ctx, ident):
        now[0] += 60
        if ident == 1:
            return dict(outcome='retention_lost', fold_verdict='failed')
        return dict(success(), release_verdict='clear', release_windows=measured_windows())
    monkeypatch.setattr(runner, 'Context', lambda: nullcontext(SimpleNamespace(value=value)))
    monkeypatch.setattr(runner, 'reset_placement', reset)
    monkeypatch.setattr(runner, 'live', live)
    monkeypatch.setattr(runner, 'load', lambda _: (dict(station=dict(metric=dict(reach_bounds=[[0,1],[0,1]]))), None))
    bundle = tmp_path/'bundle'
    bundle.write_text('{}')
    args = SimpleNamespace(execute=True, bundle=bundle, workspace=tmp_path, output=tmp_path/'episodes',
                           trial_kind=kind, revision=None, reset_mode=None, cycles=3, sensors=True, approach_only=False)
    if kind == 'evaluation':
        args.cycles = 1
        campaign.data['frozen'] = runner.digest(bundle)
    block = runner.practice_block(args)
    if kind == 'evaluation':
        assert [(r['fold'], r['reset']) for r in block['attempts']] == [('failed','confirmed')]
        spy.assert_not_called()
        return
    assert [(r['fold'], r['reset']) for r in block['attempts']] == [('failed','confirmed'), ('confirmed','failed')]
    assert len(campaign.data['trials']) == 2 and len(campaign.data['resets']) == 2
    assert campaign.cycle_metrics()['confirmed_autonomous_cycles_per_hour'] == 0
    assert campaign.data['cycles'][1]['measured_start']['centroid_xy'] == [.5, .02]
    assert len(list(args.output.glob('*/cycle.json'))) == 2
    spy.assert_not_called()


def test_flatten_rejects_stroke_outside_table_before_any_motion():
    from tasks.fold_towel.helpers import towel_reset
    obs = reset_frame("crumpled")
    obs["table_bounds"] = [[0., .08], [-.2, .2]]
    obs["flat_depth_m"] = .2
    jaws = {s: dict(open=-.45, close=-.025) for s in towel_reset.SIDES}
    def fk(q):
        return {s+"_palm": dict(position=obs["points"][s+"_tip"], quaternion_xyzw=[0, 0, 0, 1])
                for s in towel_reset.SIDES}
    with pytest.raises(ValueError, match="no reachable spreading area"):
        towel_reset.flatten_crumpled(SimpleNamespace(value=lambda *a, **kw: pytest.fail("unexpected motion")),
                                     obs, fk, jaws=jaws)


def test_review_slots_reconcile_once_and_do_not_change_outcomes(ledger, monkeypatch, tmp_path):
    from tasks.fold_towel import review as towel_review
    from tasks.fold_towel.views import view_folder
    from rax.json_io import write_private_json
    campaign, now, _ = ledger
    enqueued = []
    monkeypatch.setattr(towel_review, 'launch', enqueued.append)
    for n in range(10):
        cycle = campaign.cycle_start(f'cycle-{n}', 'practice')
        now[0] += 60
        if n == 3:
            # A killed executor cannot publish a finish receipt.
            continue
        trial = campaign.start('practice', reset_mode='auto')
        if n == 2:
            reason = dict(phase='lift', effect='retention_lost', before='before', after='after')
            campaign.finish(trial['id'], 'failure', {'contradiction':reason})
        else:
            campaign.finish(trial['id'], 'success', dict(success(), release_verdict='clear',
                release_windows=measured_windows()))
        campaign.reset_start(reason=f"after_trial_{trial['id']}")
        campaign.reset_finish('ready', dict(reset_verdict='confirmed', hands_clear=True,
            measured_placement=dict(state='flat_reachable'), observations=[
                dict(id=x, state='flat_reachable') for x in ('first', 'second')]))
        completed = campaign.cycle_finish(cycle['id'])
        campaign.cycle_finish(cycle['id'])
    assert completed['metrics']['attempted'] == 10
    assert completed['metrics']['confirmed_autonomous_cycles_per_hour'] == pytest.approx(48.)
    assert campaign.data['cycles'][3]['interrupted'] and campaign.data['cycles'][3]['fold'] == 'unknown'
    directory, = enqueued
    chosen = campaign.data['cycles'][2]
    assert directory == campaign.review_directory(chosen) and campaign.status()['queries_used'] == 1
    for ident in ('before', 'after'):
        folder = view_folder(directory, ident)
        folder.mkdir(parents=True)
        write_private_json(folder/'capture.json', dict(observation_id=ident, cameras={
            'right_arm':dict(width=40, height=40, capture_us=100)}))
        (folder/'right_arm.jpg').write_bytes(b'\xff\xd8fake\xff\xd9')
    binary = tmp_path/'codex'
    binary.write_text('''#!/usr/bin/env python3
import json, sys
from pathlib import Path
args = sys.argv[1:]
assert [args[i+1] for i,v in enumerate(args) if v=="-m"] == ["gpt-6.2-sol"]
assert [v for v in args if v.startswith("model_reasoning_effort=")] == ['model_reasoning_effort="low"']
assert [v for v in args if v.startswith("service_tier=")] == ['service_tier="ultrafast"']
assert 'model_provider="towel_review"' in args
provider, = [v for v in args if v.startswith("model_providers.towel_review=")]
assert "request_max_retries=0" in provider and "stream_max_retries=0" in provider
catalog_path, = [json.loads(v.split("=", 1)[1]) for v in args if v.startswith("model_catalog_json=")]
model, = json.loads(Path(catalog_path).read_text())["models"]
assert model["slug"] == "gpt-6.2-sol" and model["service_tiers"][0]["id"] == "ultrafast"
assert model["input_modalities"] == ["text", "image"]
assert args.count("--image") == 2
q = json.loads(sys.stdin.read().splitlines()[-1])
check, = q["checks"]
answer = dict(observation_id=q["observation_id"], state="unknown", candidates=[],
              checks=[dict(name=check, verdict="unknown", evidence="occluded")])
Path(args[args.index("-o")+1]).write_text(json.dumps(answer))
print(json.dumps(dict(type="turn.completed", usage=dict(input_tokens=12, output_tokens=3))))
''')
    binary.chmod(0o755)
    import os
    monkeypatch.setenv('PATH', str(tmp_path)+':'+os.environ['PATH'])
    result = towel_review.work(directory)
    assert result['outcome'] == 'unknown', result
    assert result['duration_s'] < 20 and result['provider_service_tier'] is None
    assert campaign.status()['weighted_tokens'] == 27
    assert chosen['fold'] == 'failed' and chosen['reset'] == 'confirmed'
    assert campaign.status()['queries_used'] == 1 and campaign.status()['weighted_tokens'] == 27

def test_interrupted_cycle_keeps_its_receipts_and_retry_allowance(ledger):
    campaign, _, _ = ledger
    cycle = campaign.cycle_start('interrupted', 'practice')
    assert campaign.cycle_start('interrupted', 'practice')['id'] == cycle['id']
    trial = campaign.start('practice')
    pending = campaign.cycle_finish(cycle['id'])
    assert pending['interrupted'] and pending['fold'] == pending['reset'] == 'unknown'
    assert 'end' not in pending
    with pytest.raises(ValueError, match='physical receipt'):
        campaign.cycle_start('new-attempt', 'practice')
    campaign.finish(trial['id'], 'indeterminate', dict(reason='controller restarted'))
    campaign.reset_start(f"after_trial_{trial['id']}")
    campaign.reset_finish('aborted', dict(reason='reset interrupted'))
    with pytest.raises(ValueError, match='admit this reset'):
        campaign.reset_start(f"after_trial_{trial['id']}")
    receipt = campaign.cycle_finish(cycle['id'])
    assert 'end' in receipt and receipt['metrics']['attempted'] == 1
    assert receipt['fold'] == receipt['reset'] == 'unknown'


@pytest.mark.parametrize('lose_tip', [False, True])
def test_reset_replays_measured_travel_without_reissuing_a_motion(tmp_path, monkeypatch, lose_tip):
    from copy import deepcopy
    import numpy as np
    from tasks.fold_towel.helpers import towel_reset as reset
    from sdk.trial import ReplayContext, TrialContext
    from tasks.fold_towel.helpers.towel_phases import PhaseBudget

    frame = reset_frame('flat_out_of_bounds')
    points = frame['points']
    jaws = {s: dict(open=-.45, close=-.025) for s in reset.SIDES}
    moves = []
    captures = []
    monkeypatch.setattr(reset, 'PhaseBudget', lambda: PhaseBudget(clock=lambda: 100.))

    def value(name, **kw):
        if name == 'status':
            return dict(towel_campaign=dict(cooldown=None, reset_remaining_s=600))
        if name in ('evo_history', 'towel_reset_start', 'towel_reset_finish'):
            return {}
        if name == 'test_metric_capture':
            obs = deepcopy(frame)
            if lose_tip and moves:
                del obs['points']['left_tip']
            captures.append(len(captures)+1)
            return dict(obs, id=str(captures[-1]), capture_us=time.time_ns() // 1000,
                        wrists={s: {"capture_ns": time.monotonic_ns()} for s in reset.SIDES},
                        body_positions=dict(frame["positions"]))
        if name == "evo_status":
            return dict(state=dict(positions=dict(frame["positions"])), feedback_fresh=True, recording=True)
        if name == 'evo_fk':
            return dict(poses={s+'_palm': dict(position=points[s+'_tip'], quaternion_xyzw=[0, 0, 0, 1])
                               for s in reset.SIDES})
        if name == 'evo_preview':
            return {'valid': True}
        if name == 'evo_action_status':
            return dict(state='succeeded', action_id=kw['action_id'], physical_stop_verified=True)
        assert name == 'evo_follow_path'
        waypoint, = kw['waypoints']
        side = next(s for s in reset.SIDES if s in waypoint)
        dest = waypoint[side]['position']
        start = points[side+'_tip']
        if max(start[2], dest[2]) < .706:
            for corner in reset.CORNERS:
                points[corner][:2] = (np.array(points[corner][:2]) + np.subtract(dest[:2], start[:2])).tolist()
        points[side+'_tip'] = dest
        moves.append(dest)
        return dict(action_id=str(len(moves)))

    def run(ctx):
        return reset.autonomous_reset(ctx, lambda: ctx.value('test_metric_capture'),
            lambda q: ctx.value('evo_fk', joints=q)['poses'], jaws=jaws,
            reach_bounds=[[.32, .8], [-.23, .23]], reason='start_state_recovery')

    directory = tmp_path/'reset'
    recorder = TrialContext(SimpleNamespace(value=value), directory)
    try:
        actual = run(recorder)
    finally:
        recorder.close()
    if lose_tip:
        assert actual['reset_verdict'] == 'unknown' and len(moves) == 1 and len(captures) == 3
        assert actual['phase_budget']['reset']['ambiguity'] == 1
        assert actual['phase_budget']['reset']['retry'] == 0
    else:
        assert actual['reset_verdict'] == 'confirmed' and len(moves) > 1
        assert len({v['id'] for v in actual['observations'][-2:]}) == 2
    replay = ReplayContext(directory)
    # A replay on another day must use the clocks recorded around the preview.
    monkeypatch.setattr(reset, "time", SimpleNamespace(monotonic=time.monotonic, sleep=time.sleep))
    assert run(replay) == actual
    assert replay.index == len(replay.calls)


def test_station_wrist_map_and_cached_fk(monkeypatch):
    from tasks.fold_towel.helpers.towel_reset import apply_wrist_model_map
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from evo_pixel_fold import cached_fk
    q = dict(left_joint5=.1, left_joint6=-.2, left_joint7=.3, right_joint5=.4)
    model = {f"left_joint{i}":dict(scale=-1.) for i in (5,6,7)}
    model["left_joint7"]["offset"] = .205116
    mapped = apply_wrist_model_map(q, model)
    assert mapped == pytest.approx(dict(left_joint5=-.1, left_joint6=.2, left_joint7=-.094884, right_joint5=.4))
    assert q["left_joint7"] == .3 and apply_wrist_model_map(q, None) == q
    ctx = Mock()
    ctx.value.return_value = {"poses":{}}
    fk = cached_fk(ctx, dict(wrist_model_map=model))
    fk(q)
    fk(q)
    ctx.value.assert_called_once_with("evo_fk", joints=mapped, links=["left_palm","right_palm"])


class ThermalArmFixture:
    """Each palm translates with three measured joints. The right arm starts extended."""
    def __init__(self):
        from sdk.evo_kinematics import arm_joints
        self.q = {n: 0. for s in ("left","right") for n in arm_joints(s)}
        self.rest = {s: {n:0. for n in arm_joints(s)} for s in ("left","right")}
        self.q.update(left_joint1=.20, right_joint1=.35)
        self.moves = []
        self.readings = iter([57., 49., 46.])
        self.refuse = False

    def fk(self, q):
        return {s+"_palm":dict(position=[q[s+"_joint1"],q[s+"_joint5"],q[s+"_joint3"]],
                               quaternion_xyzw=[0,0,0,1]) for s in self.rest}

    def value(self, tool, **args):
        if tool == "status":
            t = next(self.readings)
            return {"towel_campaign":{"thermal":dict(max_c=t, headroom_c=60.-t)}}
        if tool == "evo_fk":
            return {"poses":self.fk(args["joints"])}
        if tool == "evo_status":
            return {"state":{"positions":self.q.copy()}}
        if tool == "evo_preview":
            from rax.robots.evo_v3.backend import BY_NAME, validate_value
            validate_value(args, BY_NAME[tool]["inputSchema"])
            self.preview = args["action"]
            return {"valid":not self.refuse}
        if tool == "evo_move_joints":
            assert self.preview == dict(kind="move_joints", **args)
            targets = args["targets"]
            side, = {n.split("_")[0] for n in targets}
            self.q.update(targets)
            self.moves.append((side, self.fk(self.q)[side+"_palm"]["position"]))
            return {"action_id":str(len(self.moves))}
        assert tool == "evo_action_status"
        return dict(state="succeeded", physical_stop_verified=True, **args)


def test_thermal_retracts_extended_arm_vertically_parks_then_moves_other_arm():
    from tasks.fold_towel.helpers.towel_reset import ensure_thermal_headroom
    robot = ThermalArmFixture()
    sleeps = []
    result = ensure_thermal_headroom(robot, rest_targets=robot.rest, sleep_fn=sleeps.append)
    assert result == dict(cooled=True, max_c=46.)
    assert sleeps == [2.]
    split = next(i for i, (s, _) in enumerate(robot.moves) if s == "left")
    for moves, side, x in ((robot.moves[:split],"right",.35),(robot.moves[split:],"left",.2)):
        assert all(s == side for s, _ in moves)
        points = [p for _, p in moves]
        assert points[-1] == [0,0,0]
        assert points[-2][2] >= .06
        previous_z = 0.
        for px, py, z in points[:-1]:
            assert px == pytest.approx(x) and py == pytest.approx(0.)
            assert 0 < z-previous_z <= .013
            previous_z = z


@pytest.mark.parametrize("thermal", [None, dict(max_c=45., headroom_c=15.)])
def test_thermal_no_op_without_hot_reading(thermal):
    from tasks.fold_towel.helpers.towel_reset import ensure_thermal_headroom
    ctx = Mock()
    ctx.value.return_value = {"towel_campaign":{"thermal":thermal}}
    assert not ensure_thermal_headroom(ctx)["cooled"]
    ctx.value.assert_called_once_with("status")


def test_thermal_timeout_and_refusal_do_not_resume():
    from tasks.fold_towel.helpers.towel_reset import ensure_thermal_headroom
    robot = ThermalArmFixture()
    with pytest.raises(TimeoutError, match="confirmed cooling"):
        ensure_thermal_headroom(robot, rest_targets=robot.rest, max_wait_s=0)
    robot = ThermalArmFixture()
    robot.refuse = True
    with pytest.raises(RuntimeError):
        ensure_thermal_headroom(robot, rest_targets=robot.rest)
    assert not robot.moves


def test_mapped_reset_withdraws_only_mapped_arm_in_joint_space():
    from tasks.fold_towel.helpers import towel_reset as reset
    robot = ThermalArmFixture()
    robot.q["left_joint3"] = .20
    # In this measured model the vertical axis is driven by the flipped fifth encoder.
    def fk(q):
        poses = robot.fk(q)
        p = poses["left_palm"]["position"]
        p[1], p[2] = p[2], p[1]
        return poses
    obs = dict(points={"table":[0,0,.1],"left_tip":[.2,.2,.105],"right_tip":[.35,0,.2]},
               positions={**robot.q, "left_finger_joint1":-.45,"right_finger_joint1":-.45})
    reset._manipulate(robot, obs, fk, {s:dict(open=-.45) for s in robot.rest}, "withdraw",
                      wrist_model_map={"left_joint5":{"scale":-1.,"offset":.105}})
    assert all(side == "left" for side, _ in robot.moves)
    assert robot.q["left_joint5"] == pytest.approx(-.045, abs=.0025)


def test_anchor_and_iron_keeps_sweep_inside_table_and_lifts_in_order():
    import numpy as np
    from tasks.fold_towel.helpers import towel_reset as reset
    obs = reset_frame("crumpled")
    bounds = [[.31,.68],[-.15,.15]]
    jaws = {s:dict(open=-.45,close=-.025) for s in reset.SIDES}
    moves, grips = [], []
    def fk(q):
        return {s+"_palm":dict(position=obs["points"][s+"_tip"],quaternion_xyzw=[0,0,0,1]) for s in reset.SIDES}
    def step(ctx, tool, args):
        if tool == "evo_set_grip":
            grips.append(args)
        else:
            wp, = args["waypoints"]
            side, = set(wp) - {"duration_s"}
            moves.append((side, np.array(wp[side]["position"])))
        return True, {}, ""
    reset.anchor_and_iron(None, obs, fk, jaws=jaws, table_bounds=bounds, step_fn=step)
    assert grips == [dict(side=s, position_rad=-.025, retain=False) for s in ("left","right")]
    anchor, pin = [m for m in moves if m[0] == "left"][-2]
    iron, end = moves[-3]
    assert anchor == "left" and iron == "right"
    np.testing.assert_allclose(pin, [.5,0,.702])
    assert end[1] == pytest.approx(-.15 + .055)
    assert .31+.055 <= end[0] <= .68-.055
    assert moves[-2][0] == iron and moves[-1][0] == anchor
    np.testing.assert_allclose(moves[-2][1]-end,[0,0,.06])
    np.testing.assert_allclose(moves[-1][1]-pin,[0,0,.06])


def test_thermal_partial_park_stops_before_the_other_arm():
    from tasks.fold_towel.helpers import towel_reset as reset
    robot = ThermalArmFixture()
    def move(ctx, tool, request):
        if request["targets"] == robot.rest["right"]:
            # Native completion alone cannot prove that the rest pose was reached.
            return True, {}, ""
        return reset.preview_and_execute(ctx, tool, request)
    with pytest.raises(RuntimeError, match="rest pose unconfirmed for right"):
        reset.ensure_thermal_headroom(robot, rest_targets=robot.rest, step_fn=move)
    assert robot.moves and all(s == "right" for s, _ in robot.moves)


def test_reset_reobserves_after_rest_before_selecting_ironing(monkeypatch):
    from tasks.fold_towel.helpers import towel_reset as reset
    from itertools import count
    hot = True
    state = "crumpled"
    views = count(1)
    events = []
    def value(tool, **kwargs):
        assert tool == "status"
        thermal = dict(max_c=59.,headroom_c=1.) if hot else None
        return dict(towel_campaign=dict(cooldown=None, remaining_active_s=200, thermal=thermal))
    def observe():
        n = next(views)
        events.append(("view",n))
        return dict(reset_frame(state), id=str(n), capture_us=n)
    def cool(ctx, **kwargs):
        nonlocal hot
        hot = False
        events.append(("cool",kwargs["obs"]["capture_us"]))
        return {"cooled":True,"max_c":46.}
    def iron(ctx, obs, fk, **kwargs):
        nonlocal state
        events.append(("iron",obs["capture_us"]))
        assert kwargs["wrist_model_map"] == {"left_joint5":{"scale":-1}}
        state = "flat_reachable"
    monkeypatch.setattr(reset,"ensure_thermal_headroom",cool)
    monkeypatch.setattr(reset,"anchor_and_iron",iron)
    result = reset.autonomous_reset(SimpleNamespace(value=value), observe, None, jaws={}, guarded=False,
                                    flatten_method="anchor_and_iron", wrist_model_map={"left_joint5":{"scale":-1}})
    assert result["outcome"] == "ready"
    assert events[:4] == [("view",1),("cool",1),("view",2),("iron",2)]


def test_ironing_checks_clearance_before_releasing_or_moving():
    from tasks.fold_towel.helpers import towel_reset as reset
    obs = reset_frame("crumpled")
    obs["positions"]["left_finger_joint1"] = -.025
    robot = ThermalArmFixture()
    jaws = {s:dict(open=-.45,close=-.025) for s in reset.SIDES}
    with pytest.raises(ValueError, match="55 mm"):
        reset.anchor_and_iron(robot, obs, lambda _: robot.fk(robot.q), jaws=jaws,
                              table_bounds=[[.3,.7],[-.2,.2]], edge_clearance_m=.04)
    assert not robot.moves

def test_thermal_rest_checks_both_tip_landmarks_before_first_move():
    from tasks.fold_towel.helpers.towel_reset import ensure_thermal_headroom
    robot = ThermalArmFixture()
    obs = dict(points={"right_tip":[.35,0,0], "table":[0,0,-.2]}, table_bounds=[[-1,1],[-1,1]])
    with pytest.raises((ValueError, KeyError), match="left_tip"):
        ensure_thermal_headroom(robot, rest_targets=robot.rest, obs=obs)
    assert robot.moves == []


def test_operator_request_during_reset_marks_cycle_assisted(station, monkeypatch):
    from rax.service import operator
    campaign = station.plugin.guard.campaign
    cycle = campaign.cycle_start("reset-help", "practice")
    trial = campaign.start("practice")
    campaign.finish(trial["id"], "indeterminate", dict(reason="cloth occluded"))
    campaign.reset_start(f"after_trial_{trial['id']}")
    monkeypatch.setattr(operator, "wait", lambda *a: {"done": True})
    response = station.call("request_operator", {"kind": "help", "message": "Move the towel onto the table."})
    assert not response.get("isError") and campaign.cycle["id"] == cycle["id"]
    assert campaign.cycle["assisted"] is True


def test_flattening_progress_preserves_reset_retry(monkeypatch):
    from tasks.fold_towel.helpers import towel_reset as reset
    views, strokes = [], []
    def observe():
        frame = reset_frame("crumpled" if len(strokes) < 3 else "flat_reachable")
        frame["points"]["near_right"][2] = .7 + max(0, .036 - .012 * len(strokes))
        views.append(len(views) + 1)
        return dict(frame, id=str(views[-1]), capture_us=views[-1])
    monkeypatch.setattr(reset, "flatten_crumpled", lambda *args, **kwargs: strokes.append(True))
    ctx = SimpleNamespace(value=lambda *a, **kw: dict(towel_campaign=dict(cooldown=None, remaining_active_s=120)))
    result = reset.autonomous_reset(ctx, observe, None, jaws={}, guarded=False)
    assert len(strokes) == 3 and result["reset_verdict"] == "confirmed"
    assert result["phase_budget"]["reset"]["retry"] == 0


@pytest.mark.parametrize("change", ["head_age", "left_wrist_age", "right_wrist_age", "joint_drift",
                                     "carriage_drift", "repeated_delay"])
def test_reset_discards_target_if_preview_outlives_observation(tmp_path, monkeypatch, change):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import evo_pixel_fold as runner

    wall, mono = 50_000_000_000, 10_000_000_000
    q = {"left_joint4": .1, "carriage_joint": .2}
    captures, previews, receipts = [], [], []

    def sample(*_):
        nonlocal wall, mono
        # The next exposure sees that the cloth has already moved into reach.
        state = "flat_out_of_bounds" if not captures or change == "repeated_delay" else "flat_reachable"
        obs = reset_frame(state)
        wall += 10_000_000
        mono += 10_000_000
        wrists = {s: {"capture_ns": mono} for s in ("left", "right")}
        if change in ("left_wrist_age", "right_wrist_age"):
            wrists[change.split("_")[0]]["capture_ns"] -= 100_000_000
        obs.update(id=f"head-{len(captures)}", capture_us=wall // 1000, body_positions=dict(q))
        captures.append(obs)
        return obs, wrists

    def value(name, **kw):
        nonlocal wall, mono
        if name == "status":
            return dict(towel_campaign=dict(cooldown=None, reset_remaining_s=600))
        if name in ("towel_reset_start", "evo_history"):
            return {}
        if name == "towel_reset_finish":
            receipts.append(kw)
            return {}
        if name == "evo_fk":
            return dict(poses={s + "_palm": dict(position=captures[-1]["points"][s + "_tip"],
                                                  quaternion_xyzw=[0, 0, 0, 1]) for s in ("left", "right")})
        if name == "evo_status":
            return dict(state=dict(positions=dict(q)), feedback_fresh=True, recording=True)
        if name == "evo_preview":
            previews.append(captures[-1]["id"])
            if change in ("joint_drift", "carriage_drift"):
                # Each reading is within tolerance of the exposure, but the pair is not.
                key, drift = ("left_joint4", .03) if change == "joint_drift" else ("carriage_joint", .008)
                q[key] += drift
            elif change.endswith("wrist_age"):
                mono += 950_000_000
                wall += 950_000_000
            else:
                wall += 1_000_001_000
            return {"valid": True}
        pytest.fail(f"Dispatched a command from a rejected preview: {name}")

    def sample_with_drift(*args):
        result = sample(*args)
        if change == "joint_drift":
            q["left_joint4"] -= .015
        elif change == "carriage_drift":
            q["carriage_joint"] -= .004
        return result

    monkeypatch.setattr(runner, "sample_frame", sample_with_drift)
    trial = SimpleNamespace(context=SimpleNamespace(value=value), value=value, directory=tmp_path,
                            sample_clocks=lambda: (wall, mono))
    jaws = {s: {"open": -.45, "close": -.025} for s in ("left", "right")}
    data = dict(examples=[], station=dict(metric=dict(reach_bounds=[[.32, .8], [-.23, .23]], jaws=jaws)))
    row = runner.reset_placement(trial, SimpleNamespace(workspace=tmp_path), data, guarded=True)
    assert previews == (["head-0", "head-1"] if change == "repeated_delay" else ["head-0"])
    assert row["attempts"] == 0
    assert [item["observation"] for item in row["dispatch_refusals"]] == previews
    assert row["outcome"] == ("operator_needed" if change == "repeated_delay" else "ready")
    assert [r["outcome"] for r in receipts] == [row["outcome"]]
