"""Read-only Evo diagnostics, depth decoding, supervised hold and the wire contract."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from scripts import evo_health_check as health
from rax.robots.evo_v4.contract import CAMERAS
from rax.robots.evo_v4.options import DEFAULTS
from rax.robots.evo_v4.client import EvoReader
from test_evo_v4_backend import service


def encoded(image, fmt):
    stream = BytesIO()
    image.save(stream, fmt)
    return base64.b64encode(stream.getvalue()).decode()


class EvoFixture:
    def __init__(self):
        self.calls = []
        self.caps = {'robot': 'evo-v4', 'control': 'exclusive_agent', 'simulated': True,
                     'depth': True, 'depth_cameras': ['left_arm'], 'scene': {'configured': False},
                     'sam': {'configured': False}}
        self.status = {'armed': False, 'feedback_fresh': True, 'recording': True,
                       'owner': None, 'active_action': None, 'state': {'positions': {'j1': 0.4}}}
        self.cameras = {cam: {'capture_us': 10_000 + 1000*i, 'width': 2, 'height': 2,
                              'jpeg': encoded(Image.new('RGB', (2, 2)), 'JPEG'),
                              'depth_available': cam == 'left_arm', 'geometry_validated': cam != 'right_arm'}
                        for i, cam in enumerate(CAMERAS)}
        pixels = np.array([[0, 500], [1500, 1000]], dtype=np.uint16)
        self.cameras['left_arm'].update(depth_png=encoded(Image.fromarray(pixels), 'PNG'), depth_scale_m=0.001)
        self.ray = {'frame': 'base_link', 'direction': [0, 0, 1]}
        self.points = {'frame': 'base_link', 'points': [{'position': [1, 2, 3], 'valid_fraction': .75, 'spread_m': .01}]}
        self.mapping_state = {'sensors_fresh': True, 'scan_count': 5, 'pose': [0.0, 0.0, 0.0]}

    def read(self, method, **params):
        self.calls.append((method, params))
        if method == 'mapping' and params.get('operation') == 'state':
            return self.mapping_state
        return {'capabilities': self.caps, 'status': self.status,
                'observe': {'cameras': self.cameras, 'observation_id': 'capture'},
                'camera_ray': self.ray, 'pixel_to_position': self.points,
                'mapping_state': self.mapping_state}[method]


def test_read_only_checks_save_original_images(tmp_path):
    client = EvoFixture()
    result = health.inspect(client, tmp_path)
    assert result['ok'] and result['capture_skew_ms'] == 2 and result['status']['joint_count'] == 1
    assert result['cameras']['left_arm']['median_depth_m'] == 1
    assert result['cameras']['left_arm']['nonzero_fraction'] == .75
    assert set(p.name for p in tmp_path.iterdir()) == {'base.jpg', 'left_arm.jpg', 'left_arm_depth.png', 'right_arm.jpg'}
    assert (tmp_path/'left_arm_depth.png').read_bytes() == base64.b64decode(client.cameras['left_arm']['depth_png'])
    assert client.calls == [('capabilities', {}), ('status', {}), ('observe', {}),
                            ('camera_ray', dict(observation_id='capture', camera='base', pixel=[1, 1])),
                            ('pixel_to_position', dict(observation_id='capture', camera='left_arm', pixels=[[1, 1]], radius=3))]


@pytest.mark.parametrize('fault,reason', [('missing', 'Incomplete'), ('png8', '16-bit'), ('zero', 'no valid'),
                                          ('position', 'depth point'), ('ray', 'unit camera ray'), ('recording', 'recorder')])
def test_diagnostics_report_specific_failure(fault, reason):
    client = EvoFixture()
    if fault == 'missing':
        del client.cameras['right_arm']
    elif fault == 'png8':
        client.cameras['left_arm']['depth_png'] = encoded(Image.new('L', (2, 2)), 'PNG')
    elif fault == 'zero':
        client.cameras['left_arm']['depth_png'] = encoded(Image.new('I;16', (2, 2)), 'PNG')
    elif fault == 'position':
        client.points['points'][0]['valid_fraction'] = 0
    elif fault == 'ray':
        client.ray['direction'] = [0, 0, 2]
    elif fault == 'recording':
        client.status['recording'] = False
    report = health.inspect(client)
    assert not report['ok'] and reason in ' '.join(report['errors'])


@pytest.mark.parametrize('field,value', [('robot', 'other'), ('control', 'shared'),
                                         ('depth', False), ('simulated', 1), ('sam', {}), ('scene', {})])
def test_unexpected_capabilities_fail(field, value):
    client = EvoFixture()
    client.caps[field] = value
    with pytest.raises((ValueError, KeyError)):
        health.inspect(client)
    assert client.calls == [('capabilities', {})]


@pytest.mark.parametrize('armed,active,state,verified,ok', [(False, None, 'succeeded', True, False),
                                                         (True, {}, 'succeeded', True, False),
                                                         (True, None, 'succeeded', False, False),
                                                         (True, None, 'failed', True, False),
                                                         (True, None, 'succeeded', True, True)])
def test_supervised_hold_requires_armed_idle_and_measured_stop(tmp_path, monkeypatch, armed, active, state, verified, ok):
    calls = []
    class Backend:
        def __init__(self, config):
            assert config.root.parent == tmp_path/'sessions'

        def status(self):
            return {'armed': armed, 'active_action': active}

        def call(self, name, args):
            calls.append(name)
            if name == 'evo_hold':
                return {'state': 'stopping', 'action_id': 'h'}, []
            assert args == {'action_id': 'h'}
            return {'state': state, 'physical_stop_verified': verified}, []

        def close(self):
            calls.append('closed')

    monkeypatch.setattr(health, 'EvoV4Backend', Backend)
    if ok:
        assert health.supervised_hold(DEFAULTS)['physical_stop_verified'] is True
    else:
        with pytest.raises(ValueError):
            health.supervised_hold(DEFAULTS)
    assert calls == (['evo_hold', 'evo_action_status'] if armed and active is None else []) + ['closed']
    assert list((tmp_path/'sessions').iterdir()) == []


def test_default_json_never_opens_a_session(monkeypatch, capsys):
    client = EvoFixture()
    monkeypatch.setattr(health, 'EvoReader', lambda options: client)
    monkeypatch.setattr(health, 'supervised_hold', lambda *a: pytest.fail('unexpected hold'))
    assert health.main(['--json']) == 0
    assert json.loads(capsys.readouterr().out)['ok']


def test_health_check_over_evo_socket(tmp_path):
    client = EvoFixture()
    with service(tmp_path, lambda r: client.read(r['method'], **r['params'])) as (backend, received):
        assert health.inspect(EvoReader(backend.options))['ok']
        assert all(r['session_id'] is None for r in received)
        assert [r['method'] for r in received] == [m for m, _ in client.calls]


def test_health_check_verifies_mapping_sensors_and_scan_count(tmp_path):
    from rax.operator import cli as operator_cli

    client = EvoFixture()
    client.caps['allowed_actions'] = ['drive']
    client.caps['mapping'] = {'configured': True, 'sources': ['/stereo_camera/depth/points']}
    with service(tmp_path, lambda r: client.read(r['method'], **r['params'])) as (backend, received):
        report = health.inspect(EvoReader(backend.options))
        assert report['ok'] is True
        assert report['mapping']['sensors_fresh'] is True and report['mapping']['scan_count'] == 5
        assert report['capabilities']['allowed_actions'] == ['drive']
        assert any(r['method'] == 'mapping' and r['session_id'] is None for r in received)
        table = operator_cli.format_health_table(report)
        assert 'Allowed actions: drive' in table
        assert 'Mapping: fresh=True scans=5' in table

    client.mapping_state = {'sensors_fresh': False, 'scan_count': 0}
    bad = health.inspect(client)
    assert bad['ok'] is False
    assert any('sensors_fresh' in e for e in bad['errors'])
    assert any('scan_count' in e for e in bad['errors'])
