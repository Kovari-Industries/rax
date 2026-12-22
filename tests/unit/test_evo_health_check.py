"""Read-only Evo diagnostics, depth decoding, supervised hold and the wire contract."""
import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from rax.operator import health
from rax.robots.evo_v3.contract import CAMERAS
from rax.robots.evo_v3.options import DEFAULTS
from rax.robots.evo_v3.client import EvoReader
from test_evo_v3_backend import service


def encoded(image, fmt):
    stream = BytesIO()
    image.save(stream, fmt)
    return base64.b64encode(stream.getvalue()).decode()


class EvoFixture:
    def __init__(self):
        self.calls = []
        self.caps = {'robot': 'evo-v3', 'control': 'exclusive_agent', 'simulated': True,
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

    def read(self, method, **params):
        self.calls.append((method, params))
        return {'capabilities': self.caps, 'status': self.status,
                'observe': {'cameras': self.cameras, 'observation_id': 'capture'},
                'camera_ray': self.ray, 'pixel_to_position': self.points}[method]


def test_read_only_checks_save_original_images(tmp_path):
    client = EvoFixture()
    client.caps["allowed_actions"] = ["move_body"]
    result = health.inspect(client, tmp_path)
    assert result["capabilities"]["allowed_actions"] == ["move_body"]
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

    monkeypatch.setattr(health, 'EvoV3Backend', Backend)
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


def test_health_check_pairs_host_wrist_captures_and_reports_missing(tmp_path, monkeypatch, capsys):
    import struct
    import time

    def write_evr1(path, serial, capture_ns, depth_mm=350):
        w, h = 8, 6
        meta = {
            'serial': serial,
            'registered': True,
            'width': w,
            'height': h,
            'depth_scale_m': 0.001,
            'capture_ns': capture_ns,
            'sequence': 3,
            'color_us': 100,
            'depth_us': 100,
        }
        mb = json.dumps(meta).encode()
        yuy2 = np.full((h, w, 2), 128, dtype=np.uint8)
        depth = np.full((h, w), depth_mm, dtype='<u2')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(struct.pack('<4I', 0x31525645, len(mb), yuy2.nbytes, depth.nbytes) + mb + yuy2.tobytes() + depth.tobytes())

    left_file = tmp_path / 'shm-left' / 'capture'
    right_file = tmp_path / 'shm-right' / 'capture'
    now_mono = time.monotonic_ns()
    now_us = time.time_ns() // 1000
    write_evr1(left_file, 'SN-L', now_mono - 3_000_000, depth_mm=320)
    write_evr1(right_file, 'SN-R', now_mono - 2_000_000, depth_mm=380)

    backend_opts = tmp_path / 'backend-options.json'
    wrist_cfg = {
        'left': {
            'file': str(left_file),
            'serial': 'SN-L',
            'camera_in_palm': {'position': [0.0, 0.0, 0.0], 'quaternion_xyzw': [0.0, 0.0, 0.0, 1.0]},
            'geometry_validated': True,
        },
        'right': {
            'file': str(right_file),
            'serial': 'SN-R',
            'camera_in_palm': {'position': [0.0, 0.0, 0.0], 'quaternion_xyzw': [0.0, 0.0, 0.0, 1.0]},
            'geometry_validated': True,
        },
    }
    backend_opts.write_text(json.dumps({'wrist_captures': wrist_cfg}))

    class BaseOnlyEvo(EvoFixture):
        def __init__(self):
            super().__init__()
            self.caps['depth'] = False
            self.caps['depth_cameras'] = []
            self.cameras = {'base': {**self.cameras['base'], 'capture_us': now_us}}

        def read(self, method, **params):
            self.calls.append((method, params))
            if method == 'observe':
                return {
                    'ok': False,
                    'errors': {'left_arm': 'camera unavailable', 'right_arm': 'camera unavailable'},
                    'cameras': self.cameras,
                    'observation_id': 'obs-host-wrist',
                }
            if method == 'pixel_to_position':
                raise AssertionError('Should not query Evo pixel_to_position for host-attached wrists')
            return {'capabilities': self.caps, 'status': self.status, 'camera_ray': self.ray}[method]

    client = BaseOnlyEvo()
    monkeypatch.setattr(health, 'EvoReader', lambda options: client)
    rc = health.main(['--backend-options', str(backend_opts), '--json'])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report['ok'] is True and report['errors'] == []
    assert set(report['cameras']) == {'base', 'left_arm', 'right_arm'}
    assert report['cameras']['left_arm']['median_depth_m'] == pytest.approx(0.320)
    assert report['cameras']['right_arm']['median_depth_m'] == pytest.approx(0.380)
    assert report['cameras']['left_arm']['source'] == 'host_wrist_capture'
    assert report['wrist_captures']['ok'] is True

    # Missing right wrist fails clearly while still inspecting healthy left wrist.
    right_file.unlink()
    rc = health.main(['--backend-options', str(backend_opts), '--json'])
    assert rc == 1
    report = json.loads(capsys.readouterr().out)
    assert report['ok'] is False
    assert 'left_arm' in report['cameras'] and 'right_arm' not in report['cameras']
    assert any('right wrist capture snapshot missing' in err for err in report['errors'])

    # Direction belongs to Evo. Reject any wrist override and report invalid native offsets.
    write_evr1(right_file, 'SN-R', now_mono - 2_000_000, depth_mm=380)
    wrist_cfg['left']['fk_joint_map'] = {'left_joint7': {'scale': -1.0, 'offset': 0.205116}}
    backend_opts.write_text(json.dumps({'wrist_captures': wrist_cfg}))
    assert health.main(['--backend-options', str(backend_opts), '--json']) == 1
    assert 'fk_joint_map' in capsys.readouterr().out
    del wrist_cfg['left']['fk_joint_map']
    backend_opts.write_text(json.dumps({'wrist_captures': wrist_cfg}))

    client.caps['model'] = {'arm_joint_calibration': {'left_joint7': {'scale': -1.0, 'offset': 0.205116}}}
    assert health.main(['--backend-options', str(backend_opts), '--json']) == 1
    report = json.loads(capsys.readouterr().out)
    assert any('offset' in err and 'left_joint7' in err for err in report['errors'])
    client.caps['model']['arm_joint_calibration']['left_joint7']['offset'] = 0.0
    rc = health.main(['--backend-options', str(backend_opts), '--json'])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report['ok'] is True
    assert report['capabilities']['arm_joint_calibration'] == {'left_joint7': {'scale': -1.0, 'offset': 0.0}}
