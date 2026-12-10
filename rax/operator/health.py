"""Check the Evo v4 connection, measured state, cameras and calibrated geometry."""
from __future__ import annotations

import argparse
import base64
from io import BytesIO
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from rax.robots.evo_v4.backend import EvoV4Backend
from rax.robots.evo_v4.client import EvoReader
from rax.robots.evo_v4.contract import BY_NAME, CAMERAS
from rax.robots.evo_v4.options import DEFAULTS
from rax.service.config import Configuration
from rax.storage_root import artifact_root


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def vector3(value):
    return isinstance(value, list) and len(value) == 3 and all(finite(v) for v in value)


def check_camera(client, name, cam, ident, depth_expected, save_dir):
    width, height = cam['width'], cam['height']
    require(type(width) is int and width > 0 and type(height) is int and height > 0, 'invalid image size')
    require(type(cam['capture_us']) is int and cam['capture_us'] > 0, 'invalid capture timestamp')
    calibrated, depth = cam['geometry_validated'], cam['depth_available']
    require(type(calibrated) is bool and type(depth) is bool, 'invalid camera capability flags')
    result = {'capture_us': cam['capture_us'], 'geometry_validated': calibrated, 'depth_available': depth}
    rgb = base64.b64decode(cam['jpeg'], validate=True)
    with Image.open(BytesIO(rgb)) as image:
        require(image.format == 'JPEG' and image.size == (width, height), 'invalid RGB JPEG or dimensions')
        image.load()
    if save_dir:
        (save_dir / f'{name}.jpg').write_bytes(rgb)

    require(
        depth == (cam.get('depth_png') is not None) and depth == depth_expected,
        'depth PNG availability differs from the reported capability',
    )
    if depth:
        png = base64.b64decode(cam['depth_png'], validate=True)
        require(png[12:16] == b'IHDR' and png[24:26] == bytes([16, 0]), 'expected grayscale 16-bit depth PNG')
        with Image.open(BytesIO(png)) as image:
            require(image.format == 'PNG' and image.size == (width, height), 'invalid depth dimensions')
            image.verify()
        with Image.open(BytesIO(png)) as image:
            pixels = np.asarray(image)
        valid = pixels[pixels != 0]
        require(valid.size, 'depth PNG contains no valid samples')
        scale = cam['depth_scale_m']
        require(finite(scale) and scale > 0, 'invalid depth scale')
        result.update(nonzero_fraction=valid.size / pixels.size, median_depth_m=float(np.median(valid)) * scale)
        if save_dir:
            (save_dir / f'{name}_depth.png').write_bytes(png)
    if calibrated:
        pixel = [width // 2, height // 2]
        args = {'observation_id': ident, 'camera': name}
        if depth:
            reply = client.read('pixel_to_position', **args, pixels=[pixel], radius=3)
            require(reply['frame'] == 'base_link' and len(reply['points']) == 1, 'invalid depth geometry frame')
            point = reply['points'][0]
            require(
                vector3(point.get('position'))
                and finite(point.get('valid_fraction'))
                and 0 < point['valid_fraction'] <= 1
                and finite(point.get('spread_m'))
                and point['spread_m'] >= 0,
                'invalid center depth point',
            )
            result['geometry'] = {'frame': 'base_link', **point}
        else:
            ray = client.read('camera_ray', **args, pixel=pixel)
            require(
                ray['frame'] == 'base_link'
                and vector3(ray['direction'])
                and math.isclose(math.hypot(*ray['direction']), 1, abs_tol=1e-6),
                'invalid unit camera ray',
            )
            result['geometry'] = {'frame': 'base_link', 'direction': ray['direction']}
    return result


def inspect(client, save_dir=None):
    caps = client.read('capabilities')
    require(caps['robot'] == 'evo-v4' and caps['control'] == 'exclusive_agent', 'unexpected robot or control mode')
    depth = caps['depth_cameras']
    require(
        isinstance(depth, list)
        and set(depth) <= set(CAMERAS)
        and len(depth) == len(set(depth))
        and caps['depth'] is bool(depth),
        'invalid depth capabilities',
    )
    require(type(caps['simulated']) is bool, 'invalid simulation flag')
    for feature in ('sam', 'scene'):
        require(type(caps[feature]['configured']) is bool, f'invalid {feature} capability')
    mapping_cap = caps.get('mapping')
    if mapping_cap is not None:
        require(
            isinstance(mapping_cap, dict) and type(mapping_cap.get('configured')) is bool,
            'invalid mapping capability',
        )
    require('evo_pixel_to_position' in BY_NAME, 'client contract lacks evo_pixel_to_position')
    status = client.read('status')
    summary = {k: status[k] for k in ('armed', 'feedback_fresh', 'recording', 'owner', 'active_action')}
    require(all(type(summary[k]) is bool for k in ('armed', 'feedback_fresh', 'recording')), 'invalid status flags')
    if 'motion_blocked' in status:
        require(type(status['motion_blocked']) is bool, 'invalid motion_blocked flag')
        summary['motion_blocked'] = status['motion_blocked']
    require(summary['owner'] is None or isinstance(summary['owner'], str), 'invalid owner')
    require(summary['active_action'] is None or isinstance(summary['active_action'], dict), 'invalid active action')
    positions = status['state']['positions']
    require(isinstance(positions, dict) and all(finite(v) for v in positions.values()), 'invalid measured joints')
    summary['joint_count'] = len(positions)
    errors = []
    if summary.get('motion_blocked') is True:
        errors.append('Evo motion_blocked is latched true after an unverified stop; restart Evo')
    if not (positions and summary['feedback_fresh'] and summary['recording']):
        errors.append('Evo needs measured joints, fresh feedback and a ready recorder')
    mapping_report = None
    if isinstance(mapping_cap, dict) and mapping_cap.get('configured') is True:
        try:
            mstate = client.read('mapping_state')
            fresh = mstate.get('sensors_fresh')
            scans = mstate.get('scan_count', 0)
            mapping_report = {
                'configured': True,
                'sources': mapping_cap.get('sources', []),
                'sensors_fresh': fresh,
                'scan_count': scans,
                'capture_us': mstate.get('capture_us'),
            }
            if fresh is not True or type(scans) is not int or scans < 1:
                errors.append(
                    f'Mapping point cloud is stale or unavailable (sensors_fresh={fresh}, scan_count={scans})'
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            mapping_report = {'configured': True, 'sources': mapping_cap.get('sources', []), 'error': str(exc)}
            errors.append(f'mapping: {exc}')
    obs = client.read('observe')
    ident = obs['observation_id']
    cams = obs['cameras']
    require(isinstance(cams, dict), 'invalid observation camera map')
    if set(cams) != set(CAMERAS) or obs.get('ok') is False or obs.get('errors'):
        errors.append(f"Incomplete observation: {sorted(cams)}; Evo errors: {obs.get('errors', {})}")
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in CAMERAS:
        if name in cams:
            try:
                results[name] = check_camera(client, name, cams[name], ident, name in depth, save_dir)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f'{name}: {exc}')
    stamps = [
        cam['capture_us']
        for cam in cams.values()
        if isinstance(cam, dict) and type(cam.get('capture_us')) is int and cam['capture_us'] > 0
    ]
    cap_summary = {k: caps[k] for k in ('robot', 'control', 'simulated', 'depth', 'depth_cameras', 'sam', 'scene')}
    if mapping_cap is not None:
        cap_summary['mapping'] = mapping_cap
    if 'allowed_actions' in caps:
        cap_summary['allowed_actions'] = caps['allowed_actions']
    report = {
        'ok': not errors,
        'errors': errors,
        'status': summary,
        'capabilities': cap_summary,
        'observation_id': ident,
        'cameras': results,
        'capture_skew_ms': (max(stamps) - min(stamps)) / 1000 if stamps else None,
    }
    if mapping_report is not None:
        report['mapping'] = mapping_report
    return report


def supervised_hold(options):
    sessions = artifact_root() / 'sessions'
    sessions.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='health-', dir=sessions) as directory:
        config = Configuration(root=Path(directory), task='health_check', backend_options=options)
        backend = EvoV4Backend(config)
        try:
            status = backend.status()
            require(status['armed'] is True and status['active_action'] is None, 'hold requires an armed, idle Evo')
            action, _ = backend.call('evo_hold', {})
            deadline = time.monotonic() + options['socket_timeout_s']
            result = action
            while result['state'] not in ('succeeded', 'failed', 'cancelled'):
                require(time.monotonic() < deadline, 'timed out waiting for measured stop verification')
                result, _ = backend.call('evo_action_status', {'action_id': action['action_id']})
                time.sleep(0.05)
            require(
                result['state'] == 'succeeded' and result.get('physical_stop_verified') is True,
                'Evo did not verify a successful physical stop',
            )
            return result
        finally:
            backend.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', default=DEFAULTS['control_socket'])
    parser.add_argument('--timeout', type=float, default=5.0)
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--supervised-motion', action='store_true', help='Request and verify a supervised Evo hold')
    args = parser.parse_args(argv)
    options = {'control_socket': args.socket, 'socket_timeout_s': args.timeout}
    report = {'ok': False, 'errors': []}
    try:
        report = inspect(EvoReader(options), args.save_dir)
        if args.supervised_motion and report['ok']:
            report['hold'] = supervised_hold(options)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report['ok'] = False
        report['errors'].append(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print('Evo health check', 'passed' if report['ok'] else 'failed')
        for label in ('capabilities', 'status', 'mapping', 'capture_skew_ms', 'hold'):
            if label in report:
                print(label, json.dumps(report[label]))
        if report.get('cameras'):
            print('Camera | Calibrated | Depth | Nonzero fraction | Median depth (m) | Center geometry')
            for camera, data in report['cameras'].items():
                print(
                    camera,
                    data['geometry_validated'],
                    data['depth_available'],
                    data.get('nonzero_fraction', '-'),
                    data.get('median_depth_m', '-'),
                    json.dumps(data.get('geometry')),
                    sep=' | ',
                )
        for error in report['errors']:
            print(error)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
