"""Check the Evo v3 connection, measured state, cameras and calibrated geometry."""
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

from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.client import EvoReader
from rax.robots.evo_v3.contract import BY_NAME, CAMERAS
from rax.robots.evo_v3.options import DEFAULTS
from rax.robots.evo_v3.wrist_captures import check_wrist_captures, read_paired_wrists, validate_wrist_captures
from rax.service.config import Configuration
from rax.storage_root import artifact_root
from sdk.evo_wrist_capture import decode_evr1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def vector3(value):
    return isinstance(value, list) and len(value) == 3 and all(finite(v) for v in value)


def check_camera(client, name, cam, ident, depth_expected, save_dir, *, query_evo_geometry=True):
    width, height = cam['width'], cam['height']
    require(type(width) is int and width > 0 and type(height) is int and height > 0, 'invalid image size')
    require(type(cam['capture_us']) is int and cam['capture_us'] > 0, 'invalid capture timestamp')
    calibrated, depth = cam['geometry_validated'], cam['depth_available']
    require(type(calibrated) is bool and type(depth) is bool, 'invalid camera capability flags')
    result = {'capture_us': cam['capture_us'], 'geometry_validated': calibrated, 'depth_available': depth}
    for key in ('source', 'serial'):
        if key in cam:
            result[key] = cam[key]
    rgb = base64.b64decode(cam['jpeg'], validate=True)
    with Image.open(BytesIO(rgb)) as image:
        require(image.format == 'JPEG' and image.size == (width, height), 'invalid RGB JPEG or dimensions')
        image.load()
    if save_dir:
        (save_dir/f'{name}.jpg').write_bytes(rgb)

    require(depth == (cam.get('depth_png') is not None) and depth == depth_expected,
            'depth PNG availability differs from the reported capability')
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
            (save_dir/f'{name}_depth.png').write_bytes(png)
    if calibrated:
        if query_evo_geometry:
            pixel = [width // 2, height // 2]
            args = {'observation_id': ident, 'camera': name}
            if depth:
                reply = client.read('pixel_to_position', **args, pixels=[pixel], radius=3)
                require(reply['frame'] == 'base_link' and len(reply['points']) == 1, 'invalid depth geometry frame')
                point = reply['points'][0]
                require(vector3(point.get('position')) and finite(point.get('valid_fraction')) and
                        0 < point['valid_fraction'] <= 1 and finite(point.get('spread_m')) and point['spread_m'] >= 0,
                        'invalid center depth point')
                result['geometry'] = {'frame': 'base_link', **point}
            else:
                ray = client.read('camera_ray', **args, pixel=pixel)
                require(ray['frame'] == 'base_link' and vector3(ray['direction']) and
                        math.isclose(math.hypot(*ray['direction']), 1, abs_tol=1e-6), 'invalid unit camera ray')
                result['geometry'] = {'frame': 'base_link', 'direction': ray['direction']}
        else:
            result['geometry'] = {'frame': 'base_link', 'source': cam.get('source', 'host_wrist_capture')}
    return result


def _load_wrist_captures(backend_options, wrist_captures):
    if backend_options and wrist_captures:
        raise ValueError('Use --backend-options or --wrist-captures, not both')
    if wrist_captures is not None:
        return validate_wrist_captures(json.loads(Path(wrist_captures).read_text()))
    if backend_options is not None:
        payload = json.loads(Path(backend_options).read_text())
        if isinstance(payload, dict) and payload.get('wrist_captures'):
            return validate_wrist_captures(payload['wrist_captures'])
    return None


def inspect(client, save_dir=None, *, wrist_captures=None):
    caps = client.read('capabilities')
    require(caps['robot'] == 'evo-v3' and caps['control'] == 'exclusive_agent', 'unexpected robot or control mode')
    depth = caps['depth_cameras']
    require(isinstance(depth, list) and set(depth) <= set(CAMERAS) and len(depth) == len(set(depth))
            and caps['depth'] is bool(depth), 'invalid depth capabilities')
    require(type(caps['simulated']) is bool, 'invalid simulation flag')
    for feature in ('sam', 'scene'):
        require(type(caps[feature]['configured']) is bool, f'invalid {feature} capability')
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
    obs = client.read('observe')
    ident = obs['observation_id']
    raw_cams = obs['cameras']
    require(isinstance(raw_cams, dict), 'invalid observation camera map')
    cams = dict(raw_cams)
    obs_errors = dict(obs.get('errors') or {})
    obs_ok = obs.get('ok')
    depth_expected_cams = set(depth)
    host_attached_wrists = set()
    wrist_report = None

    if wrist_captures is not None:
        wrist_cfg = (
            wrist_captures
            if isinstance(wrist_captures, dict) and isinstance(wrist_captures.get('devices'), dict)
            else validate_wrist_captures(wrist_captures)
        )
        wrist_report = check_wrist_captures(wrist_cfg)
        missing_sides = {
            side: dev
            for side, dev in wrist_cfg['devices'].items()
            if f'{side}_arm' not in cams
        }
        if missing_sides:
            healthy_missing = {
                side: dev
                for side, dev in missing_sides.items()
                if wrist_report['devices'].get(side, {}).get('ok')
            }
            for side in missing_sides:
                side_err = wrist_report['devices'].get(side, {}).get('error')
                if side_err:
                    errors.append(f'wrist_captures: {side_err}')
            if healthy_missing and 'base' in cams and type(cams['base'].get('capture_us')) is int:
                try:
                    import cv2

                    paired = read_paired_wrists(
                        healthy_missing,
                        cams['base']['capture_us'],
                        max_age_ms=wrist_cfg['max_age_ms'],
                        max_skew_ms=wrist_cfg['max_skew_ms'],
                        timeout_s=wrist_cfg['timeout_s'],
                    )
                    for name, (_meta, stamp_us, raw) in paired.items():
                        decoded_meta, bgr, depth_u16 = decode_evr1(raw)
                        ok_jpg, jpg_buf = cv2.imencode('.jpg', bgr)
                        ok_png, png_buf = cv2.imencode('.png', depth_u16)
                        if not (ok_jpg and ok_png):
                            raise ValueError(f'Failed to encode {name} wrist capture')
                        side = name[:-4] if name.endswith('_arm') else name
                        dev_cfg = healthy_missing.get(side) or {}
                        cams[name] = {
                            'width': int(decoded_meta['width']),
                            'height': int(decoded_meta['height']),
                            'capture_us': int(stamp_us),
                            'geometry_validated': bool(dev_cfg.get('geometry_validated', False)),
                            'depth_available': True,
                            'depth_scale_m': decoded_meta['depth_scale_m'],
                            'jpeg': base64.b64encode(bytes(jpg_buf)).decode('ascii'),
                            'depth_png': base64.b64encode(bytes(png_buf)).decode('ascii'),
                            'serial': decoded_meta['serial'],
                            'registered': bool(decoded_meta.get('registered', False)),
                            'source': 'host_wrist_capture',
                        }
                        depth_expected_cams.add(name)
                        host_attached_wrists.add(name)
                        obs_errors.pop(name, None)
                    if obs_ok is False and not obs_errors:
                        obs_ok = True
                except (OSError, ValueError) as exc:
                    errors.append(f'wrist_captures: {exc}')

    if set(cams) != set(CAMERAS) or obs_ok is False or obs_errors:
        errors.append(f"Incomplete observation: {sorted(cams)}; Evo errors: {obs_errors}")
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in CAMERAS:
        if name in cams:
            try:
                results[name] = check_camera(
                    client,
                    name,
                    cams[name],
                    ident,
                    name in depth_expected_cams,
                    save_dir,
                    query_evo_geometry=name not in host_attached_wrists,
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f'{name}: {exc}')
    stamps = [cam['capture_us'] for cam in cams.values()
              if isinstance(cam, dict) and type(cam.get('capture_us')) is int and cam['capture_us'] > 0]
    report = {'ok': not errors, 'errors': errors, 'status': summary,
              'capabilities': {k: caps[k] for k in ('robot', 'control', 'simulated', 'depth', 'depth_cameras', 'sam', 'scene')},
              'observation_id': ident, 'cameras': results,
              'capture_skew_ms': (max(stamps) - min(stamps)) / 1000 if stamps else None}
    if 'allowed_actions' in caps:
        report['capabilities']['allowed_actions'] = caps['allowed_actions']
    if wrist_report is not None:
        report['wrist_captures'] = wrist_report
    return report


def supervised_hold(options):
    sessions = artifact_root()/'sessions'
    sessions.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='health-', dir=sessions) as directory:
        config = Configuration(root=Path(directory), task='health_check', backend_options=options)
        backend = EvoV3Backend(config)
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
            require(result['state'] == 'succeeded' and result.get('physical_stop_verified') is True,
                    'Evo did not verify a successful physical stop')
            return result
        finally:
            backend.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', default=DEFAULTS['control_socket'])
    parser.add_argument('--timeout', type=float, default=5.0)
    parser.add_argument('--save-dir', type=Path)
    parser.add_argument('--backend-options', type=Path, help='Optional backend-options JSON containing wrist_captures')
    parser.add_argument('--wrist-captures', type=Path, help='Optional JSON config for host EVR1 wrist captures')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--supervised-motion', action='store_true', help='Request and verify a supervised Evo hold')
    args = parser.parse_args(argv)
    options = {'control_socket': args.socket, 'socket_timeout_s': args.timeout}
    report = {'ok': False, 'errors': []}
    try:
        wrist_cfg = _load_wrist_captures(args.backend_options, args.wrist_captures)
        report = inspect(EvoReader(options), args.save_dir, wrist_captures=wrist_cfg)
        if args.supervised_motion and report['ok']:
            report['hold'] = supervised_hold(options)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        report['ok'] = False
        report['errors'].append(str(exc))
    if args.json:
        print(json.dumps(report, allow_nan=False))
    else:
        print('Evo health check', 'passed' if report['ok'] else 'failed')
        for label in ('capabilities', 'status', 'capture_skew_ms', 'hold'):
            if label in report:
                print(label, json.dumps(report[label]))
        if report.get('cameras'):
            print('Camera | Calibrated | Depth | Nonzero fraction | Median depth (m) | Center geometry')
            for camera, data in report['cameras'].items():
                print(camera, data['geometry_validated'], data['depth_available'], data.get('nonzero_fraction', '-'),
                      data.get('median_depth_m', '-'), json.dumps(data.get('geometry')), sep=' | ')
        for error in report['errors']:
            print(error)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
