"""Check the Evo v3 connection, measured state, cameras and calibrated geometry."""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
from PIL import Image

from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.client import EvoReader
from rax.robots.evo_v3.contract import BY_NAME, CAMERAS
from rax.robots.evo_v3.options import DEFAULTS, EvoOptions, arm_directions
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


from rax.operator.configure import non_empty_path, read_json_file_option

SNAPSHOT_SCHEMA = 'rax.station-snapshot/1'


def _load_backend_options_json(path):
    if path is None:
        return None
    payload = read_json_file_option(Path(path), '--backend-options')
    if not isinstance(payload, dict):
        raise ValueError('backend_options JSON must be an object')
    EvoOptions(payload)
    return payload


def _load_wrist_captures(backend_options, wrist_captures):
    if backend_options and wrist_captures:
        raise ValueError('Use --backend-options or --wrist-captures, not both')
    if wrist_captures is not None:
        return validate_wrist_captures(read_json_file_option(Path(wrist_captures), '--wrist-captures'))
    if backend_options is not None:
        payload = _load_backend_options_json(backend_options)
        if payload and payload.get('wrist_captures'):
            return validate_wrist_captures(payload['wrist_captures'])
    return None


def _write_station_snapshot(
    save_dir: Path,
    *,
    client,
    caps: dict,
    status: dict,
    obs: dict,
    cams: dict,
    obs_errors: dict,
    obs_ok,
    report: dict,
    backend_options_data: dict | None = None,
    urdf_path: Path | None = None,
) -> Path:
    """Persist a complete read-only ``rax.station-snapshot/1`` bundle for offline shadow replay."""
    save_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}

    caps_dump = dict(caps)
    if backend_options_data:
        if 'fixed_sim_joints' in backend_options_data and 'fixed_sim_joints' not in caps_dump:
            caps_dump['fixed_sim_joints'] = list(backend_options_data['fixed_sim_joints'])
        if 'joint_bounds' in backend_options_data and 'joint_bounds' not in caps_dump:
            caps_dump['joint_bounds'] = dict(backend_options_data['joint_bounds'])
    (save_dir / 'capabilities.json').write_text(json.dumps(caps_dump, indent=2, sort_keys=True) + '\n')
    files['capabilities'] = 'capabilities.json'

    (save_dir / 'status.json').write_text(json.dumps(status, indent=2, sort_keys=True) + '\n')
    files['status'] = 'status.json'

    obs_cams: dict[str, dict] = {}
    for name, cam in cams.items():
        if not isinstance(cam, dict):
            continue
        meta = {k: v for k, v in cam.items() if k not in ('jpeg', 'depth_png')}
        if (save_dir / f'{name}.jpg').is_file():
            meta['path'] = f'{name}.jpg'
        if (save_dir / f'{name}_depth.png').is_file():
            meta['depth_path'] = f'{name}_depth.png'
        obs_cams[name] = meta
    obs_dump = {
        'observation_id': obs.get('observation_id', 'snapshot'),
        'ok': obs_ok if obs_ok is not None else not bool(obs_errors),
        'cameras': obs_cams,
        'errors': dict(obs_errors),
    }
    (save_dir / 'observation.json').write_text(json.dumps(obs_dump, indent=2, sort_keys=True) + '\n')
    files['observation'] = 'observation.json'

    try:
        fk_payload = client.read('fk', links=['left_palm', 'right_palm', 'carriage_link'])
        if isinstance(fk_payload, dict) and isinstance(fk_payload.get('poses'), dict):
            (save_dir / 'fk.json').write_text(json.dumps(fk_payload, indent=2, sort_keys=True) + '\n')
            files['fk'] = 'fk.json'
    except Exception:
        pass

    tool_names = {
        t.get('name') for t in (caps.get('tools') or ()) if isinstance(t, dict) and isinstance(t.get('name'), str)
    }
    if not tool_names or 'evo_dynamics' in tool_names:
        dyn_dump: dict[str, dict] = {}
        for side in ('left', 'right'):
            try:
                reply = client.read('dynamics', side=side)
                if isinstance(reply, dict):
                    dyn_dump[side] = reply
            except Exception:
                continue
        if dyn_dump:
            (save_dir / 'dynamics.json').write_text(json.dumps(dyn_dump, indent=2, sort_keys=True) + '\n')
            files['dynamics'] = 'dynamics.json'

    if backend_options_data is not None:
        (save_dir / 'backend_options.json').write_text(
            json.dumps(backend_options_data, indent=2, sort_keys=True) + '\n'
        )
        files['backend_options'] = 'backend_options.json'

    has_urdf = False
    if urdf_path is not None:
        src = Path(urdf_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f'URDF file does not exist: {urdf_path}')
        shutil.copy2(src, save_dir / 'robot.urdf')
        files['urdf'] = 'robot.urdf'
        has_urdf = True

    manifest = {
        'schema': SNAPSHOT_SCHEMA,
        'captured_utc': datetime.now(timezone.utc).isoformat(),
        'observation_id': obs.get('observation_id'),
        'ok': bool(report.get('ok')),
        'errors': list(report.get('errors') or ()),
        'cameras': sorted(obs_cams),
        'files': files,
        'has_backend_options': backend_options_data is not None,
        'has_urdf': has_urdf,
    }
    manifest_path = save_dir / 'snapshot.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest_path


def inspect(
    client,
    save_dir=None,
    *,
    wrist_captures=None,
    save_snapshot=False,
    backend_options_data=None,
    urdf_path=None,
):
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
    try:
        arm_directions(caps.get('model', {}))
    except ValueError as exc:
        errors.append(str(exc))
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
    for extra_key in ('allowed_actions', 'calibrated_force', 'dynamics_overlay'):
        if extra_key in caps:
            report['capabilities'][extra_key] = caps[extra_key]
    if isinstance(caps.get('model'), dict) and 'arm_joint_calibration' in caps['model']:
        report['capabilities']['arm_joint_calibration'] = caps['model']['arm_joint_calibration']
    if wrist_report is not None:
        report['wrist_captures'] = wrist_report
    if save_snapshot:
        if save_dir is None:
            raise ValueError('save_snapshot=True requires save_dir')
        snap_path = _write_station_snapshot(
            Path(save_dir),
            client=client,
            caps=caps,
            status=status,
            obs=obs,
            cams=cams,
            obs_errors=obs_errors,
            obs_ok=obs_ok,
            report=report,
            backend_options_data=backend_options_data,
            urdf_path=urdf_path,
        )
        report['snapshot_path'] = str(snap_path)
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
    parser.add_argument('--save-dir', type=non_empty_path)
    parser.add_argument('--snapshot', action='store_true', help='Also save a full rax.station-snapshot/1 into --save-dir')
    parser.add_argument('--snapshot-dir', type=non_empty_path, help='Shorthand for --save-dir <dir> --snapshot')
    parser.add_argument('--urdf', type=non_empty_path, help='Optional robot URDF to copy into the saved station snapshot')
    parser.add_argument('--backend-options', type=non_empty_path, help='Optional backend-options JSON containing wrist_captures')
    parser.add_argument('--wrist-captures', type=non_empty_path, help='Optional JSON config for host EVR1 wrist captures')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--supervised-motion', action='store_true', help='Request and verify a supervised Evo hold')
    args = parser.parse_args(argv)
    options = {'control_socket': args.socket, 'socket_timeout_s': args.timeout}
    report = {'ok': False, 'errors': []}
    try:
        save_dir = args.snapshot_dir or args.save_dir
        save_snapshot = bool(args.snapshot or args.snapshot_dir)
        backend_options_data = _load_backend_options_json(args.backend_options) if args.backend_options else None
        wrist_cfg = _load_wrist_captures(args.backend_options, args.wrist_captures)
        report = inspect(
            EvoReader(options),
            save_dir,
            wrist_captures=wrist_cfg,
            save_snapshot=save_snapshot,
            backend_options_data=backend_options_data,
            urdf_path=args.urdf,
        )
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
