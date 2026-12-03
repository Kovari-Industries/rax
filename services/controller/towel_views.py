"""Attach station wrist camera exposures to a native head-only observation."""
import base64
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time

from services.json_io import write_private_json


def paired_wrists(devices, head_us):
    deadline = time.monotonic() + .35
    while True:
        frames = {}
        stamps = [head_us]
        for side, device in devices.items():
            raw = Path(device['file']).read_bytes()
            _, size, _, _ = struct.unpack_from('<4I', raw)
            meta = json.loads(raw[16:16+size])
            if meta['serial'] != device['serial'] or meta['registered'] is not True:
                raise ValueError(f'Need the registered {side} wrist camera')
            age = time.monotonic_ns() - meta['capture_ns']
            stamp = (time.time_ns() - age) // 1000
            if not 0 <= age <= 300_000_000:
                break
            stamps.append(stamp)
            frames[side+'_arm'] = (meta, stamp, raw)
        if len(frames) == len(devices) and max(stamps) - min(stamps) <= 100_000:
            return frames
        if time.monotonic() >= deadline:
            raise ValueError('Need fresh wrist exposures synchronized with the head')
        time.sleep(.03)


def attach_wrists(root, observation, images, wrists):
    import cv2
    from scripts.evo_trial_views import decode_wrist

    workspace = root/'agent-workspace'
    folder = workspace/'runtime'/'frames'/observation['frame_id']
    # The policy journals each pair. Keep just the latest pair in the handoff.
    handoff = workspace/'runtime'/'towel-wrists'
    handoff.mkdir(mode=0o700, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        for name, (meta, stamp, raw) in wrists.items():
            color, _ = decode_wrist(raw)
            ok, jpeg = cv2.imencode('.jpg', color)
            if not ok:
                raise ValueError(f'Cannot encode {name} wrist RGB')
            target = folder/(name+'.jpg')
            (Path(staging)/target.name).write_bytes(jpeg)
            raw_path = handoff/(name+'.evr')
            temporary = Path(staging)/raw_path.name
            temporary.write_bytes(raw)
            temporary.replace(raw_path)
            observation['cameras'][name] = dict(width=meta['width'], height=meta['height'], capture_us=stamp,
                serial=meta['serial'], evr_snapshot_path=str(raw_path.relative_to(workspace)),
                evr_sha256=hashlib.sha256(raw).hexdigest(), path=str(target.relative_to(workspace)))
            images.append(dict(type='image', mimeType='image/jpeg', data=base64.b64encode(jpeg).decode('ascii')))
        for name in wrists:
            jpeg = Path(staging)/(name+'.jpg')
            jpeg.replace(folder/jpeg.name)
    write_private_json(folder/'meta.json', observation)


def capture(backend, campaign, observation, images, floor=None):
    floor = floor or 0
    attempts = 1 if getattr(campaign, 'cycle', None) else 4
    for attempt in range(attempts):
        cameras = observation['cameras']
        if 'base' not in cameras:
            raise ValueError('Missing Evo head exposure')
        times = [c['capture_us'] for c in cameras.values()]
        wrists = {}
        if min(times)/1e6 >= floor and set(cameras) == {'base'} and campaign.settings.get('wrists'):
            wrists = paired_wrists(campaign.settings['wrists'], cameras['base']['capture_us'])
            times.extend(stamp for _, stamp, _ in wrists.values())
        if min(times)/1e6 >= floor:
            break
        if attempt + 1 == attempts or time.time() - floor > .5:
            raise ValueError('Camera exposure predates trial, reset or cooldown end')
        time.sleep(.08)
        fresh, fresh_images = backend.call('evo_observe', {})
        observation.clear()
        observation.update(fresh)
        images[:] = fresh_images
    if cameras.keys() | wrists.keys() != {'base', 'left_arm', 'right_arm'}:
        raise ValueError('A campaign observation needs head and both wrist views')
    if max(times) - min(times) > 100_000 or not 0 <= time.time() - min(times)/1e6 <= 1:
        raise ValueError('Camera exposures are stale or unsynchronized')
    if wrists:
        attach_wrists(backend.config.root, observation, images, wrists)
    # The host keeps the original RGB bytes for metered inspections by capture ID.
    # Record practice evidence at its durable destination during normal capture.
    # A later worker can read it after the session workspace has been archived.
    cycle = getattr(campaign, 'cycle', None)
    root = campaign.review_directory(cycle) if cycle and cycle['kind'] == 'practice' else backend.config.root
    folder = view_folder(root, observation['observation_id'])
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, image in zip(cameras, images, strict=True):
        (folder / (name+'.jpg')).write_bytes(base64.b64decode(image['data'], validate=True))
    write_private_json(folder/'capture.json', observation)
    return min(times)/1e6


def view_folder(root, ident):
    return root/'towel-observations'/hashlib.sha256(ident.encode()).hexdigest()


def inspection_roots(campaign, session_root):
    cycle = campaign.cycle
    if cycle and cycle['kind'] == 'practice':
        yield campaign.review_directory(cycle)
    yield session_root
    for row in reversed(campaign.data['cycles']):
        if row is not cycle and row['session'] == campaign.session and row['kind'] == 'practice':
            yield campaign.review_directory(row)


def _read_saved_views(roots, ident, selected):
    for root in roots:
        folder = view_folder(root, ident)
        try:
            observation = json.loads((folder/'capture.json').read_text())
        except FileNotFoundError:
            continue
        break
    else:
        raise ValueError(f'Unknown saved observation: {ident}')
    cameras = observation['cameras']
    selected = list(cameras) if selected is None else selected
    if (observation['observation_id'] != ident or not isinstance(selected, list) or not 1 <= len(selected) <= 3
            or len(set(selected)) != len(selected) or set(selected) - cameras.keys()):
        raise ValueError('Unknown or mismatched capture or cameras')
    observation['cameras'] = {k: cameras[k] for k in selected}
    views = [dict(mimeType='image/jpeg', data=base64.b64encode((folder/(k+'.jpg')).read_bytes()).decode('ascii'))
             for k in selected]
    return observation, views


def saved_views(root, ident, selected, compare_ident=None):
    """Resolve each capture from one host root or an ordered iterable of roots."""
    roots = (root,) if isinstance(root, Path) else tuple(root)
    if compare_ident is None:
        return _read_saved_views(roots, ident, selected)
    if ident == compare_ident:
        raise ValueError('Select two distinct observations for comparison')
    selected = ['right_arm'] if selected is None else selected
    if len(selected) != 1:
        raise ValueError('Select one camera for comparison (at most three views total)')
    camera, = selected
    cameras, views = {}, []
    for phase, capture_id in [('before', ident), ('after', compare_ident)]:
        observation, images = _read_saved_views(roots, capture_id, selected)
        cameras[f'{phase}:{camera}'] = observation['cameras'][camera]
        views.extend(images)
    return dict(observation_id=f'{ident}/{compare_ident}', cameras=cameras), views
