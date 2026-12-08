"""Attach station wrist camera exposures to a native head-only observation."""
import base64
import hashlib
import json
from pathlib import Path
import time

from rax.json_io import write_private_json
from rax.robots.evo_v4.wrist_captures import attach_wrist_frames, read_paired_wrists
from rax.service.vision_files import open_image


def paired_wrists(devices, head_us):
    return read_paired_wrists(devices, head_us, clock=time)


def attach_wrists(root, observation, wrists):
    workspace = root/'agent-workspace'
    folder = workspace/'runtime'/'frames'/observation['frame_id']
    # The policy journals each pair. Keep just the latest pair in the handoff.
    handoff = workspace/'runtime'/'towel-wrists'
    attach_wrist_frames(
        workspace,
        folder,
        observation,
        None,
        wrists,
        handoff_dir=handoff,
        include_evr_snapshot=True,
        write_meta=True,
    )


def capture(backend, campaign, observation, floor=None):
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
        fresh, _ = backend.call('evo_observe', {'include_images': False})
        observation.clear()
        observation.update(fresh)
    if cameras.keys() | wrists.keys() != {'base', 'left_arm', 'right_arm'}:
        raise ValueError('A campaign observation needs head and both wrist views')
    if max(times) - min(times) > 100_000 or not 0 <= time.time() - min(times)/1e6 <= 1:
        raise ValueError('Camera exposures are stale or unsynchronized')
    if wrists:
        attach_wrists(backend.config.root, observation, wrists)
    # The host keeps the original RGB bytes for metered inspections by capture ID.
    # Record practice evidence at its durable destination during normal capture.
    # A later worker can read it after the session workspace has been archived.
    cycle = getattr(campaign, 'cycle', None)
    root = campaign.review_directory(cycle) if cycle and cycle['kind'] == 'practice' else backend.config.root
    folder = view_folder(root, observation['observation_id'])
    workspace = backend.config.root/'agent-workspace'
    originals = {}
    for name, camera in cameras.items():
        with open_image(workspace, workspace/camera['path']) as image:
            original = image.read(camera['rgb_bytes'] + 1)
        if len(original) != camera['rgb_bytes'] or hashlib.sha256(original).hexdigest() != camera['rgb_sha256']:
            raise ValueError(f'Camera image changed before archival: {name}')
        originals[name] = original
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, original in originals.items():
        (folder / (name+'.jpg')).write_bytes(original)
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
