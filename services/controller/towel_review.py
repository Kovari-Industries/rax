"""Asynchronous, at-most-once visual review of closed towel cycles."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from services.json_io import write_private_json
from . import sol
from .towel_views import saved_views

DEADLINE_S = 20
PROJECT = Path(__file__).resolve().parents[2]


def question(fold, reset):
    """Use one camera. Material motion requires two exposures of the same view."""
    for evidence in (fold, reset):
        mismatch = evidence.get('contradiction')
        if not mismatch or not mismatch.get('after'):
            continue
        phase = mismatch['phase']
        wrist = 'left_arm' if mismatch.get('side') == 'right' else 'right_arm'
        before = mismatch.get('before')
        effect = mismatch.get('effect')
        if effect in ('closure_unconfirmed', 'jaw_opening_unconfirmed'):
            before = None
            name, camera = ('Are the jaw pads closed?' if effect == 'closure_unconfirmed'
                            else 'Are the jaw pads open?'), wrist
        elif phase == 'withdraw':
            before = None
            name, camera = 'Are both pads clear of the towel?', 'base'
        elif phase == 'reset':
            name, camera = 'Did the towel move toward the requested flat start?', 'base'
        elif phase in ('inspect', 'carry', 'release'):
            name, camera = 'Did the moving hem reach the stationary hem?', 'base'
        elif before:
            name, camera = 'Did the same cloth edge move with the gripping jaw?', wrist
        else:
            name, camera = 'Is the cloth edge between the jaw pads?', wrist
        ids = list(dict.fromkeys(filter(None, (before, mismatch['after']))))
        return dict(category='contradiction', name=name, camera=camera, observations=ids)
    if fold.get('release_verdict') == 'hem_followed_pad':
        for window in fold.get('release_windows', {}).values():
            if (window.get('peak_rise_m') or 0) > .005 and window.get('first') and window.get('last'):
                baseline = fold['release_windows'].get('release', window)['first']
                peak = window.get('peak_observation', window['last'])
                return dict(category='contradiction', name='Did the moving hem rise with a withdrawing pad?',
                            camera='base', observations=list(dict.fromkeys((baseline, peak))))
    if fold.get('observation_id') and fold.get('outcome') == 'folded':
        return dict(category='audit', name='Do the towel halves overlap with both hands clear?',
                    camera='base', observations=[fold['observation_id']])


def select(cycles, seed):
    """One slot per ten development starts. Every second slot is a success audit."""
    practice = [c for c in cycles if c['kind'] == 'practice']
    slots = len(practice) // 10
    used = {c['review_slot'] for c in practice if 'review_slot' in c}
    if len(used) >= slots:
        return None
    pool = [c for c in practice if c.get('question') and 'end' in c and 'review_slot' not in c]
    audits = [c for c in pool if c['fold'] == c['reset'] == 'confirmed' and c.get('autonomous') and c['question']['category'] == 'audit']
    conflicts = [c for c in pool if c['question']['category'] == 'contradiction']
    for slot in range(1, slots + 1):
        if slot in used:
            continue
        choices = (conflicts or audits) if slot % 2 else audits
        if choices:
            return slot, min(choices, key=lambda c: hashlib.sha256(f"{seed}/{c['key']}".encode()).digest())


def launch(directory):
    # The worker has no robot socket and can finish after the session exits.
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'CODEX_HOME', 'LANG', 'SSL_CERT_FILE',
                                      'HTTPS_PROXY', 'HTTP_PROXY', 'NO_PROXY') if k in os.environ}
    subprocess.Popen([sys.executable, '-m', 'services.controller.towel_review', str(directory)], cwd=PROJECT, env=env,
                     start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL)


def answer(directory, deadline):
    spec = json.loads((directory/'job.json').read_text())
    first, *later = spec['observations']
    obs, views = saved_views(directory, first, [spec['camera']], later[0] if later else None)
    result = sol.inspect(None, obs, views, [spec['name']], deadline=deadline)
    return dict(outcome=result['data']['checks'][0]['verdict'], answer=result['data']['checks'][0],
                provider_service_tier=result['provider_service_tier'], usage=result['usage'])


def invoke(directory, deadline):
    # The supervisor can stop input decoding and CLI startup, including descendants.
    process = subprocess.Popen([sys.executable, '-m', 'services.controller.towel_review', str(directory),
                                '--answer-before', str(deadline)], cwd=PROJECT, start_new_session=True,
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        out, err = process.communicate(timeout=max(0., deadline-time.monotonic()))
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise
    if process.returncode == 124:
        raise TimeoutError('visual review deadline')
    if process.returncode:
        raise RuntimeError(err[-600:])
    return json.loads(out)


def work(directory, *, invoke_fn=invoke, clock=time.monotonic):
    with (directory/'worker.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        picked = clock()
        result_path = directory/'result.json'
        if result_path.exists():
            return
        claim = directory/'claim.json'
        if claim.exists():
            record = json.loads(claim.read_text())
            elapsed = max(0., time.time()-record['picked_at'])
            record.update(outcome='timed_out' if elapsed >= DEADLINE_S else 'interrupted', duration_s=elapsed)
        else:
            record = dict(picked_at=time.time(), model=sol.MODEL, reasoning_effort='low',
                          requested_service_tier=sol.TIER, provider_service_tier=None)
            write_private_json(claim, record)  # Permanent before any input preparation or CLI launch.
            deadline = picked + DEADLINE_S
            try:
                answer_data = invoke_fn(directory, deadline)
                if clock() >= deadline:
                    raise TimeoutError('late response')
                record.update(answer_data)
            except (TimeoutError, subprocess.TimeoutExpired):
                record.update(outcome='timed_out')
            except Exception as exc:
                record.update(outcome='error', error=str(exc)[:600])
            record['duration_s'] = clock()-picked
        write_private_json(result_path, record)
        return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--answer-before', type=float)
    args = parser.parse_args()
    if args.answer_before is None:
        work(args.directory)
    else:
        try:
            print(json.dumps(answer(args.directory, args.answer_before)))
        except (TimeoutError, subprocess.TimeoutExpired):
            sys.exit(124)
