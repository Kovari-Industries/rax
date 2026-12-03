"""Recorded evidence can change a future revision only. All model calls are fake."""
import time
import subprocess
import sys

import pytest

from services.controller import towel_review as review


def test_sampler_prioritizes_contradictions_and_reserves_random_success_audits():
    rows = [dict(id=i, key=str(i), kind='practice', end=i+1, fold='confirmed',
                 reset='confirmed', autonomous=True, question={'category':'audit'}) for i in range(1, 21)]
    rows[2].update(fold='failed', question={'category':'contradiction'})
    rows[8] = dict(id=9, key='interrupted', kind='practice', fold='unknown', reset='unknown')
    assert review.select(rows[:9], 'campaign') is None
    slot, first = review.select(rows[:10], 'campaign')
    assert slot == 1 and first == rows[2]
    first['review_slot'] = 1
    assert review.select(rows[:19], 'campaign') is None
    slot, last = review.select(rows, 'campaign')
    assert slot == 2 and last['autonomous'] and last != first and last['question']['category'] == 'audit'
    assert len({review.select(rows, str(seed))[1]['id'] for seed in range(20)}) > 1
    last['review_slot'] = 2
    assert review.select(rows, 'campaign') is None


@pytest.mark.parametrize('effect,expected', [('unknown', 'unknown'), ('late', 'timed_out'),
                                              ('timeout', 'timed_out'), ('error', 'error')])
def test_worker_records_one_attempt_and_never_retries(tmp_path, effect, expected):
    now = [70.]
    calls = []
    def fake(directory, deadline):
        assert deadline == 90. and (directory/'claim.json').is_file()
        calls.append(deadline)
        now[0] += 20.1 if effect in ('late', 'timeout') else 3.
        if effect == 'timeout':
            raise subprocess.TimeoutExpired('codex', 20)
        if effect == 'error':
            raise RuntimeError('login failed')
        return dict(outcome='unknown' if effect == 'unknown' else 'verified')
    record = review.work(tmp_path, invoke_fn=fake, clock=lambda: now[0])
    assert record['outcome'] == expected and record['duration_s'] == pytest.approx(now[0]-70.)
    assert record['provider_service_tier'] is None
    review.work(tmp_path, invoke_fn=fake)
    assert len(calls) == 1


def test_interrupted_worker_claim_is_never_launched_again(tmp_path):
    def crash(*args):
        raise SystemExit(1)
    with pytest.raises(SystemExit):
        review.work(tmp_path, invoke_fn=crash)
    assert not (tmp_path/'result.json').exists()
    result = review.work(tmp_path, invoke_fn=lambda *a: pytest.fail('second call'))
    assert result['outcome'] == 'interrupted'


def test_supervisor_deadline_includes_preparation_and_terminates_child(tmp_path, monkeypatch):
    popen = subprocess.Popen
    def slow_preparation(*args, **kwargs):
        return popen([sys.executable, '-c', 'import time;time.sleep(60)'], **kwargs)
    monkeypatch.setattr(review.subprocess, 'Popen', slow_preparation)
    monkeypatch.setattr(review, 'DEADLINE_S', .15)
    start = time.monotonic()
    result = review.work(tmp_path)
    assert result['outcome'] == 'timed_out' and .1 <= result['duration_s'] < 2
    assert time.monotonic()-start < 2


def test_question_uses_only_the_evidence_needed_for_the_named_effect():
    assert review.question({'contradiction':dict(phase='lift', effect='retention_lost', before='a', after='b')},
                           {})['observations'] == ['a', 'b']
    audit = review.question({'outcome':'folded','observation_id':'a'}, {})
    assert audit['observations'] == ['a'] and audit['camera'] == 'base'
    assert review.question({}, {}) is None

def test_unused_audit_slot_does_not_block_later_contradictions():
    rows = [dict(id=i, key=str(i), kind='practice', end=i+1, fold='failed', reset='unknown',
                 question={'category':'contradiction'}) for i in range(30)]
    rows[0]['review_slot'] = 1
    assert review.select(rows[:20], 'seed') is None
    slot, row = review.select(rows, 'seed')
    assert slot == 3 and row is not rows[0]


def test_review_uses_the_sample_that_recorded_peak_rise():
    fold = dict(release_verdict='hem_followed_pad', release_windows={
        'release': dict(first='closed', last='open', peak_rise_m=0),
        'withdraw': dict(first='begin-lift', last='settled', peak_rise_m=.007, peak_observation='hem-raised')})
    assert review.question(fold, {})['observations'] == ['closed', 'hem-raised']
