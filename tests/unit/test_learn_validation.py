"""Offline evidence and between-trial dispatch invariants."""
import json
from types import SimpleNamespace

import pytest

from rax.operator import cli, learn
from rax.operator.digest import _summarize_trace


def test_snapshot_joins_selected_frame_to_measured_fk_and_capture_state(tmp_path):
    evidence = tmp_path / "trial"
    frame = evidence / "frame"
    frame.mkdir(parents=True)
    (frame / "base.jpg").write_bytes(b"rgb fixture")
    event = {"event": "keyframe", "tag": "observe", "observation_id": "obs"}
    (evidence / "trace.json").write_text(json.dumps({"trace": [event]}))
    state = {"source_us": 1_000_000, "positions": {"joint": 0.2}}
    camera = {"capture_us": 1_000_010, "capture_time_state": state}
    (frame / "meta.json").write_text(json.dumps({"observation_id": "obs", "cameras": {"base": camera}}))
    def result(tool, value, cid="a"):
        return {"event": "mcp_result", "tool": tool, "time": 1, "result": json.dumps(value), "call_id": cid}
    rows = [
        result("evo_capabilities", {"robot": "fixture"}),
        result("evo_status", {"state": {**state, "source_us": 940_000}, "feedback_fresh": True}),
        {"event": "mcp_request", "tool": "evo_fk", "arguments": {}, "call_id": "a"},
        result("evo_fk", {"poses": {"left_palm": "matched"}}),
        {"event": "mcp_request", "tool": "evo_fk", "arguments": {"joints": {"joint": 1}}, "call_id": "b"},
        result("evo_fk", {"poses": {"left_palm": "hypothetical"}}, "b"),
        result("evo_observe", {"observation_id": "obs"}),
        result("evo_status", {"state": {"source_us": 3_000_000}}),
        result("evo_fk", {"poses": {"left_palm": "later"}}),
    ]
    (tmp_path / "mcp.jsonl").write_text("\n".join(map(json.dumps, rows)))
    snap = learn._build_trial_snapshot(tmp_path, evidence, [frame])
    assert json.loads((snap / "status.json").read_text())["state"] == state
    assert json.loads((snap / "fk.json").read_text())["poses"]["left_palm"] == "matched"
    camera["capture_us"] += 500_000
    (frame / "meta.json").write_text(json.dumps({"observation_id": "obs", "cameras": {"base": camera}}))
    assert learn._build_trial_snapshot(tmp_path, evidence, [frame]) is None


@pytest.mark.parametrize("validation", ["failed", "inconclusive", "passed"])
def test_learn_stops_on_validation_or_repeated_tracking(tmp_path, monkeypatch, validation):
    session = tmp_path / "session"
    session.mkdir()
    cfg = session / "operator-input.json"
    cfg.write_text("{}")
    policy = tmp_path / "policy"
    policy.mkdir()
    monkeypatch.setattr(learn, "start_shipper", lambda _: None)
    monkeypatch.setattr(learn, "_validate_revised_policy", lambda *a, **kw: {"status": validation, "ok": validation == "passed"})
    trials = []
    def runner(cmd, **kwargs):
        if "--run-policy" in cmd:
            trials.append(cmd)
            directory = session / "policy-runs" / f"run-{len(trials)}"
            directory.mkdir(parents=True)
            error = ["target tracking timeout", "stale or unavailable odometry", "pre_pull_approach_descend_tracking_timeout"][len(trials)-1]
            (directory / "result.json").write_text(json.dumps({
                "ok": False, "episodes_completed": 1, "execute": True, "outcomes": [{"error": error}],
            }))
        return SimpleNamespace(returncode=0, stdout=str(cfg) + "\n", stderr="")
    args = cli.build_parser().parse_args([
        "learn", "fold_towel", "--policy", str(policy), "--policy-execute", "--mode", "revise-between", "--trials", "4",
    ])
    summary = learn.cmd_learn(args, runner=runner)
    assert not summary["ok"]
    assert len(trials) == (3 if validation == "passed" else 1)
    reason = "repeated_tracking_failure_requires_operator_review" if validation == "passed" else f"revision_validation_{validation}"
    assert json.loads((session / "learn-summary.json").read_text())["stop_reason"] == reason


def test_physical_validation_needs_a_complete_native_preview(tmp_path, monkeypatch):
    assert learn._validate_revised_policy(tmp_path, None)["status"] == "inconclusive"
    (tmp_path / "policy.json").write_text("{}")
    (tmp_path / "snapshot.json").write_text("{}")
    monkeypatch.setattr("sdk.check.run_preflight_checks", lambda *a, **kw: {"ok": True})
    report = {"ok": True, "result": {"ok": True}, "previews": [{"valid": True}]}
    monkeypatch.setattr(learn, "_isolated_shadow", lambda *a: report)
    def validate():
        return learn._validate_revised_policy(tmp_path, tmp_path, physical=True)["status"]
    assert validate() == "inconclusive"
    report["native_model_used"] = True
    assert validate() == "passed"
    report["result"] = {"ok": False, "why": "observe_pose_preview_ok_requires_execute"}
    assert validate() == "inconclusive"
    report["result"] = {"ok": False, "why": "self collision"}
    assert validate() == "failed"


def test_preview_and_missing_fold_verification_never_count_as_goals(tmp_path):
    trace = tmp_path / "trace.json"
    for executed in (False, True):
        trace.write_text(json.dumps({"measured": {"mode": "full_quarter_fold", "execute": executed}, "trace": []}))
        summary, _ = _summarize_trace(trace, [{"summary": {"ok": True, "execute": executed}}], [])
        assert summary["goal_achieved"] is False
