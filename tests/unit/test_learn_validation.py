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
    # Older preview returns omitted the observe keyframe. Only a unique, explicit
    # preview capture is admissible, with exactly the same timestamp checks.
    (evidence / "trace.json").write_text("{}")
    result = {"measured": {"observe_preview_ok": True}, "observation_ids": ["obs"]}
    receipt = {"schema": "rax.policy-run/1", "task": "fold_towel", "execute": False, "ok": False,
               "outcomes": [{"result": result}]}
    for ids, expected in [(["obs", "other"], False), (["wrong"], False), (["obs"], True)]:
        result["observation_ids"] = ids
        (evidence / "result.json").write_text(json.dumps(receipt))
        assert bool(learn._build_trial_snapshot(tmp_path, evidence, [frame])) == expected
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


@pytest.mark.parametrize("command", ["run", "learn"])
def test_observation_launch_selects_fresh_compiled_policy_only(command, capsys):
    args = [command, "fold_towel", "--observe-only", "--dry-run"]
    if command == "learn":
        args.extend(["--trials", "1"])
    assert cli.main(args) == 0
    dry = json.loads(capsys.readouterr().out)
    start = dry.get("start_cmd") or dry["trial_cmd_template"]
    assert "--observe-only" in start and "--run-policy" in start and "--policy-execute" not in start
    assert not dry.get("revise_cmd_template")
    for forbidden in [["--policy-execute"], ["--observation-profile", "rgb-only"], ["--policy", "/tmp/other"],
                      ["--trials", "2"] if command == "learn" else ["--policy-episodes", "2"]]:
        with pytest.raises(SystemExit, match="2"):
            cli.main(args + forbidden)


def test_observation_dispatch_only_allows_ordered_previewed_arm_steps(tmp_path):
    from rax.service.dispatch import ToolDispatcher
    from rax.storage_root import PROJECT

    config = SimpleNamespace(root=tmp_path, task="fold_towel", robot="evo-v3", task_plugin=None)
    session = SimpleNamespace(config=config, audit=lambda row: None)
    spec = json.loads((PROJECT / "tasks/fold_towel/policy/policy.json").read_text())["parameters"]["observe"]
    step1, step2 = [{"targets": step, "speed_scale": spec["speed_scale"]} for step in spec["waypoints"]]
    motions = []
    blocked = ["evo_move_pair", "evo_set_grip", "evo_set_impedance", "evo_drive", "evo_hold"]
    tools = ["evo_preview", "evo_move_body", "evo_action_status", *blocked]

    def backend_call(name, args):
        if name == "evo_preview":
            return {"valid": True}, []
        if name == "evo_action_status":
            return {"state": "succeeded", "physical_stop_verified": stopped}, []
        motions.append(args)
        return {"action_id": "move"}, []

    backend = SimpleNamespace(tools=lambda: [{"name": t} for t in tools], call=backend_call)
    dispatcher = ToolDispatcher(session, backend, None, observe_only=True)

    def preview(step):
        assert not dispatcher.call("evo_preview", {"action": {"kind": "move_body", **step}}).get("isError")

    def moved(step):
        return not dispatcher.call("evo_move_body", step).get("isError")

    for name in blocked:
        assert dispatcher.call(name, {})["isError"]
    assert not moved(step1)
    preview(step2)
    assert not moved(step2)
    preview(step1)
    assert not moved({**step1, "speed_scale": 1})
    assert not moved({**step1, "targets": {**step1["targets"], "left_finger_joint1": 0}})
    assert moved(step1)
    stopped = False
    dispatcher.call("evo_action_status", {"action_id": "move"})
    preview(step2)
    assert not moved(step2)
    stopped = True
    dispatcher.call("evo_action_status", {"action_id": "move"})
    preview(step2)
    assert moved(step2)
    dispatcher.call("evo_action_status", {"action_id": "move"})
    preview(step1)
    assert not moved(step1)
    assert motions == [step1, step2]


def test_digest_surfaces_pickup_endpoint_signed_tracking_summary_and_stalls(tmp_path):
    from rax.operator.digest import build_digest

    trace_dir = tmp_path / "policy-runs" / "run-1" / "episode-001"
    trace_dir.mkdir(parents=True)
    trace_payload = {
        "measured": {"mode": "fold1_only", "execute": True, "goal_achieved": False},
        "trace": [
            {
                "event": "pickup_endpoint",
                "stage": "fold1_pickup_left_hover",
                "side": "left",
                "phase": "hover",
                "palm_error_m": 0.0085,
                "nip_error_m": 0.0092,
                "hand_clearance_m": 0.095,
                "target": {"position": [0.550, 0.150, 0.800], "quaternion_xyzw": [0, 0, 0, 1]},
                "actual_palm": [0.549, 0.151, 0.792],
                "tracking_rms_rad": 0.014,
            },
            {
                "event": "pickup_endpoint",
                "stage": "fold1_pickup_left_descend",
                "side": "left",
                "phase": "descend",
                "palm_error_m": 0.012,
                "nip_error_m": 0.013,
                "hand_clearance_m": 0.0045,
                "target": {"position": [0.550, 0.150, 0.710], "quaternion_xyzw": [0, 0, 0, 1]},
                "actual_palm": [0.548, 0.152, 0.698],
            },
            {
                "event": "pickup_action_failed",
                "stage": "fold1_pickup_right_descend",
                "receipt": {
                    "state": "failed",
                    "reason": "target tracking stalled",
                    "physical_stop_verified": True,
                    "dynamics": {"tracking_rms_rad": 0.062, "peak_effort_nm": 9.8},
                },
            },
        ],
    }
    (trace_dir / "trace.json").write_text(json.dumps(trace_payload))
    digest = build_digest(tmp_path)
    ts = digest["trace_summary"]
    trk = ts["tracking_summary"]
    assert trk["endpoint_count"] == 2
    assert trk["max_palm_error_mm"] == 12.0
    assert trk["max_nip_error_mm"] == 13.0
    assert trk["mean_delta_xyz_mm"]["left"] == [-1.5, 1.5, -10.0]
    assert trk["stalls_or_timeouts"] == 1
    assert trk["failures"][0]["reason"] == "target tracking stalled"
    assert trk["failures"][0]["tracking_rms_rad"] == 0.062
    assert ts["first_divergence"]["source"] == "pickup_action_failed"
    assert ts["first_divergence"]["reason"] == "target tracking stalled"


def test_manual_fold_pickup_requires_pickup_or_fold_preview(tmp_path):
    from rax.service.dispatch import ToolDispatcher

    config = SimpleNamespace(root=tmp_path, task="fold_towel", robot="evo-v3", task_plugin=None)
    tools = ("evo_set_grip", "evo_preview", "evo_hold", "evo_status")
    valid = False
    commands = []

    def backend_call(name, args):
        if name == "evo_preview":
            return {"valid": valid}, []
        if name == "evo_status":
            return {"last_action": {"state": "failed"}}, []
        commands.append(name)
        return {"action_id": "motion"}, []

    backend = SimpleNamespace(tools=lambda: [{"name": t} for t in tools], call=backend_call)
    dispatcher = ToolDispatcher(SimpleNamespace(config=config, audit=lambda row: None), backend, None)
    grip_r = {"side": "right", "position_rad": 0., "retain": True}
    grip_l = {"side": "left", "position_rad": 0., "retain": True}
    grip_both = {"side": "both", "position_rad": 0., "retain": True}
    path = [dict(midpoint=[x, 0., z], separation=[0, width, 0],
                 left_contact_in_palm_m=[0, 0, .05], right_contact_in_palm_m=[0, 0, .05])
            for x, z, width in ((.4, .2, .3), (.4, .02, .3), (.41, .02, .3), (.41, .06, .3),
                                (.5, .17, .3), (.6, .03, .3), (.61, .03, .33), (.61, .1, .33))]
    single_right = [{"right": {"position": [.45, -.15, .82], "quaternion_xyzw": [0, 0, 0, 1]}}]

    def preview_pair(points):
        dispatcher.call("evo_preview", {"action": {"kind": "move_pair", "frame": "base_link", "waypoints": points}})

    def preview_path(points):
        dispatcher.call("evo_preview", {"action": {"kind": "follow_path", "frame": "base_link", "waypoints": points}})

    # Unpreviewed or failed preview blocks retained grip.
    preview_pair(path)
    assert dispatcher.call("evo_set_grip", grip_r)["isError"]
    # Single-arm proof-lift / pickup follow_path unlocks only that side.
    valid = True
    preview_path(single_right)
    assert dispatcher.call("evo_set_grip", grip_l)["isError"]
    assert dispatcher.call("evo_set_grip", grip_both)["isError"]
    assert not dispatcher.call("evo_set_grip", grip_r).get("isError")
    # Paired pickup or full-fold preview unlocks both sides.
    preview_pair(path[:4])
    assert not dispatcher.call("evo_set_grip", grip_l).get("isError")
    assert not dispatcher.call("evo_set_grip", grip_both).get("isError")
    # A failed re-preview clears readiness for the covered sides.
    valid = False
    preview_pair(path)
    assert dispatcher.call("evo_set_grip", grip_r)["isError"]
    # A failed action status clears readiness; releasing (retain=False) stays permitted.
    valid = True
    preview_pair(path)
    dispatcher.call("evo_status", {})
    assert dispatcher.call("evo_set_grip", grip_r)["isError"]
    assert not dispatcher.call("evo_set_grip", dict(grip_r, retain=False)).get("isError")
    assert commands == ["evo_set_grip", "evo_set_grip", "evo_set_grip", "evo_set_grip"]
