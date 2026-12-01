"""Run a complete ideal-tracking fold without a socket, and exercise the recorded failure modes."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import evo_pixel_fold as runner
from api.towel_pixel_policy import Policy, JOINTS, JAWS, arguments
from api.towel_fold_geometry import GeometryFold, localize


def test_metric_fold_with_two_material_points_and_relative_joints():
    jaws = {s: {"open": -0.45, "close": -0.025} for s in ("left", "right")}
    candidate = GeometryFold(jaws)
    q = {k: 0.0 for k in JOINTS + JAWS}
    corners = {}
    held = {}
    for arm, y in (("left", 0.12), ("right", -0.12)):
        for k, v in enumerate((0.375, y, 0.75), 1):
            q[f"{arm}_joint{k}"] = v
        corners["near_" + arm] = np.array([0.4, y, 0.7])
        corners["far_" + arm] = np.array([0.6, y, 0.7])

    def fk(positions):
        return {
            s + "_palm": dict(
                position=[positions[f"{s}_joint{i}"] for i in (1, 2, 3)],
                quaternion_xyzw=[0, 0, 0, 1],
            )
            for s in jaws
        }

    def frame(t):
        points = {k: v.copy() for k, v in corners.items()}
        points["table"] = [0.38, 0, 0.7]
        for s in jaws:
            tip = np.array(fk(q)[s + "_palm"]["position"])
            points[s + "_tip"] = tip
            points[s + "_upper"] = tip + [-0.032, 0, 0.003]
            if s in held:
                points["near_" + s] = tip + held[s]
        outline = [[0, 100], [100, 100], [100, 0], [0, 0]]
        if candidate.initial and candidate.phase >= candidate.steps.index(("pair", "withdraw")):
            outline = [[0, 50], [100, 50], [100, 0], [0, 0]]
        return dict(
            id=str(t),
            capture_us=t * 300_000,
            positions=q.copy(),
            points=points,
            outline=outline,
            contact={s: bool(abs(points[s + "_tip"][2] - 0.7) < 0.002) for s in jaws},
        )

    trace = []
    for t in range(1, 600, 2):
        before = frame(t)
        proposal = candidate.predict(before, fk)
        if proposal["outcome"] == "folded":
            assert proposal["max_corner_gap_m"] < 0.03
            break
        if proposal["outcome"] == "observe_next":
            continue
        assert proposal["outcome"] == "propose", proposal
        action, side = proposal["action"], proposal["side"]
        candidate.on_action_issued(proposal, before, str(t))
        trace.append((side, proposal["phase"]))
        request = arguments(action, q)
        if action["tool"] == "evo_move_joints":
            q.update(request["targets"])
        else:
            q[side + "_finger_joint1"] = request["position_rad"]
            if request["retain"]:
                held[side] = before["points"]["near_" + side] - before["points"][side + "_tip"]
            elif side in held:
                corners["near_" + side] = before["points"]["near_" + side].copy()
                corners["near_" + side][2] = 0.7
                del held[side]
        result = dict(action_id=str(t), state="succeeded", physical_stop_verified=True)
        assert candidate.on_result(frame(t + 1), result) == "achieved"
    else:
        pytest.fail("ideal-tracking fold failed to terminate")
    assert all(
        (arm, phase) in trace
        for arm in jaws
        for phase in ("seat", "insert", "close", "lift", "pull", "release")
    )
    assert ("pair", "carry") in trace and ("pair", "withdraw") in trace


def test_open_and_retention_use_current_observation():
    candidate = Policy([])
    s = dict(
        id="a",
        capture_us=1,
        serials={},
        positions={k: 0.0 for k in JOINTS + JAWS},
        left_stitch=dict(gap_px=22.0, tip_y_px=138.0, stitch_y_px=160.0),
    )
    after = dict(s, id="b", capture_us=2)
    result = dict(state="succeeded", physical_stop_verified=True)
    action = dict(tool="evo_set_grip", arguments=dict(side="left", position_rad=-0.2, retain=False))
    assert candidate.evaluate("left.open", s, after, action, result) == "jaw_opening_unconfirmed"
    assert (
        candidate.evaluate("left.pull", s, after, dict(tool="evo_move_joints"), result)
        == "grasp_unconfirmed_before_motion"
    )
    candidate.index = 6
    candidate.initial_outline = []
    assert candidate.predict(s)["outcome"] == "grasp_unconfirmed_before_pull"
    candidate.reset()
    assert candidate.index == 0 and not candidate.issued


def test_approach_uses_measured_progress_and_rejoins_midway():
    def observed(t, **angles):
        return dict(
            id=str(t),
            capture_us=t,
            positions={**dict.fromkeys(JOINTS + JAWS, 0.0), **angles},
            outline=[[0, 1], [1, 1], [1, 0], [0, 0]],
            serials={"right": "R", "left": "L"},
            right=[10],
            right_depth=[300],
        )

    start = observed(1)
    raised = observed(2, left_joint4=0.36)
    side = observed(3, left_joint4=0.36, right_joint4=-0.31)
    route = [
        dict(
            before=start,
            after=raised,
            arm="left",
            joints=["left_joint4"],
            name="raise",
            action_id="a",
        ),
        dict(
            before=raised,
            after=side,
            arm="right",
            joints=["right_joint4"],
            name="view",
            action_id="b",
        ),
    ]
    candidate = Policy([], route)
    proposal = candidate.predict(start)
    assert proposal["action"]["deltas_rad"] == {"left_joint4": pytest.approx(0.14)}
    candidate.on_action_issued(proposal, start, "1")
    timeout = dict(
        action_id="1", state="failed", reason="target tracking timeout", physical_stop_verified=True
    )
    assert candidate.on_result(observed(4, left_joint4=0.095), timeout) == "achieved"
    candidate.reset()
    close_to_first = observed(5, left_joint4=0.28)
    candidate.on_action_issued(candidate.predict(close_to_first), close_to_first, "1")
    assert (
        candidate.on_result(dict(close_to_first, id="6", capture_us=6), timeout)
        == "waypoint_skipped_no_progress"
    )
    assert candidate.predict(dict(close_to_first, id="7", capture_us=7))["waypoint"] == "view"
    candidate.reset()
    candidate.on_action_issued(candidate.predict(start), start, "1")
    assert (
        candidate.on_result(dict(start, id="2", capture_us=2), timeout)
        == "approach_progress_unconfirmed"
    )
    candidate.reset()
    midway = observed(5, left_joint4=0.36, right_joint4=-0.17, right_joint7=0.08)
    proposal = candidate.predict(midway)
    assert proposal["waypoint"] == "view"
    assert proposal["action"]["deltas_rad"] == {"right_joint4": pytest.approx(-0.14)}
    candidate.on_action_issued(proposal, midway, "1")
    assert (
        candidate.on_result(dict(midway, id="6", capture_us=6), timeout)
        == "approach_progress_unconfirmed"
    )
    candidate.reset()
    decision = candidate.predict(dict(side, right_depth=[800]))
    assert decision["outcome"] == "observe_next" and decision["side_depth_rmse_mm"] == 500


def test_pickup_open_uses_recorded_aperture_and_measured_jaw_travel():
    def frame(t, angle):
        return dict(
            id=str(t),
            capture_us=t,
            outline=[],
            serials={"right": "R", "left": "L"},
            positions={"left_finger_joint1": angle},
        )

    closure = dict(
        id="retained",
        phase="left.close",
        effect="achieved",
        action={"arguments": {"retain": True}},
        before=frame(1, -0.33),
        after=frame(2, -0.06),
    )
    candidate = Policy([closure])
    candidate.index = 1
    before = frame(3, -0.125)
    decision = candidate.predict(before)
    assert decision["action"]["arguments"]["position_rad"] == pytest.approx(-0.175)
    candidate.on_action_issued(decision, before, "jaw-1")
    result = dict(
        state="failed",
        reason="target tracking timeout",
        action_id="jaw-1",
        physical_stop_verified=True,
    )
    assert candidate.on_result(frame(4, -0.16), result) == "achieved"
    assert candidate.index == 1
    next_frame = frame(5, -0.16)
    candidate.on_action_issued(candidate.predict(next_frame), next_frame, "jaw-2")
    assert (
        candidate.on_result(frame(6, -0.1601), dict(result, action_id="jaw-2"))
        == "jaw_opening_unconfirmed"
    )
    assert candidate.predict(frame(7, -0.1601))["outcome"] == "jaw_opening_unconfirmed"
    candidate.reset()
    candidate.index = 1
    assert candidate.predict(frame(8, -0.34))["outcome"] == "observe_next"
    assert candidate.index == 2


def test_patch_localization_checks_depth_and_ambiguity():
    rng = np.random.default_rng(7)
    image = np.zeros((100, 150), np.uint8)
    patch = rng.integers(0, 255, (17, 17), dtype=np.uint8)
    image[42:59, 67:84] = patch
    meta = dict(width=150, height=100, k=[100, 0, 75, 0, 100, 50, 0, 0, 1], distortion=[0] * 5)
    depth = np.full(image.shape, 0.4)
    pose = dict(position=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1])
    mount = dict(translation=[0, 0, 0], rotation=[0, 0, 0, 1])

    def locate():
        return localize(image, depth, meta, patch, pose, mount)

    assert np.allclose(locate(), [0, 0, 0.4])
    depth[50, 75] = 0.0
    assert locate() is None
    depth[:] = 0.4
    image[2:19, 2:19] = patch
    assert locate() is None


def test_shadow_and_replay_cannot_issue_unlogged_predictions(tmp_path, monkeypatch):
    """The run and replay entry points share predict. Shadow never calls motion."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    now_ns = 2_000_000_000
    wall_ns = 1_700_000_000_000_000_000
    monkeypatch.setattr(runner, "time", SimpleNamespace(
        time_ns=lambda: wall_ns, monotonic_ns=lambda: now_ns,
    ))
    obs = dict(
        id="head1",
        capture_us=(wall_ns - 100_000_000) // 1000,
        serials={"left": "L", "right": "R"},
        positions={k: 0.0 for k in JOINTS + JAWS},
        outline=[[0, 10], [10, 10], [10, 0], [0, 0]],
        left_stitch=None,
        hashes={},
    )
    obs["body_positions"] = {**obs["positions"], "carriage_joint": 0.0}
    for name in ("head", "left", "right", "left_depth", "right_depth"):
        obs[name] = [2, 3, 4]
    action = dict(tool="evo_move_joints", deltas_rad={"left_joint4": 0.012})
    train = dict(
        id="test", phase="left.approach", effect="achieved", before=obs, after=obs, action=action
    )
    bundle = tmp_path / "policy.json"
    runner.save(
        bundle,
        dict(
            schema="rax.towel-pixel-fold/1", source=runner.signature(), examples=[train], station={}
        ),
    )
    monkeypatch.setattr(runner, "features", lambda *_: obs)
    context = MagicMock()
    ctx = context.return_value.__enter__.return_value
    ctx.value.return_value = {"observation_id": "head1"}
    monkeypatch.setattr(runner, "Context", context)
    wrists = {side: {"capture_ns": now_ns - 100_000_000} for side in ("left", "right")}
    monkeypatch.setattr(runner, "record_wrist_pair", lambda *args, **kw: wrists)
    args = SimpleNamespace(
        bundle=bundle,
        workspace=tmp_path,
        left=None,
        right=None,
        output=tmp_path / "trial",
        execute=False,
    )
    proposal = runner.live(args)
    assert proposal["outcome"] == "propose"
    assert [call.args[0] for call in ctx.value.call_args_list] == ["evo_history", "evo_observe"]
    context.reset_mock()
    runner.replay(bundle, args.output, tmp_path / "review.json")
    assert runner.read(tmp_path / "review.json")["steps"][0]["outcome"] == "unissued"
    context.assert_not_called()

    def native_refusal(tool, **kwargs):
        if tool == "evo_history":
            return {"recording": "/operator/recordings/evo-run"}
        if tool == "evo_observe":
            return {"observation_id": "head1"}
        if tool == "evo_status":
            return dict(
                owner=None,
                armed=False,
                recording=True,
                feedback_fresh=True,
                state={"positions": {**obs["body_positions"], "left_joint4": 0.01}},
            )
        if tool == "evo_preview":
            raise RuntimeError("self collision: camera mount")
        pytest.fail(f"unexpected dispatch: {tool}")

    ctx.value.side_effect = native_refusal
    refused = SimpleNamespace(**{**vars(args), "output": tmp_path / "native", "execute": True})
    assert runner.live(refused)["outcome"] == "preview_refused"
    runner.replay(bundle, refused.output, tmp_path / "native.json")
    row = runner.read(tmp_path / "native.json")["steps"][0]
    assert row["outcome"] == "preview_refused" and "camera mount" in row["reason"]

    def native_disarmed(tool, **kwargs):
        if tool == "evo_preview":
            return {"valid": True}
        if tool == "evo_move_joints":
            raise RuntimeError("operator session disarmed")
        return native_refusal(tool, **kwargs)

    ctx.value.side_effect = native_disarmed
    refused.output = tmp_path / "disarmed"
    assert runner.live(refused)["outcome"] == "dispatch_error"
    runner.replay(bundle, refused.output, tmp_path / "disarmed.json")
    row = runner.read(tmp_path / "disarmed.json")["steps"][0]
    assert row["outcome"] == "dispatch_error" and "disarmed" in row["reason"]

    def check_refusal(name, expected_stage, expected_reason, *, status_changes=None, during_preview=None):
        def native(tool, **kwargs):
            if tool == "evo_preview":
                assert expected_stage == "after_preview"
                during_preview()
                return {"valid": True}
            if tool == "evo_status":
                status = native_refusal(tool, **kwargs)
                status.update(status_changes or {})
                return status
            return native_refusal(tool, **kwargs)

        ctx.value.side_effect = native
        refused.output = tmp_path / name
        assert runner.live(refused)["outcome"] == "dispatch_refused"
        output = tmp_path / f"{name}.json"
        runner.replay(bundle, refused.output, output)
        row = runner.read(output)["steps"][0]
        assert row["outcome"] == "dispatch_refused"
        assert row["stage"] == expected_stage and expected_reason in row["reason"]

    check_refusal("stale-feedback", "before_preview", "fresh idle", status_changes={"feedback_fresh": False})
    check_refusal("pose-drift", "before_preview", "measured pose changed", status_changes={
        "state": {"positions": {**obs["body_positions"], "left_joint4": 0.4}},
    })
    wrist_capture = wrists["right"]["capture_ns"]
    wrists["right"]["capture_ns"] = now_ns - 1_100_000_000
    check_refusal("old-wrist", "before_preview", "stale or future-dated")
    wrists["right"]["capture_ns"] = wrist_capture
    head_capture = obs["capture_us"]
    obs["capture_us"] = (wall_ns - 30_000_000_000) // 1000
    check_refusal("old-head", "before_preview", "stale or future-dated")
    obs["capture_us"] = head_capture

    def expire_during_preview():
        nonlocal now_ns, wall_ns
        now_ns += 1_000_000_000
        wall_ns += 1_000_000_000

    check_refusal("slow-preview", "after_preview", "stale or future-dated", during_preview=expire_during_preview)
    now_ns -= 1_000_000_000
    wall_ns -= 1_000_000_000

    drift_status = {}
    check_refusal("pose-changed-during-preview", "after_preview", "measured pose changed",
                  status_changes=drift_status, during_preview=lambda: drift_status.update(
                      state={"positions": {**obs["body_positions"], "left_joint4": -0.015}}))

    previewed = False

    def dispatch_after_small_drift(tool, **kwargs):
        nonlocal previewed
        if tool == "evo_preview":
            previewed = True
            return {"valid": True}
        if tool == "evo_status":
            status = native_refusal(tool, **kwargs)
            if previewed:
                status["state"]["positions"]["left_joint4"] = 0.011
            return status
        if tool == "evo_move_joints":
            assert kwargs == {"targets": {"left_joint4": 0.022}}
            return {"action_id": "move1", "state": "accepted"}
        if tool == "evo_action_status":
            return {"action_id": "move1", "state": "succeeded", "physical_stop_verified": True}
        return native_refusal(tool, **kwargs)

    ctx.value.side_effect = dispatch_after_small_drift
    refused.output = tmp_path / "dispatched"
    live_result = runner.live(refused)
    assert live_result["action_id"] == "move1"
    runner.replay(bundle, refused.output, tmp_path / "dispatched.json")
    row = runner.read(tmp_path / "dispatched.json")["steps"][0]
    assert row["outcome"] == live_result["outcome"]

    data = runner.read(bundle)
    data["examples"][0]["action"]["deltas_rad"]["left_joint4"] = 0.01
    revision = tmp_path / "new.json"
    runner.save(revision, data)
    runner.replay(revision, args.output, tmp_path / "diverged.json")
    assert runner.read(tmp_path / "diverged.json")["steps"][0]["outcome"] == "proposal_diverged"
    data["approach_route"] = [
        dict(
            arm="left",
            joints=["left_joint4"],
            name="hover",
            action_id="hover-stop",
            before=obs,
            after=obs,
        )
    ]
    route_bundle = tmp_path / "route.json"
    runner.save(route_bundle, data)
    ctx.value.side_effect = lambda tool, **kwargs: (
        {"observation_id": "head1"} if tool in ("evo_history", "evo_observe") else pytest.fail(tool)
    )
    isolated = SimpleNamespace(
        **{
            **vars(args),
            "bundle": route_bundle,
            "execute": True,
            "approach_only": True,
            "output": tmp_path / "approach-only",
        }
    )
    assert runner.live(isolated)["outcome"] == "approach_complete"


def test_contact_uses_both_measured_distributions_at_similar_poses():
    from api.towel_fold_geometry import table_contact

    def sample(torque):
        return dict(q_rad=[0.0] * 7, dq_rad_s=[0.0] * 7, torque_nm=[torque] + [0.0] * 6)

    refs = [
        dict(surface=surface, sample=sample(t))
        for surface, t in (("free", 0.09), ("free", 0.1), ("table", 0.3), ("table", 0.32))
    ]
    assert table_contact(refs, sample(0.31)) is True
    assert table_contact(refs, sample(0.09)) is False
    assert table_contact(refs, dict(sample(0.31), q_rad=[1] * 7)) is None
