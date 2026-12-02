"""Run a complete ideal-tracking fold without a socket, and exercise the recorded failure modes."""

import json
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


@pytest.fixture
def metric_scene():
    jaws = {s: {"open": -0.45, "close": -0.025} for s in runner.policy.SIDES}
    obs = dict(id="1", capture_us=1, positions=dict.fromkeys(JOINTS + JAWS, 0.0), points={},
               outline=[[0, 100], [120, 100], [120, 0], [0, 0]], contact={})
    for side, y in (("left", 0.12), ("right", -0.12)):
        for key, x, z in (("near_" + side, 0.4, 0.7), ("far_" + side, 0.6, 0.7),
                          (side + "_tip", 0.38, 0.74)):
            obs["points"][key] = np.array([x, y, z])
        obs["positions"][side + "_finger_joint1"] = jaws[side]["open"]
        obs["contact"][side] = True
    obs["points"]["table"] = np.array([0.35, 0, 0.7])
    candidate = GeometryFold(jaws, recover=True)
    candidate.predict(obs, None)
    return candidate, obs


def test_pause_preserves_released_fold_and_restarts_settling_window(metric_scene):
    candidate, obs = metric_scene
    for phase in ("withdraw", "inspect"):
        candidate.phase = candidate.steps.index(("pair", phase))
        candidate.pending = candidate.failure = candidate.inspection = object()
        candidate.resume_after_pause(obs)
        assert candidate.steps[candidate.phase] == ("pair", phase)
        assert candidate.pending is candidate.failure is candidate.inspection is candidate.recovery is None
    obs["outline"] = [[0, 50], [120, 50], [120, 0], [0, 0]]
    for s in runner.policy.SIDES:
        obs["points"]["near_" + s] = obs["points"]["far_" + s].copy()
    assert candidate.predict(obs, None)["outcome"] == "observe_next"
    obs["capture_us"] += 250_000
    obs["points"]["near_right"][0] += 0.005
    assert candidate.predict(obs, None)["outcome"] == "settling_unconfirmed"
    assert candidate.inspection[0] == obs["capture_us"]
    obs["capture_us"] += 250_000
    assert candidate.predict(obs, None)["outcome"] == "folded"


def test_recovery_checks_pending_failure_and_skips_open_jaws(metric_scene):
    candidate, obs = metric_scene
    candidate.start_recovery("retention_lost")
    candidate.pending = object()
    with pytest.raises(ValueError, match="pending"):
        candidate.predict(obs, None)
    candidate.clear_pending()
    candidate.failure = {"outcome": "unverified"}
    assert candidate.predict(obs, None) == candidate.failure
    candidate.failure = None
    obs["points"]["left_tip"][2] = np.nan
    assert candidate.predict(obs, None)["outcome"] == "invalid_landmarks"
    obs["points"]["left_tip"][2] = 0.74
    obs["positions"]["right_finger_joint1"] = -0.30
    prop = candidate.predict(obs, None)
    assert (prop["phase"], prop["side"]) == ("recover_open", "right")
    candidate.on_action_issued(prop, obs, "g")
    after = {**obs, "id": "2", "capture_us": 2,
             "positions": {**obs["positions"], "right_finger_joint1": -0.40}}
    assert candidate.on_result(after, dict(state="failed", reason="target tracking timeout",
        action_id="g", physical_stop_verified=True)) == "achieved"
    assert candidate.predict(dict(after, id="3", capture_us=3), None)["phase"] == "reacquire_flat_towel"
    assert candidate.insertion_bonus_m == 0.004


@pytest.mark.parametrize("phase", ["hover", "seat", "insert", "lift", "pull"])
def test_right_pickup_uses_live_material_point(metric_scene, monkeypatch, phase):
    candidate, obs = metric_scene
    pts = obs["points"]
    candidate.phase = candidate.steps.index(("right", phase))
    for k in ("near_right", "far_right"):
        pts[k] = pts[k] + [0.025, 0, 0]
    pts["left_tip"] = pts["near_left"].copy()
    pts["right_tip"] = pts["near_right"].copy()
    candidate.insertion_bonus_m = 0.004
    displacements = []
    def step(side, positions, tip, displacement, fk):
        displacements.append(displacement)
        return {"right_joint1": float(displacement[0])}
    monkeypatch.setattr(runner.geometry, "joint_step", step)
    assert candidate.predict(obs, None)["outcome"] == "propose"
    assert displacements[0][0] == pytest.approx(-0.020 if phase in ("seat", "hover") else 0.012,
                                                 abs=0.002)


@pytest.mark.parametrize(("height", "offset", "expected"), [
    (0.020, 0.045, "correct"), (0.020, 0.121, "alignment_unconfirmed"),
    (0.008, 0.029, "descend"), (0.008, 0.031, "cloth_supported_before_alignment")])
def test_last_carry_uses_stationary_far_corner_during_occlusion(metric_scene, monkeypatch,
                                                               height, offset, expected):
    candidate, obs = metric_scene
    candidate.phase = candidate.steps.index(("left", "release")) - 1
    pts = obs["points"]
    for s in runner.policy.SIDES:
        pts["near_" + s] = pts.pop("far_" + s) + [-offset, 0., height]
        pts[s + "_tip"] = pts["near_" + s].copy()
    targets = []
    def step(side, positions, tip, displacement, fk):
        targets.append(displacement)
        return {side + "_joint1": float(displacement[0])}
    monkeypatch.setattr(runner.geometry, "joint_step", step)
    prop = candidate.predict(obs, None)
    if expected in ("correct", "descend"):
        assert prop["outcome"] == "propose"
        np.testing.assert_allclose(targets[0], [offset, 0, 0] if expected == "correct" else [0, 0, -0.005],
                                   atol=1e-8)
    else:
        assert prop["outcome"] == expected


def test_nonmetric_pause_drops_interrupted_action():
    candidate = Policy([])
    candidate.pending = object()
    candidate.clear_pending()
    assert candidate.predict({"outline": None, "capture_us": 5}) == {"outcome": "flat_towel_unseen"}


class CampaignRobot:
    """Cartesian test fixture. Wrist FK and the grasped material follow measured joints."""
    def __init__(self, candidate, obs, fault):
        self.jaws = candidate.jaws
        self.q = obs["positions"].copy()
        self.q["carriage_joint"] = 0.3
        self.points = {k: v.tolist() for k, v in obs["points"].items() if k in runner.towel_reset.CORNERS}
        for s in self.jaws:
            self.q.update({f"{s}_joint{i}": float(p)
                           for i, p in enumerate(obs["points"][s + "_tip"], 1)})
        self.held = {}
        self.fault = fault
        self.fired = self.nudged = False
        self.slips = 0
        self.withdraw_stops = 0
        self.pause_pending = False
        self.pauses = 0
        self.phase = ""
        self.clock = 0
        self.calls = []
        self.moves = []
        self.receipt = None

    def palm(self, q, s):
        return [q[f"{s}_joint{i}"] for i in (1, 2, 3)]

    def scene(self, *args):
        self.clock += 1
        assert self.clock < 450, "runner did not terminate"
        pts = {k: v.copy() for k, v in self.points.items()}
        pts["table"] = [0.35, 0., 0.7]
        for s in self.jaws:
            tip = np.array(self.palm(self.q, s))
            pts[s + "_tip"] = tip.tolist()
            pts[s + "_upper"] = (tip + [-0.032, 0, 0.003]).tolist()
            if s in self.held:
                pts["near_" + s] = (tip + self.held[s]).tolist()
        outline = [[0, 100], [120, 100], [120, 0], [0, 0]]
        if all(abs(pts["near_" + s][0] - pts["far_" + s][0]) < 0.03 for s in self.jaws):
            outline[:2] = [[0, 50], [120, 50]]
        return dict(id=str(self.clock), capture_us=self.clock * 300_000, positions=self.q.copy(),
                    body_positions=self.q.copy(), outline=outline, points=pts,
                    contact={s: True for s in self.jaws}), {}

    def value(self, tool, **kw):
        self.calls.append((tool, kw))
        if tool == "status":
            cooldown = None
            if self.pause_pending:
                self.pause_pending = False
                self.pauses += 1
                cooldown = {"reason": "temperature"}
            return {"towel_campaign": dict(cooldown=cooldown, trial={"id": 17}, pauses_completed=self.pauses,
                                           remaining_active_s=1000)}
        if tool == "towel_checkpoint":
            assert kw["ident"] == 17
            self.phase = kw["phase"]
            return {}
        if tool == "evo_history":
            return {}
        if tool == "evo_status":
            return {"state": {"positions": self.q.copy()}}
        if tool == "evo_fk":
            return {"poses": {s + "_palm": dict(position=self.palm(kw["joints"], s),
                                                quaternion_xyzw=[0, 0, 0, 1]) for s in self.jaws}}
        if tool == "evo_preview":
            if self.fault == "scaled" and self.phase == "hover" and not self.fired:
                self.fired = True
                return dict(valid=False, reason="workspace limit")
            if self.fault == "preview" and not self.nudged and self.phase == "hover":
                if kw["action"]["kind"] == "move_joints" and abs(kw["action"]["targets"].get(
                        "left_joint3", self.q["left_joint3"]) - self.q["left_joint3"]) < 0.03:
                    return dict(valid=False, reason="workspace limit")
            return {"valid": True}
        if tool == "evo_action_status":
            return self.receipt
        if self.fault == "dispatch" and not self.nudged and self.phase == "hover" and tool == "evo_move_joints":
            raise RuntimeError("IK unreachable")
        self.moves.append((tool, kw, self.phase))
        stop = dict(state="succeeded", reason="", action_id=str(len(self.moves)), physical_stop_verified=True)
        if tool == "evo_set_grip":
            s = kw["side"]
            self.q[s + "_finger_joint1"] = kw["position_rad"]
            missed = self.fault == "first_miss" and kw["retain"] and not self.fired
            if missed:
                self.fired = True
            if kw["retain"] and s not in self.held and not missed:
                self.held[s] = np.subtract(self.points["near_" + s], self.palm(self.q, s))
            if not kw["retain"] and s in self.held:
                self.points["near_" + s] = (self.held.pop(s) + self.palm(self.q, s)).tolist()
                self.points["near_" + s][2] = 0.7
        elif tool == "evo_move_joints":
            if self.fault == "withdraw_stalls" and self.phase == "withdraw":
                self.pause_pending = True
                self.withdraw_stops += 1
                stop.update(state="cancelled", reason="temperature")
            else:
                self.q.update(kw["targets"])
            slip = (self.phase == "lift" and self.fault in ("slip", "repeat_slip") and
                    self.slips < (2 if self.fault == "repeat_slip" else 1))
            if slip or (not self.fired and self.fault in ("lift", "hover") and self.phase == self.fault):
                stop.update(state="failed", reason="target tracking timeout")
                self.fired = True
                if slip:
                    self.slips += 1
                    self.held.clear()
                    self.points["near_left"][0] += 0.025
                    # The free portion lands translated on the support.
                    for key in ("far_left", "far_right", "near_right"):
                        self.points[key][0] += 0.025
            if not self.fired and self.fault == "pause_withdraw" and self.phase == "withdraw":
                self.fired = self.pause_pending = True
                stop.update(state="cancelled", reason="temperature")
        elif tool == "evo_move_carriage":
            self.q["carriage_joint"] = kw["position_m"]
        elif tool == "evo_follow_path":
            waypoint, = kw["waypoints"]
            s = next(s for s in self.jaws if s in waypoint)
            dest = waypoint[s]["position"]
            start = self.palm(self.q, s)
            if start[2] < 0.706 and dest[2] < 0.706:
                self.nudged = True
                for p in self.points.values():
                    p[:2] = (np.array(p[:2]) + np.subtract(dest[:2], start[:2])).tolist()
            self.q.update({f"{s}_joint{i}": v for i, v in enumerate(dest, 1)})
        else:
            pytest.fail(tool)
        self.receipt = stop
        return {"action_id": stop["action_id"]}


@pytest.mark.parametrize("fault", ["preview", "dispatch", "stale", "hover", "lift", "first_miss", "slip", "repeat_slip", "pause_withdraw", "withdraw_stalls", "scaled"])
def test_campaign_recovers_and_completes_same_trial(fault, tmp_path, monkeypatch, metric_scene):
    from types import SimpleNamespace
    candidate, frame = metric_scene
    robot = CampaignRobot(candidate, frame, fault)
    # The robot and its images are synthetic. Journal persistence has separate tests.
    monkeypatch.setattr("api.trial.os.fsync", lambda fd: None)
    bundle = tmp_path / "bundle.json"
    runner.save(bundle, dict(schema="rax.towel-pixel-fold/1", source=runner.signature(),
                             station=dict(metric=dict(jaws=candidate.jaws)), examples=[]))
    args = SimpleNamespace(bundle=bundle, workspace=tmp_path, output=tmp_path/"journal", execute=True)
    def sample(trial, args, station, fk, when):
        obs, wrists = robot.scene()
        if fault in ("first_miss", "scaled"):
            runner.save(trial.directory / (when + "-features.json"), obs)
        return obs, wrists
    monkeypatch.setattr(runner, "sample_frame", sample)
    stale = []
    def check(trial, obs, wrists, *, preview_positions=None):
        if fault == "stale" and not stale and preview_positions is not None:
            stale.append(obs["id"])
            return robot.q.copy(), {}, "camera exposures are stale or future-dated"
        return robot.q.copy(), {}, None
    monkeypatch.setattr(runner, "check_dispatch", check)
    outcome = runner.live(args, robot, campaign_trial=17)
    if fault in ("preview", "dispatch"):
        assert outcome["outcome"] in ("preview_refused", "dispatch_error")
        assert not robot.nudged
        return
    if fault == "withdraw_stalls":
        assert robot.withdraw_stops == 2 and outcome["fold_verdict"] == "failed"
        assert outcome["phase_budget"]["release_withdraw"]["retry"] == 1
        return
    if fault == "repeat_slip":
        assert outcome["fold_verdict"] == "failed" and robot.slips == 2
        assert outcome["phase_budget"]["grasp"]["retry"] == 1
        return
    assert outcome["outcome"] == "folded", outcome
    assert outcome["hands_clear"] and outcome["release_verdict"] == "clear"
    assert outcome["hem_gap_m"]["mid"] is None
    for tool, args, phase in robot.moves:
        if phase == "withdraw" and tool == "evo_move_joints":
            assert len({name.split("_")[0] for name in args["targets"]}) == 1
    assert not any(k.startswith("towel_reset_") or k == "towel_start" for k, _ in robot.calls)
    if fault == "stale":
        assert stale and robot.clock > 1
        assert robot.calls.count(("towel_checkpoint", {"ident": 17, "phase": "open"})) >= 3
    if fault in ("hover", "lift", "slip"):
        assert robot.fired
    if fault == "lift":
        assert any(k == "evo_set_grip" and phase == "lift" and kw["retain"] for k, kw, phase in robot.moves)
    if fault == "first_miss":
        assert robot.fired and outcome["phase_budget"]["grasp"]["retry"] == 1
        assert outcome["contradiction"]["effect"] == "retention_unconfirmed"
    if fault in ("first_miss", "scaled"):
        calls = len(robot.calls)
        monkeypatch.setattr(runner, "features", lambda folder, when, *a: json.loads(
            (folder / (when + "-features.json")).read_text()))
        output = tmp_path / "replayed.json"
        runner.replay(bundle, tmp_path / "journal", output)
        steps = json.loads(output.read_text())["steps"]
        if fault == "first_miss":
            assert [s["retry"] for s in steps if "retry" in s] == ["retention_unconfirmed"]
        else:
            assert sum("issued_action" in s for s in steps) == 1
        assert steps[-1]["proposal"]["outcome"] == "folded", steps[-1]
        if fault == "scaled":
            changed, = (step for step in steps if "issued_action" in step)
            journal = tmp_path / "journal" / changed["step"] / "events.jsonl"
            events = [json.loads(line) for line in journal.read_text().splitlines()]
            refused = next(e for e in events if e.get("value", {}).get("valid") is False)
            refused["value"]["valid"] = True
            journal.write_text("".join(json.dumps(e) + "\n" for e in events))
            other = tmp_path / "diverged.json"
            runner.replay(bundle, tmp_path / "journal", other)
            assert json.loads(other.read_text())["steps"][-1]["outcome"] == "different_issued_action"
        assert len(robot.calls) == calls
    if fault == "slip":
        assert outcome["phase_budget"]["grasp"]["retry"] == 1
        assert sum(phase == "recover_open" for _, _, phase in robot.moves) == robot.slips
        assert robot.slips == 1
    if fault == "pause_withdraw":
        assert robot.pauses == 1
        assert sum(tool == "evo_set_grip" and kw["retain"] for tool, kw, _ in robot.moves) == 2


def test_per_step_fk_cache_includes_body_joints_and_ignores_dict_order():
    from unittest.mock import Mock
    trial = Mock()
    trial.value.return_value = {"poses": {"left_palm": {}, "right_palm": {}}}
    fk = runner.cached_fk(trial)
    q = {"left_joint1": 0.1, "carriage_joint": 0.4}
    assert fk(q) is fk(dict(reversed(q.items())))
    assert trial.value.call_count == 1
    fk(dict(q, carriage_joint=0.41))
    assert trial.value.call_count == 2


def test_joint_limit_projection_preserves_free_joint(monkeypatch):
    q = dict(left_joint1=1.0, left_joint2=0.1)
    requests = []
    def value(tool, **kw):
        if tool == "evo_preview":
            requests.append(kw["action"]["targets"])
            return dict(valid="left_joint1" not in requests[-1], reason="joint limit")
        if tool == "evo_capabilities":
            return dict(model=dict(limits={k: {"lower": -1.0, "upper": 1.0} for k in q}))
        assert tool == "evo_move_joints"
        return dict(action_id="projected")
    from types import SimpleNamespace
    monkeypatch.setattr(runner, "check_dispatch", lambda *args, **kw: (q, {}, None))
    accepted, issued = runner.issue_proposal(SimpleNamespace(value=value, annotate=lambda *a: None), {}, {},
        dict(tool="evo_move_joints", deltas_rad=dict(left_joint1=0.08, left_joint2=0.04)), True)
    assert accepted["action_id"] == "projected"
    assert issued["deltas_rad"] == {"left_joint2": pytest.approx(0.01)}
    assert len(requests) == 4


def test_nonmetric_live_drops_interrupted_wait_and_rejoins_route(tmp_path, monkeypatch):
    from types import SimpleNamespace
    q = dict.fromkeys(JOINTS + JAWS, 0.0)
    frame = dict(id="0", capture_us=0, outline=[[0, 10], [10, 10], [10, 0], [0, 0]],
                 positions=q.copy(), serials={}, right=[0], right_depth=[0])
    end = dict(frame, positions={**q, "left_joint1": 0.25})
    route = [dict(before=frame, after=end, joints=["left_joint1"], name="raise", action_id="demo")]
    bundle = tmp_path / "policy.json"
    runner.save(bundle, dict(schema="rax.towel-pixel-fold/1", source=runner.signature(), station={},
                             examples=[], approach_route=route))
    args = SimpleNamespace(bundle=bundle, workspace=tmp_path, output=tmp_path/"run", execute=True,
                           approach_only=True)
    stamp = commands = pauses = 0
    stopped = False
    def value(tool, **kw):
        nonlocal commands, stopped, pauses
        if tool == "status":
            cooldown = None
            if stopped:
                cooldown = {"reason": "thermal stop"}
                pauses += 1
                stopped = False
            return dict(towel_campaign=dict(trial={"id": 3}, cooldown=cooldown, remaining_active_s=600,
                                            pauses_completed=pauses))
        if tool == "evo_preview":
            return {"valid": True}
        if tool == "evo_move_joints":
            commands += 1
            if commands > 1:
                q.update(kw["targets"])
            return dict(action_id=str(commands))
        if tool == "evo_action_status":
            stopped = commands == 1
            return dict(action_id=kw["action_id"], state="cancelled" if stopped else "succeeded",
                        physical_stop_verified=True)
        assert tool in ("evo_history", "towel_checkpoint")
        return {}
    def sample(*args):
        nonlocal stamp
        stamp += 1
        return dict(frame, id=str(stamp), capture_us=stamp, positions=q.copy(), body_positions=q.copy()), {}
    monkeypatch.setattr(runner, "sample_frame", sample)
    monkeypatch.setattr(runner, "check_dispatch", lambda *a, **kw: (q.copy(), {}, None))
    result = runner.live(args, SimpleNamespace(value=value), campaign_trial=3)
    assert result["outcome"] == "approach_complete"
    assert commands == 3 and pauses == 1


@pytest.mark.parametrize("yaw", [0., .65, 1.4])
def test_signed_hem_gaps_follow_towel_pose_and_observe_middle_bow(yaw):
    axis = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    def point(x, y):
        return np.r_[axis @ [x, y] + [.52, -.08], .73]
    first = {edge + "_" + side: point(x, y) for edge, x in (("near", 0.), ("far", .2))
             for side, y in (("left", .1), ("right", -.1))}
    laid = dict(first, near_left=first["far_left"], near_right=first["far_right"])
    assert runner.towel_evidence.landing_gaps(first, laid) == dict(left=0., right=0., mid=None)
    laid["near_mid"] = point(.154, 0.)
    assert runner.towel_evidence.landing_gaps(first, laid)["mid"] == pytest.approx(-.046)


def test_release_peak_is_attributed_to_the_window_with_missing_middle():
    record = runner.towel_evidence.ReleaseEvidence()
    def observe(phase, ident, left):
        record.observe(phase, dict(id=ident, points=dict(near_left=[0, 0, left], near_right=[0, 0, .73])))
    observe("release", "a", .73)
    observe("release", "b", .73)
    assert record.verdict() == "release_unconfirmed"
    observe("withdraw", "c", .737)
    observe("withdraw", "d", .73)
    assert record.verdict() == "hem_followed_pad"
    assert record.windows["withdraw"]["peak_observation"] == "c"
    assert record.windows["withdraw"]["peak_rise_m"] == pytest.approx(.007)
    assert record.windows["release"]["missing_sites"] == ["mid"]


def test_retry_second_corner_preserves_observed_first_grasp(metric_scene):
    candidate, obs = metric_scene
    candidate.phase = candidate.steps.index(("right", "close"))
    pts = obs["points"]
    pts["left_tip"] = pts["near_left"].copy()
    obs["positions"]["left_finger_joint1"] = candidate.jaws["left"]["close"]
    obs["positions"]["right_finger_joint1"] = candidate.jaws["right"]["open"]
    candidate.start_recovery("insertion_unconfirmed")
    assert candidate.predict(obs, None)["phase"] == "reacquire_corner"
    assert candidate.steps[candidate.phase] == ("right", "open")
    assert candidate.holding_arms(obs) == ["left"]


def test_real_contour_counts_missing_cloth_between_aligned_corners():
    from api.towel_pixel_policy import footprint_overlap
    flat = [[0, 100], [100, 100], [100, 0], [0, 0]]
    bowed = [[0, 50], [100, 50], [100, 0], [50, 35], [0, 0]]
    assert footprint_overlap(flat, bowed) < .8

@pytest.mark.parametrize(("yaw", "tip_xy"), [(0., [.25, .2]), (.6, [.48, -.07]), (-.8, [.35, .05])])
def test_approach_travel_uses_observed_tip_and_towel_pose(metric_scene, monkeypatch, yaw, tip_xy):
    candidate, obs = metric_scene
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for key in runner.towel_reset.CORNERS:
        obs["points"][key][:2] = rot @ obs["points"][key][:2] + [.08, -.03]
    obs["points"]["left_tip"][:2] = tip_xy
    candidate.phase = candidate.steps.index(("left", "hover"))
    travel = []
    def step(side, positions, tip, displacement, fk):
        travel.append(displacement)
        return {"left_joint1": .01}
    monkeypatch.setattr(runner.geometry, "joint_step", step)
    assert candidate.predict(obs, None)["outcome"] == "propose"
    expected = obs["points"]["near_left"][:2] - .020 * rot[:, 0] - tip_xy
    np.testing.assert_allclose(travel[0][:2], expected)

def test_first_image_replay_changes_only_vision_and_stops_on_divergence(tmp_path, monkeypatch):
    import json
    bundle = tmp_path/"bundle.json"
    bundle.write_text("{}")
    class Candidate:
        def predict(self, obs):
            return dict(outcome="observe_next", pixel=obs["pixel"], position=obs["position"])
    monkeypatch.setattr(runner, "load", lambda _: (dict(station={}), Candidate()))
    monkeypatch.setattr(runner, "read_capture", lambda *args: ("first", 1, {}, {"left": "L", "right": "R"}))
    monkeypatch.setattr(runner, "wrist", lambda folder, ref: (ref, "depth"))
    def features(folder, when, station, fk, *, image_override=None):
        step = int(folder.name.split("-")[-1])
        observed = step if image_override is None else image_override["head"]
        if image_override:
            assert image_override["left"] == ("L", "depth") and image_override["right"] == ("R", "depth")
        return dict(id=str(step), pixel=observed, position=step)
    monkeypatch.setattr(runner, "features", features)
    for step in (1, 2, 3):
        directory = tmp_path/f"step-{step}"
        directory.mkdir()
        decision = dict(outcome="observe_next", pixel=step, position=step)
        event = dict(outcome="pixel_policy", note=json.dumps(dict(decision=decision)))
        (directory/"events.jsonl").write_text(json.dumps(event))
    for freeze in (False, True):
        output = tmp_path/f"report-{freeze}.json"
        runner.replay(bundle, tmp_path, output, freeze_first_vision=freeze)
        report = runner.read(output)
        if freeze:
            assert report["frozen_vision_source"] == "first"
            assert report["steps"][-1]["outcome"] == "proposal_diverged"
            assert report["steps"][-1]["proposal"] == dict(outcome="observe_next", pixel=1, position=2)
        else:
            assert len(report["steps"]) == 3


def test_occluded_corner_during_withdrawal_marks_the_release_unknown():
    record = runner.towel_evidence.ReleaseEvidence()
    pts = {f"near_{side}": [0., 0., .73] for side in ("left", "right", "mid")}
    for phase in ("release", "withdraw"):
        record.observe(phase, dict(id=phase+"-start", points=pts))
        visible = pts if phase == "release" else {k: v for k, v in pts.items() if k != "near_right"}
        record.observe(phase, dict(id=phase+"-end", points=visible))
    assert record.verdict() == "release_unconfirmed"
    assert record.windows["withdraw"]["missing_sites"] == ["right"]


def test_persistent_ambiguity_ends_after_one_extra_view(metric_scene, tmp_path, monkeypatch):
    from types import SimpleNamespace
    candidate, frame = metric_scene
    robot = CampaignRobot(candidate, frame, None)
    def occluded(*args):
        obs, wrists = robot.scene(*args)
        del obs['points']['far_left']
        return obs, wrists
    monkeypatch.setattr(runner, 'sample_frame', occluded)
    bundle = tmp_path/'bundle.json'
    runner.save(bundle, dict(schema='rax.towel-pixel-fold/1', source=runner.signature(),
                             station=dict(metric=dict(jaws=candidate.jaws)), examples=[]))
    args = SimpleNamespace(bundle=bundle, workspace=tmp_path, output=tmp_path/'trial', execute=True)
    result = runner.live(args, robot, campaign_trial=17)
    assert result['fold_verdict'] == 'unknown' and robot.clock == 2 and not robot.moves
    assert result['phase_budget']['observe']['ambiguity'] == 1


def test_phase_deadline_and_allowances_survive_reentry():
    from api.towel_phases import PhaseBudget, PhaseExpired
    now = [0.]
    budget = PhaseBudget(lambda: now[0])
    budget.enter('grasp')
    assert budget.take('retry') and budget.take('ambiguity')
    budget.enter('fold_place')
    budget.enter('grasp')
    assert not budget.take('retry') and not budget.take('ambiguity')
    now[0] = 360.
    with pytest.raises(PhaseExpired):
        budget.enter('grasp')
    budget.enter('reset')
    assert budget.remaining() == 600.
    now[0] += 599.
    budget.enter('verify_start')
    assert budget.remaining() == 1.
