from unittest.mock import Mock
import pytest
from auto_research_agent.api.cloth_trial import artifacts
from auto_research_agent.api.evo_table import execute_step


def test_pose_frame_is_not_a_sam_image():
    assert list(artifacts({"frame": "base_link", "poses": {"left_palm": {}}})) == []


def test_close_requires_visible_cloth_and_records_observations(monkeypatch):
    t = Mock()
    request = dict(
        schema="evo.cloth.table-step/1",
        placement="A",
        arm="left",
        pad="fixed",
        frame=dict(observation_id="table", clock="boot"),
        phase="close",
        position_m=[0, 0, 0],
        jaw=dict(position_rad=-0.05, retain=True),
    )
    obs = dict(
        placement="A",
        arm="left",
        pad="fixed",
        observation_id="1",
        clock="boot",
        acquired_ns=1,
        delivered_ns=1,
        frame_id="table",
        cloth_between_pads=False,
    )
    called = Mock(return_value=dict(action_id="grip", physical_stop_verified=True))
    monkeypatch.setattr("auto_research_agent.api.evo_table.Evo.execute", called)
    with pytest.raises(ValueError, match="between pads"):
        execute_step(t, request, movement={"kind": "set_grip"}, observe=lambda *_: obs)
    called.assert_not_called()
    samples = iter(
        [
            dict(obs, cloth_between_pads=True),
            dict(obs, acquired_ns=2, delivered_ns=3, observation_id="2", tip_m=[0, 0, 0.001]),
        ]
    )
    report = execute_step(
        t, request, movement={"kind": "set_grip"}, observe=lambda *_: next(samples)
    )
    assert report["before"]["observation_id"] == "1"
    assert report["after"]["observation_id"] == "2"
    assert report["residual_table_m"] == [0, 0, 0.001]
    called.assert_called_once_with(
        "evo_set_grip", side="left", position_rad=-0.05, retain=True, cancelled=None
    )


def test_observed_move_ends_on_measured_contact(monkeypatch):
    from auto_research_agent.api.evo import EvoActionFailed
    from auto_research_agent.api.evo_table import move_until

    trial = Mock()
    trial.value.side_effect = [
        dict(
            armed=True,
            feedback_fresh=True,
            recording=True,
            active_action=None,
            state=dict(positions={"left_joint4": 1.0}),
        ),
        {"valid": True},
        {"action_id": "jog"},
    ]

    def wait(self, action, cancelled):
        assert cancelled()
        raise EvoActionFailed(
            dict(state="cancelled", physical_stop_verified=True, action_id=action["action_id"])
        )

    monkeypatch.setattr("auto_research_agent.api.evo_table.Evo.wait", wait)
    samples = iter(
        [
            dict(acquired_ns=i, observation_id=str(i), decision=d)
            for i, d in enumerate(["advance", "advance", "reached"])
        ]
    )
    report = move_until(trial, "left", {"left_joint4": 0.01}, lambda: next(samples))
    assert report["outcome"] == "reached" and report["result"]["physical_stop_verified"]
    assert trial.value.call_args_list[-1].args == ("evo_move_joints",)


def test_missing_view_prevents_observed_move():
    from auto_research_agent.api.evo_table import move_until

    trial = Mock()

    def lost():
        raise ValueError("depth unavailable")

    assert move_until(trial, "left", {"left_joint1": 0.01}, lost) == dict(
        outcome="unseen", dispatched=False
    )
    trial.value.assert_not_called()


def test_full_trial_log_still_stops_the_accepted_action(tmp_path, monkeypatch):
    from auto_research_agent.api.cloth_trial import TrialContext
    from auto_research_agent.api.evo_table import move_until

    context = Mock()
    context.value.side_effect = [
        {"recording": "/operator/recordings/evo-run"},
        dict(armed=True, feedback_fresh=True, recording=True, active_action=None,
             state=dict(positions={"left_joint1": 0.5})),
        {"valid": True},
        {"action_id": "slide"},
        {"state": "running"},
        {"state": "stopping"},
        {"state": "cancelled", "physical_stop_verified": True},
    ]
    trial = TrialContext(context, tmp_path / "run")
    frames = iter(range(3))

    def observe():
        i = next(frames)
        if i == 2:
            monkeypatch.setattr(trial.stream, "flush", Mock(side_effect=OSError("disk full")))
        return dict(acquired_ns=i, observation_id=str(i), decision="advance")

    try:
        with pytest.raises(RuntimeError, match="closed after an error"):
            move_until(trial, "left", {"left_joint1": 0.01}, observe)
        assert [call.args[0] for call in context.value.call_args_list] == [
            "evo_history", "evo_status", "evo_preview", "evo_move_joints",
            "evo_action_status", "evo_cancel", "evo_action_status",
        ]
        with pytest.raises(RuntimeError, match="closed after an error"):
            trial.value("evo_move_joints", targets={"left_joint1": 0.5})
    finally:
        monkeypatch.undo()
        trial.close()
