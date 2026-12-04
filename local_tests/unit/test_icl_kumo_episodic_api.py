"""Offline episodic inference and the Evo RPC boundary. No robot connection is needed."""
from unittest.mock import Mock

import numpy as np
import pytest

from auto_research_agent.api import icl_proprio as api
from auto_research_agent.api.evo import Evo, EvoActionFailed
from services.evo_v3.backend import BY_NAME, validate_value


def jaw_close(offset=0.):
    return [dict(stamp_s=t, position_rad=offset + t / 4., command_rad=.1 + t,
                 effort_nm=.15 + t**2) for t in (0., .05, .1, .16, .2, .25, .32)]


def contact_window():
    return [dict(stamp_s=t, pos_m=np.array([.1 + t**2, t, .4 - t / 20.]),
                 vel_m_s=np.array([2 * t, 1., -.05]),
                 wrench_base=np.array([t * 8 if t < .16 else .1, t, -3 - 10*t, t, -t, 2*t]),
                 tau_res_nm=(1 + np.arange(7)) * t, q_err_m=np.array([t**2, t, -2*t]),
                 z_score=4*t) for t in (0., .05, .1, .15, .2)]


@pytest.mark.parametrize("rotation", [
    np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]]),  # -Z to +X
    np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]]) / 3.,
])
def test_normal_projection_is_rotation_invariant(rotation):
    axis = np.array([0., 0., -1.])
    window = contact_window()
    feat = api.extract_contact_features(window, normal_axis=axis)
    assert tuple(feat) == api.CONTACT_FEATURES and len(feat) == 19
    assert feat["fz"] == pytest.approx(2.)
    assert feat["dfz100"] == pytest.approx(10.)
    assert feat["stiffness_slope"] == pytest.approx(200.)
    assert feat["palm_vz"] == pytest.approx(.05) and feat["fxy_drop"] > .7
    for s in window:
        for key in ("pos_m", "vel_m_s", "q_err_m"):
            s[key] = rotation @ s[key]
        w = s["wrench_base"].reshape(2, 3)
        s["wrench_base"] = (w @ rotation.T).flatten()
    assert api.extract_contact_features(window, normal_axis=rotation @ axis) == pytest.approx(feat)
    with pytest.raises(ValueError, match="normal_axis"):
        api.extract_contact_features(window, normal_axis=[0, 0, 0])


def test_contact_reference_handles_bias_and_existing_contact():
    window = contact_window()
    for s in window:
        s["wrench_base"] += [11., -8., 4., .1, .2, .3]
        s["tau_res_nm"] += np.arange(1., 8.)
    assert api.extract_contact_features(window) == pytest.approx(api.extract_contact_features(contact_window()))
    # A sliding window starts after contact. Keep the earlier free-space zero.
    last = [window[-1]]
    feat = api.extract_contact_features(last, free_space_reference=window[0])
    assert feat["fz"] == pytest.approx(-2.)
    assert feat["tau_res_6"] == pytest.approx(1.4)
    r = api.KumoProprioReasoner()
    r._predict = Mock(return_value={"probs": dict.fromkeys(api.CONTACT_CLASSES, .25)})
    r.classify_contact_regime(last, free_space_reference=window[0])
    assert r._predict.call_args.args[2] == pytest.approx([feat[k] for k in api.CONTACT_FEATURES])
    with pytest.raises(ValueError, match="raw contact"):
        r.classify_contact_regime(feat, free_space_reference=window[0])


def test_phase3_class_mapping():
    assert tuple(map(api.jaw_class, ("empty_air", "seated_empty", "cloth_pinch", "thick_bite"))) == api.JAW_CLASSES
    assert tuple(map(api.contact_class, ("free_space", "soft_cloth", "rigid_table", "slip"))) == api.CONTACT_CLASSES


STOP = dict(side="left", normal_base=[0, 0, -1], max_normal_n=3., min_z_score=2., debounce_ticks=3)
SOURCE = dict(kind="micro_dynamics", range_n=[0, 10], max_uncertainty_n=2., on_n=2., off_n=1.)
SLIDE = dict(side="left", setup="pad", inward_base=[0, 0, -1], travel_m=.01, duration_s=1., target_n=3.)
BODY = dict(waypoints=(dict(targets={"left_joint3": .15}, duration_s=2.),
                       dict(targets={"left_joint3": .25, "right_joint3": .1}, duration_s=.5)))


@pytest.mark.parametrize("name, args, enabled, disabled", [
    ("move_body", BODY,
     dict(contact_stop=STOP, sag_compensation=True), dict(contact_stop=None, sag_compensation=False)),
    ("follow_path", dict(frame="base_link", waypoints=[{"duration_s": 1}]),
     dict(contact_stop=STOP, sag_compensation=True), dict(contact_stop=None, sag_compensation=False)),
    ("move_eef", dict(frame="base_link", left={"position": [0, 0, 1], "quaternion_xyzw": [0, 0, 0, 1]}),
     dict(sag_compensation=True), dict(sag_compensation=None)),
    ("move_pair", dict(frame="base_link", waypoints=[dict(duration_s=1, midpoint=[0, 0, 1],
         separation=[0, .2, 0], left_quaternion_xyzw=[0, 0, 0, 1], right_quaternion_xyzw=[0, 0, 0, 1])]),
     dict(sag_compensation=True), dict(sag_compensation=False)),
    ("normal_slide", SLIDE, dict(force_source=SOURCE), dict(force_source=None)),
    ("normal_slide", SLIDE, dict(force_source={"kind": "linear_calibration"}), {}),
])
def test_rpc_payload_and_verified_stop(name, args, enabled, disabled):
    result = dict(state="succeeded", reason="contact_detected", physical_stop_verified=True)
    ctx = Mock()
    def dispatch(tool, **kw):
        validate_value(kw, BY_NAME[tool]["inputSchema"])
        if tool == "evo_action_status":
            return result
        return {"valid": True} if tool == "evo_preview" else {"action_id": "offline-action"}
    ctx.value.side_effect = dispatch
    method = getattr(Evo(ctx), name)
    for options, sent in (({}, {}), (disabled, {}), (enabled, enabled)):
        assert method(**args, **options, preview=True, wait_timeout_s=1) == result
        preview, motion, status = ctx.value.call_args_list[-3:]
        assert preview.args == ("evo_preview",) and preview.kwargs == {"action": {"kind": name, **args, **sent}}
        assert motion.args == ("evo_" + name,) and motion.kwargs == args | sent
        assert status.args == ("evo_action_status",) and status.kwargs == {"action_id": "offline-action"}
    result["physical_stop_verified"] = False
    with pytest.raises(EvoActionFailed):
        method(**args, **enabled)


@pytest.mark.parametrize("option, value", [
    ("sag_compensation", 1),
    ("contact_stop", True), ("contact_stop", STOP | {"side": "both"}),
    ("contact_stop", STOP | {"normal_base": [0, 0, 0]}), ("contact_stop", STOP | {"max_normal_n": float("nan")}),
    ("contact_stop", STOP | {"debounce_ticks": False}), ("contact_stop", STOP | {"normal_base": [1, 0]}),
    ("force_source", "micro_dynamics"), ("force_source", {"kind": "micro_dynamics"}),
    ("force_source", SOURCE | {"range_n": [0]}), ("force_source", SOURCE | {"off_n": 2.}),
])
def test_invalid_options_fail_before_rpc(option, value):
    ctx = Mock()
    evo = Evo(ctx)
    if option == "force_source":
        motions = [(evo.normal_slide, SLIDE)]
    else:
        motions = [(evo.follow_path, dict(frame="base_link", waypoints=[])),
                   (evo.move_body, BODY)]
    for method, args in motions:
        with pytest.raises(ValueError, match=option):
            method(**args, **{option: value})
    ctx.value.assert_not_called()


@pytest.mark.parametrize("duration", [False, .099, 29.901, float("nan"), float("inf"), "1"])
def test_invalid_later_segment_blocks_preview_and_motion(duration):
    ctx = Mock()
    points = [BODY["waypoints"][0], dict(targets={"right_joint4": .1}, duration_s=duration)]
    with pytest.raises(ValueError, match=r"waypoints\[1\].duration_s"):
        Evo(ctx).move_body(waypoints=points, preview=True)
    ctx.value.assert_not_called()


def test_move_body_rejects_legacy_arguments():
    ctx = Mock()
    evo = Evo(ctx)
    with pytest.raises(TypeError):
        evo.move_body({"left_joint3": .15}, 2.)
    with pytest.raises(ValueError, match="waypoints"):
        evo.move_body(**BODY, duration_s=2.)
    ctx.value.assert_not_called()
