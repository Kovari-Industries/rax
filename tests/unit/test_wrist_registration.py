"""Offline registration and encoder-space integration checks."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from rax.harness.wrist_registration import WRISTS, fit_pair, refine_pairs, replay_registration
from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.client import EvoRefused

IDENTITY = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
RULES = {"left_joint7": {"scale": -1.0, "offset": 0.2}}


def scene():
    observation = {"cameras": {}}
    landmarks = {}
    points = np.array([
        [-0.3, 0.25, 0.8], [0.3, 0.25, 0.8], [0, -0.25, 0.8],
        [-0.2, 0.3, 1.3], [0.3, 0, 1.1], [-0.2, -0.2, 1.2],
        [0.05, 0.3, 0.85], [0.2, 0.2, 1.5],
    ])
    for name, sign in zip(WRISTS, (-1, 1)):
        observation["cameras"][name] = {
            "serial": f"fixture-{name}", "registered": True, "geometry_validated": True,
            "camera_to_base": IDENTITY | {"position": [0, sign * 0.21, 0]},
            "camera_in_palm": IDENTITY, "palm_link": name.replace("arm", "palm"),
        }
        landmarks[name] = {"points_base_m": (points + [0, sign * 0.01, 0]).tolist(),
                           "normal": [0, 0, 1], "origin_m": [0, 0, 0.8]}
    return observation, landmarks


def test_registration_replays_once_without_modifying_observation():
    obs, marks = scene()
    original = deepcopy(obs)
    fit = fit_pair(obs, marks)
    assert "arm_joint_calibration" not in fit
    assert all("fk_joint_map" not in dev for dev in fit["devices"].values())
    assert np.median(fit["raw_landmark_errors_after_m"]) < 0.002
    replay = replay_registration(obs, fit)
    assert original == obs
    for name in WRISTS:
        cam = replay["cameras"][name]
        assert cam["camera_in_palm"] == fit["devices"][name]["candidate_camera_in_palm"]
        assert abs(cam["camera_to_base"]["position"][1]) == pytest.approx(0.2, abs=0.003)
    with pytest.raises(ValueError, match="mount changed"):
        replay_registration(replay, fit)
    obs["cameras"]["left_arm"]["serial"] = "replacement"
    with pytest.raises(ValueError, match="identity mismatch"):
        replay_registration(obs, fit)


def test_additional_wrist_angles_constrain_plane_and_require_same_mount():
    obs, marks = scene()
    low = {"observation_id": "low", "cameras": deepcopy(obs["cameras"]), "planes": {}}
    for name, sign in zip(WRISTS, (-1, 1)):
        cam = low["cameras"][name]
        cam["camera_to_base"]["quaternion_xyzw"] = [2**-0.5, 0, 0, 2**-0.5]
        low["planes"][name] = {"normal": [0, 0, 1], "origin_m": [0, 0, 0.8 + sign * 0.01]}
    marks["additional_planes"] = [low]
    fit = fit_pair(obs, marks)
    assert fit["additional_observation_ids"] == ["low"]
    for name, sign in zip(WRISTS, (-1, 1)):
        offset = fit["devices"][name]["optical_correction"]["position"]
        assert offset[1] == pytest.approx(-sign * 0.01, abs=0.002)
    with pytest.raises(ValueError, match="distinct"):
        fit_pair(obs, marks | {"additional_planes": [low, low]})
    low["cameras"]["right_arm"]["camera_in_palm"] = IDENTITY | {"position": [0, 0.1, 0]}
    with pytest.raises(ValueError, match="mount changed"):
        fit_pair(obs, marks)
    low["cameras"]["left_arm"]["serial"] = "changed"
    with pytest.raises(ValueError, match="identity mismatch"):
        fit_pair(obs, marks)


def test_registration_rejects_degenerate_depth():
    obs, marks = scene()
    for pt in marks["left_arm"]["points_base_m"]:
        pt[2] = 1
    with pytest.raises(ValueError, match="coverage"):
        fit_pair(obs, marks)


def test_registration_rejects_legacy_maps():
    obs, marks = scene()
    candidate = fit_pair(obs, marks) | {"arm_joint_calibration": RULES}
    with pytest.raises(ValueError, match="override arm geometry"):
        replay_registration(obs, candidate)
    with pytest.raises(ValueError, match="override arm geometry"):
        refine_pairs(candidate, [])
    obs["cameras"]["left_arm"]["fk_joint_map"] = RULES
    with pytest.raises(ValueError, match="Legacy joint map"):
        fit_pair(obs, marks)


def test_shadow_rejects_offsets_before_loading_native_library(tmp_path):
    from rax.harness.shadow_check import NativeAgentModel, StationShadowContext

    model = {"arm_joint_calibration": RULES}
    with pytest.raises(ValueError, match="offset"):
        NativeAgentModel("missing.so", "robot.urdf", recorded_model=model)
    snapshot = {"root": tmp_path, "capabilities": {"model": model}, "status": {}, "observation": {}}
    with pytest.raises(ValueError, match="offset"):
        StationShadowContext(snapshot, workspace=tmp_path)
    snapshot["capabilities"] = {}
    snapshot["observation"] = {"cameras": {"left_arm": {"fk_joint_map": RULES}}}
    with pytest.raises(ValueError, match="legacy wrist"):
        StationShadowContext(snapshot, workspace=tmp_path)


def test_mounted_wrist_passes_encoder_angles_unchanged(tmp_path, monkeypatch):
    cfg = {"left": {"file": str(tmp_path/"camera.evr"), "serial": "fixture",
                    "camera_in_palm": IDENTITY}}
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"wrist_captures": cfg}))
    q = {f"left_joint{i}": 0 for i in range(1, 8)} | {"carriage_joint": 0.0, "left_joint7": 0.35}
    obs = {"cameras": {"base": {"capture_time_state": {"source_us": 5000, "positions": q}}}}
    wrists = {"left_arm": ({}, 5000, b"")}
    devices = backend.artifacts._wrist_captures["devices"]
    received = []
    def rpc(method, params, **kw):
        assert method == "fk"
        received.append(params["joints"]["left_joint7"])
        return {"poses": {"left_palm": IDENTITY}}

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    backend._result("evo_capabilities", {}, {"model": {"arm_joint_calibration": {
        "left_joint7": {"scale": -1, "offset": 0},
    }}})
    backend.artifacts._resolve_wrist_camera_to_base(obs, devices, wrists)
    assert received == [0.35]


@pytest.mark.parametrize("rule", [RULES["left_joint7"], {"scale": 2}, {"offset": False}, {"offset": float("nan")}])
def test_invalid_model_blocks_arm_geometry_and_commands_but_preserves_stop_tools(tmp_path, monkeypatch, rule):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    caps = {"model": {"arm_joint_calibration": {"left_joint7": rule}}}
    monkeypatch.setattr(backend.lease, "rpc", lambda *a, **kw: caps)
    assert backend.probe_capabilities()
    calls = []
    monkeypatch.setattr(backend, "_native_call", lambda name, args: calls.append(name) or {})
    for name, args in [
        ("evo_move_body", {"targets": {"left_joint7": 0.2}}),
        ("evo_fk", {"links": ["left_palm"]}),
        ("evo_observe", {}),
        ("evo_camera_geometry", {"camera": "left_arm", "capture_us": 1, "width": 16, "height": 12}),
    ]:
        with pytest.raises(EvoRefused, match="offset"):
            backend.call(name, args)
    for name, args in [("evo_hold", {}), ("evo_cancel", {"action_id": "action-a"}), ("evo_status", {})]:
        backend.call(name, args)
    assert calls == ["evo_hold", "evo_cancel", "evo_status"]
    backend._apply_capabilities({"model": {}})
    backend.call("evo_fk", {"links": ["left_palm"]})
    assert calls[-1] == "evo_fk"


def test_probe_failure_requires_capabilities_before_motion(tmp_path, monkeypatch):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    monkeypatch.setattr(backend.lease, "rpc", lambda *a, **kw: None)
    assert not backend.probe_capabilities()
    with pytest.raises(EvoRefused, match="without Evo capabilities"):
        backend.call("evo_move_body", {"targets": {"left_joint7": 0.2}})


def test_stationary_refinement_preserves_prior_and_checks_pose_diversity():
    obs, marks = scene()
    prior = fit_pair(obs, marks)
    before = deepcopy(prior)
    captures = []
    for i in range(2):
        cameras = replay_registration(obs, prior)["cameras"]
        points = {}
        for name, sign in zip(WRISTS, (-1, 1)):
            if i:
                cameras[name]["camera_to_base"]["quaternion_xyzw"] = [0, 0, 0.5, 3**0.5 / 2]
            points[name] = [[x, 0.004 * sign, 0.8] for x in np.linspace(-0.15, 0.15, 8)]
        captures.append(dict(observation_id=str(i), cameras=cameras, points_base_m=points))
    updated = refine_pairs(prior, captures)
    assert prior == before
    assert np.median(updated["refinement"]["after_m"]) < 0.005
    for name in WRISTS:
        replay = replay_registration(obs, updated)
        assert replay["cameras"][name]["camera_in_palm"] == updated["devices"][name]["candidate_camera_in_palm"]
    with pytest.raises(ValueError, match="distinct"):
        refine_pairs(prior, [captures[0], captures[0]])
    with pytest.raises(ValueError, match="angle"):
        refine_pairs(prior, [captures[0], dict(captures[0], observation_id="another")])
    captures[1]["cameras"]["left_arm"]["serial"] = "different"
    with pytest.raises(ValueError, match="identity"):
        refine_pairs(prior, captures)
