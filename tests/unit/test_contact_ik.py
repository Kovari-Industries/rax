"""Offline contact IK and Cartesian re-preview regressions."""
import copy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from sdk.contact_ik import SIDES, plan_contact_path
from sdk.evo import Evo, arm_joints, is_approach_geometry_refusal, is_ik_refusal
from sdk.geometry import rotate_vector

OFFSETS = {"left": [-.018, 0., .046], "right": [.012, 0., .043]}


def waypoint(x):
    return {**{s: {"position": [x, y, .7], "quaternion_xyzw": [0., 0., 0., 1.],
                   "orientation_tolerance_rad": [.25, .25, .25]}
               for s, y in zip(SIDES, (.2, -.2))}, "speed_scale": .3}


class Model:
    """Native preview returns solved palm FK, including wrist freedom."""
    def __init__(self):
        self.calls = []
        self.error = 0.
        self.reason = ""
        self.omit_fk = False

    def value(self, tool, **kw):
        assert tool == "evo_preview"
        self.calls.append(copy.deepcopy(kw))
        if self.reason:
            return {"valid": False, "reason": self.reason}
        action = kw["action"]
        poses = []
        for wp in action["waypoints"]:
            palms = {}
            for side in SIDES:
                target = wp[side]
                offset = OFFSETS[side]
                assert target["contact_in_palm_m"] == offset
                q = target["quaternion_xyzw"]
                pos = target["position"]
                if "orientation_tolerance_rad" in target:
                    q = Rotation.from_rotvec([0, .2 if side == "left" else -.2, 0]).as_quat().tolist()
                    pos = (np.add(pos, offset) - rotate_vector(offset, q) + [0, 0, self.error]).tolist()
                palms[side] = {"position": pos, "quaternion_xyzw": q}
            poses.append(palms)
        plan = {"points": [{"positions": {"left_joint4": .1, "right_joint4": .1}}]}
        if not self.omit_fk:
            plan["ik_waypoints"] = poses
        return {"valid": True, "min_limit_margin_rad": .2, "plan": plan}


def test_native_contact_preview_and_rigid_scene_recheck():
    model = Model()
    path = [waypoint(.4), waypoint(.5)]
    before = copy.deepcopy(path)
    solved = plan_contact_path(Evo(model), path, contact_in_palm_m=OFFSETS)
    assert path == before and len(model.calls) == 2
    assert solved["metrics"]["min_limit_margin_rad"] == .2
    assert model.calls[1]["action"] == {"kind": "follow_path", "frame": "base_link", "waypoints": solved["waypoints"]}
    for wp, pinned in zip(path, solved["waypoints"]):
        assert pinned["speed_scale"] == wp["speed_scale"]
        for side in SIDES:
            pose = pinned[side]
            assert "orientation_tolerance_rad" not in pose
            assert pose["quaternion_xyzw"] != wp[side]["quaternion_xyzw"]
            tip = np.array(pose["position"]) + rotate_vector(OFFSETS[side], pose["quaternion_xyzw"])
            np.testing.assert_allclose(tip, np.add(wp[side]["position"], OFFSETS[side]), atol=1e-9)


@pytest.mark.parametrize("reason", ["self collision", "joint soft limit: right_joint4", "station offline"])
def test_native_refusal_propagates_without_client_ik_retry(reason):
    model = Model()
    model.reason = reason
    with pytest.raises(RuntimeError, match=reason):
        plan_contact_path(Evo(model), [waypoint(.4)], contact_in_palm_m=OFFSETS)
    assert len(model.calls) == 1


@pytest.mark.parametrize("missing", [True, False])
def test_missing_fk_or_contact_miss_stops_before_scene_check(missing):
    model = Model()
    model.omit_fk = missing
    model.error = .01
    with pytest.raises(RuntimeError, match="missing waypoint FK" if missing else "contact error"):
        plan_contact_path(Evo(model), [waypoint(.4)], contact_in_palm_m=OFFSETS, preview=lambda _: pytest.fail())
    assert len(model.calls) == 1


@pytest.mark.parametrize("joint", ["left_joint4", "right_joint4"])
def test_explicit_station_bounds_checked_on_final_trajectory(joint):
    model = Model()
    with pytest.raises(RuntimeError, match="joint_bounds"):
        plan_contact_path(Evo(model), [waypoint(.4)], contact_in_palm_m=OFFSETS, joint_bounds={joint: [.2, .4]})
    assert model.calls[-1]["include_trajectory"]


def test_paired_endpoint_query_preserves_independent_offsets():
    class Station:
        def value(self, tool, **kw):
            assert tool == "evo_ik"
            for side in SIDES:
                assert kw[side]["contact_in_palm_m"] == OFFSETS[side]
            return {"joints": dict.fromkeys(arm_joints("left") + arm_joints("right"), .1)}

    wp = {"midpoint": [.4, 0., .7], "separation": [0., .4, 0.]}
    for side in SIDES:
        wp[side + "_quaternion_xyzw"] = [0., 0., 0., 1.]
        wp[side + "_contact_in_palm_m"] = OFFSETS[side]
    assert Evo(Station()).solve_pair_ik(wp)[0]


def test_branch_discontinuity_can_change_hover_but_does_not_prove_a_reach_failure():
    reason = "IK branch discontinuity at knot 5"
    assert is_approach_geometry_refusal(reason)
    assert not is_ik_refusal(reason)
