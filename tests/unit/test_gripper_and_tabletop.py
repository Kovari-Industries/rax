"""Offline unit tests for sdk.gripper and sdk.tabletop shared manipulation primitives."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sdk.evo import Evo
from sdk.gripper import build_grasp_palm_quat, load_gripper_profile
from sdk.tabletop import (
    TablePlane,
    anchor_plane_from_probe,
    contact_stop_spec,
    gather_pose,
    guarded_touchdown,
    probe_surface_spec,
    seating_endpoint,
    seating_target,
    verify_contact_receipt,
)


def test_gripper_profile_clearance_and_grasp_orientation():
    profile = load_gripper_profile("openarm_fine_tip")
    origin = np.array([0.55, 0.0, 0.60])
    normal = np.array([0.0, 0.0, 1.0])
    quat = build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], normal, pitch_down_rad=math.radians(22.0))
    assert quat.shape == (4,)

    nip_goal = np.array([0.55, 0.12, 0.61])
    palm = profile.palm_position_from_nip(nip_goal, quat)
    assert np.allclose(profile.nip_position_from_palm(palm, quat), nip_goal, atol=1e-9)

    clamped = profile.enforce_pad_clearance_floor(palm, quat, origin, normal, min_clearance_m=0.004)
    assert profile.hand_min_table_clearance(clamped, quat, origin, normal) >= 0.004 - 1e-9

    # Aperture / joint mapping round-trip & read-only frozen arrays.
    j_half = profile.opening_fraction_to_joint_rad(0.5)
    assert profile.joint_rad_to_opening_fraction(j_half) == pytest.approx(0.5, abs=1e-6)
    with pytest.raises(ValueError):
        profile.nip_in_palm_m[0] = 9.0

    # read_openings requires fresh, finite, in-range finger joints; grasp_aperture_error rejects booleans.
    fresh_status = {
        "feedback_fresh": True,
        "state": {"positions": {"left_finger_joint1": j_half, "right_finger_joint1": profile.joint_closed_rad}},
        "retained_grips": {"left_finger_joint1": profile.joint_closed_rad, "right_finger_joint1": profile.joint_closed_rad},
    }
    lo, ro = profile.read_openings(fresh_status)
    assert lo == pytest.approx(0.5, abs=1e-6) and ro == pytest.approx(0.0, abs=1e-6)
    for bad_status in (
        {**fresh_status, "feedback_fresh": False},
        {"feedback_fresh": True, "state": {"positions": {"left_finger_joint1": j_half}}},
        {"feedback_fresh": True, "state": {"positions": {"left_finger_joint1": False, "right_finger_joint1": 0.0}}},
        {"feedback_fresh": True, "state": {"positions": {"left_finger_joint1": float("nan"), "right_finger_joint1": 0.0}}},
    ):
        with pytest.raises(ValueError):
            profile.read_openings(bad_status)

    bool_grasp = {
        "feedback_fresh": True,
        "state": {"positions": {"left_finger_joint1": False, "right_finger_joint1": False}},
        "retained_grips": {"left_finger_joint1": False, "right_finger_joint1": False},
    }
    assert profile.grasp_aperture_error(bool_grasp) == "missing_or_invalid_retained_grip:left"


def _urdf_pad_fk(profile, joints):
    poses = {}
    nip = np.asarray(profile.nip_in_palm_m, dtype=np.float64)
    for arm in ("left", "right"):
        angle = float(joints[f"{arm}_finger_joint1"])
        travel = profile.slide_travel_m * profile.joint_rad_to_opening_fraction(angle)
        poses[f"{arm}_palm"] = {"position": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
        poses[f"{arm}_left_finger_pad"] = {"position": (nip + np.array([0.0, travel, 0.0])).tolist(), "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
        poses[f"{arm}_right_finger_pad"] = {"position": (nip + np.array([0.0, -travel, 0.0])).tolist(), "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    return {"poses": poses}


def test_table_plane_and_seating_endpoint_lateral_vs_normal():
    pts = np.array([[0.4, -0.2, 0.60], [0.8, -0.2, 0.60], [0.4, 0.2, 0.60], [0.8, 0.2, 0.60]])
    plane = TablePlane.from_points(pts)
    assert np.allclose(plane.normal, [0.0, 0.0, 1.0], atol=1e-9)
    hit = plane.intersect_ray([0.3, 0.0, 1.0], [0.5, 0.0, -0.8], height_above_plane_m=0.01)
    assert hit[2] == pytest.approx(0.61, abs=1e-6)

    profile = load_gripper_profile("openarm_fine_tip")
    quat = np.array([0.0, 0.0, 0.0, 1.0])
    base_pos = np.array([0.55, 0.10, 0.72])
    target = {"position": base_pos.tolist(), "quaternion_xyzw": quat.tolist()}

    # Early upward touchdown (+14 mm Z, 3 mm XY) passes ONLY when contact_detected=True.
    why, _, err, nip_err = seating_endpoint(
        target, base_pos + np.array([0.003, -0.002, 0.014]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
        contact_detected=True,
    )
    assert why == "" and err > 0.01 and nip_err > 0.01
    # Without contact_detected, a +14 mm stall fails as endpoint_missed (cannot accept tracking lag as seated).
    assert seating_endpoint(
        target, base_pos + np.array([0.003, -0.002, 0.014]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
        contact_detected=False,
    )[0] == "endpoint_missed"
    # Stricter caller max_normal_above_m (1 mm) is honored verbatim and not bypassed by limit=10 mm or within_ball.
    assert seating_endpoint(
        target, base_pos + np.array([0.0, 0.0, 0.009]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
        max_normal_above_m=0.001, contact_detected=True,
    )[0] == "endpoint_missed"

    # Lateral XY miss (> 10 mm) fails.
    assert seating_endpoint(
        target, base_pos + np.array([0.011, 0.0, 0.0]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
    )[0] == "endpoint_missed"

    # Downward overshoot (> 10 mm) fails.
    assert seating_endpoint(
        target, base_pos + np.array([0.0, 0.0, -0.011]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
    )[0] == "endpoint_missed"

    # Excessive upward stall (> 25 mm) fails even with contact_detected=True.
    assert seating_endpoint(
        target, base_pos + np.array([0.0, 0.0, 0.028]), quat, profile, plane.origin, plane.normal, 0.01, 0.004,
        contact_detected=True,
    )[0] == "endpoint_missed"

    # Large wrist pitch error fails.
    angle = math.radians(15.0)
    pitched = np.array([0.0, -math.sin(angle / 2.0), 0.0, math.cos(angle / 2.0)])
    assert seating_endpoint(target, base_pos, pitched, profile, plane.origin, plane.normal, 0.01, 0.004)[0] == "endpoint_missed"

    # Clearance below floor fails.
    clearance = profile.hand_min_table_clearance(base_pos, quat, plane.origin, plane.normal)
    low_pos = base_pos - (clearance - 0.002) * plane.normal
    low_target = {"position": low_pos.tolist(), "quaternion_xyzw": quat.tolist()}
    why, height, _, _ = seating_endpoint(low_target, low_pos, quat, profile, plane.origin, plane.normal, 0.01, 0.004)
    assert why == "clearance_lost" and height < 0.004

    # Negative floor_m and lossy contact_stop_spec types are rejected.
    with pytest.raises(ValueError, match="clearance floor"):
        seating_target(base_pos, quat, "left", profile, plane.origin, plane.normal, floor_m=-0.01)
    for bad_kw in ({"debounce_ticks": True}, {"debounce_ticks": 1.9}, {"max_normal_n": True}, {"min_z_score": False}):
        with pytest.raises(ValueError):
            contact_stop_spec("left", plane.normal, **bad_kw)


def test_guarded_touchdown_accepts_early_contact_and_preserves_measured_clearance():
    profile = load_gripper_profile("openarm_fine_tip")
    plane = TablePlane(origin=np.array([0.55, 0.0, 0.60]), normal=np.array([0.0, 0.0, 1.0]))
    quat = build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], plane.normal, pitch_down_rad=math.radians(22.0))
    wp = seating_target([0.55, 0.12, 0.66], quat, "left", profile, plane.origin, plane.normal, floor_m=0.004)
    planned_pos = np.asarray(wp["left"]["position"], dtype=np.float64)
    hover_pos = planned_pos + np.array([0.0, 0.0, 0.06])
    stopped_pos = planned_pos + np.array([0.002, 0.0, 0.014])  # 14 mm early tabletop contact

    calls = []
    moved = False

    class FakeCtx:
        def value(self, tool, **kw):
            nonlocal moved
            calls.append((tool, kw))
            if tool == "evo_capabilities":
                return {
                    "calibrated_force": True,
                    "joint_bounds": {"left_joint6": [-0.8, 0.75], "right_joint7": [-1.2, 1.2]},
                    "tools": ["evo_dynamics", "evo_follow_path", "evo_set_impedance", "evo_preview", "evo_fk"],
                }
            if tool == "evo_preview":
                assert kw["action"]["waypoints"][0]["speed_scale"] == pytest.approx(0.20)
                assert kw.get("include_trajectory") is True
                return {"valid": True, "plan": {"point_count": 2, "points": [{"positions": {"left_joint6": 0.0}}, {"positions": {"left_joint6": 0.1}}]}}
            if tool == "evo_follow_path":
                moved = True
                return {"action_id": "act-1", "state": "accepted"}
            if tool == "evo_action_status":
                return {
                    "action_id": "act-1",
                    "state": "succeeded",
                    "reason": "contact_detected",
                    "physical_stop_verified": True,
                    "contact_stop": {
                        "side": "left",
                        "force_source": "dynamics_overlay",
                        "normal_force_n": 4.8,
                        "uncertainty_n": 1.0,
                        "z_score": 4.8,
                        "consecutive_hits": 3,
                    },
                }
            if tool == "evo_fk":
                if "joints" in kw:
                    return _urdf_pad_fk(profile, kw["joints"])
                pos = stopped_pos if moved else hover_pos
                return {"poses": {"left_palm": {"position": pos.tolist(), "quaternion_xyzw": quat.tolist()}}}
            raise AssertionError(f"Unexpected tool {tool}")

    evo = Evo(FakeCtx())
    res = guarded_touchdown(evo, "left", [0.55, 0.12, 0.66], quat, plane, profile)
    assert res["ok"] is True, res
    assert res["contact_detected"] is True
    assert res["palm_normal_offset_m"] == pytest.approx(0.014, abs=1e-4)
    assert res["hand_clearance_m"] >= 0.017
    assert [kw for t, kw in calls if t == "evo_set_impedance"] == []
    # Second call reuses cached gripper URDF check (no extra evo_fk(..., joints=...) calls).
    urdf_fk_count = sum(1 for t, kw in calls if t == "evo_fk" and "joints" in kw)
    assert urdf_fk_count == 2
    res2 = guarded_touchdown(evo, "left", [0.55, 0.12, 0.66], quat, plane, profile, preview_only=True)
    assert res2["ok"] is True
    assert sum(1 for t, kw in calls if t == "evo_fk" and "joints" in kw) == 2

    # Verify contact receipt rejects unverified/bad samples.
    guard = contact_stop_spec("left", plane.normal)
    assert verify_contact_receipt({"state": "succeeded", "reason": "completed", "physical_stop_verified": True}, guard) == ""
    assert verify_contact_receipt({"state": "succeeded", "reason": "contact_detected", "physical_stop_verified": False}, guard)


def test_guard_is_never_dropped_checks_midpoint_sweep_bounds_and_urdf():
    profile = load_gripper_profile("openarm_fine_tip")
    plane = TablePlane.from_points([[0, 0, 0], [0, 1, 0], [1, 0, 0]])
    quat0 = [0.0, 0.0, 0.0, 1.0]

    # 1. Silent unguarded fallback is refused when use_contact_stop=None and calibrated_force=False.
    calls = []

    class _NoForceCtx:
        def value(self, tool, **kw):
            calls.append(tool)
            if tool == "evo_fk" and "joints" in kw:
                return _urdf_pad_fk(profile, kw["joints"])
            if tool == "evo_capabilities":
                return {"calibrated_force": False}
            if tool == "evo_fk":
                return {"poses": {"right_palm": {"position": [0.3, -0.3, 0.35], "quaternion_xyzw": quat0}}}
            if tool == "evo_preview":
                return {"valid": True}
            raise AssertionError(tool)

    evo_nf = Evo(_NoForceCtx())
    refused = guarded_touchdown(evo_nf, "right", [0.3, -0.3, 0.3], quat0, plane, profile)
    assert refused["ok"] is False and refused["reason"] == "calibrated_force_unavailable"
    assert "evo_preview" not in calls
    # Explicit use_contact_stop=False is accepted for vision-gated positioning.
    explicit = guarded_touchdown(evo_nf, "right", [0.3, -0.3, 0.3], quat0, plane, profile, use_contact_stop=False, preview_only=True)
    assert explicit["ok"] is True and explicit["contact_guard"] is None

    # 2. Midpoint SLERP clearance sweep rejects a 90 deg -> 0 deg roll transition that dips into the table midway.
    q_start = build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], plane.normal, pitch_down_rad=math.radians(22.0), roll_offset_rad=math.radians(90.0))
    q_end = build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], plane.normal, pitch_down_rad=math.radians(22.0), roll_offset_rad=0.0)
    p_end = profile.enforce_pad_clearance_floor([0.55, 0.12, 0.0], q_end, plane.origin, plane.normal, 0.004)
    p_start = profile.enforce_pad_clearance_floor([0.55, 0.12, 0.0], q_start, plane.origin, plane.normal, 0.010)
    # Use constant XY at the lower height so both endpoints clear the floor (>= 4 mm) while SLERP midpoint dips below 0.
    p_start_same = np.array([p_end[0], p_end[1], p_start[2]])

    class _SweepCtx:
        def value(self, tool, **kw):
            if tool == "evo_fk" and "joints" in kw:
                return _urdf_pad_fk(profile, kw["joints"])
            if tool == "evo_capabilities":
                return {"calibrated_force": True}
            if tool == "evo_fk":
                return {"poses": {"left_palm": {"position": p_start_same.tolist(), "quaternion_xyzw": q_start.tolist()}}}
            raise AssertionError(f"Midpoint violation must stop before {tool}")

    sweep_res = guarded_touchdown(Evo(_SweepCtx()), "left", p_end, q_end, plane, profile, floor_m=0.004)
    assert sweep_res["ok"] is False and "midpoint_clearance_violation" in sweep_res["reason"]
    assert sweep_res["min_sweep_clearance_m"] < 0.0

    # 3. Station joint_bounds violation in preview trajectory is rejected.
    class _BoundsCtx:
        def value(self, tool, **kw):
            if tool == "evo_fk" and "joints" in kw:
                return _urdf_pad_fk(profile, kw["joints"])
            if tool == "evo_capabilities":
                return {"calibrated_force": True, "joint_bounds": {"left_joint6": [-0.5, 0.5]}}
            if tool == "evo_fk":
                return {"poses": {"left_palm": {"position": [0.3, 0.3, 0.35], "quaternion_xyzw": quat0}}}
            if tool == "evo_preview":
                return {"valid": True, "plan": {"point_count": 2, "points": [{"positions": {"left_joint6": 0.2}}, {"positions": {"left_joint6": 0.9}}]}}
            raise AssertionError(f"Should stop at preview, got {tool}")

    bounds_res = guarded_touchdown(Evo(_BoundsCtx()), "left", [0.3, 0.3, 0.3], quat0, plane, profile)
    assert bounds_res["ok"] is False and "joint_bounds" in bounds_res["reason"]

    # 4. Gripper URDF geometry mismatch fails closed before preview/motion.
    class _MismatchCtx:
        def value(self, tool, **kw):
            assert tool == "evo_fk" and "joints" in kw
            return {"poses": {link: {"position": [0.0, 0.0, 0.0], "quaternion_xyzw": quat0} for link in kw["links"]}}

    mismatch_res = guarded_touchdown(Evo(_MismatchCtx()), "left", [0.3, 0.3, 0.3], quat0, plane, profile)
    assert mismatch_res["ok"] is False and "gripper_geometry_mismatch" in mismatch_res["reason"]

    with pytest.raises(ValueError, match="Collinear"):
        TablePlane.from_points([[0, 0, 0], [1, 1, 1], [2, 2, 2]])

def test_gather_preserves_measured_pose_on_slope_and_rejects_bad_clearance():
    plane = TablePlane([0, 0, 0], [0, .6, .8])
    palm = dict(position=[.4, .2, .1], quaternion_xyzw=[0., 0., .6, .8])
    seat = dict(ok=True, actual_palm=palm, hand_clearance_m=.013)
    pos, quat, floor = gather_pose(seat, [.01, .02, 0], plane)
    np.testing.assert_allclose(pos, [.41, .2128, .0904])
    np.testing.assert_array_equal(quat, palm["quaternion_xyzw"])
    assert floor == .013
    for value in (None, float("nan"), float("inf"), True, .001):
        with pytest.raises(ValueError, match="invalid_seated_clearance"):
            gather_pose(dict(seat, hand_clearance_m=value), [.01, 0, 0], plane)


def test_tilted_table_plane_alignment_z_at_probe_and_contact_anchoring():
    from sdk.geometry import quat_to_rotation_matrix

    # Representative tilted plane from a right-leaning chassis (4.5 deg pitch, 2.4 deg roll).
    fit = {
        "origin_base_m": [0.6582, -0.1946, 0.7662],
        "normal_base": [-0.0784, 0.0424, 0.9960],
    }
    plane = TablePlane.from_dict(fit)
    assert plane.tilt_rad() == pytest.approx(math.acos(plane.normal[2]), abs=1e-9)
    assert math.degrees(plane.tilt_rad()) > 5.0

    # z_at satisfies (p - origin) . n == height_above_plane_m across the workspace.
    for x, y, h in ((0.50, 0.15, 0.0), (0.85, -0.22, 0.035)):
        z = plane.z_at(x, y, height_above_plane_m=h)
        assert plane.height_above([x, y, z]) == pytest.approx(h, abs=1e-9)
    assert plane.z_at(0.65, -0.20) > plane.z_at(0.65, 0.20)

    # align_quaternion tilts a level palm orientation so its horizontal axes stay tangent to the plane.
    profile = load_gripper_profile("openarm_fine_tip")
    q_level = build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], pitch_down_rad=math.radians(22.0))
    q_tilted = plane.align_quaternion(q_level)
    rot_level = quat_to_rotation_matrix(q_level)
    rot_tilted = quat_to_rotation_matrix(q_tilted)
    # Jaw opening axis (local +Y) stays strictly perpendicular to the tilted tabletop normal.
    assert abs(float(rot_tilted[:, 1] @ plane.normal)) < 1e-9
    # Palm approach axis retains the exact same pitch angle relative to the tilted normal as on a level table.
    assert float(rot_tilted[:, 2] @ plane.normal) == pytest.approx(float(rot_level[:, 2] @ np.array([0.0, 0.0, 1.0])), abs=1e-9)

    # Normal divergence detects per-arm plane disagreement (>1.5 deg).
    left_plane = TablePlane.from_dict({"origin_base_m": [0.707, 0.149, 0.728], "normal_base": [-0.010, 0.016, 0.9998]})
    assert plane.normal_divergence_deg(left_plane) > 4.0
    assert plane.normal_divergence_deg(plane) == pytest.approx(0.0, abs=1e-6)

    # probe_surface_spec descends strictly along -plane.normal with profile nip offset and 3.5 default z-score.
    spec = probe_surface_spec("right", plane, profile, max_descent_m=0.06, min_travel_m=0.006)
    assert spec["side"] == "right"
    assert spec["min_z_score"] == pytest.approx(3.5)
    assert np.allclose(spec["normal_base"], -plane.normal, atol=1e-5)
    assert np.allclose(spec["contact_in_palm_m"], profile.nip_in_palm_m)

    # anchor_plane_from_probe shifts plane origin purely along normal to match physical contact.
    phys_contact = np.array([0.66, -0.20, plane.z_at(0.66, -0.20) - 0.014])
    qualified_receipt = {
        "state": "succeeded",
        "physical_stop_verified": True,
        "probe_surface": {
            "ok": True,
            "contact_qualified": True,
            "min_travel_met": True,
            "contact_point_base": phys_contact.tolist(),
        },
    }
    anchored, shift_m = anchor_plane_from_probe(plane, qualified_receipt)
    assert shift_m == pytest.approx(-0.014 * float(plane.normal[2]), abs=1e-5)
    assert anchored.height_above(phys_contact) == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(anchored.normal, plane.normal, atol=1e-12)

    # Also accepts unwrapped Evo.probe_surface(...) dict and supports surface_offset_m.
    anchored_cloth, _ = anchor_plane_from_probe(plane, qualified_receipt["probe_surface"], surface_offset_m=0.002)
    assert anchored_cloth.height_above(phys_contact) == pytest.approx(0.002, abs=1e-9)

    # Premature or unverified probes are refused.
    with pytest.raises(ValueError, match="not qualified"):
        anchor_plane_from_probe(
            plane,
            {"ok": False, "contact_qualified": False, "min_travel_met": False, "reason": "insufficient_travel_before_contact"},
        )
    with pytest.raises(ValueError, match="verified physical stop"):
        anchor_plane_from_probe(plane, {**qualified_receipt, "physical_stop_verified": False})
