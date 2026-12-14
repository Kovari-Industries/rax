"""Offline unit and replay tests for the unified OpenArm Evo v3 towel-fold policy bundle."""
from __future__ import annotations

import copy
import importlib.util
import math
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from rax.harness.policy_runner import run_policy_bundle
from sdk.check import run_preflight_checks
from sdk.evo import Evo
from sdk.policy_contract import PolicyBundle, check_policy_bundle, load_policy, replay_policy

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_DIR = ROOT / "tasks" / "fold_towel" / "policy"


def _load_bundle_mod(name: str) -> Any:
    import sys

    mod_name = f"_test_towel_bundle_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = BUNDLE_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _look_at_camera_to_base(cam_pos: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """Build ``T_base_optical`` (+Z forward toward target, +X right, +Y down)."""
    z_axis = target - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up_hint)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.column_stack([x_axis, y_axis, z_axis])
    mat[:3, 3] = cam_pos
    return mat


def _se3_to_pose(mat: np.ndarray, geom: Any) -> dict[str, list[float]]:
    return {
        "position": [float(v) for v in mat[:3, 3]],
        "quaternion_xyzw": [float(v) for v in geom.rot_to_quat_xyzw(mat[:3, :3])],
    }


def _render_synthetic_table_scene(
    *,
    cam_model: Any,
    table_origin: np.ndarray,
    table_normal: np.ndarray,
    towel_center_2d: tuple[float, float],
    towel_size_m: tuple[float, float],
    towel_yaw_rad: float,
    towel_rgb: tuple[int, int, int],
    table_rgb: tuple[int, int, int] = (155, 128, 98),
    towel_thickness_m: float = 0.005,
    elevated_box_2d: tuple[float, float, float, float] | None = None,
    elevated_box_h_m: float = 0.22,
    lift_patch_base: np.ndarray | None = None,
    lift_patch_h_m: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Render physically consistent synthetic RGB + 16-bit millimeter depth PNG."""
    h, w = cam_model.height, cam_model.width
    perc = _load_bundle_mod("perception")
    plane = perc.TablePlane(
        origin=table_origin,
        normal=table_normal / np.linalg.norm(table_normal),
        mad_m=0.0,
        inlier_fraction=1.0,
        span_major_m=1.0,
        span_minor_m=1.0,
        broad_support=True,
        camera=cam_model.name,
    )

    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    uv = np.column_stack([us.ravel(), vs.ravel()])
    pts_base, valid = cam_model.intersect_pixels_with_plane(uv, plane.origin, plane.normal)

    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (40, 40, 44)
    depth_m = np.zeros((h * w,), dtype=np.float64)

    t_opt_base = np.linalg.inv(cam_model.camera_to_base)
    pts_2d = np.full((h * w, 2), np.nan, dtype=np.float64)
    pts_2d[valid] = plane.base_to_table_2d(pts_base[valid])

    # Wood-grain textured tabletop within [-0.45..+0.55] x [-0.55..+0.55] around table_origin.
    on_table = valid & (np.abs(pts_2d[:, 0]) <= 0.55) & (np.abs(pts_2d[:, 1]) <= 0.65)
    rgb_flat = rgb.reshape(-1, 3)
    if np.any(on_table):
        grain = (4.0 * np.sin(pts_2d[on_table, 0] * 40.0 + pts_2d[on_table, 1] * 8.0)).astype(np.int16)
        base_col = np.asarray(table_rgb, dtype=np.int16)[None, :] + grain[:, None]
        rgb_flat[on_table] = np.clip(base_col, 0, 255).astype(np.uint8)
        pts_cam = pts_base[on_table] @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
        depth_m[on_table] = np.maximum(pts_cam[:, 2], 0.0)

    # Rotated rectangular towel on tabletop.
    cx, cy = towel_center_2d
    lx, ly = towel_size_m
    c_y, s_y = math.cos(towel_yaw_rad), math.sin(towel_yaw_rad)
    dx = pts_2d[:, 0] - cx
    dy = pts_2d[:, 1] - cy
    rx = dx * c_y + dy * s_y
    ry = -dx * s_y + dy * c_y
    on_towel = on_table & (np.abs(rx) <= 0.5 * lx) & (np.abs(ry) <= 0.5 * ly)
    if np.any(on_towel):
        rgb_flat[on_towel] = np.asarray(towel_rgb, dtype=np.uint8)
        raised_pts = pts_base[on_towel] + towel_thickness_m * plane.normal[None, :]
        pts_cam = raised_pts @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
        depth_m[on_towel] = np.maximum(pts_cam[:, 2], 0.0)

    # Optional proof-lift raised cloth patch around grasped corners.
    if lift_patch_base is not None:
        raised, in_view = cam_model.intersect_pixels_with_plane(
            uv, plane.origin + lift_patch_h_m * plane.normal, plane.normal
        )
        for corner in lift_patch_base:
            d2 = np.linalg.norm(plane.project_onto_plane(raised) - corner[None, :], axis=1)
            near = in_view & (d2 <= 0.065)
            if np.any(near):
                rgb_flat[near] = np.clip(np.asarray(towel_rgb, dtype=np.int16) + 28, 0, 255).astype(np.uint8)
                lifted_pts = raised[near]
                pts_cam = lifted_pts @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
                depth_m[near] = np.maximum(pts_cam[:, 2], 0.0)

    # Optional elevated non-cloth obstacle (e.g. robot forearm above table).
    if elevated_box_2d is not None:
        x0, x1, y0, y1 = elevated_box_2d
        in_obs = on_table & (pts_2d[:, 0] >= x0) & (pts_2d[:, 0] <= x1) & (pts_2d[:, 1] >= y0) & (pts_2d[:, 1] <= y1)
        if np.any(in_obs):
            rgb_flat[in_obs] = (230, 30, 30)
            obs_pts = pts_base[in_obs] + elevated_box_h_m * plane.normal[None, :]
            pts_cam = obs_pts @ t_opt_base[:3, :3].T + t_opt_base[:3, 3]
            depth_m[in_obs] = np.maximum(pts_cam[:, 2], 0.0)

    depth_u16 = np.round(depth_m.reshape(h, w) / cam_model.depth_scale_m).clip(0, 65535).astype(np.uint16)
    return rgb, depth_u16


def test_bundle_preflight_and_hashes_pass():
    bundle = PolicyBundle.load(BUNDLE_DIR)
    verified = bundle.verify_sources()
    assert set(verified) == {"geometry.py", "perception.py", "policy.py", "trajectories.py"}
    assert bundle.task == "fold_towel"
    assert bundle.parameters["gripper_profile"] == "openarm_fine_tip"
    assert bundle.status == "rehearsed"

    caps = {
        "model": {
            "limits": {
                "left_finger_joint1": {"lower": -0.90163709, "upper": 0.0},
                "right_finger_joint1": {"lower": -0.90163709, "upper": 0.0},
            }
        },
        "workspace": {"min": [0.1, -0.7, 0.2], "max": [1.0, 0.7, 1.4]},
    }
    report = check_policy_bundle(BUNDLE_DIR, capabilities=caps, verify_hashes=True)
    assert report["ok"], report

    preflight = run_preflight_checks([BUNDLE_DIR], skip_lint=False, skip_types=False)
    assert preflight["ok"], preflight


@pytest.mark.parametrize("profile_name", ["openarm_stock", "openarm_fine_tip"])
def test_openarm_profiles_kinematics_pad_floor_and_self_mask(profile_name):
    geom = _load_bundle_mod("geometry")
    bundle = PolicyBundle.load(BUNDLE_DIR)
    profile = geom.OpenArmProfile.from_dict(
        profile_name, bundle.parameters["gripper_profiles"][profile_name]
    )

    # Opening fraction <-> finger_joint1_rad mapping respects Evo v3 open margin.
    closed_rad = profile.opening_fraction_to_joint_rad(0.0)
    assert closed_rad == pytest.approx(0.0)
    full_open_rad = profile.opening_fraction_to_joint_rad(1.0)
    assert full_open_rad == pytest.approx(profile.joint_open_rad + profile.joint_open_margin_rad)
    mid_rad = profile.opening_fraction_to_joint_rad(0.316456)
    assert profile.joint_rad_to_opening_fraction(mid_rad) == pytest.approx(0.316456, abs=1e-5)

    # Palm <-> nip exact round-trip under arbitrary orientation.
    q = geom.build_grasp_palm_quat([1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], pitch_down_rad=0.6)
    nip = np.array([0.52, 0.18, 0.64])
    palm = profile.palm_position_from_nip(nip, q)
    assert np.allclose(profile.nip_position_from_palm(palm, q), nip, atol=1e-9)

    # CAD pad clearance floor works on BOTH horizontal and tilted tabletop planes.
    for normal in (np.array([0.0, 0.0, 1.0]), np.array([0.08, -0.05, 0.995])):
        normal = normal / np.linalg.norm(normal)
        table_origin = np.array([0.55, 0.0, 0.60])
        too_low = table_origin + 0.002 * normal
        lifted = profile.enforce_pad_clearance_floor(too_low, q, table_origin, normal, 0.0115)
        clearance = profile.pad_min_table_clearance(lifted, q, table_origin, normal)
        assert clearance == pytest.approx(0.0115, abs=1e-9)

    # A rolled wrist can lower one pad during release, even if the palm stays still.
    rolled = [math.sin(math.pi / 12), 0.0, 0.0, math.cos(math.pi / 12)]
    up = np.array([0.0, 0.0, 1.0])
    closed = np.min(profile.pad_face_vertices_in_palm_m @ geom.quat_xyzw_to_rot(rolled).T @ up)
    assert profile.pad_min_height_offset(rolled, up) == pytest.approx(closed - profile.slide_travel_m / 2)

    # Aperture-aware self-mask expands when jaw opens across pinhole, plumb_bob, and equidistant models.
    palm_se3 = np.eye(4, dtype=np.float64)
    palm_se3[:3, 3] = np.array([0.50, 0.15, 0.72])
    cam_to_base = _look_at_camera_to_base(
        cam_pos=np.array([0.46, 0.15, 0.62]),
        target=np.array([0.50, 0.15, 0.76]),
        up_hint=np.array([1.0, 0.0, 0.0]),
    )
    k_mat = np.array([[420.0, 0.0, 320.0], [0.0, 420.0, 180.0], [0.0, 0.0, 1.0]])
    for model, dist in (
        (None, np.zeros(0)),
        ("plumb_bob", np.array([-0.08, 0.02, 0.0, 0.0, 0.0])),
        ("equidistant", np.array([-0.03, 0.005, 0.0, 0.0])),
    ):
        polys_closed = geom.project_self_mask_polygons(
            profile, 0.0,
            palm_se3_in_base=palm_se3,
            camera_to_base_se3=cam_to_base,
            k_mat=k_mat,
            distortion=dist,
            distortion_model=model,
            image_hw=(360, 640),
        )
        polys_open = geom.project_self_mask_polygons(
            profile, 0.85,
            palm_se3_in_base=palm_se3,
            camera_to_base_se3=cam_to_base,
            k_mat=k_mat,
            distortion=dist,
            distortion_model=model,
            image_hw=(360, 640),
        )
        assert polys_closed and polys_open
        pad_c = next(p["polygon_px"] for p in polys_closed if p["name"] == "left_finger_pad")
        pad_o = next(p["polygon_px"] for p in polys_open if p["name"] == "left_finger_pad")
        assert not np.allclose(pad_c.mean(axis=0), pad_o.mean(axis=0))


@pytest.mark.parametrize(
    "towel_rgb,use_depth",
    [
        ((240, 240, 238), True),   # white towel RGB-D
        ((28, 48, 92), True),      # navy towel RGB-D
        ((95, 98, 102), True),     # charcoal gray towel RGB-D
        ((25, 145, 140), False),   # teal towel RGB-only
    ],
)
def test_zero_sam_table_plane_and_multi_color_towel_segmentation(towel_rgb, use_depth):
    perc = _load_bundle_mod("perception")
    bundle = PolicyBundle.load(BUNDLE_DIR)
    table_origin = np.array([0.55, 0.0, 0.60])
    table_normal = np.array([0.04, -0.02, 1.0])
    table_normal /= np.linalg.norm(table_normal)

    cam_to_base = _look_at_camera_to_base(
        cam_pos=np.array([0.15, 0.0, 1.38]),
        target=np.array([0.56, 0.0, 0.60]),
        up_hint=np.array([1.0, 0.0, 0.0]),
    )
    cam = perc.CameraModel(
        name="base",
        width=640,
        height=360,
        k_mat=np.array([[460.0, 0.0, 320.0], [0.0, 460.0, 180.0], [0.0, 0.0, 1.0]]),
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=cam_to_base,
        depth_scale_m=0.001,
    )
    rgb, depth_u16 = _render_synthetic_table_scene(
        cam_model=cam,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.02, -0.01),
        towel_size_m=(0.44, 0.70),
        towel_yaw_rad=math.radians(12.0),
        towel_rgb=towel_rgb,
        # Place a bright red elevated robot-arm obstacle in view when depth is enabled.
        elevated_box_2d=(-0.35, -0.20, 0.30, 0.45) if use_depth else None,
    )

    fitted = perc.fit_tabletop_plane(depth_u16, cam, bundle.parameters)
    assert fitted.broad_support
    assert abs(float(fitted.normal @ table_normal)) > 0.999
    assert abs(float((fitted.origin - table_origin) @ table_normal)) < 0.005

    fp = perc.segment_towel_on_table(
        rgb,
        depth_u16 if use_depth else None,
        cam,
        fitted,
        bundle.parameters,
    )
    assert fp is not None
    assert fp.length_m == pytest.approx(0.70, rel=0.12)
    assert fp.width_m == pytest.approx(0.44, rel=0.12)
    assert fp.rectangularity >= 0.85
    # Corners ordered: near_left has larger Y than near_right, far has larger X than near.
    assert fp.corners_base["near_left"][1] > fp.corners_base["near_right"][1]
    assert fp.corners_base["far_left"][0] > fp.corners_base["near_left"][0]


def test_wrist_hem_detector_and_causal_feature_state():
    geom = _load_bundle_mod("geometry")
    perc = _load_bundle_mod("perception")
    bundle = PolicyBundle.load(BUNDLE_DIR)
    profile = geom.OpenArmProfile.from_dict(
        "openarm_stock", bundle.parameters["gripper_profiles"]["openarm_stock"]
    )

    table_origin = np.array([0.55, 0.0, 0.60])
    table_normal = np.array([0.0, 0.0, 1.0])
    plane = perc.TablePlane(
        origin=table_origin,
        normal=table_normal,
        mad_m=0.0,
        inlier_fraction=1.0,
        span_major_m=1.0,
        span_minor_m=1.0,
        broad_support=True,
        camera="base",
    )

    # Render a towel spanning X in [0.40, 0.72] (far hem at table-2D x = +0.17 -> base X = 0.72),
    # Y in [-0.28, +0.28] (width = 0.56 m, y_mid = 0.0), tilted 3 deg.
    yaw = math.radians(3.0)
    k_wrist = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]])
    # Intentionally rotate right wrist camera roll by 90 deg to test orientation invariance!
    cam_l = perc.CameraModel(
        name="left_arm", width=640, height=360, k_mat=k_wrist,
        distortion=np.zeros(0), distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.48, 0.24, 0.92]), np.array([0.64, 0.22, 0.60]), np.array([1.0, 0.0, 0.0])
        ),
    )
    cam_r = perc.CameraModel(
        name="right_arm", width=640, height=360, k_mat=k_wrist,
        distortion=np.zeros(0), distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.48, -0.24, 0.92]), np.array([0.64, -0.22, 0.60]), np.array([0.0, 1.0, 0.0])
        ),
    )
    towel_rgb = (40, 150, 155)
    rgb_l, depth_l = _render_synthetic_table_scene(
        cam_model=cam_l, table_origin=table_origin, table_normal=table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.32, 0.56), towel_yaw_rad=yaw, towel_rgb=towel_rgb,
    )
    rgb_r, depth_r = _render_synthetic_table_scene(
        cam_model=cam_r, table_origin=table_origin, table_normal=table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.32, 0.56), towel_yaw_rad=yaw, towel_rgb=towel_rgb,
    )

    palm_l = np.eye(4, dtype=np.float64)
    palm_l[:3, 3] = np.array([0.40, 0.22, 0.88])
    palm_r = np.eye(4, dtype=np.float64)
    palm_r[:3, 3] = np.array([0.40, -0.22, 0.88])

    app = perc.lock_cloth_appearance_from_wrists(
        rgb_l, rgb_r, cam_l, cam_r, palm_l, palm_r, 0.05, 0.05, profile, plane, bundle.parameters,
        left_depth=depth_l, right_depth=depth_r,
    )
    assert app is not None

    detector = perc.WristHemDetector(profile, app, plane, bundle.parameters)
    meas = detector.detect_bimanual_hem(
        left_rgb=rgb_l, right_rgb=rgb_r, left_cam=cam_l, right_cam=cam_r,
        left_palm_se3=palm_l, right_palm_se3=palm_r, left_opening=0.05, right_opening=0.05,
        ref_slope=0.0, ref_width=0.56,
    )
    assert meas["mode"] == "dual_wrist" and meas["valid"]
    # True far hem at y=0 is x = 0.01 + 0.16 / cos(3 deg) ~ 0.170 m in table-2D coordinates.
    assert meas["x0_hem"] == pytest.approx(0.170, abs=0.012)
    assert meas["y_mid"] is not None
    assert abs(meas["y_mid"]) < 0.015
    assert meas["width"] == pytest.approx(0.56, abs=0.015)

    # Single-wrist occlusion MUST preserve ref_slope and NEVER emit single-wrist y_mid.
    meas_single = detector.detect_bimanual_hem(
        left_rgb=rgb_l, right_rgb=None, left_cam=cam_l, right_cam=None,
        left_palm_se3=palm_l, right_palm_se3=None, left_opening=0.05, right_opening=0.05,
        ref_slope=0.052, ref_width=0.56,
    )
    assert meas_single["mode"] == "single_left"
    assert meas_single["slope_hem"] == pytest.approx(0.052)
    assert meas_single["y_mid"] is None

    # CausalFeatureState: single-frame outlier rejected; 2-frame persistent shift re-anchors.
    causal = perc.CausalFeatureState(default_width_m=0.56, innov_gate_x_m=0.015)
    causal.update(meas)
    x_init = causal.x0_est
    assert x_init is not None

    outlier = {**meas, "x0_hem": x_init + 0.06}
    causal.update(outlier)
    assert causal.rejected_outliers == 1
    assert causal.x0_est == pytest.approx(x_init)

    causal.update(outlier)
    assert causal.contradiction_resets == 1
    assert causal.x0_est == pytest.approx(x_init + 0.06)


def test_fold1_and_fold2_trajectories_respect_invariants():
    geom = _load_bundle_mod("geometry")
    perc = _load_bundle_mod("perception")
    traj = _load_bundle_mod("trajectories")
    bundle = PolicyBundle.load(BUNDLE_DIR)
    profile = geom.OpenArmProfile.from_dict(
        "openarm_fine_tip", bundle.parameters["gripper_profiles"]["openarm_fine_tip"]
    )
    plane = perc.TablePlane(
        origin=np.array([0.55, 0.0, 0.60]),
        normal=np.array([0.0, 0.0, 1.0]),
        mad_m=0.0, inlier_fraction=1.0, span_major_m=1.0, span_minor_m=1.0,
        broad_support=True, camera="base",
    )
    dummy_app = perc.ClothAppearance(
        chroma_mean_normrgb=np.array([0.33, 0.33, 0.34]), chroma_radius=0.12,
        lab_mean=np.array([70.0, 0.0, 0.0]), lab_std=np.array([5.0, 5.0, 5.0]),
        min_intensity_sum=30.0, source="test",
    )
    fp = perc.TowelFootprint(
        corners_base={
            "near_left": np.array([0.35, 0.22, 0.60]),
            "near_right": np.array([0.35, -0.22, 0.60]),
            "far_left": np.array([0.95, 0.22, 0.60]),
            "far_right": np.array([0.95, -0.22, 0.60]),
        },
        center_base=np.array([0.65, 0.0, 0.60]),
        long_axis_base=np.array([1.0, 0.0, 0.0]),
        short_axis_base=np.array([0.0, 1.0, 0.0]),
        length_m=0.60, width_m=0.44, area_m2=0.264, mask_area_m2=0.260,
        rectangularity=0.98, aspect_ratio=1.36, appearance=dummy_app,
        mask_area_px=12000, depth_used=True, camera="base",
    )

    plan1 = traj.choose_fold_plan(fp, 1, plane, bundle.parameters)
    assert plan1.direction_name == "near_to_far"
    plan2 = traj.choose_fold_plan(fp, 2, plane, bundle.parameters, previous_travel_dir_base=plan1.travel_dir_base)
    assert plan2.direction_name == "left_to_right"

    # Fold 1 hinge carry: <= 32 waypoints, CAD floor satisfied, C1 inward relief at apex.
    start_l = plan1.left_grasp_base + np.array([0.0, 0.0, 0.055])
    start_r = plan1.right_grasp_base + np.array([0.0, 0.0, 0.055])
    f1_carry, f1_lower = traj.first_fold_hinge_waypoints(
        start_l, start_r, plan1.left_quat_xyzw, plan1.right_quat_xyzw,
        plan1.crease_line_2d, profile, plane, bundle.parameters,
    )
    assert 1 <= len(f1_carry) <= 32 and 1 <= len(f1_lower) <= 32
    start_span = float(np.linalg.norm(start_l[:2] - start_r[:2]))
    mid_wp = f1_carry[len(f1_carry) // 2]
    assert float(np.linalg.norm(mid_wp["separation"][:2])) < start_span
    for wp in f1_carry + f1_lower:
        mid = np.asarray(wp["midpoint"])
        sep = np.asarray(wp["separation"])
        p_l, p_r = mid + 0.5 * sep, mid - 0.5 * sep
        assert profile.pad_min_table_clearance(p_l, wp["left_quaternion_xyzw"], plane.origin, plane.normal) >= 0.0099
        assert profile.pad_min_table_clearance(p_r, wp["right_quaternion_xyzw"], plane.origin, plane.normal) >= 0.0099

    # Fold 2 S0 carry + S1 laydown: monotonic lateral tautening + CAD floor >= 11.5 mm.
    s0_wps, apex_th = traj.second_fold_s0_carry_waypoints(
        start_l, start_r, plan1.left_quat_xyzw, plan1.right_quat_xyzw,
        plan1.crease_line_2d, profile, plane, bundle.parameters,
    )
    assert 1 <= len(s0_wps) <= 32
    assert float(np.linalg.norm(s0_wps[-1]["separation"][:2])) > start_span + 0.007
    apex_l = plane.table_2d_to_base(apex_th[0, :2], height_m=float(apex_th[0, 2]))
    apex_r = plane.table_2d_to_base(apex_th[1, :2], height_m=float(apex_th[1, 2]))
    s1_wps = traj.second_fold_s1_laydown_waypoints(
        apex_l, apex_r, plan1.left_receive_base, plan1.right_receive_base,
        plan1.left_quat_xyzw, plan1.right_quat_xyzw, profile, plane, bundle.parameters,
    )
    assert 1 <= len(s1_wps) <= 32
    for wp in s0_wps + s1_wps:
        mid = np.asarray(wp["midpoint"])
        sep = np.asarray(wp["separation"])
        p_l, p_r = mid + 0.5 * sep, mid - 0.5 * sep
        assert profile.pad_min_table_clearance(p_l, wp["left_quaternion_xyzw"], plane.origin, plane.normal) >= 0.01149
        assert profile.pad_min_table_clearance(p_r, wp["right_quaternion_xyzw"], plane.origin, plane.normal) >= 0.01149


class FakeEvoTowelEnv:
    """Offline synthetic Evo v3 MCP Context driving RGB-D base + dual-wrist observations."""

    def __init__(
        self,
        workspace: Path,
        *,
        fail_first_proof_lift: bool = False,
        fixed_sim_joints: list[str] | None = None,
        start_half_folded: bool = False,
    ) -> None:
        self.workspace = workspace
        self.geom = _load_bundle_mod("geometry")
        self.perc = _load_bundle_mod("perception")
        self.fail_first_proof_lift = fail_first_proof_lift
        self.fixed_sim_joints = list(fixed_sim_joints or ())
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._action_seq = 0
        self._obs_seq = 0
        self._proof_lift_attempts = 0

        self.table_origin = np.array([0.55, 0.0, 0.60])
        self.table_normal = np.array([0.0, 0.0, 1.0])
        self.towel_rgb = (35, 145, 150)
        # Stage 0: flat (0.64 x 0.42); Stage 1: half-folded (0.32 x 0.42); Stage 2: quarter-folded (0.32 x 0.21).
        self.fold_stage = 1 if start_half_folded else 0
        self.lifted_corners: np.ndarray | None = None
        self.grippers_closed = start_half_folded
        self.left_finger = -0.02 if start_half_folded else -0.65
        self.right_finger = -0.02 if start_half_folded else -0.65

        q0 = self.geom.build_grasp_palm_quat([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], pitch_down_rad=0.6)
        self.left_palm = {"position": [0.40, 0.18, 0.72], "quaternion_xyzw": q0.tolist()}
        self.right_palm = {"position": [0.40, -0.18, 0.72], "quaternion_xyzw": q0.tolist()}
        self._move_pair_count = 0
        self._laydown = False
        self._reason = "completed"
        params = PolicyBundle.load(BUNDLE_DIR).parameters
        name = params["gripper_profile"]
        self.profile = self.geom.OpenArmProfile.from_dict(name, params["gripper_profiles"][name])
        if start_half_folded:
            self.lifted_corners = np.array([[0.51, 0.15, 0.60], [0.51, -0.15, 0.60]])
            for palm, corner in zip((self.left_palm, self.right_palm), self.lifted_corners):
                palm["position"] = self.profile.palm_position_from_nip(corner + 0.055 * self.table_normal, q0).tolist()

        self.base_cam = self.perc.CameraModel(
            name="base", width=640, height=360,
            k_mat=np.array([[460.0, 0.0, 320.0], [0.0, 460.0, 180.0], [0.0, 0.0, 1.0]]),
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.array([0.12, 0.0, 1.42]), np.array([0.56, 0.0, 0.60]), np.array([1.0, 0.0, 0.0])
            ),
        )

    def _current_towel_geom(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.fold_stage == 0:
            return (0.04, 0.0), (0.64, 0.42)
        if self.fold_stage == 1:
            return (0.12, 0.0), (0.32, 0.42)
        return (0.12, -0.105), (0.32, 0.21)

    def _write_obs(self) -> dict[str, Any]:
        self._obs_seq += 1
        frame_dir = self.workspace / "runtime" / "frames" / f"obs-{self._obs_seq:03d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        center_2d, size_m = self._current_towel_geom()

        cameras_meta: dict[str, Any] = {}
        k_wrist = np.array([[320.0, 0.0, 320.0], [0.0, 320.0, 180.0], [0.0, 0.0, 1.0]])
        cam_l = self.perc.CameraModel(
            name="left_arm", width=640, height=360, k_mat=k_wrist,
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.asarray(self.left_palm["position"]) + np.array([0.0, 0.04, 0.16]),
                np.array([0.67, 0.14, 0.60]),
                np.array([1.0, 0.0, 0.0]),
            ),
        )
        cam_r = self.perc.CameraModel(
            name="right_arm", width=640, height=360, k_mat=k_wrist,
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.asarray(self.right_palm["position"]) + np.array([0.0, -0.04, 0.16]),
                np.array([0.67, -0.14, 0.60]),
                np.array([1.0, 0.0, 0.0]),
            ),
        )

        for cam in (self.base_cam, cam_l, cam_r):
            rgb, depth_u16 = _render_synthetic_table_scene(
                cam_model=cam,
                table_origin=self.table_origin,
                table_normal=self.table_normal,
                towel_center_2d=center_2d,
                towel_size_m=size_m,
                towel_yaw_rad=0.0,
                towel_rgb=self.towel_rgb,
                lift_patch_base=self.lifted_corners if cam.name == "base" else None,
            )
            rgb_path = frame_dir / f"{cam.name}.jpg"
            depth_path = frame_dir / f"{cam.name}_depth.png"
            cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(depth_path), depth_u16)
            cameras_meta[cam.name] = {
                "path": str(rgb_path.relative_to(self.workspace)),
                "depth_path": str(depth_path.relative_to(self.workspace)),
                "width": cam.width,
                "height": cam.height,
                "depth_scale_m": cam.depth_scale_m,
                "intrinsics": {"k": cam.k_mat.tolist(), "d": [], "distortion_model": "none"},
                "camera_to_base": _se3_to_pose(cam.camera_to_base, self.geom),
                "geometry_validated": True,
                "capture_us": self._obs_seq * 100_000,
            }
        return {"observation_id": f"obs-{self._obs_seq:03d}", "cameras": cameras_meta}

    def value(self, tool: str, **kwargs: Any) -> dict[str, Any]:
        self.calls.append((tool, copy.deepcopy(kwargs)))
        if tool == "evo_capabilities":
            return {
                "robot": "evo-v3",
                "tools": [{"name": name} for name in ("evo_dynamics", "evo_set_impedance", "evo_move_pair", "evo_set_grip")],
                "fixed_sim_joints": self.fixed_sim_joints,
                "workspace": {"frame": "base_link", "min": [0.15, -0.65, 0.2], "max": [1.05, 0.65, 1.4]},
            }
        if tool == "evo_dynamics":
            return {"micro_dynamics": {"sag_q50_rad": [0.0] * 7, "normal_force_n": 0.0, "normal_force_z": 0.0}}
        if tool == "evo_status":
            return {
                "retained_grips": {"left_finger_joint1": -0.02, "right_finger_joint1": -0.02} if self.grippers_closed else {},
                "armed": True,
                "feedback_fresh": True,
                "motion_blocked": False,
                "active_action": None,
                "state": {
                    "fault": None,
                    "positions": {
                        "left_finger_joint1": self.left_finger,
                        "right_finger_joint1": self.right_finger,
                    },
                },
            }
        if tool == "evo_fk":
            poses = {"left_palm": self.left_palm, "right_palm": self.right_palm}
            if "joints" in kwargs:
                for arm in ("left", "right"):
                    palm = self.geom.pose_to_se3(poses[f"{arm}_palm"])
                    angle = kwargs["joints"][f"{arm}_finger_joint1"]
                    travel = self.profile.joint_rad_to_opening_fraction(angle) * self.profile.slide_travel_m
                    for jaw, shift in (("left", travel), ("right", -travel)):
                        pad = palm.copy()
                        pad[:3, 3] += palm[:3, :3] @ (self.profile.nip_in_palm_m + [0.0, shift, 0.0])
                        poses[f"{arm}_{jaw}_finger_pad"] = _se3_to_pose(pad, self.geom)
            return {"frame": "base_link", "poses": poses}
        if tool == "evo_observe":
            return self._write_obs()
        if tool == "evo_preview":
            return {"valid": True}
        if tool == "evo_set_impedance":
            return {"ok": True}
        if tool == "evo_set_grip":
            self._action_seq += 1
            pos = float(kwargs["position_rad"])
            if kwargs["side"] in ("left", "both"):
                self.left_finger = pos
            if kwargs["side"] in ("right", "both"):
                self.right_finger = pos
            was_closed = self.grippers_closed
            self.grippers_closed = bool(kwargs["retain"])
            if was_closed and not self.grippers_closed:
                # Releasing after a fold carry advances the simulated cloth state.
                if self._laydown and self.fold_stage < 2:
                    self.fold_stage += 1
                self.lifted_corners = None
            return {"state": "accepted", "action_id": f"act-{self._action_seq}"}
        if tool == "evo_move_pair":
            self._action_seq += 1
            self._move_pair_count += 1
            last_wp = kwargs["waypoints"][-1]
            mid = np.asarray(last_wp["midpoint"], dtype=np.float64)
            sep = np.asarray(last_wp["separation"], dtype=np.float64)
            self.left_palm = {
                "position": (mid + 0.5 * sep).tolist(),
                "quaternion_xyzw": list(last_wp["left_quaternion_xyzw"]),
            }
            self.right_palm = {
                "position": (mid - 0.5 * sep).tolist(),
                "quaternion_xyzw": list(last_wp["right_quaternion_xyzw"]),
            }
            self._laydown = "contact_stop" in kwargs
            if self.grippers_closed and not self._laydown and len(kwargs["waypoints"]) == 1:
                self._proof_lift_attempts += 1
                if self.fail_first_proof_lift and self._proof_lift_attempts == 1:
                    self.lifted_corners = None
                else:
                    # Render the elevated cloth at the physical nip, not the palm origin.
                    p_l = self.profile.nip_position_from_palm(mid + sep / 2, last_wp["left_quaternion_xyzw"])
                    p_r = self.profile.nip_position_from_palm(mid - sep / 2, last_wp["right_quaternion_xyzw"])
                    p_l[2] = self.table_origin[2]
                    p_r[2] = self.table_origin[2]
                    self.lifted_corners = np.vstack([p_l, p_r])
            return {"state": "accepted", "action_id": f"act-{self._action_seq}"}
        if tool == "evo_action_status":
            return {
                "action_id": kwargs["action_id"], "state": "succeeded",
                "physical_stop_verified": True, "reason": self._reason,
            }
        raise AssertionError(f"Unexpected tool call: {tool}({kwargs})")

    def __enter__(self) -> FakeEvoTowelEnv:
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def test_replay_policy_preview_and_live_execution_both_modes(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()

    # 1. Standard offline replay_policy (execute=False dry-run preview mode).
    env_preview = FakeEvoTowelEnv(ws)
    # Use absolute paths in replay_policy where workspace=None by injecting absolute frame paths:
    orig_write = env_preview._write_obs

    def _abs_obs() -> dict[str, Any]:
        obs = orig_write()
        for meta in obs["cameras"].values():
            meta["path"] = str(ws / meta["path"])
            meta["depth_path"] = str(ws / meta["depth_path"])
        return obs

    env_preview._write_obs = _abs_obs  # type: ignore[method-assign]
    replay = replay_policy(BUNDLE_DIR, [("preview_ep", env_preview)])
    assert replay["passed"] == 1 and replay["failed"] == 0, replay
    called_tools = [name for name, _ in env_preview.calls]
    assert "evo_preview" in called_tools
    assert "evo_move_pair" not in called_tools
    assert "evo_set_grip" not in called_tools

    # 2. Full autonomous quarter-fold live execution (including proof-lift retry on attempt 1!).
    env_full = FakeEvoTowelEnv(ws, fail_first_proof_lift=True)
    summary_full = run_policy_bundle(
        BUNDLE_DIR, ws, tmp_path / "run_full", execute=True, episodes=1, context_factory=lambda: env_full
    )
    assert summary_full["ok"] is True, summary_full
    res_full = summary_full["outcomes"][0]["result"]
    assert res_full["step"] == "quarter_fold_complete"
    assert env_full._proof_lift_attempts == 3
    assert res_full["measured"]["terminal_verification"]["area_ratio"] == pytest.approx(0.25, abs=0.06)
    assert (tmp_path / "run_full" / "episode-001" / "trace.json").is_file()
    # Verified synchronized dual-grip and move_pair contact_stop were dispatched.
    grip_sides = [args["side"] for name, args in env_full.calls if name == "evo_set_grip"]
    assert grip_sides and all(s == "both" for s in grip_sides)
    assert any(
        name == "evo_move_pair" and "contact_stop" in args for name, args in env_full.calls
    )

    # 3. Stage-1 neon-v4-apex parity mode ("fold2_only") using the SAME bundle!
    _, fn = load_policy(BUNDLE_DIR)
    params_f2 = copy.deepcopy(PolicyBundle.load(BUNDLE_DIR).parameters)
    params_f2["mode"] = "fold2_only"
    env_f2 = FakeEvoTowelEnv(ws, start_half_folded=True)
    out_f2 = fn(env_f2, params_f2, execute=True, workspace=ws, output_dir=tmp_path / "run_f2")
    assert out_f2.ok is True, out_f2
    assert out_f2.step == "fold2_complete"
    assert out_f2.measured["gripper_profile"] == "openarm_fine_tip"
    assert any(name == "evo_set_grip" and args["side"] == "both" for name, args in env_f2.calls)
    assert any(name == "evo_move_pair" and "contact_stop" in args for name, args in env_f2.calls)

    # 4. Refuses cleanly before motion when finger_joint1 is configured as fixed/simulated.
    env_blocked = FakeEvoTowelEnv(ws, fixed_sim_joints=["left_finger_joint1"])
    out_blocked = fn(env_blocked, PolicyBundle.load(BUNDLE_DIR).parameters, execute=True, workspace=ws)
    assert out_blocked.ok is False
    assert "blocked_fixed_sim_gripper" in out_blocked.why


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("open", "open_measured_grip"),
        ("no_retention", "missing_or_invalid_retained_grip"),
        ("flat", "missing_lifted_cloth"),
        ("no_scene", "missing_handoff_towel"),
        ("no_model", "micro_dynamics_unavailable"),
        ("bad_right_sag", "sag_prediction_unavailable:right"),
        ("no_contact", "contact_estimate_unavailable:left"),
        ("old_urdf", "gripper_geometry_unavailable"),
        ("wrong_travel", "gripper_geometry_mismatch:right"),
    ],
)
def test_handoff_and_station_failures_do_not_change_robot(tmp_path, monkeypatch, fault, reason):
    bundle, run = load_policy(BUNDLE_DIR)
    env = FakeEvoTowelEnv(tmp_path, start_half_folded=True)
    if fault == "open":
        env.right_finger = -0.65
    elif fault == "no_retention":
        env.grippers_closed = False
    elif fault == "flat":
        env.lifted_corners = None
    elif fault == "no_scene":
        env.lifted_corners = None
        monkeypatch.setattr(env, "_current_towel_geom", lambda: ((0., 0.), (0., 0.)))

    value = env.value

    def inject(tool, **kwargs):
        reply = value(tool, **kwargs)
        if tool == "evo_dynamics":
            if fault == "no_model":
                return {}
            if fault == "bad_right_sag" and kwargs["side"] == "right":
                reply["micro_dynamics"]["sag_q50_rad"] = [float("nan")] * 7
            if fault == "no_contact":
                reply["micro_dynamics"]["normal_force_z"] = None
        if tool == "evo_fk" and "joints" in kwargs:
            if fault == "old_urdf":
                raise RuntimeError("unknown pad frame")
            if fault == "wrong_travel" and kwargs["joints"]["right_finger_joint1"] < 0:
                reply["poses"]["right_left_finger_pad"]["position"][1] += 0.004
        return reply

    monkeypatch.setattr(env, "value", inject)
    out = run(env, {**bundle.parameters, "mode": "fold2_only"}, execute=True, workspace=tmp_path)
    assert not out.ok and reason in out.why, out
    assert not any(tool in ("evo_move_pair", "evo_set_grip", "evo_set_impedance") for tool, _ in env.calls)


@pytest.mark.parametrize("mode", ["full_quarter_fold", "fold2_only"])
@pytest.mark.parametrize("fault", ["contact_detected", "missed_right_endpoint"])
def test_interrupted_laydown_never_releases_or_withdraws(tmp_path, monkeypatch, mode, fault):
    bundle, run = load_policy(BUNDLE_DIR)
    env = FakeEvoTowelEnv(tmp_path, start_half_folded=mode == "fold2_only")
    value = env.value

    def interrupt(tool, **kwargs):
        if tool == "evo_move_pair" and "contact_stop" in kwargs:
            if fault == "contact_detected":
                env.calls.append((tool, kwargs))
                env._reason = "contact_detected"
                return {"state": "accepted", "action_id": "early-stop"}
            reply = value(tool, **kwargs)
            env.right_palm["position"][2] += 0.05
            return reply
        return value(tool, **kwargs)

    monkeypatch.setattr(env, "value", interrupt)
    out = run(env, {**bundle.parameters, "mode": mode}, execute=True, workspace=tmp_path)
    assert not out.ok
    assert out.why == ("laydown_interrupted:contact_detected" if fault == "contact_detected"
                       else "laydown_endpoint_missed:right")
    moves = [(tool, args) for tool, args in env.calls if tool in ("evo_set_grip", "evo_move_pair")]
    assert moves[-1][0] == "evo_move_pair" and "contact_stop" in moves[-1][1]


def test_proof_requires_visible_cloth_motion_on_both_sides(tmp_path):
    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    env = FakeEvoTowelEnv(tmp_path)
    cam = env.base_cam
    scene = dict(cam_model=cam, table_origin=env.table_origin, table_normal=env.table_normal,
                 towel_center_2d=(0., 0.), towel_size_m=(0.45, 0.45), towel_yaw_rad=0., towel_rgb=env.towel_rgb)
    rgb, depth = _render_synthetic_table_scene(**scene)
    plane = perc.fit_tabletop_plane(depth, cam, params)
    fp = perc.segment_towel_on_table(rgb, depth, cam, plane, params)
    detector = perc.WristHemDetector(env.profile, fp.appearance, plane, params)
    points = np.array([[0.55, 0.1, 0.6], [0.55, -0.1, 0.6]])
    raised = points + 0.045 * env.table_normal
    palms = tuple(env.geom.pose_to_se3(p) for p in (env.left_palm, env.right_palm))

    def capture(color, z, stamp):
        base = {"camera": cam, "rgb": color, "depth": z, "meta": {"capture_us": stamp}}
        return {"cams": {"base": base}, "palms": palms, "openings": (0.02, 0.02)}

    def verify(before, after):
        return perc.verify_proof_lift(detector=detector, before=before, after=after, grasp_points_base=points,
                                      nips_base=raised, params=params)["ok"]

    first = capture(rgb, depth, 1)
    # The former P90-minus-median test counted static elevated red objects as a lift.
    red, z = rgb.copy(), depth.copy()
    for y in (-0.1, 0.1):
        occluded, z_occ = _render_synthetic_table_scene(
            **scene, elevated_box_2d=(-0.02, 0.02, y - 0.02, y + 0.02), elevated_box_h_m=0.06
        )
        mask = z_occ != depth
        red[mask], z[mask] = occluded[mask], z_occ[mask]
    assert not verify(capture(red, z, 1), capture(red, z, 2))
    assert not verify(first, capture(red, z, 2))
    assert not verify(first, capture(red, None, 2))
    one_rgb, one_z = _render_synthetic_table_scene(**scene, lift_patch_base=points[:1])
    assert not verify(first, capture(one_rgb, one_z, 2))
    both_rgb, both_z = _render_synthetic_table_scene(**scene, lift_patch_base=points)
    assert not verify(first, capture(both_rgb, both_z, 1))
    assert verify(first, capture(both_rgb, both_z, 2))
    assert not perc.verify_settled_fold(fp, fp, None, 0.5, params)["ok"]


def test_sdk_evo_set_grip_and_move_pair_contact_stop_validation():
    ctx = Mock()
    evo = Evo(ctx)

    with pytest.raises(ValueError, match="side"):
        evo.set_grip("middle", -0.2, retain=False)
    with pytest.raises(ValueError, match="finite"):
        evo.set_grip("both", float("nan"), retain=False)
    with pytest.raises(ValueError, match="boolean"):
        evo.set_grip("both", -0.2, retain="yes")  # type: ignore[arg-type]

    wp = {
        "midpoint": [0.5, 0.0, 0.7],
        "separation": [0.0, 0.3, 0.0],
        "left_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "right_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    with pytest.raises(ValueError, match="contact_stop"):
        evo.move_pair(
            "base_link",
            [wp],
            contact_stop={
                "side": "both",
                "normal_base": [0.0, 0.0, -1.0],
                "max_normal_n": 3.0,
                "min_z_score": 3.0,
                "debounce_ticks": 3,
            },
        )
    ctx.value.assert_not_called()
