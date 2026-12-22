"""Offline unit and replay tests for the unified OpenArm Evo v3 towel-fold policy bundle."""
from __future__ import annotations

import copy
import importlib.util
import json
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
    assert set(verified) == {"geometry.py", "gripper_profiles.json", "perception.py", "pickup.py", "policy.py", "qualification.py", "trajectories.py"}
    assert bundle.task == "fold_towel"
    assert bundle.parameters["gripper_profile"] == "openarm_fine_tip"
    assert bundle.parameters["pickup"]["max_retries"] == 2  # Includes the initial closure.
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


def test_kovari_step_tips_and_mount_match_palm_profile():
    from sdk.perception import OPENARM_FINE_TIP_NIP_IN_PALM_M

    profile = _load_bundle_mod("geometry").load_gripper_profile("openarm_fine_tip")
    # KOVARI NEW GRIPPERS (2026-08-25), both variants. STEP Y -> palm Z,
    # STEP Z -> -palm Y. The modeled 10 mm rubber face ends flush with the toe.
    center_x = (-22.5 - 13.889013) / 2
    expected_nip = np.array([center_x, 0, 78 - 5 - 27.36]) / 1000
    np.testing.assert_allclose(profile.nip_in_palm_m, expected_nip, atol=1e-6)
    np.testing.assert_allclose(OPENARM_FINE_TIP_NIP_IN_PALM_M, profile.nip_in_palm_m)
    assert profile.pad_face_vertices_in_palm_m[:, 2].max() == pytest.approx(0.05064)
    for opening in (0, 0.5, 1):
        for sign in (-1, 1):
            # The positive STEP Z finger has an additional mounting tab.
            points = [(-22.5, 78, 0), (-13.889, 78, 2.1745), (-24.5, 66, 0), (-6.98575, 66, 0)]
            if sign == -1:
                points += [(-30.5, 0, 31.6), (-31.3, 5, 31.6)]
            for x, y, z in points:
                point = np.array([x, sign * (2 + z + opening * 47.4), y - 27.36]) / 1000
                assert any(
                    np.all(point >= box.closed_min_m + opening * box.opening_translation_per_unit_m - 1e-9)
                    and np.all(point <= box.closed_max_m + opening * box.opening_translation_per_unit_m + 1e-9)
                    for box in profile.self_mask_boxes_in_palm if box.part_type == "metal"
                )


@pytest.mark.parametrize("profile_name", ["openarm_stock", "openarm_fine_tip"])
def test_openarm_profiles_kinematics_pad_floor_and_self_mask(profile_name):
    geom = _load_bundle_mod("geometry")
    profile = geom.load_gripper_profile(profile_name)

    # Opening fraction <-> finger_joint1_rad mapping respects Evo v3 open margin.
    closed_rad = profile.opening_fraction_to_joint_rad(0.0)
    assert closed_rad == pytest.approx(0.0)
    full_open_rad = profile.opening_fraction_to_joint_rad(1.0)
    assert full_open_rad == pytest.approx(profile.joint_open_rad + profile.joint_open_margin_rad)
    mid_rad = profile.opening_fraction_to_joint_rad(0.316456)
    assert profile.joint_rad_to_opening_fraction(mid_rad) == pytest.approx(0.316456, abs=1e-5)

    # Palm <-> nip exact round-trip under arbitrary orientation, with palm +X kept upright (+Z_base).
    q = geom.build_grasp_palm_quat([1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], pitch_down_rad=0.6)
    assert float(geom.quat_xyzw_to_rot(q)[:, 0] @ np.array([0.0, 0.0, 1.0])) > 0.0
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
        assert clearance >= 0.0115 - 1e-9
        assert profile.hand_min_table_clearance(lifted, q, table_origin, normal) == pytest.approx(0.0115, abs=1e-9)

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
    profile = geom.load_gripper_profile("openarm_stock")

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
    profile = geom.load_gripper_profile("openarm_fine_tip")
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
    assert abs(plan1.travel_dir_base @ plan2.travel_dir_base) < 1e-6

    # Landscape towel (wide along Y) still chooses symmetric near_to_far Fold 1 when prefer_near_to_far_first=True.
    fp_land = perc.TowelFootprint(
        corners_base={
            "near_left": np.array([0.42, 0.36, 0.60]),
            "near_right": np.array([0.42, -0.36, 0.60]),
            "far_left": np.array([0.84, 0.36, 0.60]),
            "far_right": np.array([0.84, -0.36, 0.60]),
        },
        center_base=np.array([0.63, 0.0, 0.60]),
        long_axis_base=np.array([0.0, 1.0, 0.0]),
        short_axis_base=np.array([1.0, 0.0, 0.0]),
        length_m=0.72, width_m=0.42, area_m2=0.3024, mask_area_m2=0.295,
        rectangularity=0.97, aspect_ratio=1.71, appearance=dummy_app,
        mask_area_px=12000, depth_used=True, camera="left_arm+right_arm",
    )
    assert traj.choose_fold_plan(fp_land, 1, plane, bundle.parameters).direction_name == "near_to_far"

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
        self.profile = self.geom.load_gripper_profile(name, params=params)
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
                lift_patch_base=self.lifted_corners,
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
                "tools": [{"name": name} for name in ("evo_dynamics", "evo_set_impedance", "evo_move_pair", "evo_follow_path", "evo_set_grip")],
                "fixed_sim_joints": self.fixed_sim_joints,
                "workspace": {"frame": "base_link", "min": [0.15, -0.65, 0.2], "max": [1.05, 0.65, 1.4]},
            }
        if tool == "evo_dynamics":
            return {"micro_dynamics": {"sag_q50_rad": [0.0] * 7, "normal_force_n": 0.0, "normal_force_z": 0.0, "ridge_calibrated": True}}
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
            return {"ok": True, "side": kwargs["side"], "valid_for_s": kwargs["valid_for_s"]}
        if tool == "evo_follow_path":
            self._action_seq += 1
            wp = kwargs["waypoints"][-1]
            side = kwargs["contact_stop"]["side"] if "contact_stop" in kwargs else ("left" if "left" in wp else "right")
            assert set(wp) == {side, "speed_scale"}
            setattr(self, side + "_palm", copy.deepcopy(wp[side]))
            return {"state": "accepted", "action_id": f"act-{self._action_seq}"}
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
            p_l = self.profile.nip_position_from_palm(mid + sep / 2, last_wp["left_quaternion_xyzw"])
            p_r = self.profile.nip_position_from_palm(mid - sep / 2, last_wp["right_quaternion_xyzw"])
            near_table = (
                p_l[2] <= self.table_origin[2] + 0.035 and p_r[2] <= self.table_origin[2] + 0.035
            )
            self._laydown = "contact_stop" in kwargs or (self.grippers_closed and near_table)
            if self.grippers_closed and not self._laydown and len(kwargs["waypoints"]) == 1:
                self._proof_lift_attempts += 1
                if self.fail_first_proof_lift and self._proof_lift_attempts == 1:
                    self.lifted_corners = None
                else:
                    # Render the elevated cloth at the physical nip, not the palm origin.
                    p_l_t = p_l.copy()
                    p_r_t = p_r.copy()
                    p_l_t[2] = self.table_origin[2]
                    p_r_t[2] = self.table_origin[2]
                    self.lifted_corners = np.vstack([p_l_t, p_r_t])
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


def _bringup_params(base_params: dict[str, Any]) -> dict[str, Any]:
    """Explicit opt-in for mock stations with partial views, unlimited reach and approximate FK."""
    params = copy.deepcopy(base_params)
    params["reach"].update(require_full_preview=False, enable_pre_pull=True, allow_laydown_clamp=True)
    params["perception"].update(require_view_agreement=False, multi_cam_max_registration_disagreement_m=0.045)
    params["pickup"]["max_retries"] = 2
    ver = params["verification"]
    ver.update({key: False for key in ver if key.startswith("enforce_")})
    ver.update(verify_gripper_urdf=False, min_fold_rectangularity=0.4, max_release_error_m=0.045)
    ver.pop("max_palm_error_m")
    return params


def _strict_params(base_params: dict[str, Any], *, mode: str | None = None) -> dict[str, Any]:
    """Enable strict qualification gates on top of the bundle's bring-up defaults."""
    p = _bringup_params(base_params)
    if mode is not None:
        p["mode"] = mode
    p["dynamics"]["sag_compensation"] = True
    p["dynamics"]["use_contact_stop"] = True
    p["dynamics"]["strict_dynamics_check"] = True
    v = p["verification"]
    v["verify_gripper_urdf"] = True
    v["gripper_urdf_tol_m"] = 0.001
    v["enforce_proof_lift"] = True
    v["enforce_laydown_gate"] = True
    v["enforce_mid_fold_gate"] = True
    v["enforce_fold2_handoff_gate"] = True
    v["enforce_terminal_gate"] = True
    v["max_release_error_m"] = 0.008
    v["max_grasp_aperture_m"] = 0.012
    v["area_ratio_tolerance"] = 0.14
    v["min_fold_rectangularity"] = 0.65
    return p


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
    assert replay["passed"] == 0 and replay["failed"] == 1, replay
    called_tools = [name for name, _ in env_preview.calls]
    assert "evo_observe" in called_tools
    assert "evo_move_pair" not in called_tools
    assert "evo_set_grip" not in called_tools

    # 2. Full autonomous quarter-fold live execution in strict mode (including proof-lift retry on attempt 1!).
    _, fn = load_policy(BUNDLE_DIR)
    strict_full = _strict_params(PolicyBundle.load(BUNDLE_DIR).parameters, mode="full_quarter_fold")
    env_full = FakeEvoTowelEnv(ws, fail_first_proof_lift=True)
    res_strict = fn(env_full, strict_full, execute=True, workspace=ws, output_dir=tmp_path / "run_full_strict")
    assert res_strict.ok is True, res_strict
    assert res_strict.step == "quarter_fold_complete"
    assert env_full._proof_lift_attempts == 3
    assert res_strict.measured["terminal_verification"]["area_ratio"] == pytest.approx(0.25, abs=0.06)
    assert (tmp_path / "run_full_strict" / "trace.json").is_file()
    grip_sides = [args["side"] for name, args in env_full.calls if name == "evo_set_grip"]
    assert grip_sides and all(s == "both" for s in grip_sides)
    assert any(name == "evo_move_pair" and "contact_stop" in args for name, args in env_full.calls)

    # 2b. The same out-of-reach scene must stop before any contact under shipped settings.
    env_default = FakeEvoTowelEnv(ws)
    summary_full = run_policy_bundle(
        BUNDLE_DIR, ws, tmp_path / "run_full", execute=True, episodes=1, context_factory=lambda: env_default
    )
    assert summary_full["ok"] is False, summary_full
    assert summary_full["outcomes"][0]["result"]["step"] in ("localize_initial_towel", "fold1_pickup")
    assert not any(t in ("evo_move_pair", "evo_set_grip") for t, _ in env_default.calls)
    assert (tmp_path / "run_full" / "episode-001" / "trace.json").is_file()

    # 3. Stage-1 neon-v4-apex parity mode ("fold2_only") in strict mode with contact_stop!
    params_f2 = _strict_params(PolicyBundle.load(BUNDLE_DIR).parameters, mode="fold2_only")
    env_f2 = FakeEvoTowelEnv(ws, start_half_folded=True)
    out_f2 = fn(env_f2, params_f2, execute=True, workspace=ws, output_dir=tmp_path / "run_f2")
    assert out_f2.ok is True, out_f2
    assert out_f2.step == "fold2_complete"
    assert out_f2.measured["gripper_profile"] == "openarm_fine_tip"
    assert any(name == "evo_set_grip" and args["side"] == "both" for name, args in env_f2.calls)
    assert any(name == "evo_move_pair" and "contact_stop" in args for name, args in env_f2.calls)

    # 4. Refuses cleanly before motion when finger_joint1 is configured as fixed/simulated (even in bring-up).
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
    test_params = _strict_params(bundle.parameters, mode="fold2_only")
    out = run(env, test_params, execute=True, workspace=tmp_path)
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
    test_params = _strict_params(bundle.parameters, mode=mode)
    out = run(env, test_params, execute=True, workspace=tmp_path)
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


@pytest.mark.parametrize(
    "towel_rgb,table_rgb",
    [
        ((240, 240, 238), (34, 34, 38)),    # white towel on matte black Jetson-105 table
        ((28, 48, 95), (205, 200, 194)),    # dark navy towel on bright table
    ],
)
@pytest.mark.parametrize("focal_px", [490.0, 520.0])
def test_multi_wrist_plane_fit_and_shared_segmentation(towel_rgb, table_rgb, focal_px):
    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    table_origin = np.array([0.62, 0.0, 0.72])
    table_normal = np.array([0.03, -0.02, 1.0])
    table_normal /= np.linalg.norm(table_normal)

    k_narrow = np.array([[focal_px, 0.0, 320.0], [0.0, focal_px, 180.0], [0.0, 0.0, 1.0]])
    # Left wrist looks primarily at the +Y half; right wrist looks primarily at the -Y half.
    cam_l = perc.CameraModel(
        name="left_arm",
        width=640,
        height=360,
        k_mat=k_narrow,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.28, 0.24, 1.18]), np.array([0.64, 0.20, 0.72]), np.array([1.0, 0.0, 0.0])
        ),
    )
    cam_r = perc.CameraModel(
        name="right_arm",
        width=640,
        height=360,
        k_mat=k_narrow,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.28, -0.24, 1.18]), np.array([0.64, -0.20, 0.72]), np.array([1.0, 0.0, 0.0])
        ),
    )
    rgb_l, depth_l = _render_synthetic_table_scene(
        cam_model=cam_l,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.02, 0.0),
        towel_size_m=(0.40, 0.68),
        towel_yaw_rad=0.0,
        towel_rgb=towel_rgb,
        table_rgb=table_rgb,
    )
    rgb_r, depth_r = _render_synthetic_table_scene(
        cam_model=cam_r,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.02, 0.0),
        towel_size_m=(0.40, 0.68),
        towel_yaw_rad=0.0,
        towel_rgb=towel_rgb,
        table_rgb=table_rgb,
    )

    plane = perc.fit_tabletop_plane_multi([(cam_l, depth_l), (cam_r, depth_r)], params)
    assert plane.broad_support
    assert plane.camera == "left_arm+right_arm"
    assert abs(float(plane.normal @ table_normal)) > 0.999
    assert abs(float((plane.origin - table_origin) @ table_normal)) < 0.005

    evidence = {}
    fp = perc.segment_towel_multi_camera(
        [
            {"camera": cam_l, "rgb": rgb_l, "depth": depth_l},
            {"camera": cam_r, "rgb": rgb_r, "depth": depth_r},
        ],
        plane,
        params,
        diagnostics=evidence,
        workspace_xy=((0.11, 0.88), (-0.55, 0.55)),
    )
    if focal_px == 520.0:
        # Both masks agree, but this narrower view cuts through the near hem.
        assert fp is None
        assert evidence["reason"] == "wrist_frame_clips_hem"
        assert 0 < evidence["wrist_perimeter_coverage"] < 1
        return
    assert fp is not None
    assert evidence["wrist_perimeter_coverage"] == 1
    corners = np.array(list(fp.corners_base.values()))
    assert all(not cam.project_base_points(corners)[1].all() for cam in (cam_l, cam_r))
    assert fp.camera == "left_arm+right_arm"
    # Identical RGB masks cannot compensate for a bad depth extrinsic.
    from dataclasses import replace
    tilted = cam_l.camera_to_base.copy()
    tilted[2, 3] += 0.018
    evidence = {}
    assert perc.segment_towel_multi_camera(
        [{"camera": replace(cam_l, camera_to_base=tilted), "rgb": rgb_l, "depth": depth_l},
         {"camera": cam_r, "rgb": rgb_r, "depth": depth_r}],
        plane, params, workspace_xy=((0.11, 0.88), (-0.55, 0.55)), diagnostics=evidence,
    ) is None
    assert evidence["shared_height_gap_p90_m"] > evidence["max_registration_gap_m"]
    assert fp.length_m == pytest.approx(0.68, rel=0.14)
    assert fp.width_m == pytest.approx(0.40, rel=0.14)
    assert fp.rectangularity >= 0.80

    # Empty tabletop must return None (never hallucinate a towel).
    empty_l, empty_dl = _render_synthetic_table_scene(
        cam_model=cam_l,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.0, 0.0),
        towel_size_m=(0.0, 0.0),
        towel_yaw_rad=0.0,
        towel_rgb=towel_rgb,
        table_rgb=table_rgb,
    )
    empty_r, empty_dr = _render_synthetic_table_scene(
        cam_model=cam_r,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.0, 0.0),
        towel_size_m=(0.0, 0.0),
        towel_yaw_rad=0.0,
        towel_rgb=towel_rgb,
        table_rgb=table_rgb,
    )
    assert (
        perc.segment_towel_multi_camera(
            [
                {"camera": cam_l, "rgb": empty_l, "depth": empty_dl},
                {"camera": cam_r, "rgb": empty_r, "depth": empty_dr},
            ],
            plane,
            params,
        )
        is None
    )


def test_verify_proof_lift_combines_dual_wrist_evidence(tmp_path):
    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    env = FakeEvoTowelEnv(tmp_path)
    k_narrow = np.array([[560.0, 0.0, 320.0], [0.0, 560.0, 180.0], [0.0, 0.0, 1.0]])
    cam_l = perc.CameraModel(
        name="left_arm",
        width=640,
        height=360,
        k_mat=k_narrow,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.48, 0.24, 0.92]), np.array([0.56, 0.22, 0.60]), np.array([1.0, 0.0, 0.0])
        ),
    )
    cam_r = perc.CameraModel(
        name="right_arm",
        width=640,
        height=360,
        k_mat=k_narrow,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.48, -0.24, 0.92]), np.array([0.56, -0.22, 0.60]), np.array([1.0, 0.0, 0.0])
        ),
    )
    plane = perc.TablePlane(
        origin=env.table_origin,
        normal=env.table_normal,
        mad_m=0.0,
        inlier_fraction=1.0,
        span_major_m=1.0,
        span_minor_m=1.0,
        broad_support=True,
        camera="left_arm+right_arm",
    )
    points = np.array([[0.56, 0.22, 0.60], [0.56, -0.22, 0.60]])
    raised = points + 0.045 * env.table_normal
    palms = (np.eye(4), np.eye(4))
    palms[0][:3, 3] = np.array([0.32, 0.32, 0.95])
    palms[1][:3, 3] = np.array([0.32, -0.32, 0.95])

    rgb_over, d_over = _render_synthetic_table_scene(
        cam_model=env.base_cam, table_origin=env.table_origin, table_normal=env.table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.36, 0.52), towel_yaw_rad=0.0, towel_rgb=env.towel_rgb,
    )
    fp = perc.segment_towel_on_table(rgb_over, d_over, env.base_cam, plane, params)
    assert fp is not None
    detector = perc.WristHemDetector(env.profile, fp.appearance, plane, params)

    rgb_l0, d_l0 = _render_synthetic_table_scene(
        cam_model=cam_l, table_origin=env.table_origin, table_normal=env.table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.36, 0.52), towel_yaw_rad=0.0, towel_rgb=env.towel_rgb,
    )
    rgb_r0, d_r0 = _render_synthetic_table_scene(
        cam_model=cam_r, table_origin=env.table_origin, table_normal=env.table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.36, 0.52), towel_yaw_rad=0.0, towel_rgb=env.towel_rgb,
    )

    rgb_l1, d_l1 = _render_synthetic_table_scene(
        cam_model=cam_l, table_origin=env.table_origin, table_normal=env.table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.36, 0.52), towel_yaw_rad=0.0, towel_rgb=env.towel_rgb,
        lift_patch_base=points[:1],
    )
    rgb_r1, d_r1 = _render_synthetic_table_scene(
        cam_model=cam_r, table_origin=env.table_origin, table_normal=env.table_normal,
        towel_center_2d=(0.01, 0.0), towel_size_m=(0.36, 0.52), towel_yaw_rad=0.0, towel_rgb=env.towel_rgb,
        lift_patch_base=points[1:],
    )

    before = {
        "cams": {
            "left_arm": {"camera": cam_l, "rgb": rgb_l0, "depth": d_l0, "meta": {"capture_us": 100}},
            "right_arm": {"camera": cam_r, "rgb": rgb_r0, "depth": d_r0, "meta": {"capture_us": 100}},
        },
        "palms": palms,
        "openings": (0.72, 0.72),
    }
    after_one = {
        "cams": {
            "left_arm": {"camera": cam_l, "rgb": rgb_l1, "depth": d_l1, "meta": {"capture_us": 200}},
            "right_arm": {"camera": cam_r, "rgb": rgb_r0, "depth": d_r0, "meta": {"capture_us": 200}},
        },
        "palms": palms,
        "openings": (0.02, 0.02),
    }
    after_both = {
        "cams": {
            "left_arm": {"camera": cam_l, "rgb": rgb_l1, "depth": d_l1, "meta": {"capture_us": 200}},
            "right_arm": {"camera": cam_r, "rgb": rgb_r1, "depth": d_r1, "meta": {"capture_us": 200}},
        },
        "palms": palms,
        "openings": (0.02, 0.02),
    }
    assert not perc.verify_proof_lift(
        detector=detector, before=before, after=after_one, grasp_points_base=points, nips_base=raised, params=params
    )["ok"]
    res = perc.verify_proof_lift(
        detector=detector, before=before, after=after_both, grasp_points_base=points, nips_base=raised, params=params
    )
    assert res["ok"] is True
    assert res["camera"] == "left_arm+right_arm"


class FakeWristOnlyEvoEnv(FakeEvoTowelEnv):
    """Simulates a Jetson-105 wrist-only station (uncalibrated base, hanging arms at startup)."""

    def __init__(
        self,
        workspace: Path,
        *,
        start_hanging: bool = True,
        start_half_folded: bool = False,
        fixed_sim_joints: list[str] | None = None,
    ) -> None:
        super().__init__(
            workspace,
            fixed_sim_joints=fixed_sim_joints
            if fixed_sim_joints is not None
            else ["carriage_joint", "neck_pitch_joint", "neck_yaw_joint"],
            start_half_folded=start_half_folded,
        )
        self.observe_pose_reached = not start_hanging
        self.arm_joints: dict[str, float] = {
            "left_joint1": 0.18,
            "left_joint2": 0.0,
            "left_joint3": 0.0,
            "left_joint4": 0.0,
            "left_joint5": 0.0,
            "left_joint6": 0.0,
            "left_joint7": 0.0,
            "right_joint1": -0.18,
            "right_joint2": 0.0,
            "right_joint3": 0.0,
            "right_joint4": 0.0,
            "right_joint5": 0.0,
            "right_joint6": 0.0,
            "right_joint7": 0.0,
        }

    def _write_obs(self) -> dict[str, Any]:
        self._obs_seq += 1
        frame_dir = self.workspace / "runtime" / "frames" / f"wrist-obs-{self._obs_seq:03d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        center_2d, size_m = self._current_towel_geom()
        cameras_meta: dict[str, Any] = {}

        # Uncalibrated RGB-only base camera (just like Jetson-105 robot-active.yaml).
        dummy_base = np.full((360, 640, 3), 50, dtype=np.uint8)
        base_path = frame_dir / "base.jpg"
        cv2.imwrite(str(base_path), dummy_base)
        cameras_meta["base"] = {
            "path": str(base_path.relative_to(self.workspace)),
            "width": 640,
            "height": 360,
            "depth_available": False,
            "camera_to_base": None,
            "geometry_validated": False,
            "capture_us": self._obs_seq * 100_000,
        }

        k_wrist = np.array([[360.0, 0.0, 320.0], [0.0, 360.0, 180.0], [0.0, 0.0, 1.0]])
        if not self.observe_pose_reached:
            # Hanging arms: wrists point straight down at the concrete floor (z=0.0, out of table bounds).
            cam_l = self.perc.CameraModel(
                name="left_arm", width=640, height=360, k_mat=k_wrist,
                distortion=np.zeros(0), distortion_model=None,
                camera_to_base=_look_at_camera_to_base(
                    np.array([0.38, 0.14, 0.49]), np.array([0.38, 0.14, 0.0]), np.array([1.0, 0.0, 0.0])
                ),
            )
            cam_r = self.perc.CameraModel(
                name="right_arm", width=640, height=360, k_mat=k_wrist,
                distortion=np.zeros(0), distortion_model=None,
                camera_to_base=_look_at_camera_to_base(
                    np.array([0.42, -0.17, 0.49]), np.array([0.42, -0.17, 0.0]), np.array([1.0, 0.0, 0.0])
                ),
            )
            for cam in (cam_l, cam_r):
                rgb = np.full((cam.height, cam.width, 3), 90, dtype=np.uint8)
                depth_u16 = np.zeros((cam.height, cam.width), dtype=np.uint16)
                rgb_path = frame_dir / f"{cam.name}.jpg"
                depth_path = frame_dir / f"{cam.name}_depth.png"
                cv2.imwrite(str(rgb_path), rgb)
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
            return {"observation_id": f"wrist-obs-{self._obs_seq:03d}", "cameras": cameras_meta}

        # Raised wrist cameras: panoramic dual-wrist view over tabletop.
        cam_l = self.perc.CameraModel(
            name="left_arm", width=640, height=360, k_mat=k_wrist,
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.array([0.20, 0.16, 1.28]), np.array([0.60, 0.04, 0.60]), np.array([1.0, 0.0, 0.0])
            ),
        )
        cam_r = self.perc.CameraModel(
            name="right_arm", width=640, height=360, k_mat=k_wrist,
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.array([0.20, -0.16, 1.28]), np.array([0.60, -0.04, 0.60]), np.array([1.0, 0.0, 0.0])
            ),
        )
        for idx, cam in enumerate((cam_l, cam_r)):
            patch = None
            if self.lifted_corners is not None:
                patch = self.lifted_corners[idx : idx + 1]
            rgb, depth_u16 = _render_synthetic_table_scene(
                cam_model=cam,
                table_origin=self.table_origin,
                table_normal=self.table_normal,
                towel_center_2d=center_2d,
                towel_size_m=size_m,
                towel_yaw_rad=0.0,
                towel_rgb=self.towel_rgb,
                lift_patch_base=patch,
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
        return {"observation_id": f"wrist-obs-{self._obs_seq:03d}", "cameras": cameras_meta}

    def value(self, tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_status":
            res = super().value(tool, **kwargs)
            res["state"]["positions"].update(self.arm_joints)
            return res
        if tool == "evo_move_body":
            self.calls.append((tool, copy.deepcopy(kwargs)))
            self._action_seq += 1
            for k, v in kwargs.get("targets", {}).items():
                self.arm_joints[str(k)] = float(v)
            if abs(self.arm_joints.get("left_joint4", 0.0)) > 1.2:
                self.observe_pose_reached = True
                self.left_palm["position"] = [0.22, 0.24, 1.05]
                self.right_palm["position"] = [0.22, -0.24, 1.05]
            return {"state": "accepted", "action_id": f"act-{self._action_seq}"}
        return super().value(tool, **kwargs)


def test_observation_runner_moves_only_arms_and_saves_settled_view(tmp_path):
    env = FakeWristOnlyEvoEnv(tmp_path)
    out = tmp_path / "out"
    receipt = run_policy_bundle(BUNDLE_DIR, tmp_path, out, observe_only=True, context_factory=lambda: env)
    assert receipt["observe_only"] and receipt["ok"], receipt
    result = receipt["outcomes"][0]["result"]
    assert result["step"] == "observation_complete"
    assert not result["measured"]["goal_achieved"]
    repeat = result["measured"]["repeat_localization"]
    assert repeat["source"] == "wrist_rgb"
    assert repeat["max_corner_shift_m"] == max(repeat["corner_shifts_m"].values()) <= repeat["tolerance_m"]
    assert result["measured"]["table_plane"]["broad_support"]
    # The fake model accepts both paths even though this towel crosses the old X cutoff.
    reach = result["measured"]["reach_preview"]
    assert reach["ok"] and reach["first_fold_ok"] and reach["second_fold_predicted"]
    assert sum(t == "evo_preview" and a["action"]["kind"] == "move_pair" for t, a in env.calls) == 2
    spec = PolicyBundle.load(BUNDLE_DIR).parameters["observe"]
    moves = [args for name, args in env.calls if name == "evo_move_body"]
    assert moves == [{"targets": step, "speed_scale": spec["speed_scale"]} for step in spec["waypoints"]]
    assert [a["action"] for t, a in env.calls if t == "evo_preview" and a["action"]["kind"] == "move_body"] == [
        {"kind": "move_body", **args} for args in moves
    ]
    assert not any(t in ("evo_set_grip", "evo_move_pair", "evo_set_impedance", "evo_drive") for t, _ in env.calls)
    trace = json.loads((out / "episode-001" / "trace.json").read_text())["trace"]
    assert [(e["tag"], e["observation_id"]) for e in trace if e["event"] == "keyframe"] == [
        ("observe_start", "wrist-obs-001"), ("observe", "wrist-obs-002"), ("confirm_scene", "wrist-obs-003"),
    ]


@pytest.mark.parametrize("case", ["at_view", "retained", "stale", "tracking", "no_depth", "refused"])
def test_observation_only_fails_closed_and_avoids_unnecessary_motion(tmp_path, case):
    bundle, run = load_policy(BUNDLE_DIR)
    params = bundle.parameters
    params["mode"] = "observe_only"
    params["observe"]["settle_s"] = 0
    env = FakeWristOnlyEvoEnv(tmp_path, start_hanging=case != "at_view")
    if case == "at_view":
        env.arm_joints.update(params["observe"]["waypoints"][-1])
    env.grippers_closed = case == "retained"
    original = env.value

    def value(tool, **kw):
        reply = original(tool, **kw)
        if tool == "evo_observe":
            if case == "stale":
                reply["observation_id"] = "frozen"
            if case == "no_depth":
                reply["cameras"]["left_arm"].pop("depth_path")
        if tool == "evo_status" and case == "tracking":
            reply["state"]["positions"]["left_joint1"] = 0.18
        if tool == "evo_preview" and case == "refused":
            return {"valid": False, "reason": "refused"}
        return reply

    env.value = value
    out = tmp_path / "out"
    result = run(env, params, execute=True, workspace=tmp_path, output_dir=out)
    assert result.ok == (case == "at_view"), result
    assert sum(t == "evo_move_body" for t, _ in env.calls) == {"stale": 2, "tracking": 1}.get(case, 0)
    assert not any(t in ("evo_set_grip", "evo_move_pair", "evo_set_impedance") for t, _ in env.calls)
    trace = json.loads((out / "trace.json").read_text())["trace"]
    if case == "stale":
        assert not any(e.get("tag") == "observe" for e in trace)
    if case == "refused":
        assert any(e.get("tag") == "observe" and e["observation_id"] == "wrist-obs-001" for e in trace)


def test_observation_requires_broad_dual_wrist_table_support(monkeypatch):
    from types import SimpleNamespace

    p = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    assert not params["perception"]["allow_narrow_plane_support"]
    assert params["perception"]["max_edge_error_m"] == 0.01
    params["mode"] = "observe_only"
    cams = {name: {"camera": object(), "depth": object()} for name in ("base", "left_arm", "right_arm")}
    plane = SimpleNamespace(camera="left_arm+right_arm", broad_support=False)
    monkeypatch.setattr(p, "fit_tabletop_plane_multi", lambda *a: plane)
    monkeypatch.setattr(p, "fit_tabletop_plane", lambda *a: pytest.fail("single-camera fallback"))
    assert "narrow_plane_support" in p.calibrate_table_from_cams(cams, params)[1]
    plane.broad_support = True
    assert p.calibrate_table_from_cams(cams, params) == (plane, "")
    plane.camera = "left_arm"
    assert p.calibrate_table_from_cams(cams, params)[0] is None
    del cams["right_arm"]
    assert p.calibrate_table_from_cams(cams, params)[0] is None


def test_wrist_only_station_moves_to_observe_and_completes_quarter_fold(tmp_path):
    bundle, run = load_policy(BUNDLE_DIR)
    params = _bringup_params(bundle.parameters)
    params["observe"]["settle_s"] = 0.0
    params["verification"]["post_release_settle_s"] = 0.0
    # Inject a fixed_sim_joint into observe waypoint to verify it is stripped cleanly.
    params["observe"]["waypoints"][0]["carriage_joint"] = 0.25

    # 1. Dry-run preview from hanging arms previews observe waypoints without moving.
    ws_prev = tmp_path / "ws_prev"
    ws_prev.mkdir()
    env_prev = FakeWristOnlyEvoEnv(ws_prev, start_hanging=True)
    res_prev = run(env_prev, params, execute=False, workspace=ws_prev, output_dir=tmp_path / "out_prev")
    assert res_prev.ok is False
    assert res_prev.why == "observe_pose_preview_ok_requires_execute"
    assert res_prev.measured["observe_preview_ok"] is True
    trace = json.loads((tmp_path / "out_prev" / "trace.json").read_text())["trace"]
    assert [e["observation_id"] for e in trace if e.get("tag") == "observe"] == ["wrist-obs-001"]
    assert not any(e["event"] == "table_plane_calibrated" for e in trace)
    assert not any(t in ("evo_move_body", "evo_move_pair", "evo_set_grip") for t, _ in env_prev.calls)
    body_previews = [
        args["action"]
        for t, args in env_prev.calls
        if t == "evo_preview" and args["action"].get("kind") == "move_body"
    ]
    assert len(body_previews) == len(params["observe"]["waypoints"])
    assert all("carriage_joint" not in act["targets"] for act in body_previews)

    # 2. Live execution from hanging arms raises wrists via observe, calibrates, and completes quarter-fold.
    ws_live = tmp_path / "ws_live"
    ws_live.mkdir()
    env_live = FakeWristOnlyEvoEnv(ws_live, start_hanging=True)
    res_live = run(env_live, params, execute=True, workspace=ws_live, output_dir=tmp_path / "out_live")
    assert res_live.ok is True, res_live
    assert res_live.step == "quarter_fold_complete"
    assert res_live.measured["table_plane"]["camera"] == "left_arm+right_arm"
    assert res_live.measured["terminal_verification"]["area_ratio"] == pytest.approx(0.25, abs=0.06)
    move_bodies = [args["targets"] for t, args in env_live.calls if t == "evo_move_body"]
    # 2 initial observe waypoints + 1 fold1_verify_observe + 1 fold2_verify_observe.
    assert len(move_bodies) == 4
    assert all("carriage_joint" not in targets for targets in move_bodies)

    # 3. fold2_only never moves to observe before handoff, verifies per-hand across wrists, then observes post-release.
    ws_f2 = tmp_path / "ws_f2"
    ws_f2.mkdir()
    params_f2 = copy.deepcopy(params)
    params_f2["mode"] = "fold2_only"
    env_f2 = FakeWristOnlyEvoEnv(ws_f2, start_hanging=False, start_half_folded=True)
    res_f2 = run(env_f2, params_f2, execute=True, workspace=ws_f2, output_dir=tmp_path / "out_f2")
    assert res_f2.ok is True, res_f2
    assert res_f2.step == "fold2_complete"
    motion_tools = [t for t, _ in env_f2.calls if t in ("evo_move_body", "evo_move_pair", "evo_set_grip")]
    assert motion_tools[0] == "evo_move_pair"
    assert motion_tools[-1] == "evo_move_body"


def test_supervised_horizon_chunking_for_move_body_and_move_pair(tmp_path, monkeypatch):
    bundle, run = load_policy(BUNDLE_DIR)
    params = _bringup_params(bundle.parameters)
    params["observe"]["settle_s"] = 0.0
    params["verification"]["post_release_settle_s"] = 0.0

    # Simulate Jetson-105 --supervised velocity caps (0.075 rad/s arm, 0.05 rad/s finger)
    # and enforce Evo's 30 s MAX_POINTS preparation horizon on evo_preview.
    ws = tmp_path / "ws_sup"
    ws.mkdir()
    env = FakeWristOnlyEvoEnv(ws, start_hanging=True)
    orig_value = env.value
    supervised_limits = {
        **{f"left_joint{i}": {"velocity": 0.075, "acceleration": 0.3} for i in range(1, 8)},
        **{f"right_joint{i}": {"velocity": 0.075, "acceleration": 0.3} for i in range(1, 8)},
        "left_finger_joint1": {"velocity": 0.05, "acceleration": 0.2},
        "right_finger_joint1": {"velocity": 0.05, "acceleration": 0.2},
    }
    split_once = {"done": False}

    def supervised_value(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_value(tool, **kwargs)
            res["joint_limits"] = supervised_limits
            return res
        if tool == "evo_preview":
            act = kwargs["action"]
            if act.get("kind") == "move_body":
                scale = float(act.get("speed_scale", 1.0))
                max_dur = max(
                    abs(float(goal) - float(env.arm_joints.get(j, 0.0))) / (0.075 * scale)
                    for j, goal in act["targets"].items()
                )
                if max_dur >= 29.0:
                    raise RuntimeError('EvoRefused: "trajectory exceeds preparation horizon"')
            elif act.get("kind") == "move_pair" and len(act.get("waypoints", [])) >= 10 and not split_once["done"]:
                split_once["done"] = True
                raise RuntimeError('EvoRefused: "trajectory exceeds preparation horizon"')
        elif tool == "evo_move_body":
            scale = float(kwargs.get("speed_scale", 1.0))
            max_dur = max(
                abs(float(goal) - float(env.arm_joints.get(j, 0.0))) / (0.075 * scale)
                for j, goal in kwargs["targets"].items()
            )
            if max_dur >= 29.0:
                raise RuntimeError('EvoRefused: "trajectory exceeds preparation horizon"')
        elif tool == "evo_move_pair" and len(kwargs.get("waypoints", [])) >= 10 and not split_once["done"]:
            split_once["done"] = True
            raise RuntimeError('EvoRefused: "trajectory exceeds preparation horizon"')
        return orig_value(tool, **kwargs)

    monkeypatch.setattr(env, "value", supervised_value)

    # Dry-run preview from hanging arms must succeed within horizon on chunk 0 without raising.
    res_prev = run(env, params, execute=False, workspace=ws, output_dir=tmp_path / "out_prev")
    assert res_prev.ok is False
    assert res_prev.why == "observe_pose_preview_ok_requires_execute"
    assert res_prev.measured["observe_preview_ok"] is True

    # Joint motion still chunks horizon refusals. Recheck Cartesian descent from the measured hover.
    env.calls.clear()
    split_once["done"] = False
    res_live = run(env, params, execute=True, workspace=ws, output_dir=tmp_path / "out_live")
    assert res_live.ok is True, res_live
    assert res_live.step == "quarter_fold_complete"
    assert split_once["done"] is True
    previews = [args["action"] for t, args in env.calls if t == "evo_preview"]
    assert previews and all(a["kind"] == "move_pair" for a in previews)
    move_bodies = [args for t, args in env.calls if t == "evo_move_body"]
    # Hanging -> wp0 splits into multiple segments under 0.075 rad/s while respecting observe speed_scale.
    assert len(move_bodies) >= 5
    observe_scale = float(params["observe"]["speed_scale"])
    assert all(args["speed_scale"] <= observe_scale + 1e-9 for args in move_bodies)
    # Requested move_pair speed_scales are respected as an upper bound (never boosted to 1.0).
    pair_wps = [wp for t, args in env.calls if t == "evo_move_pair" for wp in args["waypoints"]]
    assert pair_wps and any(wp.get("speed_scale", 1.0) < 0.9 for wp in pair_wps)
    assert all(0.0 < wp.get("speed_scale", 1.0) <= 1.0 for wp in pair_wps)


def test_bringup_gates_degrade_gracefully_and_log_telemetry(tmp_path, monkeypatch):
    import json

    bundle, run = load_policy(BUNDLE_DIR)
    params = _bringup_params(bundle.parameters)
    params["dynamics"]["sag_compensation"] = True  # verify graceful degradation even when requested
    params["dynamics"]["use_contact_stop"] = True  # verify graceful degradation even when requested
    params["observe"]["settle_s"] = 0.0
    params["verification"]["post_release_settle_s"] = 0.0

    # 1. Full quarter-fold in default bring-up mode survives missing URDF pads, missing sag/contact
    #    dynamics, failed proof lift, and >45 mm laydown sag without getting stuck holding the towel.
    ws = tmp_path / "ws_bu"
    ws.mkdir()
    out_dir = tmp_path / "out_bu"
    env = FakeEvoTowelEnv(ws, fail_first_proof_lift=True)
    orig_val = env.value
    sagged_once = {"done": False}

    def degraded_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_fk" and "joints" in kwargs:
            raise RuntimeError("unknown frame: left_left_finger_pad")
        if tool == "evo_dynamics":
            return {"micro_dynamics": {"sag_q50_rad": [float("nan")] * 7, "normal_force_n": None, "normal_force_z": None}}
        reply = orig_val(tool, **kwargs)
        if tool == "evo_move_pair" and env._laydown and not sagged_once["done"]:
            sagged_once["done"] = True
            # Inject 60 mm static sag (> 45 mm bring-up tolerance); robot MUST still release & withdraw.
            env.right_palm["position"][2] += 0.06
        return reply

    monkeypatch.setattr(env, "value", degraded_val)
    res = run(env, params, execute=True, workspace=ws, output_dir=out_dir)
    assert res.ok is True, res
    assert res.step == "quarter_fold_complete"
    assert sagged_once["done"] is True
    # Confirm sag_compensation and contact_stop were both degraded off before motion.
    pair_calls = [args for t, args in env.calls if t == "evo_move_pair"]
    assert pair_calls and all("sag_compensation" not in a and "contact_stop" not in a for a in pair_calls)
    trace_data = json.loads((out_dir / "trace.json").read_text())["trace"]
    degraded_flags = {ev["disabled"] for ev in trace_data if ev.get("event") == "dynamics_degraded"}
    assert degraded_flags == {"sag_compensation", "use_contact_stop"}
    bypassed = {ev["gate"] for ev in trace_data if ev.get("event") == "gate_bypassed"}
    assert {"verify_gripper_urdf", "proof_lift", "laydown"} <= bypassed

    # 2. fold2_only bring-up closes & retains open grips in place and proceeds even without lifted cloth.
    ws_f2 = tmp_path / "ws_bu_f2"
    ws_f2.mkdir()
    params_f2 = _bringup_params(bundle.parameters)
    params_f2["mode"] = "fold2_only"
    params_f2["verification"]["post_release_settle_s"] = 0.0
    env_f2 = FakeEvoTowelEnv(ws_f2, start_half_folded=True)
    env_f2.grippers_closed = False
    env_f2.right_finger = -0.65
    env_f2.lifted_corners = None
    out_f2 = run(env_f2, params_f2, execute=True, workspace=ws_f2, output_dir=tmp_path / "out_bu_f2")
    assert out_f2.ok is True, out_f2
    assert out_f2.step == "fold2_complete"
    assert any(t == "evo_set_grip" and a["retain"] is True for t, a in env_f2.calls)

    # 3. Per-camera plane diagnostics report all failed cameras (never just the last camera).
    ws_err = tmp_path / "ws_err"
    ws_err.mkdir()
    env_err = FakeWristOnlyEvoEnv(ws_err, start_hanging=True)
    params_no_obs = _bringup_params(bundle.parameters)
    params_no_obs["observe"]["enabled"] = False
    out_err = run(env_err, params_no_obs, execute=False, workspace=ws_err)
    assert out_err.ok is False
    assert "base:uncalibrated" in out_err.why
    assert "left_arm:" in out_err.why and "right_arm:" in out_err.why

    # 4. Hardware safety checks (not armed / motion_blocked) STILL block live motion in bring-up mode.
    env_unarmed = FakeEvoTowelEnv(ws)
    orig_unarmed = env_unarmed.value
    monkeypatch.setattr(
        env_unarmed,
        "value",
        lambda tool, **kw: {**orig_unarmed(tool, **kw), "armed": False} if tool == "evo_status" else orig_unarmed(tool, **kw),
    )
    out_unarmed = run(env_unarmed, bundle.parameters, execute=True, workspace=ws)
    assert out_unarmed.ok is False and out_unarmed.why == "robot_not_armed"


def test_multi_wrist_registration_bloat_requires_agreement_or_one_independent_mask():
    bundle, _ = load_policy(BUNDLE_DIR)
    perc = _load_bundle_mod("perception")

    table_origin = np.array([0.65, 0.0, 0.68])
    table_normal = np.array([0.0, 0.0, 1.0])
    plane = perc.TablePlane(
        origin=table_origin,
        normal=table_normal,
        mad_m=0.002,
        inlier_fraction=0.95,
        span_major_m=0.8,
        span_minor_m=0.6,
        broad_support=True,
        camera="left_arm+right_arm",
    )
    k_wrist = np.array([[360.0, 0.0, 320.0], [0.0, 360.0, 180.0], [0.0, 0.0, 1.0]])
    cam_r = perc.CameraModel(
        name="right_arm",
        width=640,
        height=360,
        k_mat=k_wrist,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.36, -0.16, 1.02]), np.array([0.68, 0.03, 0.68]), np.array([1.0, 0.0, 0.0])
        ),
    )
    cam_l_true = perc.CameraModel(
        name="left_arm",
        width=640,
        height=360,
        k_mat=k_wrist,
        distortion=np.zeros(0),
        distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.34, 0.16, 1.02]), np.array([0.68, 0.03, 0.68]), np.array([1.0, 0.0, 0.0])
        ),
    )
    # 34 x 42 cm white towel on dark tabletop, centered at table 2D (+0.02, +0.03) -> X=[0.50, 0.84], Y=[-0.18, +0.24].
    rgb_r, dep_r = _render_synthetic_table_scene(
        cam_model=cam_r,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.02, 0.03),
        towel_size_m=(0.34, 0.42),
        towel_yaw_rad=0.0,
        towel_rgb=(235, 235, 235),
        table_rgb=(38, 40, 44),
    )
    rgb_l, dep_l = _render_synthetic_table_scene(
        cam_model=cam_l_true,
        table_origin=table_origin,
        table_normal=table_normal,
        towel_center_2d=(0.02, 0.03),
        towel_size_m=(0.34, 0.42),
        towel_yaw_rad=0.0,
        towel_rgb=(235, 235, 235),
        table_rgb=(38, 40, 44),
    )
    # Perturb reported left camera_to_base by (+5 cm X, -7 cm Y) to mimic extrinsic misregistration.
    shifted_c2b = cam_l_true.camera_to_base.copy()
    shifted_c2b[:3, 3] += np.array([0.05, -0.07, 0.0])
    cam_l_bad = perc.CameraModel(
        name="left_arm",
        width=cam_l_true.width,
        height=cam_l_true.height,
        k_mat=cam_l_true.k_mat,
        distortion=cam_l_true.distortion,
        distortion_model=cam_l_true.distortion_model,
        camera_to_base=shifted_c2b,
        depth_scale_m=cam_l_true.depth_scale_m,
    )
    views = [
        {"camera": cam_l_bad, "rgb": rgb_l, "depth": dep_l},
        {"camera": cam_r, "rgb": rgb_r, "depth": dep_r},
    ]
    assert perc.segment_towel_multi_camera(views, plane, bundle.parameters) is None
    fp = perc.segment_towel_multi_camera(views, plane, _bringup_params(bundle.parameters))
    assert fp is not None
    assert fp.camera in {"left_arm", "right_arm"}
    assert abs(fp.area_m2 - (0.34 * 0.42)) < 0.025
    expected_max = 0.84 if fp.camera == "right_arm" else 0.89
    assert max(float(p[0]) for p in fp.corners_base.values()) == pytest.approx(expected_max, abs=0.03)


def test_fold1_apex_scale_pre_pull_reach_clamp_and_fold1_only_mode(tmp_path):
    bundle, run = load_policy(BUNDLE_DIR)
    geom = _load_bundle_mod("geometry")
    perc = _load_bundle_mod("perception")
    traj = _load_bundle_mod("trajectories")

    profile = geom.load_gripper_profile(bundle.parameters["gripper_profile"], params=bundle.parameters)
    plane = perc.TablePlane(
        origin=np.array([0.65, 0.0, 0.68]),
        normal=np.array([0.0, 0.0, 1.0]),
        mad_m=0.002,
        inlier_fraction=0.95,
        span_major_m=0.8,
        span_minor_m=0.6,
        broad_support=True,
        camera="right_arm",
    )
    dummy_app = perc.ClothAppearance(
        chroma_mean_normrgb=np.array([0.33, 0.33, 0.34]),
        chroma_radius=0.12,
        lab_mean=np.array([92.0, 0.0, 0.0]),
        lab_std=np.array([5.0, 3.0, 3.0]),
        min_intensity_sum=30.0,
        source="test",
    )
    fp_far = perc.TowelFootprint(
        corners_base={
            "near_left": np.array([0.51, 0.24, 0.68]),
            "near_right": np.array([0.50, -0.18, 0.68]),
            "far_left": np.array([0.86, 0.23, 0.68]),
            "far_right": np.array([0.85, -0.19, 0.68]),
        },
        center_base=np.array([0.68, 0.025, 0.68]),
        long_axis_base=np.array([0.0, 1.0, 0.0]),
        short_axis_base=np.array([1.0, 0.0, 0.0]),
        length_m=0.42,
        width_m=0.35,
        area_m2=0.147,
        mask_area_m2=0.145,
        rectangularity=0.95,
        aspect_ratio=1.2,
        appearance=dummy_app,
        mask_area_px=5000,
        depth_used=True,
        camera="right_arm",
    )

    plan_far = traj.choose_fold_plan(fp_far, 1, plane, bundle.parameters)
    assert traj.compute_pre_pull_distance_m(plan_far, bundle.parameters) == 0
    pull_m = traj.compute_pre_pull_distance_m(plan_far, _bringup_params(bundle.parameters))
    assert 0.06 <= pull_m <= 0.12
    pp = traj.pre_pull_waypoints(plan_far, pull_m, profile, plane, bundle.parameters)
    assert len(pp["approach_and_gather"]) == 3 and len(pp["slide"]) == 3 and len(pp["lift_clear"]) == 1
    assert pp["pull_vector_base"][0] < -0.05

    # Reach clamp pulls excess receiving X inward cleanly.
    clamped, info = traj.clamp_fold_plan_reach(plan_far, plane, _bringup_params(bundle.parameters))
    assert info is not None and info["clamped_shift_m"] > 0.0
    assert float(clamped.left_receive_base[0]) < float(plan_far.left_receive_base[0])

    # fold1.apex_scale lowers peak hinge height relative to apex_scale=1.0.
    p_full = _bringup_params(bundle.parameters)
    p_full["fold1"]["apex_scale"] = 1.0
    p_flat = _bringup_params(bundle.parameters)
    p_flat["fold1"]["apex_scale"] = 0.5
    s_l = clamped.left_grasp_base + np.array([0.0, 0.0, 0.055])
    s_r = clamped.right_grasp_base + np.array([0.0, 0.0, 0.055])
    c_full, _ = traj.first_fold_hinge_waypoints(
        s_l, s_r, clamped.left_quat_xyzw, clamped.right_quat_xyzw, clamped.crease_line_2d, profile, plane, p_full
    )
    c_flat, _ = traj.first_fold_hinge_waypoints(
        s_l, s_r, clamped.left_quat_xyzw, clamped.right_quat_xyzw, clamped.crease_line_2d, profile, plane, p_flat
    )
    assert max(w["midpoint"][2] for w in c_flat) < max(w["midpoint"][2] for w in c_full) - 0.03

    # End-to-end live run in fold1_only mode with a far towel triggers pre-pull and stops after Fold 1.
    ws = tmp_path / "ws_f1_only"
    ws.mkdir()
    env = FakeEvoTowelEnv(ws)
    towel_shift = {"dx": 0.0}

    def far_towel_geom() -> tuple[tuple[float, float], tuple[float, float]]:
        # table_origin.x = 0.55 -> Stage 0 at dx=0 spans X=[0.50, 0.85] (0.35 x 0.42 m), triggering pre-pull.
        if env.fold_stage == 0:
            return (0.125 + towel_shift["dx"], 0.0), (0.35, 0.42)
        return (0.2125 + towel_shift["dx"], 0.0), (0.175, 0.42)

    env._current_towel_geom = far_towel_geom  # type: ignore[method-assign]
    orig_val = env.value

    def shift_on_pre_pull(tool: str, **kwargs: Any) -> dict[str, Any]:
        res = orig_val(tool, **kwargs)
        if tool == "evo_move_pair" and env.grippers_closed:
            wps = kwargs.get("waypoints", [])
            if len(wps) == 3 and wps[-1]["midpoint"][0] < wps[0]["midpoint"][0] - 0.03:
                towel_shift["dx"] += float(wps[-1]["midpoint"][0] - wps[0]["midpoint"][0])
        return res

    env.value = shift_on_pre_pull  # type: ignore[method-assign]
    params_f1 = _bringup_params(bundle.parameters)
    params_f1["mode"] = "fold1_only"
    params_f1["verification"]["post_release_settle_s"] = 0.0

    # Dry-run preview also previews pre-pull cleanly without moving.
    out_prev = run(env, params_f1, execute=False, workspace=ws, output_dir=tmp_path / "out_f1_prev")
    assert out_prev.ok is True, out_prev
    assert out_prev.step == "preview_complete"

    # Live fold1_only executes pre-pull + Fold 1 and stops cleanly at fold1_complete.
    env.calls.clear()
    env.fold_stage = 0
    towel_shift["dx"] = 0.0
    out_live = run(env, params_f1, execute=True, workspace=ws, output_dir=tmp_path / "out_f1_live")
    assert out_live.ok is True, out_live
    assert out_live.step == "fold1_complete"
    assert out_live.measured["pre_pull_executed"] is True
    assert out_live.measured["fold1_direction"] == "near_to_far"


def test_joint_space_hover_model_busy_retry_and_rate_limit_backoff(tmp_path, monkeypatch):
    import json

    bundle, run = load_policy(BUNDLE_DIR)
    ws = tmp_path / "ws_hover_ik"
    ws.mkdir()
    env = FakeWristOnlyEvoEnv(ws, start_hanging=False)
    orig_val = env.value
    injected = {"ik_busy": False, "pair_busy": False, "multi_accel": False, "single_accel": False}

    def enhanced_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_val(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_ik":
            env.calls.append((tool, copy.deepcopy(kwargs)))
            if not injected["ik_busy"]:
                injected["ik_busy"] = True
                raise RuntimeError('EvoRefused: {"code": "refused", "message": "model busy during control tick"}')
            joints = {
                **{f"left_joint{i}": 0.1 * i for i in range(1, 8)},
                **{f"right_joint{i}": -0.1 * i for i in range(1, 8)},
            }
            return {"joints": joints, "min_limit_margin_rad": 0.18, "tightest_joint": "right_joint4"}
        if tool == "evo_move_pair":
            wps = kwargs.get("waypoints", [])
            if not injected["pair_busy"]:
                injected["pair_busy"] = True
                raise RuntimeError('EvoRefused: {"code": "refused", "message": "model busy during control tick"}')
            if len(wps) >= 6 and not injected["multi_accel"]:
                injected["multi_accel"] = True
                raise RuntimeError(
                    'EvoRefused: {"code": "refused", "message": "path acceleration limit: left_joint4; increase segment duration"}'
                )
            if len(wps) == 1 and not injected["single_accel"]:
                injected["single_accel"] = True
                raise RuntimeError(
                    'EvoRefused: {"code": "refused", "message": "path acceleration limit: right_joint4; increase segment duration"}'
                )
        return orig_val(tool, **kwargs)

    monkeypatch.setattr(env, "value", enhanced_val)
    params = _bringup_params(bundle.parameters)
    params["mode"] = "fold1_only"
    params["observe"]["settle_s"] = 0.0
    params["verification"]["post_release_settle_s"] = 0.0
    params["dynamics"]["model_busy_backoff_s"] = [0.0, 0.0, 0.0]

    out_dir = tmp_path / "out_hover_ik"
    res = run(env, params, execute=True, workspace=ws, output_dir=out_dir)
    assert res.ok is True, res
    assert res.step == "fold1_complete"
    assert all(injected.values()), injected
    # Joint-space hover solved via evo_ik and executed via evo_move_body.
    assert any(t == "evo_ik" for t, _ in env.calls)
    assert any(t == "evo_move_body" for t, _ in env.calls)
    trace = json.loads((out_dir / "trace.json").read_text())["trace"]
    events = {ev.get("event") for ev in trace}
    assert {"hover_ik_solved", "model_busy_retry", "rate_limit_split", "rate_limit_slowdown"} <= events


def test_three_tier_model_busy_retry_across_tools_and_dispatched_no_retry(tmp_path, monkeypatch):
    import json
    from sdk.evo import EvoActionFailed

    bundle, run = load_policy(BUNDLE_DIR)
    ws = tmp_path / "ws_busy_all"
    ws.mkdir()
    env = FakeWristOnlyEvoEnv(ws, start_hanging=False)
    orig_val = env.value
    busy_once = {
        "evo_capabilities": False,
        "evo_status": False,
        "evo_fk": False,
        "evo_dynamics": False,
        "evo_observe": False,
        "evo_ik": False,
        "evo_move_body": False,
        "evo_move_pair": False,
        "evo_set_grip": False,
    }

    def busy_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            if not busy_once[tool]:
                busy_once[tool] = True
                raise RuntimeError('EvoRefused: {"code": "refused", "message": "model busy during control tick"}')
            res = orig_val(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool in busy_once and not busy_once[tool]:
            busy_once[tool] = True
            raise RuntimeError('EvoRefused: {"code": "refused", "message": "model busy during control tick"}')
        if tool == "evo_ik":
            env.calls.append((tool, copy.deepcopy(kwargs)))
            joints = {
                **{f"left_joint{i}": 0.1 * i for i in range(1, 8)},
                **{f"right_joint{i}": -0.1 * i for i in range(1, 8)},
            }
            return {"joints": joints, "min_limit_margin_rad": 0.2, "tightest_joint": "right_joint4"}
        return orig_val(tool, **kwargs)

    monkeypatch.setattr(env, "value", busy_val)
    params = _bringup_params(bundle.parameters)
    params["mode"] = "fold1_only"
    params["observe"]["settle_s"] = 0.0
    params["verification"]["post_release_settle_s"] = 0.0
    params["dynamics"]["sag_compensation"] = True
    params["dynamics"]["model_busy_backoff_s"] = [0.0, 0.0, 0.0, 0.0]

    out_dir = tmp_path / "out_busy_all"
    res = run(env, params, execute=True, workspace=ws, output_dir=out_dir)
    assert res.ok is True, res
    assert all(busy_once.values()), busy_once
    trace = json.loads((out_dir / "trace.json").read_text())["trace"]
    retries = [ev for ev in trace if ev.get("event") == "model_busy_retry"]
    assert len(retries) >= len(busy_once)

    # Dispatched EvoActionFailed and ambiguous/timeout errors MUST NEVER retry.
    from sdk.evo import call_with_busy_retry

    dispatched_calls = {"n": 0}

    def fail_dispatched() -> None:
        dispatched_calls["n"] += 1
        raise EvoActionFailed({"state": "failed", "reason": "model busy during control tick", "physical_stop_verified": False})

    with pytest.raises(EvoActionFailed):
        call_with_busy_retry(fail_dispatched, backoff_s=(0.0, 0.0), label="dispatched_test", trace=[])
    assert dispatched_calls["n"] == 1

    ambiguous_calls = {"n": 0}

    def fail_ambiguous() -> None:
        ambiguous_calls["n"] += 1
        raise RuntimeError("action_id=act-9 accepted then timeout after model busy during control tick")

    with pytest.raises(RuntimeError):
        call_with_busy_retry(fail_ambiguous, backoff_s=(0.0, 0.0), label="ambiguous_test", trace=[])
    assert ambiguous_calls["n"] == 1


def test_three_tier_laydown_safety_and_terminal_gate_separation(tmp_path, monkeypatch):
    import json

    bundle, run = load_policy(BUNDLE_DIR)

    # 1. Tier-3 hardware stop (contact_detected / unverified stop) MUST abort even in bring-up (enforce_laydown_gate=False).
    for fault_kind in ("contact_detected", "unverified_stop"):
        ws = tmp_path / f"ws_t3_{fault_kind}"
        ws.mkdir()
        env = FakeEvoTowelEnv(ws, start_half_folded=True)
        orig_val = env.value

        def inject_t3(tool: str, **kwargs: Any) -> dict[str, Any]:
            if tool == "evo_move_pair" and len(kwargs.get("waypoints", [])) >= 8 and env.grippers_closed:
                # S1 laydown leg
                if env._move_pair_count >= 1:
                    env.calls.append((tool, copy.deepcopy(kwargs)))
                    return {"state": "accepted", "action_id": "t3-laydown"}
            if tool == "evo_action_status" and kwargs.get("action_id") == "t3-laydown":
                if fault_kind == "contact_detected":
                    return {
                        "action_id": "t3-laydown",
                        "state": "succeeded",
                        "physical_stop_verified": True,
                        "reason": "contact_detected",
                    }
                return {
                    "action_id": "t3-laydown",
                    "state": "succeeded",
                    "physical_stop_verified": False,
                    "reason": "completed",
                }
            return orig_val(tool, **kwargs)

        monkeypatch.setattr(env, "value", inject_t3)
        params = _bringup_params(bundle.parameters)
        params["mode"] = "fold2_only"
        params["verification"]["enforce_laydown_gate"] = False
        params["verification"]["post_release_settle_s"] = 0.0

        if fault_kind == "contact_detected":
            res = run(env, params, execute=True, workspace=ws, output_dir=tmp_path / f"out_t3_{fault_kind}")
            assert res.ok is False and "laydown_interrupted:contact_detected" in res.why
        else:
            from sdk.evo import EvoActionFailed

            with pytest.raises(EvoActionFailed):
                run(env, params, execute=True, workspace=ws, output_dir=tmp_path / f"out_t3_{fault_kind}")

        # Verify robot NEVER opened grippers or withdrew after contact_detected or unverified stop.
        moves = [t for t, _ in env.calls if t in ("evo_set_grip", "evo_move_pair")]
        assert moves[-1] == "evo_move_pair"

    # 2. Tier-3 stale feedback (feedback_fresh=False) MUST abort even when enforce_proof_lift=False.
    ws_stale = tmp_path / "ws_stale"
    ws_stale.mkdir()
    env_stale = FakeEvoTowelEnv(ws_stale)
    orig_stale = env_stale.value
    close_seen = {"done": False}

    def inject_stale(tool: str, **kwargs: Any) -> dict[str, Any]:
        res = orig_stale(tool, **kwargs)
        if tool == "evo_set_grip" and kwargs.get("retain") is True:
            close_seen["done"] = True
        if tool == "evo_status" and close_seen["done"]:
            res["feedback_fresh"] = False
        return res

    monkeypatch.setattr(env_stale, "value", inject_stale)
    params_bu = _bringup_params(bundle.parameters)
    params_bu["mode"] = "fold1_only"
    params_bu["verification"]["enforce_proof_lift"] = False
    res_stale = run(env_stale, params_bu, execute=True, workspace=ws_stale)
    assert res_stale.ok is False and res_stale.why == "robot_feedback_not_fresh"

    # 3. Tier-1 terminal quality mismatch logs gate_bypassed and completes in bring-up (enforce_terminal_gate=False).
    ws_term = tmp_path / "ws_term"
    ws_term.mkdir()
    out_term = tmp_path / "out_term"
    env_term = FakeEvoTowelEnv(ws_term, start_half_folded=True)
    params_term = _bringup_params(bundle.parameters)
    params_term["mode"] = "fold2_only"
    params_term["verification"]["enforce_terminal_gate"] = False
    params_term["verification"]["post_release_settle_s"] = 0.0
    params_term["verification"]["min_fold_rectangularity"] = 1.05  # impossible quality bar
    res_term = run(env_term, params_term, execute=True, workspace=ws_term, output_dir=out_term)
    assert res_term.ok is True, res_term
    assert res_term.measured["terminal_verification"]["ok"] is False
    trace_term = json.loads((out_term / "trace.json").read_text())["trace"]
    assert any(ev.get("event") == "gate_bypassed" and ev.get("gate") == "terminal_verify" for ev in trace_term)


def test_three_tier_ik_fallback_sweep_preview_and_exhaustion(tmp_path, monkeypatch):
    import json

    bundle, run = load_policy(BUNDLE_DIR)
    geom = _load_bundle_mod("geometry")

    # 1. With evo_ik enabled: refuse nominal 15 deg pitch, accept 25 deg pitch -> logs ik_fallback_selected & succeeds.
    ws_ik = tmp_path / "ws_ik_fb"
    ws_ik.mkdir()
    out_ik = tmp_path / "out_ik_fb"
    env_ik = FakeEvoTowelEnv(ws_ik)
    orig_ik = env_ik.value
    refused_nominal = {"count": 0}

    def ik_pitch_gate(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_ik(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_ik":
            env_ik.calls.append((tool, copy.deepcopy(kwargs)))
            q_l = kwargs["left"]["quaternion_xyzw"]
            # Palm +Z points along approach pitched down by pitch_down_rad -> -z component = sin(pitch).
            rot = geom.quat_xyzw_to_rot(q_l)
            pitch_deg = math.degrees(math.asin(float(np.clip(-rot[2, 2], -1.0, 1.0))))
            if pitch_deg < 22.0:
                refused_nominal["count"] += 1
                raise RuntimeError(
                    'EvoRefused: {"code": "refused", "message": "IK target unreachable within tolerance and joint margin"}'
                )
            return {
                "joints": {
                    **{f"left_joint{i}": 0.1 * i for i in range(1, 8)},
                    **{f"right_joint{i}": -0.1 * i for i in range(1, 8)},
                },
                "min_limit_margin_rad": 0.22,
                "tightest_joint": "right_joint4",
            }
        if tool == "evo_move_body":
            env_ik.calls.append((tool, copy.deepcopy(kwargs)))
            env_ik._action_seq += 1
            return {"state": "accepted", "action_id": f"act-{env_ik._action_seq}"}
        return orig_ik(tool, **kwargs)

    monkeypatch.setattr(env_ik, "value", ik_pitch_gate)
    params_ik = _bringup_params(bundle.parameters)
    params_ik["mode"] = "fold1_only"
    params_ik["pickup"]["grasp_pitch_down_deg"] = 15.0
    params_ik["pickup"]["pitch_candidates_deg"] = [25.0, 45.0, 60.0]
    params_ik["verification"]["post_release_settle_s"] = 0.0
    res_ik = run(env_ik, params_ik, execute=True, workspace=ws_ik, output_dir=out_ik)
    assert res_ik.ok is True, res_ik
    assert res_ik.step == "fold1_complete"
    assert refused_nominal["count"] >= 1
    trace_ik = json.loads((out_ik / "trace.json").read_text())["trace"]
    selected = [ev for ev in trace_ik if ev.get("event") == "ik_fallback_selected"]
    assert selected and selected[0]["pitch_deg"] >= 25.0 and selected[0]["validated_via"] == "evo_ik+evo_preview"

    # 2. Without evo_ik: refuse wide grasp span (inset 0.15) on move_pair & preview, accept inset 0.22 via preview sweep.
    ws_prev = tmp_path / "ws_prev_fb"
    ws_prev.mkdir()
    out_prev = tmp_path / "out_prev_fb"
    env_prev = FakeEvoTowelEnv(ws_prev)
    orig_prev = env_prev.value
    refused_span = {"count": 0}

    def span_gate(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_move_pair":
            wps = kwargs.get("waypoints", [])
            if len(wps) == 1 and float(np.linalg.norm(wps[0]["separation"])) > 0.288:
                refused_span["count"] += 1
                raise RuntimeError(
                    'EvoRefused: {"code": "refused", "message": "IK target unreachable within tolerance and joint margin"}'
                )
        if tool == "evo_preview":
            act = kwargs.get("action", {})
            if act.get("kind") == "move_pair":
                for wp in act.get("waypoints", []):
                    if float(np.linalg.norm(wp["separation"])) > 0.288:
                        return {
                            "valid": False,
                            "reason": "IK target unreachable within tolerance and joint margin",
                        }
        return orig_prev(tool, **kwargs)

    monkeypatch.setattr(env_prev, "value", span_gate)
    res_prev = run(env_prev, params_ik, execute=True, workspace=ws_prev, output_dir=out_prev)
    assert res_prev.ok is True, res_prev
    assert refused_span["count"] >= 1
    trace_prev = json.loads((out_prev / "trace.json").read_text())["trace"]
    sel_prev = [ev for ev in trace_prev if ev.get("event") == "ik_fallback_selected"]
    assert sel_prev and sel_prev[0]["inset"] == pytest.approx(0.22) and sel_prev[0]["validated_via"] == "evo_preview"

    # 3. Tier-3 exhaustion: all candidates fail IK -> re-observes once, logs ik_fallback_exhausted, aborts cleanly.
    ws_exh = tmp_path / "ws_ik_exh"
    ws_exh.mkdir()
    out_exh = tmp_path / "out_ik_exh"
    env_exh = FakeEvoTowelEnv(ws_exh)
    orig_exh = env_exh.value

    def always_refuse_ik(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_exh(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_ik":
            env_exh.calls.append((tool, copy.deepcopy(kwargs)))
            raise RuntimeError(
                'EvoRefused: {"code": "refused", "message": "IK target unreachable within tolerance and joint margin"}'
            )
        return orig_exh(tool, **kwargs)

    monkeypatch.setattr(env_exh, "value", always_refuse_ik)
    res_exh = run(env_exh, params_ik, execute=True, workspace=ws_exh, output_dir=out_exh)
    assert res_exh.ok is False
    assert "ik_unreachable" in res_exh.why
    assert not any(t in ("evo_move_pair", "evo_set_grip", "evo_move_body") for t, _ in env_exh.calls)
    trace_exh = json.loads((out_exh / "trace.json").read_text())["trace"]
    events_exh = {ev.get("event") for ev in trace_exh}
    assert {"ik_fallback_reobserve", "ik_fallback_exhausted"} <= events_exh


def test_hover_self_collision_preview_selects_25deg_and_rechecks_after_grip_open(tmp_path, monkeypatch):
    import json

    bundle, run = load_policy(BUNDLE_DIR)
    geom = _load_bundle_mod("geometry")

    def _pitch_encoded_joints(q_xyzw: list[float]) -> dict[str, float]:
        rot = geom.quat_xyzw_to_rot(q_xyzw)
        pitch_deg = round(math.degrees(math.asin(float(np.clip(-rot[2, 2], -1.0, 1.0)))), 2)
        return {
            **{f"left_joint{i}": 0.1 * i for i in range(1, 7)},
            "left_joint7": round(pitch_deg * 0.01, 5),
            **{f"right_joint{i}": -0.1 * i for i in range(1, 7)},
            "right_joint7": round(-pitch_deg * 0.01, 5),
        }

    # 1. Nominal 15 deg passes evo_ik but fails evo_preview(move_body) with torso self-collision;
    #    25 deg passes both evo_ik and hover evo_preview, re-checks after opening grippers, and completes.
    ws_ok = tmp_path / "ws_sc_ok"
    ws_ok.mkdir()
    out_ok = tmp_path / "out_sc_ok"
    env_ok = FakeEvoTowelEnv(ws_ok)
    orig_ok = env_ok.value
    preview_25_hits = {"n": 0}
    dispatched_hover_j7: list[float] = []

    def sc_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_ok(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_ik":
            env_ok.calls.append((tool, copy.deepcopy(kwargs)))
            return {
                "joints": _pitch_encoded_joints(kwargs["left"]["quaternion_xyzw"]),
                "min_limit_margin_rad": 0.12,
                "tightest_joint": "right_joint4",
            }
        if tool == "evo_preview":
            env_ok.calls.append((tool, copy.deepcopy(kwargs)))
            act = kwargs.get("action", {})
            if act.get("kind") == "move_body":
                j7 = float(act["targets"]["left_joint7"])
                if j7 < 0.22:
                    raise RuntimeError(
                        'EvoRefused: {"code": "refused", "message": "model: \\"self collision: base_link_0 / left_link6_0; left_link6_0 / middle_link_0;\\""}'
                    )
                preview_25_hits["n"] += 1
                return {"valid": True, "duration_s": 3.5}
            return {"valid": True}
        if tool == "evo_move_body":
            env_ok.calls.append((tool, copy.deepcopy(kwargs)))
            dispatched_hover_j7.append(float(kwargs["targets"]["left_joint7"]))
            env_ok._action_seq += 1
            return {"state": "accepted", "action_id": f"act-{env_ok._action_seq}"}
        return orig_ok(tool, **kwargs)

    monkeypatch.setattr(env_ok, "value", sc_val)
    params = _bringup_params(bundle.parameters)
    params["mode"] = "fold1_only"
    params["pickup"]["grasp_pitch_down_deg"] = 15.0
    params["pickup"]["pitch_candidates_deg"] = [25.0, 45.0, 60.0]
    params["verification"]["post_release_settle_s"] = 0.0
    res_ok = run(env_ok, params, execute=True, workspace=ws_ok, output_dir=out_ok)
    assert res_ok.ok is True, res_ok
    assert res_ok.step == "fold1_complete"
    # Previewed once in preflight selection and re-checked once right before dispatch after opening grippers.
    assert preview_25_hits["n"] >= 2
    assert dispatched_hover_j7 and all(j7 >= 0.24 for j7 in dispatched_hover_j7)
    trace_ok = json.loads((out_ok / "trace.json").read_text())["trace"]
    sel = [ev for ev in trace_ok if ev.get("event") == "ik_fallback_selected"]
    assert sel and sel[0]["pitch_deg"] == pytest.approx(25.0) and sel[0]["validated_via"] == "evo_ik+evo_preview"
    assert any(ev.get("event") == "preview" and ev.get("duration_s") == pytest.approx(3.5) for ev in trace_ok)

    # 2. All hover candidates self-collide -> Tier-3 abort with zero motion dispatched.
    ws_all = tmp_path / "ws_sc_all"
    ws_all.mkdir()
    out_all = tmp_path / "out_sc_all"
    env_all = FakeEvoTowelEnv(ws_all)
    orig_all = env_all.value

    def sc_all_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_all(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_ik":
            env_all.calls.append((tool, copy.deepcopy(kwargs)))
            return {
                "joints": _pitch_encoded_joints(kwargs["left"]["quaternion_xyzw"]),
                "min_limit_margin_rad": 0.12,
                "tightest_joint": "right_joint4",
            }
        if tool == "evo_preview" and kwargs.get("action", {}).get("kind") == "move_body":
            env_all.calls.append((tool, copy.deepcopy(kwargs)))
            raise RuntimeError(
                'EvoRefused: {"code": "refused", "message": "model: \\"self collision: base_link_0 / left_link6_0;\\""}'
            )
        return orig_all(tool, **kwargs)

    monkeypatch.setattr(env_all, "value", sc_all_val)
    res_all = run(env_all, params, execute=True, workspace=ws_all, output_dir=out_all)
    assert res_all.ok is False and "no_valid_approach" in res_all.why
    assert not any(t in ("evo_move_body", "evo_move_pair", "evo_set_grip") for t, _ in env_all.calls)

    # 3. Selected hover invalidated after opening grippers -> never dispatches colliding move_body.
    ws_inv = tmp_path / "ws_sc_inv"
    ws_inv.mkdir()
    out_inv = tmp_path / "out_sc_inv"
    env_inv = FakeEvoTowelEnv(ws_inv)
    orig_inv = env_inv.value
    opened_grippers = {"done": False}

    def sc_inv_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_capabilities":
            res = orig_inv(tool, **kwargs)
            res["tools"] = list(res.get("tools", [])) + [{"name": "evo_ik"}, {"name": "evo_move_body"}]
            return res
        if tool == "evo_set_grip":
            opened_grippers["done"] = True
            return orig_inv(tool, **kwargs)
        if tool == "evo_ik":
            env_inv.calls.append((tool, copy.deepcopy(kwargs)))
            return {
                "joints": _pitch_encoded_joints(kwargs["left"]["quaternion_xyzw"]),
                "min_limit_margin_rad": 0.12,
                "tightest_joint": "right_joint4",
            }
        if tool == "evo_preview" and kwargs.get("action", {}).get("kind") == "move_body":
            env_inv.calls.append((tool, copy.deepcopy(kwargs)))
            j7 = float(kwargs["action"]["targets"]["left_joint7"])
            if opened_grippers["done"] or j7 < 0.22:
                raise RuntimeError(
                    'EvoRefused: {"code": "refused", "message": "model: \\"self collision: base_link_0 / left_link6_0;\\""}'
                )
            return {"valid": True, "duration_s": 3.5}
        return orig_inv(tool, **kwargs)

    monkeypatch.setattr(env_inv, "value", sc_inv_val)
    res_inv = run(env_inv, params, execute=True, workspace=ws_inv, output_dir=out_inv)
    assert res_inv.ok is False and "no_valid_approach" in res_inv.why
    assert not any(t in ("evo_move_body", "evo_move_pair") for t, _ in env_inv.calls)


@pytest.mark.parametrize(
    "err_msg",
    [
        "path acceleration limit: right_joint3; increase segment duration",
        "sag_compensation (0.69s ramp): path acceleration limit: right_joint3; increase segment duration",
    ],
)
def test_sag_compensation_rate_limit_falls_back_immediately(tmp_path, monkeypatch, err_msg):
    """When sag_compensation trips an unannotated or sag-labeled rate limit, disable sag immediately."""
    from sdk.evo import Evo

    ws = tmp_path / "ws_sag_fb"
    ws.mkdir()
    env = FakeEvoTowelEnv(ws)
    orig_val = env.value
    seen_calls: list[dict[str, Any]] = []

    def sag_fail_val(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_move_pair":
            seen_calls.append(copy.deepcopy(kwargs))
            if kwargs.get("sag_compensation") is True:
                raise RuntimeError(f'EvoRefused: {{"code": "refused", "message": "{err_msg}"}}')
        return orig_val(tool, **kwargs)

    monkeypatch.setattr(env, "value", sag_fail_val)
    wp = {
        "midpoint": [0.55, 0.0, 0.78],
        "separation": [0.0, 0.30, 0.0],
        "left_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "right_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "speed_scale": 0.55,
    }
    trace: list[dict[str, Any]] = []
    res = Evo(env).move_pair_safe(
        [wp],
        joint_vel_limits={"left_joint1": 0.3, "right_joint1": 0.3},
        sag_compensation=True,
        label="descend_test",
        trace=trace,
    )
    assert res["state"] == "succeeded"
    # Exactly 2 attempts: 1st with sag_compensation=True, 2nd immediately with sag_compensation=False
    # at the EXACT same speed_scale (never burning retries shrinking speed_scale).
    assert len(seen_calls) == 2
    assert seen_calls[0].get("sag_compensation") is True
    assert "sag_compensation" not in seen_calls[1]
    assert seen_calls[0]["waypoints"][0]["speed_scale"] == seen_calls[1]["waypoints"][0]["speed_scale"]
    degraded = [ev for ev in trace if ev.get("event") == "dynamics_degraded"]
    assert len(degraded) == 1 and degraded[0]["disabled"] == "sag_compensation"
    assert not any(ev.get("event") == "rate_limit_slowdown" for ev in trace)


def test_steep_top_down_and_independent_left_right_wrist_orientations():
    geom = _load_bundle_mod("geometry")
    perc = _load_bundle_mod("perception")
    traj = _load_bundle_mod("trajectories")
    bundle = PolicyBundle.load(BUNDLE_DIR)
    profile = geom.load_gripper_profile("openarm_fine_tip")

    plane = perc.TablePlane(
        origin=np.array([0.55, 0.0, 0.65]),
        normal=np.array([0.0, 0.0, 1.0]),
        mad_m=0.0, inlier_fraction=1.0, span_major_m=1.0, span_minor_m=1.0,
        broad_support=True, camera="left_arm+right_arm",
    )
    app = perc.ClothAppearance(
        chroma_mean_normrgb=np.array([0.33, 0.33, 0.34]), chroma_radius=0.12,
        lab_mean=np.array([80.0, 0.0, 0.0]), lab_std=np.array([5.0, 5.0, 5.0]),
        min_intensity_sum=30.0, source="test",
    )
    fp = perc.TowelFootprint(
        corners_base={
            "near_left": np.array([0.45, 0.20, 0.65]),
            "near_right": np.array([0.45, -0.20, 0.65]),
            "far_left": np.array([0.80, 0.20, 0.65]),
            "far_right": np.array([0.80, -0.20, 0.65]),
        },
        center_base=np.array([0.625, 0.0, 0.65]),
        long_axis_base=np.array([1.0, 0.0, 0.0]),
        short_axis_base=np.array([0.0, 1.0, 0.0]),
        length_m=0.35, width_m=0.40, area_m2=0.14, mask_area_m2=0.14,
        rectangularity=0.98, aspect_ratio=1.14, appearance=app,
        mask_area_px=8000, depth_used=True, camera="left_arm+right_arm",
    )

    # 1. Independent left/right steep pitches + opposing toe-in yaw produce distinct valid SO(3) palm quats.
    params_asym = _bringup_params(bundle.parameters)
    params_asym["pickup"]["left_pitch_down_deg"] = 60.0
    params_asym["pickup"]["right_pitch_down_deg"] = 45.0
    params_asym["pickup"]["left_yaw_offset_deg"] = 15.0
    params_asym["pickup"]["right_yaw_offset_deg"] = -15.0
    plan_asym = traj.choose_fold_plan(fp, 1, plane, params_asym)
    assert not np.allclose(plan_asym.left_quat_xyzw, plan_asym.right_quat_xyzw)
    rot_l = geom.quat_xyzw_to_rot(plan_asym.left_quat_xyzw)
    rot_r = geom.quat_xyzw_to_rot(plan_asym.right_quat_xyzw)
    assert math.degrees(math.asin(float(np.clip(-rot_l[2, 2], -1.0, 1.0)))) == pytest.approx(60.0, abs=0.2)
    assert math.degrees(math.asin(float(np.clip(-rot_r[2, 2], -1.0, 1.0)))) == pytest.approx(45.0, abs=0.2)

    # 2. Steep top-down "across_edge" mode aligns palm +Y jaw axis along travel_dir (+X) instead of edge (+Y).
    params_across = _bringup_params(bundle.parameters)
    params_across["pickup"]["grasp_pitch_down_deg"] = 75.0
    params_across["pickup"]["jaw_axis_mode"] = "across_edge"
    plan_across = traj.choose_fold_plan(fp, 1, plane, params_across)
    rot_a = geom.quat_xyzw_to_rot(plan_across.left_quat_xyzw)
    assert abs(float(rot_a[:, 1] @ np.array([1.0, 0.0, 0.0]))) > 0.90
    legs = traj.pickup_pinch_waypoints(plan_across, profile, plane, params_across)
    for wp in legs["approach_and_gather"] + legs["proof_lift"]:
        mid, sep = np.asarray(wp["midpoint"]), np.asarray(wp["separation"])
        assert profile.pad_min_table_clearance(mid + 0.5 * sep, wp["left_quaternion_xyzw"], plane.origin, plane.normal) >= 0.0039

    # 3. Candidate generator covers steep top-down pitches (45-75 deg) and asymmetric wrists.
    cands = traj.pickup_pose_candidates(bundle.parameters)
    assert any(c["pitch_deg"] >= 60.0 for c in cands)
    assert any(abs(c["left_yaw_deg"] - c["right_yaw_deg"]) >= 10.0 for c in cands)
    assert any(c["jaw_axis_mode"] == "across_edge" for c in cands)


def test_hover_closeup_refinement_and_exception_trace_persistence(tmp_path, monkeypatch):
    import json
    from sdk.evo import EvoActionFailed

    geom = _load_bundle_mod("geometry")
    perc = _load_bundle_mod("perception")
    bundle, run = load_policy(BUNDLE_DIR)
    profile = geom.load_gripper_profile("openarm_fine_tip")

    # 1. Close-up wrist hover check measures a 2.0 cm shifted towel edge and returns bounded XY/Z delta.
    table_origin = np.array([0.55, 0.0, 0.65])
    table_normal = np.array([0.0, 0.0, 1.0])
    plane = perc.TablePlane(
        origin=table_origin, normal=table_normal, mad_m=0.0, inlier_fraction=1.0,
        span_major_m=1.0, span_minor_m=1.0, broad_support=True, camera="left_arm+right_arm",
    )
    towel_rgb = (35, 145, 150)
    k_wrist = np.array([[320.0, 0.0, 160.0], [0.0, 320.0, 120.0], [0.0, 0.0, 1.0]])
    cam_l = perc.CameraModel(
        name="left_arm", width=320, height=240, k_mat=k_wrist,
        distortion=np.zeros(0), distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.44, 0.14, 0.85]), np.array([0.49, 0.14, 0.65]), np.array([1.0, 0.0, 0.0])
        ),
    )
    cam_r = perc.CameraModel(
        name="right_arm", width=320, height=240, k_mat=k_wrist,
        distortion=np.zeros(0), distortion_model=None,
        camera_to_base=_look_at_camera_to_base(
            np.array([0.44, -0.14, 0.85]), np.array([0.49, -0.14, 0.65]), np.array([1.0, 0.0, 0.0])
        ),
    )
    # Actual towel near edge sits at x = 0.50 (center 0.65, length 0.30), thickness 1.0 cm.
    rgb_l, dep_l = _render_synthetic_table_scene(
        cam_model=cam_l, table_origin=table_origin, table_normal=table_normal,
        towel_center_2d=(0.10, 0.0), towel_size_m=(0.30, 0.40), towel_yaw_rad=0.0,
        towel_rgb=towel_rgb, towel_thickness_m=0.010,
    )
    rgb_r, dep_r = _render_synthetic_table_scene(
        cam_model=cam_r, table_origin=table_origin, table_normal=table_normal,
        towel_center_2d=(0.10, 0.0), towel_size_m=(0.30, 0.40), towel_yaw_rad=0.0,
        towel_rgb=towel_rgb, towel_thickness_m=0.010,
    )
    towel_lab = cv2.cvtColor(np.array([[towel_rgb]], dtype=np.uint8), cv2.COLOR_RGB2LAB).reshape(3).astype(np.float64)
    towel_lab[0] *= 100.0 / 255.0
    towel_lab[1:] -= 128.0
    s_rgb = float(sum(towel_rgb))
    app = perc.ClothAppearance(
        chroma_mean_normrgb=np.array([c / s_rgb for c in towel_rgb], dtype=np.float64),
        chroma_radius=0.12, lab_mean=towel_lab, lab_std=np.array([6.0, 6.0, 6.0]),
        min_intensity_sum=30.0, source="test",
    )
    det = perc.WristHemDetector(profile, app, plane, bundle.parameters)
    cams = {
        "left_arm": {"rgb": rgb_l, "depth": dep_l, "camera": cam_l, "meta": {}},
        "right_arm": {"rgb": rgb_r, "depth": dep_r, "camera": cam_r, "meta": {}},
    }
    palm_l = np.eye(4); palm_l[:3, 3] = [0.40, 0.14, 0.88]
    palm_r = np.eye(4); palm_r[:3, 3] = [0.40, -0.14, 0.88]
    # Planned target was 2.0 cm short of the actual near edge (x=0.48 vs actual x=0.50).
    dl, dr, info = perc.refine_grasp_at_hover(
        detector=det, cams=cams, palms=(palm_l, palm_r), openings=(0.72, 0.72),
        left_target_base=np.array([0.48, 0.14, 0.65]),
        right_target_base=np.array([0.48, -0.14, 0.65]),
        travel_dir_base=np.array([1.0, 0.0, 0.0]),
        params=bundle.parameters,
    )
    assert info["applied"] is True, info
    assert 0.010 <= float(dl[0]) <= 0.030 and 0.010 <= float(dr[0]) <= 0.030
    assert 0.005 <= float(dl[2]) <= 0.018 and 0.005 <= float(dr[2]) <= 0.018

    # 2. Mid-run EvoActionFailed still writes trace.json with observe keyframe via finally block.
    ws = tmp_path / "ws_exc_trace"
    ws.mkdir()
    out_dir = tmp_path / "out_exc_trace"
    env = FakeEvoTowelEnv(ws)
    orig_val = env.value

    def fail_on_move(tool: str, **kwargs: Any) -> dict[str, Any]:
        if tool == "evo_action_status":
            return {"action_id": kwargs["action_id"], "state": "failed", "reason": "target tracking timeout", "physical_stop_verified": True}
        return orig_val(tool, **kwargs)

    monkeypatch.setattr(env, "value", fail_on_move)
    params = _bringup_params(bundle.parameters)
    params["mode"] = "fold1_only"
    with pytest.raises(EvoActionFailed):
        run(env, params, execute=True, workspace=ws, output_dir=out_dir)
    trace_file = out_dir / "trace.json"
    assert trace_file.is_file()
    tr = json.loads(trace_file.read_text())["trace"]
    assert any(ev.get("event") == "keyframe" and ev.get("tag") == "observe" for ev in tr)


def test_fold_towel_bundle_keeps_cad_tables_out_of_policy_json():
    bundle = PolicyBundle.load(BUNDLE_DIR)
    assert "gripper_profiles" not in bundle.parameters
    assert (BUNDLE_DIR / "gripper_profiles.json").is_file()
    assert len((BUNDLE_DIR / "policy.json").read_text().splitlines()) < 260
    assert len((BUNDLE_DIR / "policy.py").read_text().splitlines()) < 950

def _reachable_station(tmp_path):
    bundle, run = load_policy(BUNDLE_DIR)
    params = copy.deepcopy(bundle.parameters)
    # This synthetic station has a calibrated overhead camera and no wrist alignment error.
    params["perception"]["localize_cameras"] = ["base"]
    params["pickup"]["hover_refine_enabled"] = False
    params["verification"]["post_release_settle_s"] = 0
    env = FakeEvoTowelEnv(tmp_path)
    shapes = [((0.04, 0.0), (0.28, 0.48)), ((0.04, -0.12), (0.28, 0.24)), ((0.11, -0.12), (0.14, 0.24))]
    env._current_towel_geom = lambda: shapes[env.fold_stage]
    return env, params, run


def test_fixed_scene_previews_both_axes_and_verifies_independent_frames(tmp_path):
    import json

    env, params, run = _reachable_station(tmp_path)
    params["reach"]["preview_predicted_second_fold"] = True
    assert not params["reach"]["enable_pre_pull"] and not params["reach"]["allow_laydown_clamp"]
    assert all(v for k, v in params["verification"].items() if k.startswith("enforce_"))
    preview = run(env, params, execute=False, workspace=tmp_path)
    assert preview.ok and not preview.measured["goal_achieved"]
    assert all(name not in ("evo_move_pair", "evo_set_grip") for name, _ in env.calls)
    env.calls.clear()
    result = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    assert result.ok and result.measured["goal_achieved"], result
    assert result.measured["fold1_direction"] == "left_to_right"
    assert result.measured["fold2_direction"] == "near_to_far"
    terminal = result.measured["terminal_verification"]
    assert terminal["ok"] and terminal["release"]["ok"]
    assert len(terminal["surfaces"]) == 2 and all(e["ok"] for e in terminal["surfaces"])
    first_open = next(i for i, (tool, _) in enumerate(env.calls) if tool == "evo_set_grip")
    paths = [args["action"]["waypoints"] for tool, args in env.calls[:first_open] if tool == "evo_preview"]
    assert len(paths) == 2 and all(10 < len(path) <= 32 for path in paths)
    events = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    assert sum(e["event"] == "repeat_localization" for e in events) == 2
    assert sum(e["event"] == "approach_fk" for e in events) == 4
    assert [(e["phase"], e["side"]) for e in events if e["event"] == "pickup_endpoint"] == [
        (phase, side) for _ in range(2) for phase in ("hover", "descend", "gather") for side in ("left", "right")
    ]


@pytest.mark.parametrize("failure", ["unreachable", "second_fold_collision", "palm_error", "stale_observation"])
def test_fixed_scene_rejects_before_contact(tmp_path, failure):
    env, params, run = _reachable_station(tmp_path)
    params["reach"]["preview_predicted_second_fold"] = True
    orig = env.value
    def value(tool, **kw):
        if tool == "evo_preview" and failure == "unreachable":
            raise RuntimeError("IK target unreachable within tolerance and joint margin")
        if tool == "evo_preview" and failure == "second_fold_collision" and any(t == tool for t, _ in env.calls):
            raise RuntimeError("self collision")
        data = orig(tool, **kw)
        if tool == "evo_observe" and failure == "stale_observation":
            data["observation_id"] = "duplicate"
        if tool == "evo_fk" and failure == "palm_error" and any(t == "evo_follow_path" for t, _ in env.calls):
            data = copy.deepcopy(data)
            data["poses"]["left_palm"]["position"][0] += 0.011
        return data
    env.value = value
    out = run(env, params, execute=True, workspace=tmp_path)
    assert not out.ok and not out.measured["goal_achieved"]
    if failure == "palm_error":
        assert "endpoint_missed:left" in out.why
        assert sum(t in ("evo_follow_path", "evo_move_pair") for t, _ in env.calls) == 1
        assert not any(t == "evo_set_grip" and kw.get("retain") for t, kw in env.calls)
    else:
        assert not any(t in ("evo_move_pair", "evo_set_grip") for t, _ in env.calls)


@pytest.mark.parametrize("second", ["remeasured", "collision", "velocity", "backend_error", "strict"])
def test_prediction_never_authorizes_the_second_pickup(tmp_path, second):
    env, params, run = _reachable_station(tmp_path)
    original = env.value
    params["reach"]["preview_predicted_second_fold"] = True
    params["reach"]["allow_first_fold_without_prediction"] = second != "strict"
    attempts = []

    def value(tool, **kw):
        reply = original(tool, **kw)
        if tool == "evo_preview" and len(kw["action"].get("waypoints", ())) == 26:
            attempts.append(env.fold_stage)
            if second == "backend_error":
                raise RuntimeError("station offline")
            if env.fold_stage == 0:
                if second == "velocity":
                    raise RuntimeError("path velocity limit: left_joint4; increase segment duration (min_duration_s >= 38.40)")
                raise RuntimeError("IK target unreachable within tolerance and joint margin")
            if second == "collision":
                raise RuntimeError("self collision")
        return reply

    env.value = value
    result = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    trace = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    assert attempts[0] == 0
    grasps = sum(name == "evo_set_grip" and bool(args["retain"]) for name, args in env.calls)
    if second in ("strict", "backend_error"):
        assert not result.ok and grasps == 0
        assert not any(t in ("evo_move_pair", "evo_set_grip") for t, _ in env.calls)
        if second == "backend_error":
            assert len(attempts) == 1
        return
    assert any(e.get("label") == "fold1_recheck" and e["valid"] for e in trace)
    assert any(e.get("deferred_second_reason") for e in trace)
    assert attempts[-1] == 1
    if second == "collision":
        assert not result.ok and not result.measured["goal_achieved"] and grasps == 1
        assert result.step == "fold2_pickup"
        assert any(e["event"] == "fold_replan" and e["fold"] == 2 for e in trace)
    else:
        assert result.ok and result.measured["goal_achieved"] and grasps == 2


def test_observation_reports_first_only_and_never_dispatches_it(tmp_path):
    env = FakeWristOnlyEvoEnv(tmp_path)
    original = env.value

    def value(tool, **kw):
        reply = original(tool, **kw)
        if tool == "evo_preview" and len(kw["action"].get("waypoints", ())) == 26:
            return {"valid": False, "reason": "IK target unreachable"}
        return reply

    env.value = value
    receipt = run_policy_bundle(BUNDLE_DIR, tmp_path, tmp_path / "out", observe_only=True, context_factory=lambda: env)
    reach = receipt["outcomes"][0]["result"]["measured"]["reach_preview"]
    assert not reach["ok"] and reach["first_fold_ok"] and not reach["second_fold_predicted"]
    assert "IK target unreachable" in reach["reason"]
    assert not any(t in ("evo_move_pair", "evo_set_grip", "evo_drive") for t, _ in env.calls)


@pytest.mark.parametrize("refusal", ["trajectory exceeds preparation horizon", "path acceleration limit", "path velocity limit"])
def test_candidate_timing_refusal_tries_another_complete_path(tmp_path, refusal):
    env, params, run = _reachable_station(tmp_path)
    original = env.value
    paths = []

    def value(tool, **kw):
        reply = original(tool, **kw)
        if tool == "evo_preview" and len(kw["action"].get("waypoints", ())) == 21:
            paths.append(kw["action"]["waypoints"])
            if len(paths) == 1:
                raise RuntimeError(refusal)
        return reply

    env.value = value
    result = run(env, params, execute=False, workspace=tmp_path)
    assert result.ok and len(paths) == 2 and paths[0] != paths[1]
    assert not any(t in ("evo_move_pair", "evo_set_grip") for t, _ in env.calls)


def test_fold_verification_rejects_half_as_quarter_and_bad_first_frame():
    from types import SimpleNamespace

    perc = _load_bundle_mod("perception")
    params = copy.deepcopy(PolicyBundle.load(BUNDLE_DIR).parameters)
    params["verification"]["area_ratio_tolerance"] = 0.30
    pts = {k: np.zeros(3) for k in ("near_left", "near_right", "far_left", "far_right")}
    def fp(area):
        return SimpleNamespace(center_base=np.zeros(3), corners_base=pts, area_m2=area, aspect_ratio=1.3, rectangularity=0.9)
    assert not perc.verify_settled_fold(fp(0.5), fp(0.5), 1.0, 0.25, params)["ok"]
    assert not perc.verify_settled_fold(fp(0.5), fp(0.25), 1.0, 0.25, params)["ok"]
    assert perc.verify_settled_fold(fp(0.25), fp(0.25), 1.0, 0.25, params)["ok"]


def test_contour_support_rejects_a_corner_cutout():
    from types import SimpleNamespace

    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    contour = np.array([[0, 0], [0, .2], [.05, .2], [.05, .3], [.4, .3], [.4, 0]], dtype=np.float32)
    fp = SimpleNamespace(contour_2d=contour, edge_consensus=.95)
    plane = SimpleNamespace(base_to_table_2d=lambda pts: pts[:, :2])
    plan = SimpleNamespace(left_grasp_base=[0,.25,0], right_grasp_base=[0,.05,0],
                           left_receive_base=[.4,.25,0], right_receive_base=[.4,.05,0])
    evidence = perc.plan_support(fp, plan, plane, params)
    assert evidence["reason"] == "unsupported_hem"
    assert evidence["edge_distances_m"]["left_grasp"] < -.04
    plan.left_grasp_base = [0,.18,0]
    assert perc.plan_support(fp, plan, plane, params)["ok"]
    # Single-view RGB footprints without depth tolerate small (15 mm) homography edge drift
    # while still rejecting genuine corner cutouts (> 40 mm).
    fp_rgb = SimpleNamespace(contour_2d=contour, edge_consensus=.95, depth_used=False)
    plan_rgb = SimpleNamespace(left_grasp_base=[0, .18, 0], right_grasp_base=[0, .05, 0],
                               left_receive_base=[.415, .25, 0], right_receive_base=[.415, .05, 0])
    assert perc.plan_support(fp_rgb, plan_rgb, plane, params)["ok"]
    plan_rgb.left_grasp_base = [0, .25, 0]
    assert perc.plan_support(fp_rgb, plan_rgb, plane, params)["reason"] == "unsupported_hem"

def test_release_requires_open_clear_grippers_and_a_flat_surface(tmp_path):
    from types import SimpleNamespace

    env, params, _ = _reachable_station(tmp_path)
    mod = _load_bundle_mod("policy")
    r = mod.FoldRunner(env, params, execute=True, workspace=tmp_path, output_dir=None)
    r.profile = env.profile
    r.table_plane = SimpleNamespace(origin=env.table_origin, normal=env.table_normal, height_above=lambda pts: pts[:, 2] - 0.6)
    poses = r.read_palms()
    status = env.value("evo_status")
    assert r.checks._release_evidence(status, poses)["reason"] == "grippers_not_open"
    for side in ("left", "right"):
        status["state"]["positions"][side + "_finger_joint1"] = env.profile.opening_fraction_to_joint_rad(1)
    poses[0][2, 3] = env.table_origin[2]
    assert r.checks._release_evidence(status, poses)["reason"] == "grippers_not_clear"
    fp = SimpleNamespace(center_base=env.table_origin, long_axis_base=np.array([1,0,0]),
                         short_axis_base=np.array([0,1,0]), length_m=0.3, width_m=0.2)
    pts = np.tile(env.table_origin, (50,1))
    cam = SimpleNamespace(backproject_depth_to_base=lambda *a, **kw: (pts, None))
    view = {"base": {"camera": cam, "depth": np.ones((50, 1))}}
    assert r.checks._surface_evidence(fp, view)["ok"]
    pts[:10, 2] += 0.06
    assert r.checks._surface_evidence(fp, view)["reason"] == "uneven_fold_surface"
    assert not r.checks._surface_evidence(fp, {})["ok"]


def test_hover_plane_disagreement_prevents_descent():
    from types import SimpleNamespace

    checks = _load_bundle_mod("qualification")
    perc = _load_bundle_mod("perception")
    table = perc.TablePlane(np.zeros(3), np.array([0., 0., 1.]), 0., 1., 1., 1., True, "base")
    runner = SimpleNamespace(table_plane=table, trace=[], params=PolicyBundle.load(BUNDLE_DIR).parameters,
                             perc=SimpleNamespace(fit_tabletop_plane=lambda depth, cam, params: cam))
    plan = SimpleNamespace(left_grasp_base=np.array([0.6, 0.1, 0.]), right_grasp_base=np.array([0.6, -0.1, 0.]))
    guard = checks.ApproachChecks(runner)
    cams = {name: {"camera": table, "depth": True} for name in ("left_arm", "right_arm")}
    assert guard.hover_geometry(cams, plan) is None
    from dataclasses import replace
    cams["left_arm"]["camera"] = replace(table, origin=np.array([0., 0., 0.023]))
    assert guard.hover_geometry(cams, plan) == "hover_plane_disagreement:left_arm"
    assert runner.trace[-1]["height_gap_m"] == pytest.approx(0.023)
    cams["left_arm"]["depth"] = None
    assert guard.hover_geometry(cams, plan) == "hover_depth_unavailable:left_arm"


def test_projected_mask_keeps_near_and_unknown_depth_across_overlapping_parts():
    from types import SimpleNamespace

    perc = _load_bundle_mod("perception")
    camera = SimpleNamespace(depth_scale_m=0.001)
    cfg = {"self_mask_depth_margin_m": 0.02}
    box = {"polygon_px": [[0, 0], [5, 0], [5, 2], [0, 2]], "max_depth_m": 0.18}
    polys = [box, dict(box, max_depth_m=0.16)]
    depth = np.tile([0, 165, 195, 210, 800, 65535], (3, 1)).astype(np.uint16)
    mask = perc._projected_hand_mask(depth.shape, polys, depth, camera, cfg)
    assert mask[1].tolist() == [True, True, True, False, False, True]
    assert perc._projected_hand_mask(depth.shape, polys, None, camera, cfg).all()
    assert perc._projected_hand_mask(depth.shape, [dict(polygon_px=box["polygon_px"])], depth, camera, cfg).all()


def test_clipped_hand_box_retains_all_intersections():
    geom = _load_bundle_mod("geometry")
    points = geom._box_corners(np.array([-0.04, -0.02, -0.023]), np.array([0.04, 0.02, 0.07]))
    clipped = geom._clip_box_front(points, 0.01)
    assert (clipped[:, 2] == 0.01).sum() == 4
    assert len(clipped) == 8


def test_stationary_side_hems_share_a_crease_and_lateral_carry_keeps_nip_path():
    from dataclasses import replace
    from types import SimpleNamespace

    params = PolicyBundle.load(BUNDLE_DIR).parameters
    traj, perc, geom = (_load_bundle_mod(k) for k in ("trajectories", "perception", "geometry"))
    plane = perc.TablePlane(np.zeros(3), np.array([0., 0., 1.]), 0., 1., 1., 1., True, "test")
    profile = geom.load_gripper_profile(params["gripper_profile"])
    corners = {a + "_" + b: np.array([x, y, 0.]) for a, x in (("near", 0.45), ("far", 0.806))
               for b, y in (("left", 0.12), ("right", -0.286))}
    fp = SimpleNamespace(corners_base=corners)
    for index, direction in ((1, "left_to_right"), (2, "near_to_far")):
        candidates = traj.stationary_candidates(fp, index, direction, params)
        alt = next(c for c in candidates if c.get("side_hem_fraction") or c.get("swap_hands"))
        plan, overlay = traj.build_candidate_plan(fp, index, plane, params, dict(alt, direction=direction), apply_reach_clamp=False)
        path = traj.nominal_fold_path(plan, profile, plane, overlay)
        assert 10 < len(path) <= 32
        if index == 2:
            for side in ("left", "right"):
                start, end = (getattr(plan, side + suffix) for suffix in ("_grasp_base", "_receive_base"))
                assert 0.42 < start[0] < end[0] < 0.755
                assert end[0] + params["fold2"]["withdraw_local_dx_m"] <= 0.755
                assert start[1] == end[1] == corners["near_" + side][1]
                assert np.allclose(start + end, corners["near_" + side] + corners["far_" + side])
        else:
            assert plan.left_grasp_base[0] < plan.right_grasp_base[0]
            fixed = traj.nominal_fold_path(replace(plan, carry_yaw_deg=(0., 0.)), profile, plane, overlay)
            assert fixed[-1]["left_quaternion_xyzw"] != path[-1]["left_quaternion_xyzw"]
            for i, wp in enumerate(path):
                for side, sign in (("left", 1), ("right", -1)):
                    def nip(w):
                        palm = np.array(w["midpoint"]) + sign * np.array(w["separation"]) / 2
                        return profile.nip_position_from_palm(palm, w[side + "_quaternion_xyzw"])
                    assert np.allclose(nip(wp), nip(fixed[i]), atol=0.00003)


@pytest.mark.parametrize("direction", ["left_to_right", "right_to_left"])
def test_independent_wrist_search_and_second_fold_rotation(direction):
    from dataclasses import replace
    from types import SimpleNamespace

    params = PolicyBundle.load(BUNDLE_DIR).parameters
    traj, perc, geom = (_load_bundle_mod(k) for k in ("trajectories", "perception", "geometry"))
    plane = perc.TablePlane(np.zeros(3), np.array([0., 0., 1.]), 0., 1., 1., 1., True, "test")
    profile = geom.load_gripper_profile(params["gripper_profile"])
    corners = {a + "_" + b: np.array([x, y, 0.]) for a, x in (("near", 0.61), ("far", 0.81))
               for b, y in (("left", 0.12), ("right", -0.28))}
    fp = SimpleNamespace(corners_base=corners)
    choices = traj.stationary_candidates(fp, 2, direction, params)
    seed = choices[0]
    assert len(choices) <= params["pickup"]["max_pose_candidates"]
    assert params["perception"]["max_edge_error_m"] == 0.010
    for hand in (0, 1):
        assert any(c.get("hand_insets") and c["hand_insets"][1-hand] == seed["hand_insets"][1-hand]
                   and (seed["hand_insets"][hand] - c["hand_insets"][hand]) * 0.20 == pytest.approx(0.010)
                   for c in choices)
    for side, other in (("left", "right"), ("right", "left")):
        for angle in ("_pitch_deg", "_yaw_deg"):
            assert any(c.get("hand_insets") == seed["hand_insets"] and c[side + angle] != seed[side + angle]
                       and c[other + angle] == seed[other + angle] for c in choices)
    plan, cfg = traj.build_candidate_plan(fp, 2, plane, params, dict(seed, direction=direction), apply_reach_clamp=False)
    assert plan.left_grasp_base[0] == pytest.approx(plan.left_receive_base[0])
    assert plan.right_grasp_base[0] == pytest.approx(plan.right_receive_base[0])
    moving = traj.nominal_fold_path(plan, profile, plane, cfg)
    fixed = traj.nominal_fold_path(replace(plan, carry_yaw_deg=(0., 0.)), profile, plane, cfg)
    assert moving[:4] == fixed[:4]
    for side, sign in (("left", 1), ("right", -1)):
        key = side + "_quaternion_xyzw"
        assert moving[-3][key] == moving[-2][key] == moving[-1][key]
        for i in range(4, len(moving) - 2):
            assert not np.allclose(moving[i][key], moving[i-1][key])
        for a, b in zip(moving, fixed, strict=True):
            def nip(w):
                palm = np.asarray(w["midpoint"]) + sign * np.asarray(w["separation"]) / 2
                return profile.nip_position_from_palm(palm, w[key])
            assert np.allclose(nip(a), nip(b), atol=0.00003)


def test_side_hem_hint_saturates_without_discarding_model_candidates():
    from types import SimpleNamespace

    params = PolicyBundle.load(BUNDLE_DIR).parameters
    traj = _load_bundle_mod("trajectories")
    corners = {a + "_" + b: np.array([x, y, 0.]) for a, x in (("near", 0.47), ("far", 0.81))
               for b, y in (("left", -0.08), ("right", -0.30))}
    choices = traj.stationary_candidates(SimpleNamespace(corners_base=corners), 2, "near_to_far", params)
    assert choices[0]["side_hem_fraction"] == params["reach"]["side_hem_max_fraction"]
    assert any("side_hem_fraction" not in c for c in choices)


@pytest.mark.parametrize("execute", [True, False])
def test_observe_rejects_tracking_references_before_motion(execute):
    ctx = Mock()
    evo = Evo(ctx)
    target = {"left_joint4": 1.0, "right_joint3": -0.2}
    cfg = {"enabled": True, "waypoints": [target], "tracking_references": [{}]}
    with pytest.raises(ValueError, match="tracking_references"):
        evo.move_to_observe_pose(cfg, execute=execute)
    assert not ctx.mock_calls


@pytest.mark.parametrize("width,height", [(1280, 800), (641, 479), (480, 320)])
def test_registered_wrist_reduction_uses_the_same_source_pixel_for_depth_and_ray(width, height, monkeypatch):
    from types import SimpleNamespace

    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    sh = round(height * 480 / width)
    src_u = perc._source_centres(width, 480)
    src_v = perc._source_centres(height, sh)
    assert np.array_equal(src_u, np.floor((np.arange(480) + 0.5) * width / 480))
    assert np.array_equal(src_v, np.floor((np.arange(sh) + 0.5) * height / sh))
    # Encode a different optical depth in each source column. At ties the
    # colour patch centre maps to the higher of the two nearest indices.
    depth = np.broadcast_to(30000 + np.arange(width, dtype=np.uint16), (height, width))
    rgb = np.zeros((height, width, 3), np.uint8)
    monkeypatch.setattr(perc, "_table_roi_mask", lambda *args: np.ones((height, width), np.uint8))
    rays = []
    def undistort(pixels):
        rays.append(pixels)
        return np.tile([0., 0., 1.], (len(pixels), 1))

    def heights(pts):
        uv = rays[-1].astype(int)
        assert np.all(np.isin(uv[:, 0], src_u)) and np.all(np.isin(uv[:, 1], src_v))
        assert np.allclose(pts[:, 2], depth[uv[:, 1], uv[:, 0]] * 0.00002, rtol=0, atol=1e-10)
        return np.zeros(len(pts))

    cam = SimpleNamespace(name="wrist", camera_to_base=np.eye(4), depth_scale_m=0.00002, undistort_pixels=undistort)
    plane = SimpleNamespace(height_above=heights, base_to_table_2d=lambda pts: pts[:, :2])
    perc.segment_towel_multi_camera([dict(camera=cam, rgb=rgb, depth=depth)], plane, params,
                                   workspace_xy=((-1., 1.), (-1., 1.)))
    assert len(rays) == 1
    assert len(rays[0]) == len(src_u) * len(src_v)


def test_wrist_grid_rejects_mixed_surfaces_independently_of_other_camera():
    perc = _load_bundle_mod("perception")
    cells = np.array([0, 2, 6, 8, 0, 2, 6, 8, 10])
    heights = np.array([0., 0., .002, .002, .002, .018, .003, .005, .006])
    cloth = np.array([False, True, True, True, False, True, False, True, True])
    # Cell 2 spans two heights and cell 6 has conflicting colour evidence.
    keep = perc._single_surface_samples(cells, heights, cloth, .01)
    assert keep.tolist() == [True, False, False, True, True, False, False, True, True]
    # A calibration offset alone must remain visible to the registration gate.
    assert np.array_equal(keep, perc._single_surface_samples(cells, heights + .02, cloth, .01))


def test_paired_hem_heading_uses_full_sides_despite_a_noisy_corner():
    perc = _load_bundle_mod("perception")
    vertices = np.array([[0., 0.], [.4, 0.], [.4, .3], [0., .3]])
    pts = np.vstack([np.linspace(a, b, 80, endpoint=False) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))])
    pts[78:83, 1] -= .018
    angle = .37
    matrix = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    box, consensus = perc._edge_rectangle(pts @ matrix, .01, trim=5, refine=True)
    assert consensus > .5
    assert np.max(np.linalg.norm(box - vertices @ matrix, axis=1)) < .003


def test_observed_hem_survives_smoothing_without_filling_a_cutout():
    from types import SimpleNamespace

    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    cfg = params["perception"]
    assert cfg["max_edge_error_m"] == 0.01
    # A short strip beside an occluder is narrower than the opening kernel.
    # The same intended contact must survive a change in visible strip width.
    plane = SimpleNamespace(base_to_table_2d=lambda pts: pts[:, :2])
    pt = [0.075, 0.05, 0.]
    plan = SimpleNamespace(left_grasp_base=pt, right_grasp_base=pt, left_receive_base=pt, right_receive_base=pt)

    def check(strip_width, height, *, gap=False):
        raw = np.zeros((40, 40), np.uint8)
        raw[14:34, 4:32] = 1
        raw[10:14, 14:14 + strip_width] = 1
        if gap:
            raw[13] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel) > 0
        rows, cols = np.nonzero(raw)
        support = perc._measured_hem_mask(
            opened, rows, cols, np.where(rows < 14, height, 0.),
            max_height_m=cfg["max_edge_error_m"], min_density=cfg["min_cloth_cell_density"],
        )
        assert not np.any(support & ~opened & (raw == 0))
        contours, _ = cv2.findContours(support.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        fp = SimpleNamespace(contour_2d=contours[0].reshape(-1, 2).astype(np.float32) * .005, edge_consensus=.9)
        return opened, perc.plan_support(fp, plan, plane, params)

    assert check(6, .003)[1]["ok"]
    opened, evidence = check(3, .003)
    assert not opened[10, 15]
    assert evidence["ok"]
    for _, failed in (check(0, .003), check(3, .003, gap=True), check(3, .03), check(3, -.03)):
        assert failed["reason"] == "unsupported_hem"
        assert abs(failed["edge_distances_m"]["right_receive"]) > .01


def test_paired_hem_offsets_are_stable_as_a_partial_protrusion_changes_width():
    perc = _load_bundle_mod("perception")
    # A projection covering more than 5% of the perimeter can take over a
    # global percentile despite the majority of this side staying straight.
    vertices = np.array([[0., 0.], [.4, 0.], [.4, .3], [0., .3]])
    angle = .37
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    for span in (.04, .12):
        a, b = .2 - span / 2, .2 + span / 2
        pts = np.vstack([vertices[:1], [[a, 0.], [a, -.024], [b, -.024], [b, 0.]], vertices[1:]])
        box, _ = perc._edge_rectangle(pts @ rotation, .01, trim=5, refine=True)
        assert np.max(np.linalg.norm(box - vertices @ rotation, axis=1)) < .003


def test_flat_outline_excludes_sparse_height_outliers_without_filtering_registration_or_folded_cloth():
    perc = _load_bundle_mod("perception")
    cfg = PolicyBundle.load(BUNDLE_DIR).parameters["perception"]
    tol = cfg["max_edge_error_m"]
    fraction = cfg["min_flat_cloth_fraction"]
    assert tol == cfg["multi_cam_max_registration_disagreement_m"] == .01
    foreground = np.arange(32) < 20
    heights = np.full(len(foreground), .003)
    heights[:3] = [-.02, tol, tol - .0001]
    outline = perc._outline_samples(foreground, heights, tol, fraction)
    assert np.array_equal(outline, foreground & (np.arange(32) >= 2))
    assert np.array_equal(foreground, np.arange(32) < 20)
    # Real layers of raised fabric must survive. Background pixels cannot
    # vote to classify this scene as a single flat sheet.
    heights[:3] = .016
    assert np.array_equal(perc._outline_samples(foreground, heights, tol, fraction), foreground)


def test_low_contrast_table_patch_cannot_extend_the_hem_or_restore_contact():
    perc = _load_bundle_mod("perception")
    # A weak strip is connected to the edge, with a missing cell and a
    # high-contrast outlier that was already excluded by the depth check.
    rows = np.array([0, 0, 0, 0, 0, 0, 1, 2])
    cols = np.array([0, 1, 2, 3, 4, 5, 1, 1])
    measured = np.array([True, False, True, True, True, False, True, True])
    strong = np.array([True, False, False, False, False, True, False, False])
    tol = PolicyBundle.load(BUNDLE_DIR).parameters["perception"]["max_edge_error_m"]
    supported = perc._supported_outline(measured, strong, rows, cols, (3, 6), .005, tol)
    assert supported.tolist() == [True, False, True, False, False, False, True, False]
    assert not perc._supported_outline(measured, ~measured, rows, cols, (3, 6), .005, tol).any()


def test_wrist_table_reflection_does_not_move_the_fitted_corners():
    perc = _load_bundle_mod("perception")
    params = PolicyBundle.load(BUNDLE_DIR).parameters
    origin, normal = np.array([.60, 0., .70]), np.array([0., 0., 1.])
    views = []
    for name, dy in (("left_arm", .26), ("right_arm", -.26)):
        camera = perc.CameraModel(
            name=name, width=480, height=360,
            k_mat=np.array([[500., 0., 240.], [0., 500., 180.], [0., 0., 1.]]),
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.array([.25, dy, 1.36]), origin + [0., dy / 2, 0.], np.array([1., 0., 0.]),
            ),
        )
        rgb, depth = _render_synthetic_table_scene(
            cam_model=camera, table_origin=origin, table_normal=normal, towel_center_2d=(0., 0.),
            towel_size_m=(.32, .4), towel_yaw_rad=0., towel_rgb=(236, 236, 236), table_rgb=(54, 54, 54),
        )
        table = (rgb[:, :, 0] < 100) & (depth > 0)
        gradient = np.linspace(0, 75, num=rgb.shape[1])[None, :, None]
        rgb[table] = (rgb + gradient)[table]
        views.append({"camera": camera, "rgb": rgb, "depth": depth})
    plane = perc.fit_tabletop_plane_multi([(v["camera"], v["depth"]) for v in views], params)
    right = views[1]
    yy, xx = np.indices(right["depth"].shape)
    points, valid = right["camera"].intersect_pixels_with_plane(np.column_stack([xx.ravel(), yy.ravel()]), origin, normal)
    x, y = (points - origin)[:, :2].T
    patch = ((y < -.201) & (y > -.27) & (np.abs(x) < .08) & valid).reshape(yy.shape) & (right["rgb"][:, :, 0] < 150)
    corners = []
    for brightness in (150, 168):
        right["rgb"][patch] = (brightness + np.linspace(-30, 6, num=patch.sum())).astype(np.uint8)[:, None]
        diagnostics = {}
        fp = perc.segment_towel_multi_camera(
            views, plane, params, diagnostics=diagnostics, workspace_xy=((.1, 1.1), (-.55, .55)),
        )
        assert fp is not None, diagnostics
        assert (diagnostics["low_contrast_outline_samples_removed"] > 0) == (brightness == 168)
        corners.append(np.array(list(fp.corners_base.values())))
    assert np.linalg.norm(corners[1] - corners[0], axis=1).max() <= params["perception"]["max_edge_error_m"]


def test_observation_rejects_a_real_shift_in_the_second_render(tmp_path, monkeypatch):
    bundle, run = load_policy(BUNDLE_DIR)
    params = bundle.parameters
    params["mode"] = "observe_only"
    env = FakeWristOnlyEvoEnv(tmp_path, start_hanging=False)
    env.arm_joints.update(params["observe"]["waypoints"][-1])
    monkeypatch.setattr(env, "_current_towel_geom", lambda: ((.04, .03 if env._obs_seq > 1 else 0.), (.64, .42)))
    result = run(env, params, execute=True, workspace=tmp_path)
    assert not result.ok and result.why == "unstable_towel_edges", result
    repeat = result.measured["repeat_localization"]
    assert repeat["max_corner_shift_m"] > repeat["tolerance_m"] == .01
    assert not any(name in ("evo_move_pair", "evo_set_grip", "evo_move_body") for name, _ in env.calls)


def test_observation_rechecks_an_isolated_outlier_without_resetting_reference(tmp_path, monkeypatch):
    bundle, run = load_policy(BUNDLE_DIR)
    params = bundle.parameters
    params["mode"] = "observe_only"
    env = FakeWristOnlyEvoEnv(tmp_path, start_hanging=False)
    env.arm_joints.update(params["observe"]["waypoints"][-1])
    monkeypatch.setattr(env, "_current_towel_geom", lambda: ((.04, .03 if env._obs_seq == 2 else 0.), (.64, .42)))
    result = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    assert result.ok, result
    events = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    shifts = [ev["max_corner_shift_m"] for ev in events if ev["event"] == "repeat_localization"]
    assert len(shifts) == 3 and shifts[0] > 0.010 >= max(shifts[1:])
    assert not any(name in ("evo_move_pair", "evo_set_grip", "evo_move_body") for name, _ in env.calls)


def test_view_agreement_uses_resolved_cloth_not_single_component():
    from dataclasses import replace

    perc = _load_bundle_mod("perception")
    params = copy.deepcopy(PolicyBundle.load(BUNDLE_DIR).parameters)
    origin, normal = np.array([0.60, 0.0, 0.70]), np.array([0.0, 0.0, 1.0])
    views = []
    for name, dy in (("left_arm", 0.26), ("right_arm", -0.26)):
        camera = perc.CameraModel(
            name=name, width=480, height=360,
            k_mat=np.array([[500.0, 0.0, 240.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]]),
            distortion=np.zeros(0), distortion_model=None,
            camera_to_base=_look_at_camera_to_base(
                np.array([0.25, dy, 1.36]), origin + [0.0, dy / 2, 0.0], np.array([1.0, 0.0, 0.0]),
            ),
        )
        rgb, depth = _render_synthetic_table_scene(
            cam_model=camera, table_origin=origin, table_normal=normal, towel_center_2d=(0.0, 0.0),
            towel_size_m=(0.32, 0.40), towel_yaw_rad=0.0, towel_rgb=(236, 236, 236), table_rgb=(45, 45, 45),
        )
        views.append({"camera": camera, "rgb": rgb, "depth": depth})
    plane = perc.fit_tabletop_plane_multi([(v["camera"], v["depth"]) for v in views], params)
    # Paint a dark shadow strip that splits only the right camera's towel into two components.
    right = views[1]
    yy, xx = np.indices(right["depth"].shape)
    pts, valid = right["camera"].intersect_pixels_with_plane(np.column_stack([xx.ravel(), yy.ravel()]), origin, normal)
    dx, dy = (pts - origin)[:, :2].T
    band = ((dx > 0.03) & (dx < 0.055) & (np.abs(dy) < 0.22) & valid).reshape(yy.shape)
    right["rgb"][band] = (45, 45, 45)
    diag: dict[str, Any] = {}
    fp = perc.segment_towel_multi_camera(
        views, plane, params, diagnostics=diag, workspace_xy=((0.1, 1.1), (-0.55, 0.55)),
    )
    assert fp is not None, diag
    assert diag["shared_centroid_gap_m"] < 0.01

    # A genuine extrinsic shift in one camera must still fail wrist_registration_disagreement.
    shifted_t = right["camera"].camera_to_base.copy()
    shifted_t[1, 3] += 0.025
    views_shifted = [
        views[0],
        {**right, "camera": replace(right["camera"], camera_to_base=shifted_t)},
    ]
    diag_bad: dict[str, Any] = {}
    fp_bad = perc.segment_towel_multi_camera(
        views_shifted, plane, params, diagnostics=diag_bad, workspace_xy=((0.1, 1.1), (-0.55, 0.55)),
    )
    assert fp_bad is None and diag_bad.get("reason") == "wrist_registration_disagreement"


def test_initial_localize_retries_stationary_capture_and_preview_toggle(tmp_path, monkeypatch):
    env, params, run = _reachable_station(tmp_path)
    params["observe"]["settle_s"] = 0.0
    params["reach"]["preview_predicted_second_fold"] = False

    runner_cls = run.__globals__["FoldRunner"]
    orig_segment = runner_cls.segment
    calls = {"n": 0}

    def flaky_first_segment(self, cams, palms, openings):
        calls["n"] += 1
        if calls["n"] == 1:
            self.trace.append({"event": "view_agreement", "ok": False, "reason": "wrist_registration_disagreement"})
            return None
        return orig_segment(self, cams, palms, openings)

    monkeypatch.setattr(runner_cls, "segment", flaky_first_segment)
    out = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    assert out.ok and out.measured["goal_achieved"], out
    events = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    assert any(ev.get("event") == "initial_localize_retry" and ev.get("attempt") == 1 for ev in events)
    first_open = next(i for i, (tool, _) in enumerate(env.calls) if tool == "evo_set_grip")
    previews_before_grip = [args for tool, args in env.calls[:first_open] if tool == "evo_preview"]
    assert len(previews_before_grip) == 1


def test_refined_pickup_compliant_touchoff_and_stepped_z_retry(tmp_path):
    env, params, run = _reachable_station(tmp_path)
    params["mode"] = "fold1_only"
    params["reach"]["preview_predicted_second_fold"] = False
    params["pickup"]["max_retries"] = 2
    env.fail_first_proof_lift = True

    out = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    assert out.ok, out
    events = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    # Attempt 1 whiffs proof-lift, attempt 2 steps Z down and tightens aperture and succeeds.
    retry_evs = [ev for ev in events if ev.get("event") == "pickup_retry_params"]
    assert len(retry_evs) == 1 and retry_evs[0]["attempt"] == 2
    assert retry_evs[0]["touch_nip_height_m"] < params["pickup"]["touch_nip_height_m"]
    assert retry_evs[0]["open_fraction"] < params["pickup"]["open_fraction"]
    # Compliant impedance is applied right before descend (after hover), then stiff_carry before lift.
    imp_presets = [ev["preset"] for ev in events if ev.get("event") == "set_impedance" and ev.get("side") == "left"]
    assert "compliant_surface" in imp_presets and "stiff_carry" in imp_presets
    first_compliant_idx = next(i for i, (t, kw) in enumerate(env.calls) if t == "evo_set_impedance" and kw.get("preset") == "compliant_surface")
    first_move_idx = next(i for i, (t, _) in enumerate(env.calls) if t == "evo_follow_path")
    assert first_compliant_idx > first_move_idx

    assert retry_evs[0]["pickup_pad_clearance_floor_m"] == params["pickup"]["pickup_pad_clearance_floor_m"] == 0.004
    assert {e["side"] for e in events if e["event"] == "pickup_endpoint" and e["phase"] == "descend"} == {"left", "right"}


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("explicit", [True, False])
def test_measured_contact_clamps_only_that_hand_and_keeps_endpoint_checks(tmp_path, side, explicit):
    env, params, run = _reachable_station(tmp_path)
    params["mode"] = "fold1_only"
    params["dynamics"]["use_contact_stop"] = explicit
    original = env.value
    pending = None
    moves = {"left": [], "right": []}

    def value(tool, **kw):
        nonlocal pending
        result = original(tool, **kw)
        if tool == "evo_follow_path":
            arm = "left" if "left" in kw["waypoints"][0] else "right"
            if explicit or moves[arm]:
                assert kw["contact_stop"]["side"] == arm
            else:
                assert "contact_stop" not in kw
            target = kw["waypoints"][0][arm]
            assert target["contact_in_palm_m"] == pytest.approx(env.profile.nip_in_palm_m)
            assert "orientation_tolerance_rad" not in target
            moves[arm].append(target["position"])
            if arm == side and len(moves[arm]) == 2:
                pending = result["action_id"]
                getattr(env, side + "_palm")["position"][2] += .008
        if tool == "evo_action_status" and kw["action_id"] == pending:
            result.update(reason="contact_detected", contact_stop={
                "side": side, "source_us": 1234, "normal_force_n": 4.74, "uncertainty_n": 1.0,
                "z_score": 4.74, "ridge_adapted": True, "consecutive_hits": 3,
            })
        return result

    env.value = value
    result = run(env, params, execute=True, workspace=tmp_path)
    assert result.ok, result.why
    for arm in moves:
        hover, descend, gather = moves[arm]
        assert hover[2] > descend[2]
        assert gather[2] - descend[2] == pytest.approx(.008 if arm == side else 0., abs=.0001)


@pytest.mark.parametrize("fault", ["wrong_side", "unverified", "missing", "early_hover", "bad_force", "gather_contact"])
def test_pickup_rejects_untrusted_and_unexpected_contact(fault):
    mod = _load_bundle_mod("qualification")
    sample = {"side": "left", "normal_force_n": 5., "z_score": 4., "ridge_adapted": True, "consecutive_hits": 3}
    receipt = {"state": "succeeded", "reason": "contact_detected", "physical_stop_verified": True, "contact_stop": sample}
    guard = {"side": "left", "max_normal_n": 4., "min_z_score": 3.5, "debounce_ticks": 3}
    if fault == "wrong_side":
        sample["side"] = "right"
    if fault == "unverified":
        receipt["physical_stop_verified"] = False
    if fault == "missing":
        del receipt["contact_stop"]
    if fault == "bad_force":
        sample["normal_force_n"] = float("nan")
    phase = {"early_hover": "hover", "gather_contact": "gather"}.get(fault, "descend")
    assert mod.contact_error(receipt, guard, phase)


@pytest.mark.parametrize("fault", ["right_force", "uncalibrated", "compliance", "late_force", "unexpected_contact", "joint_limit"])
def test_station_pickup_cannot_degrade_to_unguarded_motion(tmp_path, fault):
    env, params, run = _reachable_station(tmp_path)
    params["mode"] = "fold1_only"
    params["dynamics"]["use_contact_stop"] = True
    original = env.value
    moves = []

    def value(tool, **kw):
        reply = original(tool, **kw)
        if tool == "evo_dynamics" and kw["side"] == "right":
            if fault == "right_force" or (fault == "late_force" and len(moves) == 2):
                reply["micro_dynamics"]["normal_force_z"] = None
            if fault == "uncalibrated":
                reply["micro_dynamics"]["ridge_calibrated"] = False
        if tool == "evo_set_impedance" and fault == "compliance":
            return {"ok": False}
        if tool == "evo_preview" and kw["action"]["kind"] == "follow_path" and fault == "joint_limit":
            return {"valid": False, "reason": "joint bound refused"}
        if tool == "evo_follow_path":
            moves.append(kw)
        if tool == "evo_action_status" and moves and fault == "unexpected_contact":
            reply["reason"] = "contact_detected"
        return reply

    env.value = value
    try:
        result = run(env, params, execute=True, workspace=tmp_path)
    except RuntimeError as exc:
        assert fault == "compliance" and "impedance_unconfirmed" in str(exc)
    else:
        assert not result.ok
    assert len(moves) == {"late_force": 2, "compliance": 2, "unexpected_contact": 1}.get(fault, 0)
    assert not any(t == "evo_move_pair" or (t == "evo_set_grip" and k["retain"]) for t, k in env.calls)


@pytest.mark.parametrize("fault", ["none", "compliance", "joint_limit", "unverified_stop", "unexpected_contact"])
def test_station_pickup_executes_without_contact_stop_when_disabled(tmp_path, fault):
    env, params, run = _reachable_station(tmp_path)
    params["mode"] = "fold1_only"
    assert params["dynamics"]["use_contact_stop"] is False
    params["dynamics"]["auto_contact_seating"] = False
    original = env.value
    moves = []

    def value(tool, **kw):
        if tool == "evo_dynamics":
            raise AssertionError("evo_dynamics should not be queried when sag and contact_stop are disabled")
        reply = original(tool, **kw)
        if tool == "evo_set_impedance" and fault == "compliance":
            return {"ok": False}
        if tool == "evo_preview" and kw["action"]["kind"] == "follow_path" and fault == "joint_limit":
            return {"valid": False, "reason": "joint bound refused"}
        if tool == "evo_follow_path":
            assert "contact_stop" not in kw
            moves.append(kw)
        if tool == "evo_action_status" and moves:
            if fault == "unverified_stop":
                reply["physical_stop_verified"] = False
            elif fault == "unexpected_contact":
                reply["reason"] = "contact_detected"
        return reply

    env.value = value
    try:
        result = run(env, params, execute=True, workspace=tmp_path)
    except RuntimeError as exc:
        if fault == "compliance":
            assert "impedance_unconfirmed" in str(exc)
        elif fault == "unverified_stop":
            assert getattr(exc, "result", {}).get("physical_stop_verified") is False
        else:
            raise
    else:
        assert fault != "unverified_stop"
        assert result.ok == (fault == "none"), result.why
    if fault == "none":
        assert len(moves) == 6
        assert any(t == "evo_set_impedance" and kw.get("preset") == "compliant_surface" for t, kw in env.calls)
        assert not any("contact_stop" in kw for _, kw in env.calls)
    else:
        assert not any(t == "evo_move_pair" or (t == "evo_set_grip" and k["retain"]) for t, k in env.calls)


@pytest.mark.parametrize("held", ["left", "right", "slip", "stale", "lost", "refused"])
def test_station_retries_only_a_confirmed_empty_hand(tmp_path, held):
    env, params, run = _reachable_station(tmp_path)
    params["mode"] = "fold1_only"
    original = env.value
    captures = 0
    anchors = None
    proof_id = None
    free = "right" if held == "left" else "left"
    keeper = "left" if free == "right" else "right"
    events = []

    def value(tool, **kw):
        nonlocal captures, anchors, proof_id
        if tool == "evo_observe" and env.fold_stage == 0 and anchors is not None:
            captures += 1
            env.lifted_corners = anchors if captures >= 4 else anchors[[0 if keeper == "left" else 1]]
            if held == "slip" and captures == 2:
                env.lifted_corners = None
        if anchors is not None and tool in ("evo_set_grip", "evo_follow_path", "evo_move_pair"):
            events.append((tool, kw))
        reply = original(tool, **kw)
        if tool == "evo_move_pair" and env._proof_lift_attempts == 1 and anchors is None:
            anchors = env.lifted_corners.copy()
        if tool == "evo_observe" and captures == 1:
            proof_id = reply["observation_id"]
        if tool == "evo_observe" and captures == 2 and held == "stale":
            reply["observation_id"] = proof_id
        if tool == "evo_status" and env.fold_stage == 0 and anchors is not None and not env.grippers_closed:
            reply["retained_grips"] = {keeper + "_finger_joint1": 0.0}
        if held == "lost" and tool == "evo_status" and events:
            reply["retained_grips"] = {}
        if held == "refused" and anchors is not None and tool == "evo_preview" and kw["action"]["kind"] == "move_pair":
            return {"valid": False, "reason": "carry collision"}
        if tool == "evo_set_grip" and kw["side"] == free:
            env.lifted_corners = anchors[[0 if keeper == "left" else 1]]
        return reply

    env.value = value
    if held == "lost":
        with pytest.raises(RuntimeError, match="grasp_invalidated"):
            run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
        assert [name for name, _ in events] == ["evo_set_grip"]
        return
    result = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    if held in ("slip", "stale", "refused"):
        assert not result.ok and not events
        return
    assert result.ok, result.why
    retry = events[:next(i for i, (t, _) in enumerate(events) if t == "evo_move_pair")]
    assert [(k["side"], k["retain"]) for t, k in retry if t == "evo_set_grip"] == [(free, False), (free, True)]
    assert [("left" if "left" in k["waypoints"][0] else "right") for t, k in retry if t == "evo_follow_path"] == [free] * 5
    inspect, hover, descend, gather, _ = [k["waypoints"][0][free] for t, k in retry if t == "evo_follow_path"]
    assert inspect["quaternion_xyzw"] != hover["quaternion_xyzw"] == descend["quaternion_xyzw"]
    assert np.linalg.norm(np.subtract(gather["position"], descend["position"])) == pytest.approx(
        params["pickup"]["ridge_gather_m"], abs=1e-6)


@pytest.mark.parametrize("case", ["slide", "already_reachable", "slip", "collision", "no_support",
                                  "post_slide_refusal", "missed_crease", "unexpected_reach_limit"])
def test_half_reposition_only_from_verified_crease_and_replan(tmp_path, monkeypatch, case):
    env, params, run = _reachable_station(tmp_path)
    params["reach"]["allow_first_fold_without_prediction"] = False
    params["pickup"]["max_pose_candidates"] = 1
    params["pickup"]["allow_asymmetric_wrists"] = False
    assert params["reach"]["preview_predicted_second_fold"]
    state = {"offset": 0.0, "slides": 0}
    checked = []
    runner = run.__globals__["FoldRunner"]
    preview = runner.preview_action
    original = env.value

    def geometry():
        x = .12 - state["offset"]
        return [((.0, 0.), (.48, .36)), ((x, 0.), (.24, .36)), ((x, -.09), (.24, .18))][env.fold_stage]

    def check(self, action, label, **kwargs):
        if label.startswith("fold1_") and label.endswith("_full") and "near_to_far" not in label:
            return False, "IK target unreachable"
        if label.startswith("fold2_") and label.endswith("_full"):
            # Only the translated footprint passes. Read the real gathered nip targets.
            wp = action["waypoints"][2]
            x = np.mean([self.profile.nip_position_from_palm(
                np.array(wp["midpoint"]) + sign * .5 * np.array(wp["separation"]),
                wp[side + "_quaternion_xyzw"])[0] for side, sign in (("left", 1), ("right", -1))])
            checked.append((env.fold_stage, state["slides"], x))
            if env.fold_stage and case == "collision":
                return False, "self collision"
            if state["slides"] and case == "post_slide_refusal":
                return False, "IK target unreachable"
            reachable = (env.fold_stage and case == "already_reachable") or (not env.fold_stage and case == "unexpected_reach_limit")
            if x > .61 and not reachable:
                return False, "IK target unreachable"
        return preview(self, action, label, **kwargs)

    def value(tool, **kw):
        if tool == "evo_set_grip" and env.grippers_closed and not kw["retain"] and env.fold_stage == 1 and not state["slides"]:
            if case != "already_reachable":
                env._laydown = False  # The same half moves intact on this release.
                state.update(slides=1, offset=0. if case == "slip" else .08)
        return original(tool, **kw)

    env._current_towel_geom, env.value = geometry, value
    monkeypatch.setattr(runner, "preview_action", check)
    if case == "no_support":
        checks = run.__globals__["_load_bundle_module"]("qualification").ApproachChecks
        monkeypatch.setattr(checks, "slide_supported", lambda *args: False)
    if case == "missed_crease":
        station = run.__globals__["_load_bundle_module"]("pickup").StationPickup
        original_confirm = station.confirm
        def confirm(self, proof, before, plan, stage):
            if stage == "reposition_pickup":
                return "left"
            return original_confirm(self, proof, before, plan, stage)
        monkeypatch.setattr(station, "confirm", confirm)
    out = run(env, params, execute=True, workspace=tmp_path, output_dir=tmp_path / "out")
    events = json.loads((tmp_path / "out" / "trace.json").read_text())["trace"]
    predictions = [e for e in events if e["event"] == "reposition_qualified" and e["predicted"]]
    if case == "unexpected_reach_limit":
        assert not predictions
    else:
        assert predictions and predictions[0]["distance_m"] == .08, (out.step, out.why, checked[:10])
    grasps = sum(t == "evo_set_grip" and args["retain"] for t, args in env.calls)
    if case in ("collision", "no_support"):
        assert not out.ok and grasps == 1 and state["slides"] == 0
        assert ("self collision" if case == "collision" else "unconfirmed_table_support") in out.why
    elif case == "missed_crease":
        assert not out.ok and grasps == 2 and state["slides"] == 0 and "partial_grasp" in out.why
        assert not any(e.get("label") == "reposition_from_lift" for e in events)
    elif case == "slip":
        assert not out.ok and grasps == 2 and out.why == "reposition_translation_mismatch"
    elif case == "post_slide_refusal":
        assert not out.ok and grasps == 2 and "IK target unreachable" in out.why
        assert checked[-1][1] == 1
    else:
        assert out.ok, (out.step, out.why, checked[-5:])
        assert out.measured["reposition_m"] == state["offset"]
        assert grasps == (2 if case == "already_reachable" else 3)
        assert checked[-1][1] == (0 if case == "already_reachable" else 1)


def test_reposition_checks_the_swept_table_strip_and_stops_at_the_original_edge():
    from types import SimpleNamespace

    params = PolicyBundle.load(BUNDLE_DIR).parameters
    plane = _load_bundle_mod("perception").TablePlane(
        origin=np.zeros(3), normal=np.array([0., 0., 1.]), mad_m=0., inlier_fraction=1.,
        span_major_m=1., span_minor_m=1., broad_support=True, camera="base")
    runner = SimpleNamespace(params=params, table_plane=plane, evo_sdk=Mock(is_ik_refusal=lambda why: True))
    checks = _load_bundle_mod("qualification").ApproachChecks(runner)
    corners = {key: np.array([x, y, 0.]) for key, x, y in (
        ("near_left", .4, .1), ("near_right", .4, -.1), ("far_left", .6, .1), ("far_right", .6, -.1))}
    half = SimpleNamespace(corners_base=corners)
    flat = SimpleNamespace(corners_base={k: v - [.05, 0., 0.] for k, v in corners.items()})
    first = SimpleNamespace(direction_name="near_to_far")
    assert checks.reposition_plan(flat, half, first, "IK target unreachable", predicted=True)[0] is None
    camera = Mock()
    frames = {name: {"camera": camera, "depth": True} for name in params["perception"].get("localize_cameras", ["base"])}
    x, y = np.mgrid[.28:.62:.004, -.12:.12:.004]
    xyz = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    camera.backproject_depth_to_base.return_value = xyz, None
    offset = np.array([-.08, 0., 0.])
    assert checks.slide_supported(half, offset, frames)
    xyz[(xyz[:, 0] < .37) & (xyz[:, 1] > .06), 2] = -.4
    assert not checks.slide_supported(half, offset, frames)


def test_rgb_and_bundled_planner_preview_the_same_full_path(tmp_path, monkeypatch):
    import importlib
    import sys

    from rax.workspace import Setup, build, recipe_for

    workspace = tmp_path / "rgb"
    build(recipe_for(), Setup(task="fold_towel", observation_profile="rgb-only"), workspace)
    monkeypatch.syspath_prepend(str(workspace))
    monkeypatch.chdir(workspace)
    env, params, run = _reachable_station(workspace)
    obs = env.value("evo_observe")
    meta = obs["cameras"]["base"]
    meta.pop("depth_path")
    meta["capture_time_state"] = env.value("evo_status")["state"]
    status = env.value("evo_status")
    caps = env.value("evo_capabilities")
    caps["tools"].append({"name": "evo_ik"})
    previewed = []
    calls = []

    def value(tool, **kwargs):
        calls.append(tool)
        if tool == "evo_capabilities":
            return caps
        if tool == "evo_status":
            return status
        if tool == "evo_fk":
            return {"poses": {"left_palm": env.left_palm, "right_palm": env.right_palm}}
        assert tool == "evo_preview"
        if kwargs["action"]["kind"] == "follow_path":
            targets = kwargs["action"]["waypoints"]
            for index, wp in enumerate(targets):
                for pose in wp.values():
                    assert pose["contact_in_palm_m"] == pytest.approx(env.profile.nip_in_palm_m)
                    assert ("orientation_tolerance_rad" in pose) == (index == 0)
            # Prefer the alternative hover over the low-margin nominal one.
            margin = .015 if calls.count("evo_preview") % 3 == 1 else .2
            return {"valid": True, "plan": {"ik_waypoints": targets}, "min_limit_margin_rad": margin}
        for wp in kwargs["action"]["waypoints"]:
            for side in ("left", "right"):
                assert wp[side + "_contact_in_palm_m"] == pytest.approx(env.profile.nip_in_palm_m)
        previewed.append(kwargs["action"])
        return {"valid": True}

    monkeypatch.setattr(env, "value", value)
    old = {k: v for k, v in sys.modules.items() if k == "api" or k.startswith("api.")}
    for key in old:
        monkeypatch.delitem(sys.modules, key)
    try:
        planner = importlib.import_module("api.task_planner.qualification")
        options = dict(observation=obs, table_origin=env.table_origin, table_normal=env.table_normal)
        result = planner.preview_rgb(env, **options)
        assert result["ok"], result
        rgb = result["measured"]
        assert rgb["preview_only"] and rgb["phase"] == "fold1"
        assert rgb["preview_waypoints"] == previewed[0]["waypoints"]
        from rax.service.dispatch import FoldPreview
        assert FoldPreview.complete(previewed[0])
        assert len(rgb["preview_waypoints"]) > 4
        assert rgb["pickup"]["approach_and_gather"] == rgb["preview_waypoints"][:3]
        assert len(previewed) >= 2
        assert "contact_path_selected" in {item["event"] for item in rgb["trace"]}
        assert not planner.preview_rgb(env, first_fold=rgb, settled=True, **options)["ok"]

        previewed.clear()
        pickup_only = planner.preview_rgb(env, pickup_only=True, **options)
        assert pickup_only["ok"] and pickup_only["measured"]["pickup_only"], pickup_only
        assert len(pickup_only["measured"]["preview_waypoints"]) == 4
        assert pickup_only["measured"]["closed_fraction"] == params["pickup"]["closed_fraction"]
        for key in ("pickup_impedance_preset", "carry_impedance_preset", "impedance_valid_for_s"):
            assert pickup_only["measured"]["impedance"][key] == params["dynamics"][key]
        assert len(previewed) == 1 and len(previewed[0]["waypoints"]) == 4

        # Give the bundle the identical registered frame. No synthetic depth.
        runner = run.__globals__["FoldRunner"](env, params, execute=False, workspace=workspace, output_dir=None)
        runner.has_ik, runner.caps, runner.profile = True, caps, env.profile
        runner.table_plane = env.perc.TableFrame(env.table_origin, env.table_normal)
        cams = env.perc.load_camera_frames_from_observation({"cameras": {"base": meta}}, workspace)
        palms = (env.geom.pose_to_se3(env.left_palm), env.geom.pose_to_se3(env.right_palm))
        fp = runner.segment(cams, palms, env.profile.read_openings(status))
        previewed.clear()
        plan, overlay, why = runner.checks.qualified_plan(fp, 1, None)
        assert plan is not None and not why
        assert plan.selected_hover == rgb["preview_waypoints"][0]
        assert previewed[0]["waypoints"] == rgb["preview_waypoints"]
        assert runner.traj.pickup_pinch_waypoints(plan, env.profile, runner.table_plane, overlay) == rgb["pickup"]

        previewed.clear()
        ridge = planner.preview_rgb(env, ridge=True, **options)
        assert ridge["ok"] and ridge["measured"]["ridge"], ridge
        assert ridge["measured"]["preview_waypoints"] == previewed[0]["waypoints"]
        assert FoldPreview.complete(previewed[0])
        steep = ridge["measured"]["pickup"]["approach_and_gather"]
        for side in ("left", "right"):
            key = side + "_quaternion_xyzw"
            rotation = env.geom.pose_to_se3({"position": [0, 0, 0], "quaternion_xyzw": steep[-1][key]})[:3, :3]
            assert abs(rotation[:, 1] @ env.table_normal) < 1e-6
            assert rotation[:, 2] @ env.table_normal == pytest.approx(
                -np.sin(np.deg2rad(max(params["pickup"]["pitch_candidates_deg"]))))

        # Rewrapping the same exposure in another observation cannot unlock fold two.
        stale = dict(options, observation=dict(obs, observation_id="reused"))
        assert planner.preview_rgb(env, first_fold=rgb, settled=True, **stale)["why"] == "fresh_settled_half_required"
        env.fold_stage = 1
        half = env._write_obs()
        head = half["cameras"]["base"]
        head.pop("depth_path")
        head["capture_time_state"] = meta["capture_time_state"]
        fresh = dict(options, observation=half, first_fold=rgb)
        assert planner.preview_rgb(env, **fresh)["why"] == "fresh_settled_half_required"
        previewed.clear()
        second = planner.preview_rgb(env, settled=True, **fresh)
        assert second["ok"] and second["measured"]["phase"] == "fold2", second
        assert second["measured"]["preview_waypoints"] == previewed[0]["waypoints"]
        cams = env.perc.load_camera_frames_from_observation({"cameras": {"base": head}}, workspace)
        half_fp = runner.segment(cams, palms, env.profile.read_openings(status))
        previewed.clear()
        second_plan, _, why = runner.checks.qualified_plan(half_fp, 2, plan.travel_dir_base)
        assert second_plan is not None and not why
        assert previewed[0]["waypoints"] == second["measured"]["preview_waypoints"]
        assert set(calls) <= {"evo_fk", "evo_capabilities", "evo_status", "evo_preview"}
        meta["calibration"] = {"parent_link": "head_link"}
        assert planner.preview_rgb(env, **options)["why"] == "head_table_corners_required"
        meta["geometry_validated"] = False
        assert planner.preview_rgb(env, **options)["why"] == "registered_head_frame_required"
    finally:
        for key in list(sys.modules):
            if key == "api" or key.startswith("api."):
                sys.modules.pop(key)


def test_overlay_touchdown_uses_live_thresholds_and_correct_hand():
    q = _load_bundle_mod("qualification")
    stop = q.contact_stop("right", np.array([0., 0., 1.]), {})
    sample = dict(side="right", force_source="dynamics_overlay", ridge_adapted=False,
                  normal_force_n=8., z_score=4., consecutive_hits=3, uncertainty_n=2.)
    receipt = dict(state="succeeded", reason="contact_detected", physical_stop_verified=True, contact_stop=sample)
    assert not q.contact_error(receipt, stop, "descend")
    for change in (dict(force_source="unverified"), dict(uncertainty_n=-1.), dict(side="left"),
                   dict(z_score=2.), dict(consecutive_hits=3.5)):
        assert q.contact_error(dict(receipt, contact_stop=dict(sample, **change)), stop, "descend")
