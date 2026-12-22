"""Unit tests for general RGB-D perception and ECC change detection in sdk.perception."""
from contextlib import nullcontext
import json

import cv2
import numpy as np
import pytest

from sdk.perception import (
    backproject_depth,
    fit_dominant_plane,
    height_above_plane,
    measure_background_compensated_change,
    register_static_background,
    project_points,
    project_points_to_image,
    render_geometry_overlay,
    main,
)


def _synthetic_intrinsics(w=160, h=120, f=160.0):
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)


def _textured_image(h=120, w=160, seed=7):
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8)
    # Add rich multi-scale spatial texture so ECC and Farneback flow are well-conditioned.
    yy, xx = np.indices((h, w), dtype=np.float32)
    pattern = (
        40 * np.sin(2 * np.pi * xx / 18.0) * np.cos(2 * np.pi * yy / 15.0)
        + 30 * np.sin(2 * np.pi * (xx + yy) / 27.0)
    )
    img = np.clip(base.astype(np.float32) + pattern[:, :, None], 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def test_backproject_and_dominant_plane_fit():
    h, w = 120, 160
    k = _synthetic_intrinsics(w, h)
    # Plane: z = 0.30 + 0.10 * x - 0.05 * y  =>  normal proportional to (-0.10, 0.05, 1) -> camera-facing (0.10, -0.05, -1)
    yy, xx = np.indices((h, w), dtype=np.float64)
    rx = (xx - k[0, 2]) / k[0, 0]
    ry = (yy - k[1, 2]) / k[1, 1]
    z_m = 0.30 / (1.0 - 0.10 * rx + 0.05 * ry)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.0005, size=(h, w))
    z_noisy = z_m + noise
    # Inject 8% gross outliers far from the plane.
    outliers = rng.random((h, w)) < 0.08
    z_noisy[outliers] = 0.48
    depth_u16 = np.round(z_noisy * 1000.0).astype(np.uint16)

    pts, uv, z_vals = backproject_depth(depth_u16, k, depth_scale_m=0.001, stride=2, z_range_m=(0.1, 0.6))
    assert len(pts) == len(uv) == len(z_vals) > 2000
    plane = fit_dominant_plane(pts)
    n = np.asarray(plane["normal"])
    p0 = np.asarray(plane["origin"])
    expected_n = np.array([0.10, -0.05, -1.0])
    expected_n /= np.linalg.norm(expected_n)
    assert np.dot(n, -p0) > 0
    assert abs(float(np.dot(n, expected_n))) > 0.999
    assert plane["mad_m"] < 0.0015
    assert plane["inlier_fraction"] > 0.85
    assert plane["broad_support"] is True
    assert plane["warnings"] == []
    assert plane["span_minor_m"] >= 0.08
    assert plane["grazing_angle_deg"] > 20.0

    # A point 20 mm closer to the camera along normal has +0.020 m signed height.
    raised = p0 + 0.020 * n
    assert float(height_above_plane(raised, p0, n)) == pytest.approx(0.020, abs=1e-6)


def test_dominant_plane_flags_narrow_strip_and_grazing_angle():
    rng = np.random.default_rng(7)
    # Narrow 30 cm x 3 cm strip nearly edge-on to the camera (~8 deg grazing angle).
    u = rng.uniform(-0.15, 0.15, 400)
    v = rng.uniform(-0.015, 0.015, 400)
    tilt = np.deg2rad(8.0)
    pts = np.column_stack([
        u,
        np.cos(tilt) * v,
        0.5 + np.sin(tilt) * v + rng.normal(0.0, 0.0002, 400),
    ])
    plane = fit_dominant_plane(pts)
    assert plane["broad_support"] is False
    assert plane["span_minor_m"] < 0.08
    assert any(w.startswith("narrow_support") for w in plane["warnings"])

    # Broad patch tilted at ~10 deg grazing angle from camera rays.
    u2 = rng.uniform(-0.15, 0.15, 600)
    v2 = rng.uniform(-0.15, 0.15, 600)
    # Plane normal almost perpendicular to camera viewing ray (0, 0, 1).
    ang = np.deg2rad(10.0)
    pts_grazing = np.column_stack([
        u2,
        np.sin(ang) * v2,
        0.8 + np.cos(ang) * v2 + rng.normal(0.0, 0.0002, 600),
    ])
    plane_g = fit_dominant_plane(pts_grazing)
    assert plane_g["grazing_angle_deg"] < 20.0
    assert any(w.startswith("grazing_angle") for w in plane_g["warnings"])
    assert plane_g["broad_support"] is False


def test_register_static_background_recovers_shift():
    img = _textured_image(120, 160, seed=11)
    gray0 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Shift image by dx=+2.5 px, dy=-1.5 px in the after frame.
    shift = np.array([[1.0, 0.0, 2.5], [0.0, 1.0, -1.5]], dtype=np.float32)
    gray1 = cv2.warpAffine(gray0, shift, (160, 120), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    static_mask = np.zeros((120, 160), dtype=bool)
    static_mask[10:55, 10:150] = True
    reg = register_static_background(gray0, gray1, static_mask)
    assert reg["model"] in ("affine", "translation")
    assert reg["score"] > 0.95
    assert reg["rms_shift_px"] == pytest.approx(np.hypot(2.5, -1.5), abs=0.25)

    with pytest.raises(ValueError, match="Insufficient static reference"):
        register_static_background(gray0, gray1, np.zeros((120, 160), dtype=bool))


def test_background_compensated_change_distinguishes_camera_shift_from_real_gather():
    h, w = 160, 200
    k = _synthetic_intrinsics(w, h, f=200.0)
    bgr0 = _textured_image(h, w, seed=99)
    depth0 = np.full((h, w), 300, dtype=np.uint16)  # 0.300 m flat plane (depth_scale_m = 0.001)

    # Case 1: Pure 2 px camera translation (no physical cloth/object change).
    cam_shift = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]], dtype=np.float32)
    bgr1_static = cv2.warpAffine(bgr0, cam_shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    depth1_static = cv2.warpAffine(depth0, cam_shift, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    res_static = measure_background_compensated_change(
        bgr0, depth0, bgr1_static, depth1_static,
        k=k, depth_scale_m=0.001, target_uv=(w / 2.0, h - 10.0), stride=2,
    )
    assert res_static["valid"] is True
    assert res_static["ecc_ok"] is True
    assert res_static["ecc_shift_px"] == pytest.approx(np.hypot(2.0, -1.0), abs=0.4)
    assert res_static["change_detected"] is False
    assert abs(res_static["delta_p99_mm"]) < 2.0

    # Case 2: Same camera shift PLUS a 7 mm tent & downward pixel pull in the lower active half.
    bgr1_gather = bgr0.copy()
    depth1_gather = depth0.copy()
    # Pull lower region 4 px downward toward target_uv=(w/2, h-10) and raise depth by 7 mm (closer to camera).
    bgr1_gather[94:150, 40:160] = bgr0[90:146, 40:160]
    depth1_gather[95:145, 50:150] = 293  # 7 mm closer to camera
    bgr1_gather = cv2.warpAffine(bgr1_gather, cam_shift, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    depth1_gather = cv2.warpAffine(depth1_gather, cam_shift, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)

    res_gather = measure_background_compensated_change(
        bgr0, depth0, bgr1_gather, depth1_gather,
        k=k, depth_scale_m=0.001, target_uv=(w / 2.0, h - 10.0), stride=2,
    )
    assert res_gather["valid"] is True
    assert res_gather["ecc_ok"] is True
    assert res_gather["change_detected"] is True
    assert res_gather["delta_p99_mm"] >= 6.0
    assert res_gather["flow_toward_target_p90_px"] > res_gather["flow_limit_px"]


def test_background_compensated_change_invalid_inputs_return_valid_false():
    bad = measure_background_compensated_change(
        np.zeros((20, 20, 3), np.uint8),
        np.zeros((20, 20), np.uint16),
        np.zeros((20, 20, 3), np.uint8),
        np.zeros((10, 10), np.uint16),
        k=_synthetic_intrinsics(20, 20),
        depth_scale_m=0.001,
    )
    assert bad["valid"] is False
    assert "Mismatched" in bad["reason"]


def test_v3_optical_projection_keeps_single_points_and_masks_invalid_rows():
    k = _synthetic_intrinsics()
    uv, valid = project_points_to_image([0, 0, 1e-3], k, ())
    np.testing.assert_allclose(uv, [[80, 60]])
    assert valid.tolist() == [True]
    uv, valid = project_points_to_image([[np.nan, 0, 2], [0, 0, -1], [0, 0, 1]], k)
    assert np.isnan(uv[:2]).all()
    assert valid.tolist() == [False, False, True]


def test_forward_projection_round_trip_distortion_transform_and_masks():
    k = _synthetic_intrinsics()
    distortion = [0.12, -0.025, 0.001, -0.002, 0.03]
    depth = np.ones((120, 160))
    optical, pixels, _ = backproject_depth(depth, k, distortion=distortion, stride=17)
    t = np.array([[0, -1, 0, 0.1], [1, 0, 0, -0.2], [0, 0, 1, 0.4], [0, 0, 0, 1]])
    world = (optical - t[:3, 3]) @ t[:3, :3]
    result = project_points(world, k, distortion=distortion, t_cam_from_world=t)
    np.testing.assert_allclose(result["uv_px"], pixels, atol=1e-4)
    np.testing.assert_allclose(result["depth_m"], 1.0)
    assert result["uv_px"].dtype == result["depth_m"].dtype == np.float64
    result = project_points([[0, 0, -1], [0, 0, 1e-6], [0, 0, 1], [0.5, 0, 1]], k, image_hw=(120, 160))
    np.testing.assert_array_equal(result["in_front"], [False, False, True, True])
    np.testing.assert_array_equal(result["in_bounds"], [False, False, True, False])
    assert project_points([], k)["uv_px"].shape == (0, 2)


@pytest.mark.parametrize("transform", [
    np.eye(3), np.diag([1, 1, -1, 1]), np.diag([1.01, 1, 1, 1]),
    np.diag([1, 1, 1, 0]), np.diag([1, 1, 1, np.inf]),
])
def test_projection_rejects_invalid_transforms(transform):
    with pytest.raises(ValueError):
        project_points([[0, 0, 1]], _synthetic_intrinsics(), t_cam_from_world=transform)


def test_overlay_pixels_visibility_grid_and_rotated_frame():
    image = np.zeros((120, 160, 3), np.uint8)
    point = {"xyz": [0.25, -0.25, 1], "label": "tip", "color_bgr": [115, 30, 90]}
    plane = {"origin": [-0.25, 0, 1], "normal": [0, 1, 1], "extent_m": 0.2, "grid_steps": 2}
    frame = {"position": [0, 0, 1], "quaternion_xyzw": [0, 0, 2**-0.5, 2**-0.5], "axis_length_m": 0.2}
    scene, report = render_geometry_overlay(
        image, _synthetic_intrinsics(), points=[point], planes=[plane], frames=[frame],
        polylines=[{"points": [[-.2, -.2, 1], [-.1, -.25, 1], [.15, -.2, 1]], "closed": True}],
    )
    assert not image.any() and scene[0, 0].tolist() == [12, 12, 12]
    assert scene[20, 120].tolist() == point["color_bgr"]
    assert report["behind_camera"] == report["out_of_bounds"] == 0
    assert report["visible"] == 1 + 3 + 14 + 4 and report["render_ms"] > 0
    dot, line, grid, axes = report["projected"]
    assert dot == {"kind": "point", "label": "tip", "uv_px": [[120, 20]]}
    assert scene[28, 78, 2] > 100  # Closing edge of the triangle.
    assert scene[60, 40, 2] > 100  # Projected tangent wireframe.
    np.testing.assert_allclose(axes["uv_px"], [[80, 60], [80, 92], [48, 60], [80, 60]])
    assert scene[76, 80, 2] > 100 and scene[60, 64, 1] > 100
    assert grid["uv_px"][0] != grid["uv_px"][1]


def test_overlay_clips_crossing_edges_without_joining_across_hidden_vertices():
    image = _textured_image()
    k = _synthetic_intrinsics()
    overlay, report = render_geometry_overlay(
        image, k, brighten_alpha=1, brighten_beta=0,
        polylines=[{"points": [[0, 0, 1], [0, 0, -1], [.25, 0, 1]]}],
        points=[{"xyz": [1e15, 0, 1]}, {"xyz": [0, 0, 0]}],
    )
    np.testing.assert_array_equal(image[:, 84:115], overlay[:, 84:115])
    assert np.all(image[60, 125:, 2] != overlay[60, 125:, 2])
    assert [report[k] for k in ("visible", "behind_camera", "out_of_bounds")] == [2, 2, 1]
    assert report["projected"][-1]["uv_px"][1] is None
    json.dumps(report, allow_nan=False)
    clipped, _ = render_geometry_overlay(image, k, polylines=[{"points": [[-2, 0, 1], [2, 0, 1]]}])
    assert clipped[60, :, 2].min() > 180


def test_overlay_plane_and_frame_with_hidden_origins():
    image = np.zeros((120, 160, 3), np.uint8)
    plane = {"origin": [.01, 0, -.05], "normal": [0, 0, 1], "extent_m": .4}
    frame = {"position": [.01, 0, -.05], "quaternion_xyzw": [0, 0, 0, 1], "axis_length_m": .2}
    for geometry, channel in (({"planes": [plane]}, 2), ({"frames": [frame]}, 0)):
        overlay, report = render_geometry_overlay(image, _synthetic_intrinsics(), **geometry)
        assert overlay[60, 110, channel] > 150
        assert report["behind_camera"] and report["projected"][0]["uv_px"][0] is None


@pytest.mark.parametrize("kind,item", [
    ("frames", {"position": [0, 0, 1], "quaternion_xyzw": [0, 0, 0, 0]}),
    ("planes", {"origin": [0, 0, 1], "normal": [0, 0, 0]}),
    ("planes", {"origin": [0, 0, 1], "normal": [0, 0, 1], "grid_steps": 0}),
])
def test_overlay_rejects_invalid_geometry(kind, item):
    with pytest.raises(ValueError):
        render_geometry_overlay(_textured_image(), _synthetic_intrinsics(), **{kind: [item]})


def test_overlay_cli_offline_and_confined_paths(tmp_path, capsys):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert cv2.imwrite(str(ws / "image.png"), _textured_image())
    (ws / "cal.json").write_text(json.dumps({"k": _synthetic_intrinsics().tolist()}))
    (ws / "geom.json").write_text('{"points":[{"xyz":[0,0,1],"label":"origin"}]}')
    args = ["overlay", "--workspace", str(ws), "--image", "image.png", "--calibration", "cal.json",
            "--geometry", "geom.json", "--brighten", "1", "--output", "views/image.png"]
    def offline():
        pytest.fail("offline image opened a context")
    assert main(args, context_factory=offline) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["visible"] == 1 and result["projected"][0]["uv_px"] == [[80, 60]]
    rendered = cv2.imread(result["output"])
    assert rendered is not None and rendered[0, 0].tolist() == _textured_image()[0, 0].tolist()
    (ws / "outside").symlink_to(tmp_path)
    for flag, path in [("--image", "../a.png"), ("--calibration", "outside/cal.json"),
                       ("--geometry", "../geo.json"), ("--output", "outside/a.png")]:
        altered = args.copy()
        altered[args.index(flag) + 1] = path
        assert main(altered, context_factory=offline) == 1
        assert "outside workspace" in json.loads(capsys.readouterr().out)["error"]


def test_overlay_saved_frame_capture_calibration_and_fk(tmp_path, capsys):
    directory = tmp_path / "runtime/frames/frame-4"
    directory.mkdir(parents=True)
    assert cv2.imwrite(str(directory / "base.jpg"), _textured_image())
    cam = {"path": "runtime/frames/frame-4/base.jpg", "capture_us": 321,
           "capture_time_state": {"positions": {"joint1": .2}},
           "intrinsics": {"k": _synthetic_intrinsics().tolist(), "d": [.4, 0, 0, 0, 0],
                          "distortion_model": "plumb_bob"}}
    (directory / "meta.json").write_text(json.dumps({"observation_id": "obs-1", "cameras": {"base": cam},
                                                     "state": {"positions": {"joint1": .1}}}))
    pose = {"position": [1, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
    class Session:
        def value(self, tool, **kwargs):
            if tool == "evo_camera_geometry":
                assert kwargs == {"camera": "base", "capture_us": 321, "width": 160, "height": 120}
                return {"camera_to_base": pose}
            assert tool == "evo_fk" and kwargs == {"links": ["palm"], "joints": {"joint1": .2}}
            return {"poses": {"palm": {**pose, "position": [1, 0, 1]}}}

    args = ["overlay", "--workspace", str(tmp_path), "--obs", "obs-1", "--camera", "base",
            "--geometry", "{}", "--output", "out.png"]
    assert main([*args, "--geometry", '{"points":[{"xyz":[0.4,0,1]}]}'],
                context_factory=lambda: pytest.fail("cached camera opened a socket")) == 0
    uv = json.loads(capsys.readouterr().out)["projected"][0]["uv_px"][0]
    assert uv == pytest.approx([80 + 160 * .4 * (1 + .4 * .4**2), 60])
    assert main([*args, "--links", "palm"], context_factory=lambda: nullcontext(Session())) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["fk_joints"] == "capture"
    assert result["projected"][0]["label"] == "palm" and result["projected"][0]["uv_px"][0] == [80, 60]
    assert main([*args, "--obs", "../../outside"], context_factory=lambda: pytest.fail("invalid observation")) == 1
    assert "observation ID" in json.loads(capsys.readouterr().out)["error"]




def test_sdk_geometry_numpy_primitives_and_validators():
    from sdk import geometry as geom

    assert geom.is_finite_number(1.5) and geom.is_finite_number(np.float32(2.0))
    assert not geom.is_finite_number(True)
    assert not geom.is_finite_number(float("nan"))
    assert not geom.is_finite_number(10**400)

    # Quaternion rotation (+90 deg about Z maps +X -> +Y) and SE(3) inverse
    q_z90 = [0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]
    rot = geom.quat_to_rotation_matrix(q_z90)
    assert geom.validate_so3(rot)[0] is True
    assert geom.rotate_vector([1.0, 0.0, 0.0], q_z90) == pytest.approx([0.0, 1.0, 0.0], abs=1e-9)

    pose = geom.pose_to_se3({"position": [1.0, 2.0, 3.0], "quaternion_xyzw": q_z90})
    assert geom.validate_se3(pose)[0] is True
    assert geom.is_rigid_matrix(pose, 4)
    assert pose @ geom.invert_se3(pose) == pytest.approx(np.eye(4), abs=1e-9)

    # Improper reflection matrix (det = -1) is rejected by SO(3) / SE(3)
    reflection = np.diag([1.0, 1.0, -1.0])
    assert geom.validate_so3(reflection)[0] is False
    bad_se3 = np.eye(4)
    bad_se3[:3, :3] = reflection
    assert not geom.is_rigid_matrix(bad_se3, 4)

    # Triangulation and ray-plane intersection
    tri = geom.triangulate(
        {"frame": "base_link", "origin": [0.0, -1.0, 0.0], "direction": [1.0, 1.0, 0.0], "capture_us": 1_000_000},
        {"frame": "base_link", "origin": [0.0, 1.0, 0.0], "direction": [1.0, -1.0, 0.0], "capture_us": 1_000_010},
    )
    assert tri["position"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert tri["residual_m"] == pytest.approx(0.0, abs=1e-9)

    hit = geom.on_measured_plane(
        {"frame": "base_link", "origin": [0.0, 0.0, 1.0], "direction": [0.0, 0.0, -1.0], "capture_us": 1_000_000},
        [0.0, 0.0, 0.25],
        [0.0, 0.0, 1.0],
        verified_on_surface=True,
    )
    assert hit["position"] == pytest.approx([0.0, 0.0, 0.25], abs=1e-9)
    assert hit["geometry_source"] == "measured_surface"

    # Contact-point pivot keeps a held fingertip/cloth contact point fixed under arbitrary palm rotations
    palm0 = {"position": [0.45, 0.18, 0.78], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    contact0 = np.array([0.432, 0.18, 0.826])
    local_offset = geom.contact_offset_in_palm(palm0, contact0)
    assert local_offset == pytest.approx(
        geom.quat_to_rotation_matrix(palm0["quaternion_xyzw"]).T @ (contact0 - np.array(palm0["position"])),
        abs=1e-9,
    )
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        q_step = geom.slerp_quaternion(palm0["quaternion_xyzw"], q_z90, frac)
        pivoted = geom.pivot_pose_about_point(palm0, contact0, q_step)
        reconstructed = np.array(pivoted["position"]) + geom.quat_to_rotation_matrix(pivoted["quaternion_xyzw"]) @ local_offset
        assert reconstructed == pytest.approx(contact0, abs=1e-9)

    # Cloth-corner landing target -> palm position accounts for arbitrary laydown rotation
    cloth_target = np.array([0.62, 0.21, 0.76])
    q_laydown = geom.slerp_quaternion(palm0["quaternion_xyzw"], q_z90, 0.3)
    palm_tgt = geom.palm_position_from_contact_target(cloth_target, q_laydown, local_offset)
    assert palm_tgt + geom.quat_to_rotation_matrix(q_laydown) @ local_offset == pytest.approx(cloth_target, abs=1e-9)

    # Signed hem-to-hem corner alignment (overfold > 0, underfold < 0, plus uncertainty margin)
    hem_dir = [0.0, -1.0]
    fold_dir = [1.0, 0.0]
    overfolded = geom.measure_hem_corner_alignment(
        [0.705, 0.20, 0.74], [0.60, 0.20, 0.74], hem_dir,
        fold_travel_direction_xy=fold_dir, max_error_m=0.015,
    )
    assert overfolded["ok"] is False
    assert overfolded["perpendicular_error_m"] == pytest.approx(0.105, abs=1e-9)
    assert overfolded["overfold_m"] == pytest.approx(0.105, abs=1e-9)
    assert overfolded["along_hem_error_m"] == pytest.approx(0.0, abs=1e-9)

    underfolded = geom.measure_hem_corner_alignment(
        [0.580, 0.20, 0.74], [0.60, 0.20, 0.74], hem_dir,
        fold_travel_direction_xy=fold_dir, max_error_m=0.015,
    )
    assert underfolded["ok"] is False
    assert underfolded["perpendicular_error_m"] == pytest.approx(-0.020, abs=1e-9)
    assert underfolded["overfold_m"] == pytest.approx(0.0, abs=1e-9)

    uncertain_fail = geom.measure_hem_corner_alignment(
        [0.608, 0.20, 0.74], [0.60, 0.20, 0.74], hem_dir,
        fold_travel_direction_xy=fold_dir, max_error_m=0.015, uncertainty_m=0.010,
    )
    assert uncertain_fail["ok"] is False
    assert uncertain_fail["perpendicular_error_m"] == pytest.approx(0.008, abs=1e-9)
    assert uncertain_fail["uncertainty_m"] == pytest.approx(0.010, abs=1e-9)

    bimanual_bad = geom.check_bimanual_hem_alignment(
        [0.705, 0.20, 0.74], [0.612, -0.20, 0.74],
        [0.60, 0.20, 0.74], [0.60, -0.20, 0.74],
        fold_travel_direction_xy=fold_dir, max_error_m=0.015,
    )
    assert bimanual_bad["ok"] is False
    assert bimanual_bad["max_abs_perpendicular_error_m"] == pytest.approx(0.105, abs=1e-9)
    assert bimanual_bad["left"]["overfold_m"] == pytest.approx(0.105, abs=1e-9)
    assert bimanual_bad["right"]["overfold_m"] == pytest.approx(0.012, abs=1e-9)

    bimanual_ok = geom.check_bimanual_hem_alignment(
        [0.606, 0.203, 0.74], [0.596, -0.197, 0.74],
        [0.60, 0.20, 0.74], [0.60, -0.20, 0.74],
        fold_travel_direction_xy=fold_dir, max_error_m=0.015,
    )
    assert bimanual_ok["ok"] is True
    assert bimanual_ok["max_abs_perpendicular_error_m"] <= 0.015
    assert bimanual_ok["max_abs_along_hem_error_m"] <= 0.015


def test_rgb_ray_plane_triangulate_and_near_plane_box_mask(tmp_path, capsys):
    from sdk.perception import (
        intersect_pixels_with_plane,
        pixel_ray_in_base,
        project_box_mask,
    )

    # Camera at (0.5, 0.0, 1.2) looking straight down (-Z):
    # optical +Z -> base -Z, optical +X -> base +X, optical +Y -> base -Y
    t_bc = np.array(
        [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.2],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    k = _synthetic_intrinsics(160, 120, f=200.0)
    ray = pixel_ray_in_base([80.0, 60.0], k, t_bc, capture_us=1_000_000)
    assert ray["origin"] == pytest.approx([0.5, 0.0, 1.2], abs=1e-9)
    assert ray["direction"] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)

    hits = intersect_pixels_with_plane(
        {"center": [80.0, 60.0], "offset_x": [120.0, 60.0]},
        k,
        t_bc,
        [0.0, 0.0, 0.7],
        [0.0, 0.0, 1.0],
    )
    assert all(h["ok"] for h in hits)
    assert hits[0]["position"] == pytest.approx([0.5, 0.0, 0.7], abs=1e-6)
    # 40 px / 200 f * 0.5 m depth = +0.10 m in X
    assert hits[1]["position"] == pytest.approx([0.6, 0.0, 0.7], abs=1e-6)

    # Box extending behind the camera plane must be clipped cleanly (never fill whole image)
    t_cb = np.linalg.inv(t_bc)
    mask = project_box_mask(
        (120, 160),
        [-0.03, -0.03, -0.50],
        [0.03, 0.03, 0.10],
        np.array([[1, 0, 0, 0.5], [0, 1, 0, 0.0], [0, 0, 1, 0.9], [0, 0, 0, 1]], dtype=float),
        k,
        t_cb,
        near_z_m=0.08,
    )
    assert mask.shape == (120, 160)
    assert mask[60, 80]
    assert not mask[0, 0] and not mask[119, 159]

    # Offline CLI ray-plane (--plane-z and --plane-point/--plane-normal) + triangulate (no socket!)
    frames_dir = tmp_path / "runtime" / "frames"
    for fid, cam_x, u_px in (("obs1", 0.3, 120.0), ("obs2", 0.7, 40.0)):
        d = frames_dir / fid
        d.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(d / "left_arm.jpg"), _textured_image(120, 160))
        cam_pose = t_bc.copy()
        cam_pose[0, 3] = cam_x
        meta = {
            "observation_id": fid,
            "frame_id": fid,
            "cameras": {
                "left_arm": {
                    "width": 160,
                    "height": 120,
                    "capture_us": 2_000_000,
                    "path": f"runtime/frames/{fid}/left_arm.jpg",
                    "k": k.reshape(-1).tolist(),
                    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                    "camera_to_base": cam_pose.tolist(),
                    "geometry_validated": True,
                }
            },
        }
        (d / "meta.json").write_text(json.dumps(meta))

    fail_ctx = lambda: pytest.fail("cached RGB observation should not open a live socket")
    rc = main(
        ["ray-plane", "--workspace", str(tmp_path), "--obs", "obs1", "--camera", "left_arm",
         "--pixels", "p0:80,60", "p1:120,60", "--plane-z", "0.7"],
        context_factory=fail_ctx,
    )
    assert rc == 0
    out_rp = json.loads(capsys.readouterr().out)
    assert out_rp["ok"] is True
    assert out_rp["points"][0]["position"] == pytest.approx([0.3, 0.0, 0.7], abs=1e-6)
    assert out_rp["points"][1]["position"] == pytest.approx([0.4, 0.0, 0.7], abs=1e-6)

    # Two-view RGB triangulation: obs1 at x=0.3 (+40px => slope +0.2) and obs2 at x=0.7 (-40px => slope -0.2)
    # Rays intersect at x = 0.5, y = 0.0, z = 1.2 - 0.2 / 0.2 = 0.2!
    rc2 = main(
        ["triangulate", "--workspace", str(tmp_path),
         "--obs1", "obs1", "--camera1", "left_arm", "--pixel1", "120,60",
         "--obs2", "obs2", "--camera2", "left_arm", "--pixel2", "40,60"],
        context_factory=fail_ctx,
    )
    assert rc2 == 0
    out_tri = json.loads(capsys.readouterr().out)
    assert out_tri["ok"] is True
    assert out_tri["position"] == pytest.approx([0.5, 0.0, 0.2], abs=1e-6)
    assert out_tri["residual_m"] < 1e-6


def test_contact_adjacent_motion_separates_retained_empty_and_drifting_observer(tmp_path):
    from sdk.perception import measure_contact_adjacent_motion

    h, w = 240, 320
    k = _synthetic_intrinsics(w, h, f=280.0)
    # Observer at (0.35, -0.35, 0.90) looking toward (0.45, 0.15, 0.74)
    cam_pos = np.array([0.35, -0.35, 0.90])
    target = np.array([0.45, 0.15, 0.74])
    z_axis = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x_axis = np.cross(z_axis, np.array([0.0, 0.0, 1.0]))
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, 0], t_bc[:3, 1], t_bc[:3, 2], t_bc[:3, 3] = x_axis, y_axis, z_axis, cam_pos
    t_cb = np.linalg.inv(t_bc)

    # Working palm pointing +X (toward cloth along +X) at (0.40, 0.15, 0.73) -> lifted +0.05 m in Z
    tp0 = np.eye(4, dtype=float)
    tp0[:3, :3] = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=float)  # palm +Z -> base +X
    tp0[:3, 3] = [0.40, 0.15, 0.73]
    tp1 = tp0.copy()
    tp1[:3, 3] = [0.40, 0.15, 0.78]

    # Build synthetic scene: textured dark room + bright white cloth patch adjacent to fingertip (+X)
    bg = (_textured_image(h, w, seed=19).astype(np.float32) * 0.25 + 15.0).astype(np.uint8)
    cloth_pts_base = np.array(
        [[0.46, 0.05, 0.73], [0.64, 0.05, 0.73], [0.64, 0.24, 0.73], [0.46, 0.24, 0.73]],
        dtype=float,
    )
    cloth_pts_lifted = np.array(
        [[0.46, 0.05, 0.78], [0.64, 0.05, 0.74], [0.64, 0.24, 0.74], [0.46, 0.24, 0.78]],
        dtype=float,
    )
    uv_c0 = project_points(cloth_pts_base, k, t_cam_from_world=t_cb)["uv_px"].astype(np.int32)
    uv_c1 = project_points(cloth_pts_lifted, k, t_cam_from_world=t_cb)["uv_px"].astype(np.int32)

    # Draw gripper blob inside palm pose for before/after
    uv_g0 = project_points(tp0[:3, 3][None, :], k, t_cam_from_world=t_cb)["uv_px"][0].astype(int)
    uv_g1 = project_points(tp1[:3, 3][None, :], k, t_cam_from_world=t_cb)["uv_px"][0].astype(int)

    before_bgr = bg.copy()
    cv2.fillConvexPoly(before_bgr, uv_c0, (230, 230, 230))
    cv2.circle(before_bgr, tuple(uv_g0), 14, (40, 180, 230), -1)

    after_empty = bg.copy()
    cv2.fillConvexPoly(after_empty, uv_c0, (230, 230, 230))
    cv2.circle(after_empty, tuple(uv_g1), 14, (40, 180, 230), -1)

    after_retained = bg.copy()
    cv2.fillConvexPoly(after_retained, uv_c1, (230, 230, 230))
    cv2.circle(after_retained, tuple(uv_g1), 14, (40, 180, 230), -1)

    hsv_bounds = {"v_min": 100.0, "v_max": 255.0, "s_min": 0.0, "s_max": 80.0}
    ov_path = tmp_path / "proof.jpg"
    res_ok = measure_contact_adjacent_motion(
        before_bgr, after_retained,
        k=k, camera_to_base=t_bc, camera_to_base_after=t_bc,
        working_palm_before=tp0, working_palm_after=tp1,
        foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80, overlay_path=ov_path,
    )
    assert res_ok["valid"] is True and res_ok["retained"] is True and res_ok["verdict"] == "retained"
    assert ov_path.is_file()
    assert res_ok["tips_in_view"] and res_ok["new_foreground_fraction"] > 0.025
    assert res_ok["retention_basis"] == "new_foreground" and res_ok["receding_edge"] is None
    np.testing.assert_allclose(res_ok["tip_in_palm_m"], [-0.01819465, 0, 0.04564])

    def check_lift(after, *, palm=tp1, observer=t_bc, **kwargs):
        return measure_contact_adjacent_motion(
            before_bgr, after, k=k, camera_to_base=t_bc, camera_to_base_after=observer,
            working_palm_before=tp0, working_palm_after=palm,
            foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80, **kwargs,
        )

    shadow = after_empty.copy()
    shadow[np.all(shadow == 230, axis=2)] = 150
    darkened = check_lift(shadow)
    assert darkened["adjacent_diff_p95"] > darkened["change_threshold"]
    assert darkened["new_foreground_fraction"] == 0
    assert darkened["verdict"] == "uncertain" and not darkened["retained"]
    assert check_lift(after_retained, palm=tp0)["verdict"] == "uncertain"

    outside = tp1.copy()
    outside[:3, 3] -= x_axis * 0.4
    offscreen = check_lift(after_retained, palm=outside, max_ray_distance_m=1.0,
                           near_ray_distance_m=1.0, max_plane_distance_m=1.0, exclusion_boxes_in_palm=())
    assert not offscreen["tips_in_view"] and offscreen["verdict"] == "uncertain"

    rotated = t_bc.copy()
    angle = 0.02
    c, s = np.cos(angle), np.sin(angle)
    rotated[:3, :3] = t_bc[:3, :3] @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    turned = check_lift(after_retained, observer=rotated)
    assert turned["observer_shift_m"] == 0 and turned["observer_contact_shift_m"] > 0.004
    assert turned["verdict"] == "observer_moved" and not turned["retained"]

    res_empty = measure_contact_adjacent_motion(
        before_bgr, after_empty,
        k=k, camera_to_base=t_bc, camera_to_base_after=t_bc,
        working_palm_before=tp0, working_palm_after=tp1,
        foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80,
    )
    assert res_empty["valid"] is True and res_empty["retained"] is False and res_empty["verdict"] == "empty"

    # Exposure invariance: global brightness bias (+/-24) and auto-exposure gain (1.15x) must never
    # turn an empty grasp into a false retention, nor erase a genuinely retained grasp.
    for gain, bias in ((1.0, 24.0), (1.0, -24.0), (1.15, 0.0), (0.85, 0.0)):
        pert_empty = np.clip(after_empty.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        r_pe = measure_contact_adjacent_motion(
            before_bgr, pert_empty,
            k=k, camera_to_base=t_bc, camera_to_base_after=t_bc,
            working_palm_before=tp0, working_palm_after=tp1,
            foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80,
        )
        assert r_pe["valid"] is True and r_pe["retained"] is False and r_pe["verdict"] == "empty"

        pert_ok = np.clip(after_retained.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        r_po = measure_contact_adjacent_motion(
            before_bgr, pert_ok,
            k=k, camera_to_base=t_bc, camera_to_base_after=t_bc,
            working_palm_before=tp0, working_palm_after=tp1,
            foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80,
        )
        assert r_po["valid"] is True and r_po["retained"] is True and r_po["verdict"] == "retained"

    # Drifting observer (> 4 mm) must never pass as retained
    t_bc_moved = t_bc.copy()
    t_bc_moved[2, 3] += 0.008
    res_moved = measure_contact_adjacent_motion(
        before_bgr, after_retained,
        k=k, camera_to_base=t_bc, camera_to_base_after=t_bc_moved,
        working_palm_before=tp0, working_palm_after=tp1,
        foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80,
    )
    assert res_moved["retained"] is False and res_moved["verdict"] == "observer_moved"

    # Low-contrast uniform dark background with gain-only empty grasp must NEVER falsely return retained
    rng = np.random.default_rng(11)
    for noise in (0, 3, 6):
        flat_bg = (
            np.clip(60 + rng.integers(-noise, noise + 1, size=(h, w, 3)), 0, 255).astype(np.uint8)
            if noise
            else np.full((h, w, 3), 60, dtype=np.uint8)
        )
        b0_low = flat_bg.copy()
        cv2.fillConvexPoly(b0_low, uv_c0, (230, 230, 230))
        cv2.circle(b0_low, tuple(uv_g0), 14, (40, 180, 230), -1)
        b1_low = flat_bg.copy()
        cv2.fillConvexPoly(b1_low, uv_c0, (230, 230, 230))
        cv2.circle(b1_low, tuple(uv_g1), 14, (40, 180, 230), -1)
        b1_low_gain = np.clip(b1_low.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        res_ambig = measure_contact_adjacent_motion(
            b0_low, b1_low_gain,
            k=k, camera_to_base=t_bc, camera_to_base_after=t_bc,
            working_palm_before=tp0, working_palm_after=tp1,
            foreground_hsv_bounds=hsv_bounds, stride=1, min_pixels=80,
        )
        assert res_ambig["retained"] is False
        assert res_ambig["exposure_ambiguity_fg"] > 10.0


def test_receding_hem_requires_coherent_cloth_texture_and_a_visible_lift(monkeypatch):
    from sdk.perception import measure_contact_adjacent_motion

    # A receding lower edge exposes the table. The top stays in place as
    # texture moves up the cloth, so there is no newly visible foreground.
    h, w = 320, 480
    k = _synthetic_intrinsics(w, h, f=400.0)
    cam = np.eye(4)
    cam[:3, :3] = [[1, 0, 0], [0, -0.6, 0.8], [0, -0.8, -0.6]]
    cam[:3, 3] = [0, -0.4, 0.3]
    lifted = np.eye(4)
    lifted[2, 3] = 0.025
    rng = np.random.default_rng(254)
    bg = rng.integers(5, 95, (h, w), dtype=np.uint8)
    cloth = cv2.GaussianBlur(rng.integers(105, 255, (h, w), dtype=np.uint8), (3, 3), 0.8)

    def scene(fabric, bottom):
        frame = bg.copy()
        frame[110:bottom, 255:335] = fabric[110:bottom, 255:335]
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    def check(after, **kwargs):
        return measure_contact_adjacent_motion(
            scene(cloth, 205), after, k=k, camera_to_base=cam, working_palm_before=np.eye(4),
            working_palm_after=lifted, tip_in_palm_m=(0, 0, 0), exclusion_boxes_in_palm=(),
            foreground_hsv_bounds={"v_min": 100}, stride=1, **kwargs,
        )

    raised = scene(np.roll(cloth, -6, axis=0), 199)
    proof = check(raised)
    assert proof["verdict"] == "retained" and proof["retention_basis"] == "receding_edge"
    assert proof["new_foreground_fraction"] == 0
    evidence = proof["receding_edge"]
    assert evidence["fraction"] == pytest.approx(6 / 95)
    assert evidence["tracked_correlation"] > evidence["fixed_correlation"] + 0.2
    assert check(raised, min_new_foreground_fraction=0.1)["verdict"] == "uncertain"
    # Contrast must clear the full threshold on the original component, even
    # when the brightest change has left the after mask.
    receded = check(raised, change_threshold=45)
    assert receded["min_plausible_diff_p95"] < 45 < receded["min_plausible_before_diff_p95"]
    assert receded["retained"]
    assert check(raised, change_threshold=255)["verdict"] == "uncertain"
    moved = cam.copy()
    moved[0, 3] += 0.008
    assert check(raised, camera_to_base_after=moved)["verdict"] == "observer_moved"

    # Identical disappearing border, with stationary or oppositely moving texture.
    shadow = scene(cloth - 35, 199)
    for frame in (shadow, scene(np.roll(cloth, 6, axis=0), 199)):
        rejected = check(frame)
        assert rejected["adjacent_diff_p95"] >= rejected["change_threshold"]
        assert rejected["verdict"] == "uncertain" and not rejected["retained"]

    # Even a convincing but erroneous optical flow field on a moving shadow
    # cannot substitute for texture motion or turn an interior hole into a hem.
    flow = np.zeros((h, w, 2), np.float32)
    flow[..., 1] = -6
    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", lambda *args: flow)
    assert check(raised)["retained"]
    assert check(shadow)["verdict"] == "uncertain"
    hole = scene(np.roll(cloth, -6, axis=0), 205)
    hole[150:160, 265:325] = 30
    assert check(hole)["verdict"] == "uncertain"
    monkeypatch.setattr(cv2, "findHomography", lambda *args: (None, None))
    unaligned = check(raised)
    assert not unaligned["ransac_aligned"] and unaligned["verdict"] == "uncertain"


def test_material_hinge_tensioned_descent_and_outward_withdraw():
    from sdk import geometry as geom

    # 1) Exact constant-radius material hinge about the midpoint crease
    l0 = np.array([0.30, 0.20, 0.74])
    r0 = np.array([0.30, -0.20, 0.74])
    l1 = np.array([0.70, 0.20, 0.74])
    r1 = np.array([0.70, -0.20, 0.74])
    hinge = geom.material_hinge_arc_points(
        l0, r0, l1, r1, num_points=20, apex_inward_relief_m=0.0, lateral_tension_m=0.0, final_draw_m=0.0,
    )
    assert hinge["hinge_radii_m"] == pytest.approx((0.20, 0.20), abs=1e-9)
    # Every point on the constant-radius hinge stays at distance R=0.20 m from the crease (x=0.50, z=0.74)
    l_pts = hinge["left_points"]
    radii = np.hypot(l_pts[:, 0] - 0.50, l_pts[:, 2] - 0.74)
    np.testing.assert_allclose(radii, 0.20, atol=1e-9)
    np.testing.assert_allclose(l_pts[-1], l1, atol=1e-9)
    np.testing.assert_allclose(hinge["right_points"][-1], r1, atol=1e-9)

    # 2) Independent asymmetric targets remove skew, apex inward relief peaks mid-arc and vanishes at touchdown
    l0_skew = np.array([0.34, 0.19, 0.74])
    r0_skew = np.array([0.30, -0.21, 0.74])
    h_skew = geom.material_hinge_arc_points(
        l0_skew, r0_skew, l1, r1, num_points=12, apex_inward_relief_m=0.005, final_draw_m=0.009,
    )
    # End X is drawn back by 9 mm along each hand's travel direction; Y stays squared to receiving corners
    assert h_skew["left_points"][-1][0] < l1[0] - 0.0085
    assert h_skew["right_points"][-1][0] < r1[0] - 0.0085
    mid_sep = float(np.linalg.norm(h_skew["left_points"][5][:2] - h_skew["right_points"][5][:2]))
    start_sep = float(np.linalg.norm(l0_skew[:2] - r0_skew[:2]))
    assert mid_sep < start_sep  # inward relief active near apex

    # 3) Stage S0 carry stops above crease midpoint with monotonic outward lateral tension
    s0 = geom.material_hinge_arc_points(
        l0, r0, l1, r1, num_points=10, u_end=0.5, apex_inward_relief_m=0.0, lateral_tension_m=0.0045,
    )
    assert s0["left_points"][-1][0] == pytest.approx(0.50, abs=1e-6)
    assert s0["left_points"][-1][2] == pytest.approx(0.94, abs=1e-6)
    assert s0["left_points"][-1][1] == pytest.approx(0.2045, abs=1e-6)
    assert s0["right_points"][-1][1] == pytest.approx(-0.2045, abs=1e-6)

    # 4) Stage S1 tensioned chord descent bows forward and upward mid-path and lands cleanly at target
    s1 = geom.tensioned_chord_descent_points(
        s0["left_points"][-1], s0["right_points"][-1], l1, r1,
        num_points=10, forward_bow_m=0.020, vertical_bow_m=0.014, descent_power=0.96, final_draw_m=0.001,
    )
    mid_pt = s1["left_points"][4]
    chord_mid = 0.5 * (s0["left_points"][-1] + l1)
    assert mid_pt[2] > chord_mid[2] + 0.005
    np.testing.assert_allclose(s1["left_points"][-1], l1 - np.array([0.001, 0.0, 0.0]), atol=1e-4)

    # Short S1 descent (30 mm remaining travel) caps forward bow so X stays monotonic (zero reversal)
    s1_short = geom.tensioned_chord_descent_points(
        [0.50, 0.20, 0.90], [0.50, -0.20, 0.90], [0.53, 0.20, 0.76], [0.53, -0.20, 0.76],
        num_points=20, forward_bow_m=0.020,
    )
    assert np.all(np.diff(s1_short["left_points"][:, 0]) >= -1e-9)
    assert s1_short["effective_forward_bow_m"][0] < 0.010

    # Explicit cloth_plane_height_m above start/target height is rejected
    with pytest.raises(ValueError, match="cloth_plane_height_m"):
        geom.material_hinge_arc_points(l0, r0, l1, r1, cloth_plane_height_m=0.80)

    # 5) Outward-lateral withdrawal peels hands outward along hem + forward past crease, then lifts straight up
    w = geom.outward_withdraw_targets(l1, r1, [1.0, 0.0], outward_m=0.022, forward_m=0.014, lift_dz_m=0.060)
    assert w["slide_left"] == pytest.approx([0.714, 0.222, 0.74], abs=1e-9)
    assert w["slide_right"] == pytest.approx([0.714, -0.222, 0.74], abs=1e-9)
    assert w["lift_left"] == pytest.approx([0.714, 0.222, 0.80], abs=1e-9)
    assert w["lift_right"] == pytest.approx([0.714, -0.222, 0.80], abs=1e-9)


def test_fit_robust_rectangle_2d_resists_curled_corner_and_tail():
    from sdk.perception import fit_robust_rectangle_2d

    # Clean rotated 240 x 140 rectangle is recovered to sub-pixel accuracy
    clean_mask = np.zeros((420, 420), dtype=np.uint8)
    angle_deg = 25.0
    rot = cv2.getRotationMatrix2D((210.0, 210.0), angle_deg, 1.0)
    base_rect = np.array([[90, 140], [330, 140], [330, 280], [90, 280]], dtype=np.float32)
    rot_rect = cv2.transform(base_rect[None, :, :], rot)[0]
    cv2.fillConvexPoly(clean_mask, np.round(rot_rect).astype(np.int32), 255)
    clean_c = max(cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    clean_fit = fit_robust_rectangle_2d(clean_c, tolerance=3.0, trim=3.0, refine=True)
    assert clean_fit["refined"] is True and clean_fit["agreement"] > 0.98
    assert clean_fit["width"] == pytest.approx(240.0, abs=1.5)
    assert clean_fit["height"] == pytest.approx(140.0, abs=1.5)

    # Corrupt one corner with a 40 px protruding tail that inflates/tilts minAreaRect
    mask = clean_mask.copy()
    tail = np.array([[305, 140], [370, 115], [355, 175], [315, 165]], dtype=np.float32)
    rot_tail = cv2.transform(tail[None, :, :], rot)[0]
    cv2.fillConvexPoly(mask, np.round(rot_tail).astype(np.int32), 255)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    fit = fit_robust_rectangle_2d(contour, tolerance=3.0, trim=3.0, refine=True)

    assert fit["refined"] is True
    assert fit["agreement"] > 0.85
    # Robust fitter holds the true 240x140 straight hems within ~5 px despite the 40 px tail
    assert fit["width"] == pytest.approx(240.0, abs=6.0)
    assert fit["height"] == pytest.approx(140.0, abs=4.0)
    # Whereas minAreaRect inflates width & area dramatically to enclose the tail
    mb = cv2.minAreaRect(contour)
    assert max(mb[1]) > 270.0
    assert fit["area"] < float(mb[1][0] * mb[1][1]) - 5000.0
    assert -0.5 * np.pi < fit["long_axis_angle_rad"] <= 0.5 * np.pi


def test_huber_line_wrist_hem_detection_and_pbvs_reanchor():
    from sdk.perception import (
        compute_hem_reanchor,
        detect_bimanual_receiving_hem,
        huber_line_fit_2d,
    )

    # 1) RANSAC-initialized Huber-IRLS resists high-leverage outliers at extreme lat coordinates
    lats = np.linspace(-0.20, 0.20, 20)
    fwds = 0.78 - 0.15 * lats
    pts_clean = np.column_stack((fwds, lats))
    pts_noisy = np.vstack((pts_clean, [[0.55, -0.24], [0.54, -0.25], [0.56, -0.23]]))
    fit = huber_line_fit_2d(pts_noisy, delta=0.003, ransac_init=True)
    assert fit["f0"] == pytest.approx(0.78, abs=0.003)
    assert fit["slope"] == pytest.approx(-0.15, abs=0.01)

    # 2) Calibrated dual-wrist RGB hem detection over a dark table with a bright white background wall
    h, w = 240, 320
    k = _synthetic_intrinsics(w, h, f=220.0)
    table_z = 0.72
    layer_z = table_z + 0.004

    def _look_cam(pos, target):
        pos = np.asarray(pos, dtype=float)
        z_ax = (np.asarray(target, dtype=float) - pos)
        z_ax /= np.linalg.norm(z_ax)
        x_ax = np.cross(z_ax, [0.0, 0.0, 1.0])
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        t = np.eye(4, dtype=float)
        t[:3, 0], t[:3, 1], t[:3, 2], t[:3, 3] = x_ax, y_ax, z_ax, pos
        return t

    t_bc_l = _look_cam([0.36, 0.22, 0.98], [0.76, 0.14, layer_z])
    t_bc_r = _look_cam([0.36, -0.22, 0.98], [0.76, -0.14, layer_z])

    # Towel rotated slightly (-0.08 slope -> ~-4.6 deg) with width 0.44 m centered at y=+0.01 m
    # Far hem: x = 0.80 - 0.08 * y  => left corner (0.7816, +0.23), right corner (0.8168, -0.21)
    true_f0, true_slope = 0.80, -0.08
    y_l, y_r = 0.23, -0.21
    towel_poly = np.array([
        [0.52, y_l, layer_z],
        [true_f0 + true_slope * y_l, y_l, layer_z],
        [true_f0 + true_slope * y_r, y_r, layer_z],
        [0.52, y_r, layer_z],
    ])
    table_poly = np.array([
        [0.45, 0.45, table_z], [0.90, 0.45, table_z], [0.90, -0.45, table_z], [0.45, -0.45, table_z],
    ])

    def _render(t_bc, poly):
        # Bright white wall background (235) with matte dark black tabletop (35) and bright cloth (235)
        img = np.full((h, w, 3), 235, dtype=np.uint8)
        t_cb = np.linalg.inv(t_bc)
        uv_tab = project_points(table_poly, k, t_cam_from_world=t_cb)["uv_px"]
        assert np.all(np.isfinite(uv_tab))
        cv2.fillConvexPoly(img, np.round(uv_tab).astype(np.int32), (35, 35, 35))
        uv_cl = project_points(poly, k, t_cam_from_world=t_cb)["uv_px"]
        assert np.all(np.isfinite(uv_cl))
        cv2.fillConvexPoly(img, np.round(uv_cl).astype(np.int32), (235, 235, 235))
        return {"bgr": img, "k": k, "camera_to_base": t_bc}

    lv = _render(t_bc_l, towel_poly)
    rv = _render(t_bc_r, towel_poly)
    det = detect_bimanual_receiving_hem(
        left_view=lv, right_view=rv,
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        receiving_layer_height_m=0.004, layer_height_uncertainty_m=0.006,
        table_xy_bounds=(0.45, 0.90, -0.45, 0.45),
        stride=1, observation_id="apex-1",
    )
    assert det["valid"] is True and det["mode"] == "dual_wrist"
    assert det["f0_hem_m"] == pytest.approx(true_f0, abs=0.008)
    assert det["slope_hem"] == pytest.approx(true_slope, abs=0.02)
    assert det["wrist_disagreement_m"] < 0.008
    assert det["width_m"] == pytest.approx(0.44, abs=0.015)
    assert det["plane_height_uncertainty_m"] > 0.005

    # 3) Coherent wrong edge in ONE wrist (+50 mm shifted) must flag disagreement and block re-anchor
    wrong_poly = towel_poly.copy()
    wrong_poly[1:3, 0] += 0.050
    det_wrong = detect_bimanual_receiving_hem(
        left_view=_render(t_bc_l, wrong_poly), right_view=rv,
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        receiving_layer_height_m=0.004, table_xy_bounds=(0.45, 0.90, -0.45, 0.45),
        stride=1, observation_id="apex-wrong",
    )
    assert det_wrong["wrist_disagreement_m"] is not None and det_wrong["wrist_disagreement_m"] > 0.020
    nom_l = [0.785, 0.22, 0.728]
    nom_r = [0.785, -0.22, 0.728]
    re_wrong = compute_hem_reanchor(
        nom_l, nom_r, [det_wrong, det_wrong], table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
    )
    assert re_wrong["applied"] is False

    # 4) Stale ID rejection, 1-frame large-correction confirmation gate, 2-frame confirmed Z-preserving re-anchor,
    #    and single-wrist forward-only fallback (no yaw/lateral change)
    re_stale = compute_hem_reanchor(
        nom_l, nom_r, det, table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        stale_observation_ids=["apex-1"],
    )
    assert re_stale["applied"] is False and re_stale["reason"] == "stale_observation_id"

    re_unconf = compute_hem_reanchor(
        [0.775, 0.22, 0.728], [0.775, -0.22, 0.728], det,
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        confirm_threshold_m=0.015, require_confirm_above_threshold=True,
    )
    assert re_unconf["applied"] is False and re_unconf["reason"] == "large_correction_requires_confirmation_frame"

    re_dup = compute_hem_reanchor(
        [0.775, 0.22, 0.728], [0.775, -0.22, 0.728], [det, det],
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        confirm_threshold_m=0.015, require_confirm_above_threshold=True,
    )
    assert re_dup["applied"] is False and re_dup["reason"] == "large_correction_requires_confirmation_frame"

    det2 = dict(det, observation_id="apex-2")
    re_ok = compute_hem_reanchor(
        [0.775, 0.22, 0.728], [0.775, -0.22, 0.728], [det, det2],
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        max_innovation_fwd_m=0.055, max_correction_m=0.045,
    )
    assert re_ok["applied"] is True
    assert re_ok["left_target_base"][2] == pytest.approx(0.728, abs=1e-6)
    assert re_ok["right_target_base"][2] == pytest.approx(0.728, abs=1e-6)
    assert re_ok["right_target_base"][0] > re_ok["left_target_base"][0] + 0.025  # captures negative yaw skew!

    det_single = detect_bimanual_receiving_hem(
        left_view=None, right_view=rv,
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
        receiving_layer_height_m=0.004, table_xy_bounds=(0.45, 0.90, -0.45, 0.45),
        stride=1, observation_id="apex-single-1",
    )
    assert det_single["valid"] is True and det_single["mode"] == "single_right"
    det_single2 = dict(det_single, observation_id="apex-single-2")
    re_single = compute_hem_reanchor(
        [0.80, 0.22, 0.728], [0.80, -0.22, 0.728], [det_single, det_single2],
        table_origin=[0.0, 0.0, table_z], fold_direction=[1.0, 0.0],
    )
    assert re_single["applied"] is True
    assert re_single["applied_dlat_m"] == 0.0
    assert re_single["applied_dfwd_left_m"] == pytest.approx(re_single["applied_dfwd_right_m"], abs=1e-6)


def test_equidistant_fisheye_across_change_overlay_contour_and_artifacts(tmp_path):
    from rax.robots.evo_v3.artifacts import _undistort_pixels
    from sdk.perception import (
        detect_bimanual_receiving_hem,
        measure_contact_adjacent_motion,
        project_points,
        render_geometry_overlay,
        render_table_geometry_overlay,
    )

    h, w = 270, 480
    k = _synthetic_intrinsics(w, h, f=140.0)
    d_eq = [0.0833, 0.0175, -0.0399, 0.0125]
    # Elevated head-like camera looking down onto the tabletop at z=0.72 m
    pos = np.array([0.29, 0.0, 1.54], dtype=float)
    z_ax = np.array([0.92, 0.0, -0.39], dtype=float)
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(z_ax, [0.0, 0.0, 1.0])
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    t_bc = np.eye(4, dtype=float)
    t_bc[:3, 0], t_bc[:3, 1], t_bc[:3, 2], t_bc[:3, 3] = x_ax, y_ax, z_ax, pos
    t_cb = np.linalg.inv(t_bc)

    # 1) rax.robots.evo_v3.artifacts._undistort_pixels matches cv2.fisheye.undistortPoints
    cam_meta = {
        "width": w,
        "height": h,
        "intrinsics": {"k": k.reshape(-1).tolist(), "d": d_eq, "distortion_model": "equidistant"},
    }
    _, rays, _, _ = _undistort_pixels(cam_meta, [[110.0, 210.0], [360.0, 195.0]])
    expected_rays = cv2.fisheye.undistortPoints(
        np.array([[[110.0, 210.0]], [[360.0, 195.0]]], dtype=np.float64),
        k,
        np.asarray(d_eq, dtype=np.float64),
    ).reshape(-1, 2)
    assert np.allclose(rays, expected_rays, atol=1e-6)

    # 2) Render synthetic fisheye before/after proof-lift frames from base camera
    table_z = 0.72
    tp0 = np.eye(4, dtype=float)
    tp0[:3, 3] = [0.56, 0.16, table_z + 0.01]
    tp1 = tp0.copy()
    tp1[:3, 3] = [0.56, 0.16, table_z + 0.06]

    def _render_scene(cloth_poly_3d):
        img = np.full((h, w, 3), 38, dtype=np.uint8)
        # Textured static table markers so RANSAC homography locks cleanly
        rng = np.random.default_rng(7)
        for _ in range(35):
            cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(15, h - 15))
            cv2.circle(img, (cx, cy), 4, (90, 90, 90), -1)
        uv = project_points(
            cloth_poly_3d, k, distortion=d_eq, distortion_model="equidistant", t_cam_from_world=t_cb
        )["uv_px"]
        cv2.fillConvexPoly(img, np.round(uv).astype(np.int32), (232, 232, 232))
        return img

    cloth_flat = np.array([
        [0.54, 0.22, table_z + 0.004],
        [0.86, 0.22, table_z + 0.004],
        [0.86, -0.20, table_z + 0.004],
        [0.54, -0.20, table_z + 0.004],
    ])
    cloth_lifted = cloth_flat.copy()
    cloth_lifted[0] = [0.54, 0.22, table_z + 0.075]
    cloth_lifted[1] = [0.80, 0.22, table_z + 0.045]

    img_before = _render_scene(cloth_flat)
    img_after_held = _render_scene(cloth_lifted)
    img_after_empty = img_before.copy()

    held = measure_contact_adjacent_motion(
        img_before,
        img_after_held,
        k=k,
        distortion=d_eq,
        distortion_model="equidistant",
        camera_to_base=t_bc,
        camera_to_base_after=t_bc,
        working_palm_before=tp0,
        working_palm_after=tp1,
        foreground_hsv_bounds={"v_min": 100.0, "v_max": 255.0, "s_min": 0.0, "s_max": 80.0},
        stride=1,
        min_pixels=40,
    )
    empty = measure_contact_adjacent_motion(
        img_before,
        img_after_empty,
        k=k,
        distortion=d_eq,
        distortion_model="equidistant",
        camera_to_base=t_bc,
        camera_to_base_after=t_bc,
        working_palm_before=tp0,
        working_palm_after=tp1,
        foreground_hsv_bounds={"v_min": 100.0, "v_max": 255.0, "s_min": 0.0, "s_max": 80.0},
        stride=1,
        min_pixels=40,
    )
    assert held["retained"] is True and held["verdict"] == "retained"
    assert empty["retained"] is False and empty["verdict"] == "empty"

    # 3) Overlays and contour detector accept equidistant 4-coeff distortion cleanly
    ov_img, ov_meta = render_geometry_overlay(
        img_before,
        k,
        distortion=d_eq,
        distortion_model="equidistant",
        t_cam_from_world=t_cb,
        points=[{"label": "corner", "xyz": [0.70, 0.0, table_z]}],
        polylines=[{"label": "hem", "points": [[0.86, 0.22, table_z], [0.86, -0.20, table_z]]}],
        planes=[{"label": "table", "origin": [0.70, 0.0, table_z], "normal": [0.0, 0.0, 1.0], "extent_m": 0.2}],
    )
    assert ov_img.shape == img_before.shape and ov_meta["visible"] >= 1
    tb_meta = render_table_geometry_overlay(
        img_before,
        k=k,
        distortion=d_eq,
        distortion_model="equidistant",
        plane={"origin": [0.70, 0.0, table_z], "normal": [0.0, 0.0, 1.0], "mad_m": 0.002},
        camera_to_base=t_bc,
        points_base={"corner": [0.70, 0.0, table_z + 0.01]},
        output_path=tmp_path / "eq_table.jpg",
    )
    assert tb_meta["ok"] is True and (tmp_path / "eq_table.jpg").is_file()

    det = detect_bimanual_receiving_hem(
        left_view={"bgr": img_before, "k": k, "distortion": d_eq, "distortion_model": "equidistant", "camera_to_base": t_bc},
        right_view=None,
        table_origin=[0.0, 0.0, table_z],
        fold_direction=[1.0, 0.0],
        receiving_layer_height_m=0.004,
        table_xy_bounds=(0.45, 1.05, -0.45, 0.45),
        stride=1,
    )
    assert det["valid"] is True and det["f0_hem_m"] == pytest.approx(0.86, abs=0.015)


def test_head_pitch_registration_uses_the_whole_neck_transform_once():
    from scipy.spatial.transform import Rotation
    from sdk.perception.camera import register_head_pitch

    def rotation(pitch):
        return Rotation.from_euler("ZY", [.12, pitch])

    pivot = np.array([.1, 0., 1.])
    optical_offset = np.array([.08, 0., .06])

    class Head:
        def fk_safe(self, links, *, joints):
            assert links == ["head_link"] and joints["neck_yaw_joint"] == .12
            return {"poses": {"head_link": {
                "position": pivot.tolist(), "quaternion_xyzw": rotation(joints["neck_pitch_joint"]).as_quat().tolist()}}}

    def optical(angle):
        return {"position": (pivot + rotation(angle).apply(optical_offset)).tolist(),
                "quaternion_xyzw": (rotation(angle) * Rotation.from_euler("X", np.pi)).as_quat().tolist()}

    intr = [300., 0., 320., 0., 300., 240., 0., 0., 1.]
    frame = dict(capture_us=1, width=640, height=480, geometry_validated=True,
                 calibration={"parent_link": "head_link"}, camera_to_base=optical(.03),
                 intrinsics=dict(k=intr, d=[], distortion_model="none"),
                 capture_time_state={"positions": {"neck_pitch_joint": .03, "neck_yaw_joint": .12}})
    actual = optical(.24)
    table = np.array([[.4, .2, 0], [.4, -.2, 0], [-.1, -.2, 0], [-.1, .2, 0]])
    xyz = Rotation.from_quat(actual["quaternion_xyzw"]).inv().apply(table - actual["position"])
    pixels = xyz[:, :2] / xyz[:, 2:] * 300 + [320, 240]
    limits = dict(lower=-.3, upper=.4)
    for metadata in (frame, dict(frame, camera_to_base=actual, neck_pitch_registration={"effective_rad": .24})):
        registered = register_head_pitch(Head(), metadata, pixels, [0, 0, 1], limits)
        assert registered["camera_to_base"]["position"] == pytest.approx(actual["position"])
        assert registered["registration_override"]["effective_rad"] == pytest.approx(.24)
        assert registered["capture_time_state"]["positions"]["neck_pitch_joint"] == .03
    for corners, bounds in ((pixels, dict(limits, upper=.2)), (pixels[[1, 0, 2, 3]], limits),
                            (np.zeros((4, 2)), limits)):
        with pytest.raises(ValueError):
            register_head_pitch(Head(), frame, corners, [0, 0, 1], bounds)
