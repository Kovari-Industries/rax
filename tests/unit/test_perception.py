"""Unit tests for general RGB-D perception and ECC change detection in sdk.perception."""
import cv2
import numpy as np
import pytest

from sdk.perception import (
    backproject_depth,
    fit_dominant_plane,
    height_above_plane,
    measure_background_compensated_change,
    register_static_background,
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
    rng = np.random.default_rng(123)
    # Construct a narrow, shallowly viewed strip: 24 cm wide x 2 cm deep at ~10 deg grazing angle.
    u = rng.uniform(-0.12, 0.12, size=500)
    v = rng.uniform(-0.01, 0.01, size=500)
    theta = np.deg2rad(10.0)
    # Plane normal tilted ~80 deg from viewing ray [0, 0, -1] => ~10 deg grazing angle.
    normal = np.array([0.0, np.cos(theta), -np.sin(theta)])
    t1 = np.array([1.0, 0.0, 0.0])
    t2 = np.cross(normal, t1)
    origin = np.array([0.0, 0.0, 0.40])
    pts = origin + u[:, None] * t1 + v[:, None] * t2 + rng.normal(0.0, 0.0004, size=(500, 1)) * normal
    plane = fit_dominant_plane(pts)
    assert plane["broad_support"] is False
    assert any(w.startswith("narrow_support:") for w in plane["warnings"])
    assert any(w.startswith("grazing_angle:") for w in plane["warnings"])
    assert plane["grazing_angle_deg"] < 20.0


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
