"""Unit tests for host-side unified wrist RGB-D captures in EvoV3Backend."""
import base64
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.wrist_captures import validate_wrist_captures


def _write_evr1(path: Path, *, serial: str, capture_ns: int, width: int = 8, height: int = 6,
                depth_mm: int = 320, registered: bool = True, sequence: int = 7) -> bytes:
    meta = {
        "serial": serial,
        "registered": registered,
        "width": width,
        "height": height,
        "depth_scale_m": 0.001,
        "capture_ns": capture_ns,
        "sequence": sequence,
        "color_us": 1234,
        "depth_us": 1234,
        "k": [100.0, 0.0, width / 2.0, 0.0, 100.0, height / 2.0, 0.0, 0.0, 1.0],
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    yuy2 = np.full((height, width, 2), 128, dtype=np.uint8)
    depth = np.full((height, width), depth_mm, dtype="<u2")
    raw = (
        struct.pack("<4I", 0x31525645, len(meta_bytes), yuy2.nbytes, depth.nbytes)
        + meta_bytes
        + yuy2.tobytes()
        + depth.tobytes()
    )
    path.write_bytes(raw)
    return raw


def test_validate_wrist_captures_rules(tmp_path):
    valid = validate_wrist_captures({
        "left": {"file": str(tmp_path / "l.evr"), "serial": "SN-L"},
        "right": {"file": str(tmp_path / "r.evr"), "serial": "SN-R"},
        "max_age_ms": 250,
        "required": False,
    })
    assert set(valid["devices"]) == {"left", "right"}
    assert valid["max_age_ms"] == 250.0 and valid["required"] is False

    with pytest.raises(ValueError, match="at least one"):
        validate_wrist_captures({})
    with pytest.raises(ValueError, match="distinct serial"):
        validate_wrist_captures({
            "left": {"file": str(tmp_path / "l.evr"), "serial": "DUP"},
            "right": {"file": str(tmp_path / "r.evr"), "serial": "DUP"},
        })
    with pytest.raises(ValueError, match="absolute path"):
        validate_wrist_captures({"left": {"file": "relative.evr", "serial": "SN-L"}})
    with pytest.raises(ValueError, match="unknown wrist_captures"):
        validate_wrist_captures({"left": {"file": str(tmp_path / "l.evr"), "serial": "SN-L"}, "bogus": 1})


def test_evo_v3_backend_attaches_unified_wrist_rgbd_on_live_observe(tmp_path):
    left_file = tmp_path / "host_shm" / "left.evr"
    right_file = tmp_path / "host_shm" / "right.evr"
    left_file.parent.mkdir(parents=True)
    now_mono = time.monotonic_ns()
    now_us = time.time_ns() // 1000
    _write_evr1(left_file, serial="SN-L", capture_ns=now_mono - 5_000_000, depth_mm=310)
    _write_evr1(right_file, serial="SN-R", capture_ns=now_mono - 4_000_000, depth_mm=345)

    session_root = tmp_path / "session"
    backend = EvoV3Backend(SimpleNamespace(
        root=session_root,
        backend_options={
            "wrist_captures": {
                "left": {"file": str(left_file), "serial": "SN-L"},
                "right": {"file": str(right_file), "serial": "SN-R"},
            },
        },
    ))
    head_jpeg = b"\xff\xd8head\xff\xd9"
    head_payload = {
        "observation_id": "obs-unified-1",
        "cameras": {
            "base": {
                "width": 8,
                "height": 6,
                "capture_us": now_us,
                "jpeg": base64.b64encode(head_jpeg).decode("ascii"),
            }
        },
    }

    obs, images = backend._save_observation(head_payload, attach_live_wrists=True)
    ws = session_root / "agent-workspace"
    assert set(obs["cameras"]) == {"base", "left_arm", "right_arm"}
    assert len(images) == 3

    for side, expected_mm in (("left_arm", 310), ("right_arm", 345)):
        cam = obs["cameras"][side]
        assert (ws / cam["path"]).is_file()
        depth_file = ws / cam["depth_path"]
        assert depth_file.is_file()
        decoded_depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        assert decoded_depth.dtype == np.uint16
        assert decoded_depth.shape == (6, 8)
        assert int(decoded_depth[0, 0]) == expected_mm
        assert (ws / cam["evr_snapshot_path"]).is_file()
        assert len(cam["evr_sha256"]) == 64
        assert cam["depth_scale_m"] == 0.001
        assert len(cam["k"]) == 9

    # Historical replay (_save_observation with attach_live_wrists=False) never reads live wrists.
    hist_obs, hist_images = backend._save_observation(head_payload, attach_live_wrists=False)
    assert set(hist_obs["cameras"]) == {"base"} and len(hist_images) == 1


def test_evo_v3_backend_optional_wrist_captures_records_error_instead_of_raising(tmp_path):
    session_root = tmp_path / "session_opt"
    backend = EvoV3Backend(SimpleNamespace(
        root=session_root,
        backend_options={
            "wrist_captures": {
                "left": {"file": str(tmp_path / "missing.evr"), "serial": "SN-L"},
                "required": False,
                "timeout_s": 0.02,
            },
        },
    ))
    head_payload = {
        "observation_id": "obs-opt-1",
        "cameras": {
            "base": {
                "width": 8,
                "height": 6,
                "capture_us": time.time_ns() // 1000,
                "jpeg": base64.b64encode(b"\xff\xd8head\xff\xd9").decode("ascii"),
            }
        },
    }
    obs, images = backend._save_observation(head_payload, attach_live_wrists=True)
    assert set(obs["cameras"]) == {"base"} and len(images) == 1
    assert "wrist_captures" in obs.get("errors", {})


def test_wrist_captures_clears_stale_errors_and_publishes_calibrated_extrinsics(tmp_path, monkeypatch):
    from scipy.spatial.transform import Rotation
    from rax.robots.evo_v3.wrist_captures import compose_pose
    from sdk.perception import cli_plane_fit, cli_project

    left_file = tmp_path / "host_shm" / "left.evr"
    right_file = tmp_path / "host_shm" / "right.evr"
    left_file.parent.mkdir(parents=True)
    now_mono = time.monotonic_ns()
    now_us = time.time_ns() // 1000
    _write_evr1(left_file, serial="SN-L", capture_ns=now_mono - 5_000_000, width=20, height=16, depth_mm=400)
    _write_evr1(right_file, serial="SN-R", capture_ns=now_mono - 4_000_000, width=20, height=16, depth_mm=350)

    # Verify default tolerances widened and calibrated extrinsics validated.
    cfg = {
        "left": {
            "file": str(left_file),
            "serial": "SN-L",
            "fk_joint_map": {
                "left_joint5": {"scale": -1.0, "offset": 0.0},
                "left_joint7": {"scale": -1.0, "offset": 0.205116},
            },
            "camera_in_palm": {
                "position": [0.04, 0.0, -0.02],
                "quaternion_xyzw": [0.0, 0.0, 0.70710678, 0.70710678],
            },
        },
        "right": {
            "file": str(right_file),
            "serial": "SN-R",
            "camera_in_palm": {
                "position": [0.0, -0.01, 0.01],
                "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
            },
        },
    }
    norm = validate_wrist_captures(cfg)
    assert norm["max_age_ms"] == 500.0
    assert norm["max_skew_ms"] == 200.0
    assert norm["timeout_s"] == 0.8

    # Cross-check compose_pose against scipy Rotation matrix composition.
    palm_l = {"position": [0.5, 0.2, 1.1], "quaternion_xyzw": [0.0, 1.0, 0.0, 0.0]}
    palm_r = {"position": [0.5, -0.2, 1.0], "quaternion_xyzw": [0.0, 0.70710678, 0.0, 0.70710678]}
    composed = compose_pose(palm_l, norm["devices"]["left"]["camera_in_palm"])
    T_bp = np.eye(4)
    T_bp[:3, :3] = Rotation.from_quat(palm_l["quaternion_xyzw"]).as_matrix()
    T_bp[:3, 3] = palm_l["position"]
    T_pc = np.eye(4)
    T_pc[:3, :3] = Rotation.from_quat(norm["devices"]["left"]["camera_in_palm"]["quaternion_xyzw"]).as_matrix()
    T_pc[:3, 3] = norm["devices"]["left"]["camera_in_palm"]["position"]
    T_exp = T_bp @ T_pc
    assert np.allclose(composed["position"], T_exp[:3, 3], atol=1e-9)
    assert np.allclose(Rotation.from_quat(composed["quaternion_xyzw"]).as_matrix(), T_exp[:3, :3], atol=1e-9)

    session_root = tmp_path / "session_cal"
    backend = EvoV3Backend(SimpleNamespace(root=session_root, backend_options={"wrist_captures": cfg}))
    fk_calls = []

    def fake_rpc(method, params=None, **kwargs):
        assert method == "fk"
        assert params["links"] == ["left_palm", "right_palm"]
        fk_calls.append(params["joints"])
        return {"poses": {"left_palm": palm_l, "right_palm": palm_r}}

    monkeypatch.setattr(backend, "_rpc", fake_rpc)

    head_payload = {
        "ok": False,
        "depth_available": False,
        "errors": {"left_arm": "camera unavailable", "right_arm": "camera unavailable"},
        "observation_id": "obs-cal-1",
        "cameras": {
            "base": {
                "width": 8,
                "height": 6,
                "capture_us": now_us,
                "jpeg": base64.b64encode(b"\xff\xd8head\xff\xd9").decode("ascii"),
                "capture_time_state": {
                    "positions": {"left_joint5": 0.25, "left_joint7": 0.1, "right_joint5": -0.3},
                },
            }
        },
    }
    obs, _ = backend._save_observation(head_payload, attach_live_wrists=True)
    assert obs["ok"] is True
    assert obs["depth_available"] is True
    assert obs["errors"] == {}
    assert len(fk_calls) == 1
    assert fk_calls[0]["left_joint5"] == pytest.approx(-0.25)
    assert fk_calls[0]["left_joint7"] == pytest.approx(0.205116 - 0.1)
    assert fk_calls[0]["right_joint5"] == pytest.approx(-0.3)

    left_cam = obs["cameras"]["left_arm"]
    assert left_cam["depth_available"] is True
    assert left_cam["geometry_validated"] is True
    assert np.allclose(left_cam["camera_to_base"]["position"], T_exp[:3, 3], atol=1e-9)
    assert "fk_joint_map" in left_cam

    # Verify api.perception local calibrated projection and base-frame plane-fit work out of the box.
    ws = session_root / "agent-workspace"
    proj = cli_project(None, obs_id="obs-cal-1", camera="left_arm", pixels=[[10.0, 8.0]], workspace=ws)
    assert proj["ok"] is True and proj["mode"] == "local_calibrated_rgbd"
    assert proj["points"][0]["ok"] is True
    # Optical +Z=0.4m mapped through T_exp (left palm flipped upside down: z = 1.1 + 0.02 - 0.4 = 0.72m).
    assert proj["points"][0]["position"][2] == pytest.approx(0.72, abs=1e-3)

    plane = cli_plane_fit(None, obs_id="obs-cal-1", camera="left_arm", workspace=ws, stride=1)
    assert plane["ok"] is True
    assert plane["table_z_base_m"] == pytest.approx(0.72, abs=1e-3)
    assert plane["normal_base"][2] == pytest.approx(1.0, abs=1e-3)


def test_validate_wrist_captures_rejects_bad_extrinsics(tmp_path):
    base = {"file": str(tmp_path / "l.evr"), "serial": "SN-L"}
    with pytest.raises(ValueError, match="unit quaternion"):
        validate_wrist_captures({
            "left": {**base, "camera_in_palm": {"position": [0, 0, 0], "quaternion_xyzw": [1, 1, 1, 1]}},
        })
    with pytest.raises(ValueError, match="nonzero"):
        validate_wrist_captures({
            "left": {**base, "fk_joint_map": {"left_joint5": {"scale": 0.0, "offset": 0.0}}},
        })
