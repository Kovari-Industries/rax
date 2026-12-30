"""Unit tests for host-side unified wrist RGB-D captures in EvoV3Backend."""
import base64
import hashlib
import json
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import camera_jpeg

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


@pytest.mark.parametrize("include_images", [True, False])
def test_evo_v3_backend_attaches_unified_wrist_rgbd_on_live_observe(tmp_path, monkeypatch, include_images):
    left_file = tmp_path / "host_shm" / "left.evr"
    right_file = tmp_path / "host_shm" / "right.evr"
    left_file.parent.mkdir(parents=True)
    now_mono = time.monotonic_ns()
    now_us = time.time_ns() // 1000
    for path, serial, depth in ((left_file, "SN-L", 310), (right_file, "SN-R", 345)):
        _write_evr1(path, serial=serial, capture_ns=now_mono, width=1280, height=800, depth_mm=depth)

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
    head_jpeg = camera_jpeg(1920, 1080)
    head_payload = {
        "observation_id": "obs-unified-1",
        "cameras": {
            "base": {
                "width": 1920,
                "height": 1080,
                "capture_us": now_us,
                "jpeg": base64.b64encode(head_jpeg).decode("ascii"),
            }
        },
    }

    def observe(method, params):
        assert method == "observe" and params == {}
        return head_payload

    monkeypatch.setattr(backend.lease, "rpc", observe)
    obs, images = backend.call("evo_observe", {} if include_images else {"include_images": False})
    ws = session_root / "agent-workspace"
    assert set(obs["cameras"]) == {"base", "left_arm", "right_arm"}
    shapes = [cv2.imdecode(np.frombuffer(base64.b64decode(block["data"]), np.uint8),
                           cv2.IMREAD_COLOR).shape[:2] for block in images]
    assert shapes == ([(432, 768), (480, 768), (480, 768)] if include_images else [])
    assert (ws / obs["cameras"]["base"]["path"]).read_bytes() == head_jpeg
    assert json.loads((ws / "runtime/frames" / obs["frame_id"] / "meta.json").read_text()) == obs

    for side, expected_mm in (("left_arm", 310), ("right_arm", 345)):
        cam = obs["cameras"][side]
        jpeg = (ws / cam["path"]).read_bytes()
        assert (cam["rgb_bytes"], cam["rgb_sha256"]) == (len(jpeg), hashlib.sha256(jpeg).hexdigest())
        assert cv2.imread(str(ws / cam["path"])).shape[:2] == (800, 1280)
        depth_file = ws / cam["depth_path"]
        assert depth_file.is_file()
        decoded_depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        assert decoded_depth.dtype == np.uint16
        assert decoded_depth.shape == (800, 1280)
        assert int(decoded_depth[0, 0]) == expected_mm
        assert (ws / cam["evr_snapshot_path"]).is_file()
        assert len(cam["evr_sha256"]) == 64
        assert cam["depth_scale_m"] == 0.001
        assert len(cam["k"]) == 9

    # Historical replay (_save_observation with attach_live_wrists=False) never reads live wrists.
    hist_obs, hist_images = backend.artifacts.save_observation(head_payload, attach_live_wrists=False)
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
                "jpeg": base64.b64encode(camera_jpeg(8, 6)).decode("ascii"),
            }
        },
    }
    obs, images = backend.artifacts.save_observation(head_payload, attach_live_wrists=True)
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
            "geometry_validated": True,
            "camera_in_palm": {
                "position": [0.04, 0.0, -0.02],
                "quaternion_xyzw": [0.0, 0.0, 0.70710678, 0.70710678],
            },
        },
        "right": {
            "file": str(right_file),
            "serial": "SN-R",
            "geometry_validated": True,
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

    positions = {f"{side}_joint{i}": 0.0 for side in ("left", "right") for i in range(1, 8)}
    positions.update(hip_pitch_joint=0.0, carriage_joint=0.0, left_joint5=0.25, left_joint7=0.1, right_joint5=-0.3)

    def fake_rpc(method, params=None, **kwargs):
        assert method == "fk"
        assert params["links"] == ["left_palm", "right_palm"]
        fk_calls.append(params["joints"])
        return {"frame": "base_link", "poses": {"left_palm": palm_l, "right_palm": palm_r}}

    monkeypatch.setattr(backend.lease, "rpc", fake_rpc)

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
                "jpeg": base64.b64encode(camera_jpeg(8, 6)).decode("ascii"),
                "capture_time_state": {
                    "source_us": now_us, "positions": positions,
                },
            }
        },
    }
    obs, _ = backend.artifacts.save_observation(head_payload, attach_live_wrists=True)
    assert obs["ok"] is True
    assert obs["depth_available"] is True
    assert obs["errors"] == {}
    assert fk_calls == [positions]

    left_cam = obs["cameras"]["left_arm"]
    assert left_cam["depth_available"] is True
    assert left_cam["geometry_validated"] is True
    assert np.allclose(left_cam["camera_to_base"]["position"], T_exp[:3, 3], atol=1e-9)
    from sdk.perception import camera_to_base
    extrinsic = camera_to_base(None, obs, "left_arm")
    assert "SN-L" in extrinsic["provenance"]
    assert np.allclose(extrinsic["t_base_from_optical"], T_exp)
    assert "fk_joint_map" not in left_cam
    with pytest.raises(ValueError, match="Legacy wrist"):
        camera_to_base(None, {"cameras": {"left_arm": left_cam | {"fk_joint_map": {}}}}, "left_arm")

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
    pose = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
    unverified = validate_wrist_captures({"left": {**base, "camera_in_palm": pose, "geometry_validated": False}})
    assert unverified["devices"]["left"]["geometry_validated"] is False
    with pytest.raises(ValueError, match="nonempty string"):
        validate_wrist_captures({"left": {**base, "camera_in_palm": pose, "palm_link": ""}})
    with pytest.raises(ValueError, match="unit quaternion"):
        validate_wrist_captures({
            "left": {**base, "camera_in_palm": {"position": [0, 0, 0], "quaternion_xyzw": [1, 1, 1, 1]}},
        })
    for legacy in (None, {}, {"left_joint5": {"scale": -1.0, "offset": 0.0}}, {"left_joint7": {"offset": 0.2}}):
        with pytest.raises(ValueError, match="fk_joint_map"):
            validate_wrist_captures({"left": {**base, "fk_joint_map": legacy}})


def test_each_wrist_uses_feedback_at_its_exposure(tmp_path, monkeypatch):
    pose = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
    devices = {s: {"palm_link": s + "_palm", "geometry_validated": True, "camera_in_palm": pose}
               for s in ("left", "right")}
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    q = {f"{s}_joint{i}": 0.0 for s in devices for i in range(1, 8)} | {"carriage_joint": 0.0}
    obs = {"cameras": {"base": {"capture_time_state": {"source_us": 1_000_000, "positions": q}}}}
    wrists = {"left_arm": ({}, 820_000, b""), "right_arm": ({}, 995_000, b"")}
    history = [{"source_us": 820_001, "positions": q | {"left_joint1": 1.0}}]

    frame = "base_link"

    def rpc(method, params, **kwargs):
        if method == "history":
            return {"states": history}
        assert method == "fk"
        link, = params["links"]
        return {"frame": frame, "poses": {link: pose | {"position": [params["joints"]["left_joint1"], 0, 0]}}}

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    measured = backend.artifacts._resolve_wrist_camera_to_base(obs, devices, wrists)
    assert measured["left_arm"]["position"][0] == 1.0
    assert measured["right_arm"]["position"][0] == 0.0
    history.clear()
    assert set(backend.artifacts._resolve_wrist_camera_to_base(obs, devices, wrists)) == {"right_arm"}
    frame = "carriage_link"
    assert backend.artifacts._resolve_wrist_camera_to_base(obs, devices, wrists) == {}
    frame = "base_link"
    q.pop("carriage_joint")
    assert backend.artifacts._resolve_wrist_camera_to_base(obs, devices, wrists) == {}


def test_saved_wrist_requires_matching_depth_and_validated_geometry(tmp_path):
    from rax.robots.evo_v3.wrist_captures import attach_wrist_frames
    from sdk.perception import cli_plane_fit, cli_project
    from sdk.evo_wrist_capture import parse_evr1_header

    def save(obs_id, depth_mm):
        folder = tmp_path / "runtime" / "frames" / obs_id
        folder.mkdir(parents=True)
        raw = _write_evr1(tmp_path / "camera.evr", serial="L", capture_ns=1, width=20, height=16, depth_mm=depth_mm)
        meta, *_ = parse_evr1_header(raw)
        obs = {"observation_id": obs_id, "cameras": {}, "depth_available": False}
        pose = {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}
        attach_wrist_frames(tmp_path, folder, obs, [], {"left_arm": (meta, 1, raw)}, include_depth_png=False,
                            devices={"left": {"geometry_validated": True}}, camera_to_base_by_name={"left_arm": pose})
        assert obs["depth_available"] and obs["cameras"]["left_arm"]["depth_available"]
        return folder / "meta.json"

    args = {"camera": "left_arm", "pixels": [[10, 8]], "workspace": tmp_path}
    save("first", 250)
    assert cli_project(None, obs_id="first", **args)["points"][0]["position"][2] == pytest.approx(.25)
    metadata = save("second", 450)
    with pytest.raises(ValueError, match="does not match"):
        cli_project(None, obs_id="first", **args)
    saved = json.loads(metadata.read_text())
    saved["cameras"]["left_arm"]["fk_joint_map"] = {}
    metadata.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="Legacy wrist"):
        cli_project(None, obs_id="second", **args)
    del saved["cameras"]["left_arm"]["fk_joint_map"]
    saved["cameras"]["left_arm"]["geometry_validated"] = False
    metadata.write_text(json.dumps(saved))
    with pytest.raises((ValueError, RuntimeError)):
        cli_project(None, obs_id="second", **args)
    plane = cli_plane_fit(None, obs_id="second", camera="left_arm", workspace=tmp_path, stride=1)
    assert plane["ok"] and plane["geometry_validated"] is False
    assert not ({"origin_base_m", "normal_base", "table_z_base_m"} & plane.keys())


def test_read_paired_wrists_missing_snapshot_retries_and_reports_clear_error(tmp_path):
    from rax.robots.evo_v3.wrist_captures import read_paired_wrists
    from rax.service.errors import public_failure

    left_file = tmp_path / "evo-left" / "capture"
    right_file = tmp_path / "evo-right" / "capture"
    devices = {
        "left": {"file": str(left_file), "serial": "SN-L"},
        "right": {"file": str(right_file), "serial": "SN-R"},
    }
    now_us = time.time_ns() // 1000
    with pytest.raises(ValueError) as exc_info:
        read_paired_wrists(devices, now_us, timeout_s=0.02)
    msg = str(exc_info.value)
    assert "Missing left, right wrist RGB-D capture snapshot" in msg
    assert str(tmp_path) not in msg
    # Verify host-path redaction preserves the clear message instead of mangling to "'capture'".
    redacted = public_failure(exc_info.value, operation="evo_observe", stage="robot_tool")
    assert redacted["reason"] == msg

    # Verify brief retry succeeds when the snapshot appears before timeout_s.
    left_file.parent.mkdir(parents=True)
    right_file.parent.mkdir(parents=True)

    class _AppearingClock:
        def __init__(self):
            self.now = 0.0
            self.sleeps = 0

        def monotonic(self):
            return self.now

        def monotonic_ns(self):
            return time.monotonic_ns()

        def time_ns(self):
            return time.time_ns()

        def sleep(self, dt):
            self.sleeps += 1
            self.now += dt
            if self.sleeps == 1:
                now_mono = time.monotonic_ns()
                _write_evr1(left_file, serial="SN-L", capture_ns=now_mono)
                _write_evr1(right_file, serial="SN-R", capture_ns=now_mono)

    clock = _AppearingClock()
    frames = read_paired_wrists(devices, time.time_ns() // 1000, timeout_s=0.2, clock=clock)
    assert set(frames) == {"left_arm", "right_arm"}
    assert clock.sleeps == 1


def test_check_wrist_captures_reports_healthy_missing_stale_and_wrong_serial(tmp_path):
    from rax.robots.evo_v3.wrist_captures import check_wrist_captures

    left_file = tmp_path / "left" / "capture"
    right_file = tmp_path / "right" / "capture"
    left_file.parent.mkdir(parents=True)
    right_file.parent.mkdir(parents=True)
    cfg = {
        "left": {"file": str(left_file), "serial": "SN-L"},
        "right": {"file": str(right_file), "serial": "SN-R"},
        "max_age_ms": 200.0,
        "required": True,
    }

    # Missing both
    rep = check_wrist_captures(cfg)
    assert rep["ok"] is False and rep["required"] is True
    assert len(rep["errors"]) == 2
    assert str(left_file) in rep["errors"][0] and str(right_file) in rep["errors"][1]

    # Healthy both
    now_mono = time.monotonic_ns()
    _write_evr1(left_file, serial="SN-L", capture_ns=now_mono - 5_000_000)
    _write_evr1(right_file, serial="SN-R", capture_ns=now_mono - 4_000_000)
    rep = check_wrist_captures(cfg)
    assert rep["ok"] is True and rep["errors"] == []
    assert rep["devices"]["left"]["ok"] is True and rep["devices"]["right"]["ok"] is True

    # Stale left + wrong serial right
    _write_evr1(left_file, serial="SN-L", capture_ns=now_mono - 500_000_000)
    _write_evr1(right_file, serial="WRONG", capture_ns=now_mono - 2_000_000)
    rep = check_wrist_captures(cfg)
    assert rep["ok"] is False
    assert "stale" in rep["devices"]["left"]["error"]
    assert "serial mismatch" in rep["devices"]["right"]["error"]


def test_backend_serves_pixel_to_position_camera_ray_and_depth_caps_for_evr1_wrists(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from rax.robots.evo_v3.backend import EvoV3Backend
    from rax.robots.evo_v3.client import EvoRefused

    pose = {"position": [1.0, 2.0, 3.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    backend = EvoV3Backend(SimpleNamespace(
        root=tmp_path,
        backend_options={
            "control_socket": str(tmp_path / "agent.sock"),
            "wrist_captures": {
                "left": {"file": str(tmp_path / "left.evr"), "serial": "SN-L", "camera_in_palm": {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}, "geometry_validated": True},
                "include_depth_png": True,
                "required": True,
            },
        },
    ))
    ws = tmp_path / "agent-workspace"
    frame_dir = ws / "runtime" / "frames" / "frame-abc"
    frame_dir.mkdir(parents=True)
    depth = np.full((24, 32), 500, dtype=np.uint16)
    depth[0:6, 0:6] = 0
    ok_png, png_buf = cv2.imencode(".png", depth)
    assert ok_png
    depth_rel = "runtime/frames/frame-abc/left_arm_depth.png"
    (ws / depth_rel).write_bytes(bytes(png_buf))
    meta = {
        "ok": True, "observation_id": "obs-evr-1", "frame_id": "frame-abc", "depth_available": True,
        "cameras": {"left_arm": {
            "width": 32, "height": 24, "capture_us": 456, "registered": True, "depth_available": True,
            "depth_path": depth_rel, "depth_scale_m": 0.001, "geometry_validated": True,
            "k": [100.0, 0.0, 16.0, 0.0, 100.0, 12.0, 0.0, 0.0, 1.0], "distortion": [0.0] * 5, "camera_to_base": pose,
        }},
    }
    (frame_dir / "meta.json").write_text(json.dumps(meta))

    rpc_calls = []

    def fake_rpc(method, params, **kw):
        rpc_calls.append((method, params))
        if method == "capabilities":
            return {"robot": "evo-v3", "depth": False, "depth_cameras": [], "model": {}}
        if method == "pixel_to_position":
            return {"observation_id": params["observation_id"], "camera": params["camera"], "frame": "base_link", "points": []}
        raise AssertionError(f"unexpected RPC {method}")

    monkeypatch.setattr(backend.lease, "rpc", fake_rpc)

    caps, _ = backend.call("evo_capabilities", {})
    assert caps["depth"] is True and caps["depth_cameras"] == ["left_arm"]

    rpc_calls.clear()
    res, images = backend.call("evo_pixel_to_position", {"observation_id": "obs-evr-1", "camera": "left_arm", "pixels": [[26.0, 12.0], [2.0, 2.0]], "radius": 1})
    assert images == [] and rpc_calls == [] and res["frame"] == "base_link" and res["capture_us"] == 456
    p0, p1 = res["points"]
    assert p0["position"] == pytest.approx([1.05, 2.0, 3.5], abs=1e-6) and p0["depth_m"] == pytest.approx(0.5) and p0["valid_fraction"] == pytest.approx(1.0) and p0["spread_m"] == pytest.approx(0.0)
    assert p1["error"] == "no valid depth" and p1["valid_fraction"] == 0.0

    backend.artifacts._observations.clear()
    res_fid, _ = backend.call("evo_pixel_to_position", {"observation_id": "frame-abc", "camera": "left_arm", "pixels": [[16.0, 12.0]], "radius": 0})
    assert res_fid["observation_id"] == "obs-evr-1" and res_fid["points"][0]["position"] == pytest.approx([1.0, 2.0, 3.5], abs=1e-6)

    ray, _ = backend.call("evo_camera_ray", {"observation_id": "obs-evr-1", "camera": "left_arm", "pixel": [26.0, 12.0]})
    norm = (0.1**2 + 1.0**2) ** 0.5
    assert rpc_calls == [] and ray["origin"] == [1.0, 2.0, 3.0] and ray["depth_available"] is True and ray["direction"] == pytest.approx([0.1 / norm, 0.0, 1.0 / norm], abs=1e-6)

    backend.call("evo_pixel_to_position", {"observation_id": "obs-evr-1", "camera": "base", "pixels": [[1.0, 1.0]]})
    assert rpc_calls[-1][0] == "pixel_to_position"

    with pytest.raises(EvoRefused, match="unknown or expired observation"):
        backend.call("evo_pixel_to_position", {"observation_id": "missing", "camera": "left_arm", "pixels": [[1.0, 1.0]]})
    with pytest.raises(EvoRefused, match="out of image bounds"):
        backend.call("evo_pixel_to_position", {"observation_id": "obs-evr-1", "camera": "left_arm", "pixels": [[99.0, 1.0]]})
    meta["cameras"]["left_arm"]["fk_joint_map"] = {}
    (frame_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(EvoRefused, match="Legacy wrist"):
        backend.call("evo_camera_ray", {"observation_id": "obs-evr-1", "camera": "left_arm", "pixel": [26.0, 12.0]})
    del meta["cameras"]["left_arm"]["fk_joint_map"]
    meta["cameras"]["left_arm"]["geometry_validated"] = False
    (frame_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(EvoRefused, match="metric camera geometry unavailable"):
        backend.call("evo_pixel_to_position", {"observation_id": "obs-evr-1", "camera": "left_arm", "pixels": [[16.0, 12.0]]})


def test_rgb_only_profile_withholds_all_depth_and_keeps_calibrated_rays(tmp_path, monkeypatch):
    from rax.robots.evo_v3.client import EvoRefused

    left_file = tmp_path / "host_shm" / "left.evr"
    left_file.parent.mkdir(parents=True)
    now_mono = time.monotonic_ns()
    now_us = time.time_ns() // 1000
    _write_evr1(left_file, serial="SN-L", capture_ns=now_mono, width=32, height=24, depth_mm=420)

    session_root = tmp_path / "session"
    backend = EvoV3Backend(SimpleNamespace(
        root=session_root,
        observation_profile="rgb-only",
        backend_options={
            "control_socket": str(tmp_path / "agent.sock"),
            "wrist_captures": {
                "left": {
                    "file": str(left_file),
                    "serial": "SN-L",
                    "camera_in_palm": {"position": [0.0, 0.0, 0.0], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]},
                    "geometry_validated": True,
                },
                "include_depth_png": True,
                "include_evr_snapshot": True,
                "required": True,
            },
        },
    ))

    base_jpeg = camera_jpeg(32, 24)
    ok_png, depth_png_buf = cv2.imencode(".png", np.full((24, 32), 500, dtype=np.uint16))
    assert ok_png
    base_depth_b64 = base64.b64encode(bytes(depth_png_buf)).decode("ascii")
    joints = {"carriage_joint": 0.331, **{f"left_joint{i}": 0.0 for i in range(1, 8)}}

    def fake_rpc(method, params, **kw):
        if method == "capabilities":
            return {"robot": "evo-v3", "depth": True, "depth_cameras": ["base"], "model": {}}
        if method == "observe":
            return {
                "ok": True,
                "observation_id": "obs-rgb-1",
                "depth_available": True,
                "cameras": {
                    "base": {
                        "width": 32,
                        "height": 24,
                        "capture_us": now_us,
                        "jpeg": base64.b64encode(base_jpeg).decode("ascii"),
                        "depth_png": base_depth_b64,
                        "depth_available": True,
                        "registered": True,
                        "depth_scale_m": 0.001,
                        "geometry_validated": True,
                        "capture_time_state": {"source_us": now_us, "positions": joints},
                    }
                },
            }
        if method == "fk":
            return {
                "frame": "base_link",
                "poses": {"left_palm": {"position": [0.5, 0.2, 0.8], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}},
            }
        if method == "camera_ray":
            return {
                "observation_id": params["observation_id"],
                "camera": params["camera"],
                "frame": "base_link",
                "origin": [0.3, 0.0, 1.5],
                "direction": [1.0, 0.0, 0.0],
                "depth_available": True,
            }
        raise AssertionError(f"unexpected RPC {method}")

    monkeypatch.setattr(backend.lease, "rpc", fake_rpc)

    caps, _ = backend.call("evo_capabilities", {})
    assert caps["depth"] is False and caps["depth_cameras"] == []
    assert "evo_pixel_to_position" not in {t["name"] for t in caps["tools"]}
    assert "evo_pixel_to_position" not in {t["name"] for t in backend.tools()}

    obs, images = backend.call("evo_observe", {"include_images": True})
    assert obs["depth_available"] is False and len(images) == 2
    ws = session_root / "agent-workspace"
    frame_dir = ws / "runtime" / "frames" / obs["frame_id"]
    assert (frame_dir / "base.jpg").is_file() and (frame_dir / "left_arm.jpg").is_file()
    assert not (frame_dir / "base_depth.png").exists()
    assert not (frame_dir / "left_arm_depth.png").exists()
    assert not (ws / "runtime" / "wrist-snapshots").exists()

    for cam_name in ("base", "left_arm"):
        cam = obs["cameras"][cam_name]
        assert cam["geometry_validated"] is True
        assert cam["depth_available"] is False
        assert cam.get("registered", False) is False
        assert "depth_path" not in cam and "depth_scale_m" not in cam and "evr_snapshot_path" not in cam
    assert "k" in obs["cameras"]["left_arm"] and "camera_to_base" in obs["cameras"]["left_arm"]

    # Calibrated RGB rays still work for both host wrist and native base camera, with depth_available=False.
    wrist_ray, _ = backend.call("evo_camera_ray", {"observation_id": "obs-rgb-1", "camera": "left_arm", "pixel": [16.0, 12.0]})
    assert wrist_ray["origin"] == [0.5, 0.2, 0.8] and wrist_ray["depth_available"] is False
    base_ray, _ = backend.call("evo_camera_ray", {"observation_id": "obs-rgb-1", "camera": "base", "pixel": [16.0, 12.0]})
    assert base_ray["depth_available"] is False

    # Depth back-projection is strictly refused in rgb-only.
    with pytest.raises(EvoRefused, match="rgb-only"):
        backend.call("evo_pixel_to_position", {"observation_id": "obs-rgb-1", "camera": "left_arm", "pixels": [[16.0, 12.0]]})
    with pytest.raises(EvoRefused, match="rgb-only"):
        backend.call("evo_pixel_to_position", {"observation_id": "obs-rgb-1", "camera": "base", "pixels": [[16.0, 12.0]]})
