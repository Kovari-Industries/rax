"""Offline unit tests for rax.station-snapshot/1 capture, Station Shadow Check, and shared SDK helpers."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rax.harness.shadow_check import (
    SHADOW_CHECK_SCHEMA,
    load_station_snapshot,
    run_station_shadow_check,
)
from rax.operator import cli as operator_cli
from rax.operator import health
from rax.robots.evo_v3.contract import CAMERAS
from sdk.perception import fit_dominant_plane_multi, merge_per_hand_evidence
from sdk.policy_contract import PolicyBundle

REPO_ROOT = Path(__file__).resolve().parents[2]
FOLD_TOWEL_BUNDLE = REPO_ROOT / "tasks" / "fold_towel" / "policy"


def _render_tabletop_camera(
    *,
    width: int = 160,
    height: int = 120,
    fx: float = 140.0,
    fy: float = 140.0,
    cam_pos_base: tuple[float, float, float],
    look_at_base: tuple[float, float, float],
    table_z: float = 0.72,
    towel_xy: tuple[float, float, float, float] = (0.48, 0.74, -0.14, 0.14),
    towel_rgb: tuple[int, int, int] = (45, 95, 195),
    table_rgb: tuple[int, int, int] = (205, 195, 180),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize a calibrated RGB-D frame observing a flat table with a towel."""
    pos = np.asarray(cam_pos_base, dtype=np.float64)
    target = np.asarray(look_at_base, dtype=np.float64)
    z_axis = target - pos
    z_axis /= float(np.linalg.norm(z_axis))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(z_axis @ world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis /= float(np.linalg.norm(x_axis))
    y_axis = np.cross(z_axis, x_axis)
    rot = np.column_stack([x_axis, y_axis, z_axis])  # camera_to_base rotation

    cx, cy = width / 2.0, height / 2.0
    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_cam = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1)
    rays_base = rays_cam @ rot.T

    rgb = np.full((height, width, 3), table_rgb, dtype=np.uint8)
    depth_m = np.zeros((height, width), dtype=np.float64)
    valid = rays_base[..., 2] < -1e-4
    t_hit = np.zeros((height, width), dtype=np.float64)
    t_hit[valid] = (table_z - pos[2]) / rays_base[valid, 2]
    in_front = valid & (t_hit > 0.15) & (t_hit < 2.2)
    pts = pos.reshape(1, 1, 3) + t_hit[..., None] * rays_base
    x0, x1, y0, y1 = towel_xy
    on_towel = (
        in_front
        & (pts[..., 0] >= x0)
        & (pts[..., 0] <= x1)
        & (pts[..., 1] >= y0)
        & (pts[..., 1] <= y1)
    )
    t_towel = np.zeros_like(t_hit)
    t_towel[on_towel] = (table_z + 0.008 - pos[2]) / rays_base[on_towel, 2]
    t_final = np.where(on_towel, t_towel, t_hit)
    depth_m[in_front] = t_final[in_front]
    rgb[on_towel] = towel_rgb
    depth_u16 = np.clip(np.round(depth_m * 1000.0), 0, 65535).astype(np.uint16)

    t_mat = np.eye(4, dtype=np.float64)
    t_mat[:3, :3] = rot
    t_mat[:3, 3] = pos
    meta = {
        "width": width,
        "height": height,
        "depth_scale_m": 0.001,
        "intrinsics": [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
        "distortion_model": "plumb_bob",
        "camera_to_base": t_mat.tolist(),
    }
    return rgb, depth_u16, meta


class _SnapshotEvoClient:
    """Read-only mock Evo client supporting health snapshot capture."""

    def __init__(self, *, wrist_only: bool = True) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        joint_names = (
            [f"left_joint{i}" for i in range(1, 8)]
            + [f"right_joint{i}" for i in range(1, 8)]
            + ["left_finger_joint1", "right_finger_joint1", "carriage_joint", "neck_yaw_joint", "neck_pitch_joint"]
        )
        self.caps = {
            "robot": "evo-v3",
            "control": "exclusive_agent",
            "simulated": False,
            "depth": True,
            "depth_cameras": ["left_arm", "right_arm"] if wrist_only else ["base", "left_arm", "right_arm"],
            "scene": {"configured": False},
            "sam": {"configured": False},
            "workspace": {"min": [0.15, -0.75, 0.50], "max": [0.95, 0.75, 1.45]},
            "joint_limits": {
                name: {
                    "lower": -2.8,
                    "upper": 2.8,
                    "velocity": 0.075 if name.endswith("joint1") else 0.30,
                    "acceleration": 1.2,
                }
                for name in joint_names
            },
            "tools": [{"name": "evo_ik"}, {"name": "evo_move_body"}, {"name": "evo_move_pair"}, {"name": "evo_set_grip"}],
        }
        self.caps["joint_limits"]["left_finger_joint1"] = {"lower": -0.92, "upper": 0.02, "velocity": 0.6, "acceleration": 2.0}
        self.caps["joint_limits"]["right_finger_joint1"] = {"lower": -0.92, "upper": 0.02, "velocity": 0.6, "acceleration": 2.0}
        self.caps["joint_limits"]["carriage_joint"] = {"lower": 0.0, "upper": 0.70, "velocity": 0.10, "acceleration": 0.4}

        positions = {name: 0.0 for name in joint_names}
        positions["carriage_joint"] = 0.30
        positions["left_finger_joint1"] = -0.88
        positions["right_finger_joint1"] = -0.88
        self.status = {
            "armed": True,
            "feedback_fresh": True,
            "recording": True,
            "motion_blocked": False,
            "owner": None,
            "active_action": None,
            "retained_grips": {},
            "state": {"positions": positions, "velocities": {name: 0.0 for name in joint_names}, "fault": None},
        }
        self.fk = {
            "frame": "base_link",
            "poses": {
                "left_palm": {"position": [0.42, 0.24, 0.92], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]},
                "right_palm": {"position": [0.42, -0.24, 0.92], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]},
                "carriage_link": {"position": [0.0, 0.0, 0.30], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]},
            },
        }

        rgb_b, dep_b, meta_b = _render_tabletop_camera(cam_pos_base=(0.25, 0.0, 1.38), look_at_base=(0.60, 0.0, 0.72))
        rgb_l, dep_l, meta_l = _render_tabletop_camera(cam_pos_base=(0.30, 0.28, 1.15), look_at_base=(0.60, 0.02, 0.72))
        rgb_r, dep_r, meta_r = _render_tabletop_camera(cam_pos_base=(0.30, -0.28, 1.15), look_at_base=(0.60, -0.02, 0.72))

        self.cameras: dict[str, dict[str, Any]] = {}
        for idx, (cname, rgb, dep, meta) in enumerate(
            (("base", rgb_b, dep_b, meta_b), ("left_arm", rgb_l, dep_l, meta_l), ("right_arm", rgb_r, dep_r, meta_r))
        ):
            has_depth = cname in self.caps["depth_cameras"]
            calibrated = (cname != "base") if wrist_only else True
            ok_jpg, jpg_buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            assert ok_jpg
            entry: dict[str, Any] = {
                "width": meta["width"],
                "height": meta["height"],
                "capture_us": 1_000_000 + idx * 1_000,
                "geometry_validated": calibrated,
                "depth_available": has_depth,
                "jpeg": base64.b64encode(bytes(jpg_buf)).decode("ascii"),
            }
            if calibrated:
                entry["intrinsics"] = meta["intrinsics"]
                entry["distortion"] = meta["distortion"]
                entry["distortion_model"] = meta["distortion_model"]
                entry["camera_to_base"] = meta["camera_to_base"]
            if has_depth:
                ok_png, png_buf = cv2.imencode(".png", dep)
                assert ok_png
                entry["depth_png"] = base64.b64encode(bytes(png_buf)).decode("ascii")
                entry["depth_scale_m"] = meta["depth_scale_m"]
            self.cameras[cname] = entry

    def read(self, method: str, **params: Any) -> dict[str, Any]:
        self.calls.append((method, params))
        if method == "capabilities":
            return self.caps
        if method == "status":
            return self.status
        if method == "observe":
            return {"observation_id": "snap-01", "ok": True, "cameras": self.cameras, "errors": {}}
        if method == "fk":
            return self.fk
        if method == "pixel_to_position":
            return {"frame": "base_link", "points": [{"position": [0.60, 0.0, 0.72], "valid_fraction": 0.9, "spread_m": 0.002}]}
        if method == "camera_ray":
            return {"frame": "base_link", "direction": [0.0, 0.0, -1.0]}
        raise KeyError(method)


def _make_mini_bundle(bundle_dir: Path, body: str) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    code = (
        "from __future__ import annotations\n"
        "from sdk.policy_contract import PolicyStepResult\n\n"
        "def run_policy(ctx, parameters, *, execute=False, workspace=None, output_dir=None, bundle=None):\n"
        + body
    )
    policy_py = bundle_dir / "policy.py"
    policy_py.write_text(code, encoding="utf-8")
    meta = {
        "schema": "rax.policy-bundle/1",
        "task": "shadow_test",
        "status": "rehearsed",
        "entrypoint": "policy.py:run_policy",
        "parameters": {"probe_gain": 1.0},
        "source_hashes": {"policy.py": hashlib.sha256(policy_py.read_bytes()).hexdigest()},
        "provenance": {"origin": "unit_test"},
    }
    (bundle_dir / "policy.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    PolicyBundle.load(bundle_dir)
    return bundle_dir


def test_health_save_snapshot_writes_complete_station_snapshot(tmp_path):
    client = _SnapshotEvoClient(wrist_only=True)
    snap_dir = tmp_path / "station-snap"
    urdf_src = tmp_path / "hold.urdf"
    urdf_src.write_text("<robot name='evo_v3'/>\n", encoding="utf-8")
    backend_opts = {
        "fixed_sim_joints": ["carriage_joint"],
        "joint_bounds": {"left_joint1": [-1.5, 1.5]},
    }
    report = health.inspect(
        client,
        snap_dir,
        save_snapshot=True,
        backend_options_data=backend_opts,
        urdf_path=urdf_src,
    )
    assert report["ok"] is True, report
    assert Path(report["snapshot_path"]).is_file()
    for name in ("snapshot.json", "capabilities.json", "status.json", "observation.json", "fk.json", "backend_options.json", "robot.urdf"):
        assert (snap_dir / name).is_file(), f"missing {name}"
    for cam in CAMERAS:
        assert (snap_dir / f"{cam}.jpg").is_file()
    assert (snap_dir / "left_arm_depth.png").is_file()
    assert (snap_dir / "right_arm_depth.png").is_file()
    assert not (snap_dir / "base_depth.png").exists()

    snap = load_station_snapshot(snap_dir)
    assert snap["manifest"]["schema"] == "rax.station-snapshot/1"
    assert snap["capabilities"]["fixed_sim_joints"] == ["carriage_joint"]
    assert snap["observation"]["cameras"]["base"]["geometry_validated"] is False
    assert snap["observation"]["cameras"]["left_arm"]["path"] == "left_arm.jpg"
    assert snap["observation"]["cameras"]["left_arm"]["depth_path"] == "left_arm_depth.png"


def test_shadow_check_catches_fixed_sim_workspace_and_horizon_offline(tmp_path):
    client = _SnapshotEvoClient(wrist_only=True)
    snap_dir = tmp_path / "snap"
    health.inspect(
        client,
        snap_dir,
        save_snapshot=True,
        backend_options_data={"fixed_sim_joints": ["carriage_joint"]},
    )

    # 1. Fixed simulated joint violation caught cleanly before touching hardware.
    b_fixed = _make_mini_bundle(
        tmp_path / "b_fixed",
        "    ctx.value('evo_observe')\n"
        "    ctx.value('evo_preview', action={'kind': 'move_body', 'targets': {'carriage_joint': 0.45}})\n"
        "    return PolicyStepResult(step='done', ok=True)\n",
    )
    rep_fixed = run_station_shadow_check(b_fixed, snap_dir)
    assert rep_fixed["schema"] == SHADOW_CHECK_SCHEMA
    assert rep_fixed["ok"] is False
    assert any(i["category"] == "fixed_sim_joints" for i in rep_fixed["issues"]), rep_fixed

    # 2. Out-of-workspace palm target caught cleanly.
    b_ws = _make_mini_bundle(
        tmp_path / "b_ws",
        "    ctx.value('evo_observe')\n"
        "    ctx.value('evo_ik', frame='base_link', left={'position': [1.4, 0.2, 0.8], 'quaternion_xyzw': [0, 0, 0, 1]})\n"
        "    return PolicyStepResult(step='done', ok=True)\n",
    )
    rep_ws = run_station_shadow_check(b_ws, snap_dir)
    assert rep_ws["ok"] is False
    assert any(i["category"] == "workspace" for i in rep_ws["issues"]), rep_ws

    # 3. Preparation horizon > 29.9 s under supervised 0.075 rad/s joint1 cap caught cleanly.
    b_hor = _make_mini_bundle(
        tmp_path / "b_hor",
        "    ctx.value('evo_observe')\n"
        "    ctx.value('evo_preview', action={'kind': 'move_body', 'targets': {'left_joint1': 2.5}, 'speed_scale': 1.0})\n"
        "    return PolicyStepResult(step='done', ok=True)\n",
    )
    rep_hor = run_station_shadow_check(b_hor, snap_dir)
    assert rep_hor["ok"] is False
    assert any(i["category"] == "horizon" for i in rep_hor["issues"]), rep_hor

    # 4. Valid preview within constraints passes cleanly.
    b_ok = _make_mini_bundle(
        tmp_path / "b_ok",
        "    obs = ctx.value('evo_observe')\n"
        "    ctx.value('evo_preview', action={'kind': 'move_body', 'targets': {'left_joint1': 0.2}, 'speed_scale': 1.0})\n"
        "    return PolicyStepResult(step='preview_ok', ok=True, observation_ids=(obs['observation_id'],))\n",
    )
    rep_ok = run_station_shadow_check(b_ok, snap_dir)
    assert rep_ok["ok"] is True, rep_ok
    assert rep_ok["previews"] and rep_ok["previews"][0]["valid"] is True


def test_fold_towel_bundle_rejects_shadow_without_gripper_geometry(tmp_path, capsys):
    client = _SnapshotEvoClient(wrist_only=True)
    snap_dir = tmp_path / "wrist_snap"
    health.inspect(
        client,
        snap_dir,
        save_snapshot=True,
        backend_options_data={"fixed_sim_joints": ["carriage_joint"]},
    )

    # Run via scripts/rax check <bundle> --shadow <snap> --skip-lint --skip-types --json
    rc = operator_cli.main(
        [
            "check",
            str(FOLD_TOWEL_BUNDLE),
            "--shadow",
            str(snap_dir),
            "--skip-lint",
            "--skip-types",
            "--json",
        ]
    )
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False, payload
    assert payload["preflight"]["ok"] is True
    shadow = payload["shadow_check"]
    assert shadow["ok"] is False, shadow
    assert shadow["station_constraints"]["calibrated_cameras"] == ["left_arm", "right_arm"]
    assert shadow["station_constraints"]["fixed_sim_joints"] == ["carriage_joint"]
    assert "gripper_geometry_unavailable" in shadow["result"]["why"]
    assert not shadow["previews"]


def test_sdk_multi_camera_plane_and_per_hand_evidence_helpers():
    rng = np.random.default_rng(7)
    # Two wrist clouds on slightly tilted planes (> 3 deg apart) to trigger balanced normal averaging.
    x = rng.uniform(0.4, 0.8, size=400)
    y = rng.uniform(-0.3, 0.3, size=400)
    z_l = 0.72 + 0.03 * (x - 0.6)
    z_r = 0.72 - 0.03 * (x - 0.6)
    res = fit_dominant_plane_multi(
        {
            "left_arm": np.column_stack([x, y, z_l]),
            "right_arm": np.column_stack([x, y, z_r]),
        }
    )
    assert res["source"] == "rgbd_plane_fit_multi_balanced"
    assert res["normal"][2] > 0.999
    assert abs(res["origin"][2] - 0.72) < 0.005

    merged = merge_per_hand_evidence(
        {
            "left_arm": {0: {"index": 0, "ok": True, "lift_m": 0.04, "camera": "left_arm"}},
            "right_arm": {1: {"index": 1, "ok": True, "lift_m": 0.05, "camera": "right_arm"}},
        }
    )
    assert merged is not None
    assert merged["ok"] is True
    assert merged["camera"] == "left_arm+right_arm"
    assert [pt["index"] for pt in merged["points"]] == [0, 1]


def test_shadow_preview_returns_plan_points_and_sdk_enforces_joint_bounds(tmp_path):
    from rax.harness.shadow_check import StationShadowContext, load_station_snapshot
    from sdk.evo import Evo, is_approach_geometry_refusal

    client = _SnapshotEvoClient(wrist_only=True)
    snap_dir = tmp_path / "snap"
    health.inspect(
        client,
        snap_dir,
        save_snapshot=True,
        backend_options_data={"joint_bounds": {"left_joint6": [-0.8, 0.75]}},
    )
    ctx = StationShadowContext(load_station_snapshot(snap_dir), workspace=tmp_path)
    wp = {
        "midpoint": [0.55, 0.0, 0.80],
        "separation": [0.0, 0.24, 0.0],
        "left_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "right_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
    }
    action = {"kind": "move_pair", "frame": "base_link", "waypoints": [wp, wp, wp]}
    compact = ctx.value("evo_preview", action=action)
    full = ctx.value("evo_preview", action=action, include_trajectory=True)
    assert len(compact["plan"]["points"]) == 2
    assert len(full["plan"]["points"]) == 4
    assert full["plan"]["point_count"] == 4

    evo = Evo(ctx)
    ok, why = evo.preview_safe(action, joint_bounds={"left_joint6": [-0.8, 0.75]})
    assert ok and why == ""
    ok_bad, why_bad = evo.preview_safe(action, joint_bounds={"left_joint6": [0.2, 0.5]})
    assert not ok_bad and "joint_bounds: left_joint6" in why_bad
    assert is_approach_geometry_refusal(why_bad)

    ctx.value = lambda *args, **kw: compact
    ok, why = evo.preview_safe(action, joint_bounds={"left_joint6": [-0.8, 0.75]})
    assert not ok and "joint_bounds_unverified" in why


def test_shadow_preserves_advertised_dynamics_without_inventing_samples(tmp_path):
    from rax.harness.shadow_check import StationShadowContext

    folder = tmp_path / "snap"
    health.inspect(_SnapshotEvoClient(wrist_only=True), folder, save_snapshot=True)
    snap = load_station_snapshot(folder)
    snap["capabilities"]["tools"] = [{"name": "evo_dynamics", "description": "read sample"}]
    snap["dynamics"] = None
    ctx = StationShadowContext(snap, workspace=tmp_path)
    names = {t["name"] for t in ctx.value("evo_capabilities")["tools"]}
    assert "evo_dynamics" in names and "evo_set_impedance" not in names
    assert ctx.value("evo_dynamics", side="right")["micro_dynamics"]["error"]
