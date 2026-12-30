"""Unit tests for the agent-facing `api.perception` CLI and host `scripts/rax` operator CLI."""
import base64
import json
from pathlib import Path
import struct
import subprocess
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rax.operator.learn import cmd_learn
from rax.operator.digest import build_digest
from rax.operator.capture import cmd_capture
from rax.operator import cli as operator_cli
from sdk import perception


def _synthetic_intrinsics(w=160, h=120, f=160.0):
    return [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]


def _textured_bgr(h=120, w=160, seed=5):
    rng = np.random.default_rng(seed)
    base = rng.integers(35, 220, size=(h, w, 3), dtype=np.uint8)
    yy, xx = np.indices((h, w), dtype=np.float32)
    pat = 35 * np.sin(2 * np.pi * xx / 16.0) * np.cos(2 * np.pi * yy / 14.0)
    img = np.clip(base.astype(np.float32) + pat[:, :, None], 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0.7)


def _save_workspace_frame(ws: Path, frame_id: str, obs_id: str, cam: str, bgr: np.ndarray, depth_u16: np.ndarray):
    folder = ws / "runtime" / "frames" / frame_id
    folder.mkdir(parents=True, exist_ok=True)
    rgb_file = folder / f"{cam}.jpg"
    depth_file = folder / f"{cam}_depth.png"
    assert cv2.imwrite(str(rgb_file), bgr)
    assert cv2.imwrite(str(depth_file), depth_u16)
    h, w = depth_u16.shape
    meta = {
        "observation_id": obs_id,
        "frame_id": frame_id,
        "cameras": {
            cam: {
                "width": w,
                "height": h,
                "capture_us": 1_700_000_000_000_000,
                "path": str(rgb_file.relative_to(ws)),
                "depth_path": str(depth_file.relative_to(ws)),
                "depth_scale_m": 0.001,
                "registered": True,
                "k": _synthetic_intrinsics(w, h),
                "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
            }
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    return meta


class _FakeCtx:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def value(self, tool, **kwargs):
        self.calls.append((tool, kwargs))
        handler = self.responses[tool]
        return handler(kwargs) if callable(handler) else handler


# ---------------------------------------------------------------------------
# 1. Agent-facing workspace perception CLI (`python -m api.perception ...`)
# ---------------------------------------------------------------------------

def test_agent_perception_cli_observe_and_project(capsys):
    fake_obs = {
        "observation_id": "obs-42",
        "frame_id": "frame-42",
        "cameras": {
            "base": {"width": 640, "height": 480, "capture_us": 100, "path": "runtime/frames/frame-42/base.jpg"},
            "left_arm": {"width": 640, "height": 480, "capture_us": 101, "path": "runtime/frames/frame-42/left_arm.jpg", "depth_path": "runtime/frames/frame-42/left_arm_depth.png"},
            "right_arm": {"width": 640, "height": 480, "capture_us": 102, "path": "runtime/frames/frame-42/right_arm.jpg"},
        },
        "errors": {},
    }
    ctx = _FakeCtx({
        "evo_observe": fake_obs,
        "evo_pixel_to_position": lambda kw: {
            "frame": "base_link",
            "points": [{"position": [0.5, 0.1, 0.02], "valid_fraction": 1.0, "spread_m": 0.001} for _ in kw["pixels"]],
        },
        "evo_camera_ray": lambda kw: {
            "frame": "base_link",
            "origin": [0.1, 0.0, 0.9],
            "direction": [0.0, 0.0, -1.0],
        },
    })

    # observe filtered to two cameras
    rc = perception.main(["observe", "--cameras", "base", "left_arm"], context_factory=lambda: ctx)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["observation_id"] == "obs-42"
    assert set(out["cameras"]) == {"base", "left_arm"}
    assert "images" not in out
    assert ctx.calls == [("evo_observe", {"include_images": False})]

    def call(tool, **arguments):
        assert (tool, arguments) == ("evo_observe", {"include_images": True})
        return {"content": [{"type": "text", "text": json.dumps(fake_obs)},
                            *[{"type": "image", "data": cam} for cam in fake_obs["cameras"]]]}

    ctx.call = call
    assert perception.main(["observe", "--include-images", "--cameras", "left_arm"], context_factory=lambda: ctx) == 0
    assert json.loads(capsys.readouterr().out)["images"] == [{"camera": "left_arm", "type": "image", "data": "left_arm"}]

    # project via evo_pixel_to_position
    rc = perception.main(
        ["project", "--obs", "obs-42", "--camera", "left_arm", "--pixels", "320,240", "400,260"],
        context_factory=lambda: ctx,
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "pixel_to_position" and len(out["points"]) == 2

    # project falls back to evo_camera_ray when pixel_to_position raises RuntimeError
    def _fail_depth(_):
        raise RuntimeError("depth unavailable on base camera")

    ctx.responses["evo_pixel_to_position"] = _fail_depth
    rc = perception.main(
        ["project", "--obs", "obs-42", "--camera", "base", "--pixels", "320,240"],
        context_factory=lambda: ctx,
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "camera_ray" and len(out["rays"]) == 1


def test_agent_perception_cli_plane_fit_and_diff_offline(tmp_path, capsys):
    ws = tmp_path / "agent-workspace"
    bgr0 = _textured_bgr(140, 180, seed=13)
    depth0 = np.full((140, 180), 320, dtype=np.uint16)  # 0.320 m flat plane
    _save_workspace_frame(ws, "f0", "obs-before", "left_arm", bgr0, depth0)

    # Create after frame with 2px camera shift + 7mm tent in lower active region
    bgr1 = bgr0.copy()
    depth1 = depth0.copy()
    bgr1[84:132, 30:150] = bgr0[80:128, 30:150]
    depth1[85:130, 40:140] = 313  # 7 mm rise
    shift = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, -1.0]], dtype=np.float32)
    bgr1 = cv2.warpAffine(bgr1, shift, (180, 140), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    depth1 = cv2.warpAffine(depth1, shift, (180, 140), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    _save_workspace_frame(ws, "f1", "obs-after", "left_arm", bgr1, depth1)

    def _no_socket():
        raise AssertionError("Should resolve locally cached frames without opening RAX_MCP_SOCKET")

    rc = perception.main(
        ["plane-fit", "--obs", "obs-before", "--camera", "left_arm", "--workspace", str(ws), "--stride", "2"],
        context_factory=_no_socket,
    )
    assert rc == 0
    plane = json.loads(capsys.readouterr().out)
    assert plane["ok"] is True
    assert plane["height_camera_above_plane_m"] == pytest.approx(0.320, abs=0.003)
    assert plane["mad_m"] < 0.002

    rc = perception.main(
        [
            "diff",
            "--before", "obs-before",
            "--after", "obs-after",
            "--camera", "left_arm",
            "--workspace", str(ws),
            "--target-uv", "90,135",
        ],
        context_factory=_no_socket,
    )
    assert rc == 0
    diff = json.loads(capsys.readouterr().out)
    assert diff["ok"] is True and diff["ecc_ok"] is True and diff["change_detected"] is True
    assert diff["delta_p99_mm"] >= 6.0


def test_agent_perception_cli_sam_and_dynamics(capsys):
    jac = np.zeros((6, 7), dtype=float)
    jac[:3, :3] = np.eye(3) * 0.4
    jac[3:, 3:6] = np.eye(3) * 0.5
    ctx = _FakeCtx({
        "evo_sam_segment": {"job_id": "sam-1"},
        "evo_sam_result": lambda kw: (
            {"state": "succeeded", "frame_count": 1, "result": {"prompt": "towel"}}
            if "frame_index" not in kw
            else {
                "state": "succeeded",
                "result": {"prompt": "towel"},
                "frame": {
                    "overlay": {"path": "runtime/sam/sam-1/overlay.png"},
                    "objects": [{"id": 1, "score": 0.94, "box": [10, 20, 100, 120], "mask": {"path": "runtime/sam/sam-1/mask-0.png"}}],
                },
            }
        ),
        "evo_capabilities": {"tools": [{"name": "evo_dynamics", "inputSchema": {"properties": {"side": {}}}}]},
        "evo_dynamics": {
            "frame": "base_link",
            "jacobian_6x7": jac.tolist(),
            "gravity_nm": [0.5, 1.2, 0.3, 0.8, 0.1, 0.05, 0.02],
            "wrench_base": [0.1, -0.2, -3.5, 0.0, 0.0, 0.0],
            "normal_force_n": 3.5,
        },
    })

    rc = perception.main(["sam", "--obs", "obs-1", "--camera", "base", "--prompt", "towel"], context_factory=lambda: ctx)
    assert rc == 0
    sam_out = json.loads(capsys.readouterr().out)
    assert sam_out["ok"] is True and sam_out["frames"][0]["object_count"] == 1

    rc = perception.main(["dynamics", "--side", "left"], context_factory=lambda: ctx)
    assert rc == 0
    dyn_out = json.loads(capsys.readouterr().out)
    assert dyn_out["ok"] is True and dyn_out["source"] == "evo_dynamics"
    assert dyn_out["normal_force_n"] == pytest.approx(3.5)
    assert len(dyn_out["stiffness_n_m"]) == 3 and len(dyn_out["sag_mm"]) == 3
    assert dyn_out["stiffness_source"] == "offline_estimate:jetson105_live_gains"
    assert dyn_out["sag_source"] == "offline_estimate:jetson105_live_gains"

    # When Evo provides native gravity_sag, stiffness, wrench, and gain provenance,
    # cli_dynamics passes them through directly without overwriting with hardcoded gains.
    live_ctx = _FakeCtx({
        "evo_capabilities": {"tools": [{"name": "evo_dynamics", "inputSchema": {"properties": {"side": {}}}}]},
        "evo_dynamics": {
            "frame": "base_link",
            "gain_source": "actuator_config",
            "geometry_gain_source": "last_transmitted_mit_frame",
            "telemetry_stamp_us": 1797540269900302,
            "control_modes": ["POS_FORCE", "POS_FORCE", "MIT", "MIT", "MIT", "MIT", "MIT"],
            "mit_kp": [None, None, 45.0, 80.0, 25.0, 200.0, 25.0],
            "mit_kd": [None, None, 4.0, 5.0, 1.2, 2.5, 0.9],
            "tau_ff_scale": [None, None, 0.43, 0.43, 0.5, 0.0, 0.62],
            "jacobian_6x7": jac.tolist(),
            "gravity_nm": [8.86, 0.05, -0.01, 3.05, 0.02, -0.10, -0.22],
            "gravity_sag": {"cartesian_mm": [-10.3346, -0.1121, -2.1402]},
            "translational_stiffness_diagonal": [26355.05, 3750.64, 647425.78],
            "external_wrench": {"wrench_base": [-51.46, 0.37, 203.18, -0.18, -2.29, -0.01]},
        },
    })
    rc = perception.main(["dynamics", "--side", "left"], context_factory=lambda: live_ctx)
    assert rc == 0
    live_out = json.loads(capsys.readouterr().out)
    assert live_out["sag_mm"] == [-10.335, -0.112, -2.14]
    assert live_out["stiffness_n_m"] == [26355.05, 3750.64, 647425.78]
    assert live_out["sag_source"] == "last_transmitted_mit_frame"
    assert live_out["stiffness_source"] == "last_transmitted_mit_frame"
    assert live_out["gain_source"] == "actuator_config"
    assert live_out["telemetry_stamp_us"] == 1797540269900302
    assert live_out["wrench_base"][:3] == [-51.46, 0.37, 203.18]


# ---------------------------------------------------------------------------
# 2. Host operator CLI (`scripts/rax` / `rax.operator.cli`)
# ---------------------------------------------------------------------------

def test_rax_cli_run_dry_run_interactive_and_policy(tmp_path, capsys):
    # Interactive default preset (sol) + allow-network
    rc = operator_cli.main(["run", "fold_towel", "--allow-network", "--dry-run"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["dry_run"] is True
    assert "--preset" in res["configure_cmd"] and "sol" in res["configure_cmd"]
    assert "--allow-network" in res["configure_cmd"]
    assert any("tasks/fold_towel/TASK.md" in arg for arg in res["configure_cmd"])

    # Compiled --policy mode
    bundle = tmp_path / "policy.json"
    bundle.write_text("{}")
    rc = operator_cli.main(["run", "fold_towel", "--policy", str(bundle), "--policy-execute", "--dry-run"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert "--run-policy" in res["start_cmd"] and "--policy-execute" in res["start_cmd"]

    # Built-in fold_towel task composed with a custom --goal
    rc = operator_cli.main(["run", "fold_towel", "--goal", "Verify the folded footprint", "--dry-run"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert any("tasks/fold_towel/TASK.md" in arg for arg in res["configure_cmd"])
    assert "--goal" in res["configure_cmd"]
    assert "Verify the folded footprint" in res["configure_cmd"]


def test_configure_session_composes_goal_with_base_fold_towel_task_file(tmp_path, monkeypatch):
    import subprocess
    import sys
    from rax.service.config import Configuration

    monkeypatch.setenv("RAX_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    project = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "rax.operator.configure",
            "--task",
            "fold_towel",
            "--task-file",
            str(project / "tasks" / "fold_towel" / "TASK.md"),
            "--goal",
            "Verify the folded footprint",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cfg_path = Path(proc.stdout.strip().splitlines()[-1])
    cfg = Configuration.load(cfg_path)
    assert cfg.task_description.startswith("## Mission goal\n\nVerify the folded footprint\n\n---\n\n")
    assert "# Fold a towel" in cfg.task_description
    assert "cloth-handling" in cfg.task_description


def test_rax_cli_learn_revise_between_full_loop(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("rax.operator.learn._validate_revised_policy", lambda *a, **kw: {"ok": True, "status": "passed"})
    session_root = tmp_path / "session-learn"
    session_root.mkdir()
    cfg_file = session_root / "operator-input.json"
    cfg_file.write_text("{}")
    policy_dir = tmp_path / "my_policy"
    policy_dir.mkdir()
    rest_file = tmp_path / "rest.json"
    rest_file.write_text(json.dumps({"left": {"left_joint1": 0.0}}))

    commands_seen = []
    park_calls = []

    def fake_runner(cmd, *, capture_output=False):
        commands_seen.append(list(cmd))
        if any("rax.operator.configure" in str(c) for c in cmd):
            return SimpleNamespace(returncode=0, stdout=str(cfg_file) + "\n", stderr="")
        if "--run-policy" in cmd:
            park_calls.append(cmd[cmd.index("--park-after-policy") + 1])
            # First trial fails (rc=1), second trial succeeds (rc=0)
            policy_runs = sum(1 for c in commands_seen if "--run-policy" in c)
            run_dir = session_root / "policy-runs" / f"run-{policy_runs}"
            run_dir.mkdir(parents=True, exist_ok=True)
            run_dir.with_suffix(".park.json").write_text(json.dumps({"parked": True}))
            (run_dir / "result.json").write_text(json.dumps({"ok": policy_runs >= 2, "episodes_completed": 1}))
            return SimpleNamespace(returncode=0 if policy_runs >= 2 else 1, stdout="", stderr="")
        if "--resume" in cmd:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    args = operator_cli.build_parser().parse_args([
        "learn", "fold_towel",
        "--trials", "2",
        "--mode", "revise-between",
        "--reset-mode", "auto",
        "--preset", "neon",
        "--allow-network",
        "--max-trial-min", "12",
        "--thermal-trip-c", "58",
        "--policy", str(policy_dir),
        "--policy-execute", "--rest-targets", str(rest_file),
    ])
    summary = cmd_learn(
        args,
        runner=fake_runner,
    )
    assert summary["ok"] is True
    assert summary["trials_completed"] == 2 and summary["trials_passed"] == 1
    assert summary["agent_limits"]["attempt_seconds"] == 720
    assert summary["agent_limits"]["thermal_trip_c"] == 58.0
    trials = [cmd for cmd in commands_seen if "--run-policy" in cmd]
    assert ["--resume" in cmd for cmd in trials] == [False, True]
    assert len(park_calls) == 2
    # Trial 1 triggered a between-trial revision; Trial 2 passed so no revision after it.
    assert summary["trials"][0]["revision"] is not None
    assert summary["trials"][1]["revision"] is None
    assert (session_root / "learn-summary.json").is_file()
    assert any("--resume" in cmd and "--non-interactive" in cmd for cmd in commands_seen)


def test_rax_cli_capture_reference_with_host_wrists(tmp_path):
    # Create synthetic host EVR1 file for left wrist
    evr_path = tmp_path / "left.evr"
    w, h = 8, 6
    meta = {
        "serial": "SN-L",
        "registered": True,
        "width": w,
        "height": h,
        "depth_scale_m": 0.001,
        "capture_ns": time.monotonic_ns() - 2_000_000,
        "sequence": 1,
        "color_us": 100,
        "depth_us": 100,
    }
    mb = json.dumps(meta).encode()
    yuy2 = np.full((h, w, 2), 128, dtype=np.uint8)
    depth = np.full((h, w), 300, dtype="<u2")
    evr_path.write_bytes(struct.pack("<4I", 0x31525645, len(mb), yuy2.nbytes, depth.nbytes) + mb + yuy2.tobytes() + depth.tobytes())

    wrist_cfg = tmp_path / "wrists.json"
    wrist_cfg.write_text(json.dumps({"left": {"file": str(evr_path), "serial": "SN-L"}}))

    head_ok, head_jpg = cv2.imencode(".jpg", np.full((h, w, 3), 180, dtype=np.uint8))
    assert head_ok

    class FakeReader:
        def read(self, method):
            assert method == "observe"
            return {
                "observation_id": "cap-obs-1",
                "cameras": {
                    "base": {
                        "width": w,
                        "height": h,
                        "capture_us": time.time_ns() // 1000,
                        "jpeg": base64.b64encode(bytes(head_jpg)).decode("ascii"),
                    }
                },
            }

    args = operator_cli.build_parser().parse_args([
        "capture", "fold_towel",
        "--name", "goal_check",
        "--cameras", "base", "left_arm",
        "--wrist-captures", str(wrist_cfg),
    ])
    res = cmd_capture(args, client=FakeReader(), project_root=tmp_path)
    assert res["ok"] is True
    ref_dir = tmp_path / "tasks" / "fold_towel" / "references"
    assert (ref_dir / "goal_check.jpg").is_file()
    assert (ref_dir / "goal_check_left_arm.jpg").is_file()
    assert (ref_dir / "goal_check_left_arm_depth.png").is_file()
    assert (ref_dir / "goal_check.meta.json").is_file()


def test_rax_cli_digest_health_and_passthroughs(tmp_path, capsys):
    # Build synthetic session with 2 RGB-D frames, failure.json, and sensors.jsonl
    session_dir = tmp_path / "sess"
    ws = session_dir / "agent-workspace"
    bgr0 = _textured_bgr(120, 160, seed=21)
    d0 = np.full((120, 160), 300, dtype=np.uint16)
    _save_workspace_frame(ws, "f0", "obs-0", "left_arm", bgr0, d0)
    time.sleep(0.02)
    bgr1 = bgr0.copy()
    d1 = d0.copy()
    d1[70:110, 40:120] = 292  # 8 mm rise
    _save_workspace_frame(ws, "f1", "obs-1", "left_arm", bgr1, d1)
    fb_dir = session_dir / "failure-bundle"
    fb_dir.mkdir(parents=True)
    (fb_dir / "failure.json").write_text(json.dumps({"step": "grasp", "error": "slip"}))
    (session_dir / "sensors.jsonl").write_text(
        json.dumps({"effort": {"left_joint1": 1.25, "left_joint4": -2.4}}) + "\n"
    )

    dig = build_digest(session_dir)
    assert dig["ok"] is True
    assert dig["frame_count"] == 2
    assert dig["ecc_diff"]["valid"] is True and dig["ecc_diff"]["change_detected"] is True
    assert dig["telemetry"]["sensors"]["peak_abs_effort_nm"]["left_joint4"] == pytest.approx(2.4)
    assert Path(dig["preview_image"]).is_file()
    assert Path(dig["digest_path"]).is_file()

    # Health table formatting + passthrough delegation
    sample_health = {
        "ok": True,
        "errors": [],
        "status": {"armed": False, "feedback_fresh": True, "recording": True, "joint_count": 16},
        "capabilities": {"robot": "evo-v3", "simulated": False},
        "capture_skew_ms": 4.2,
        "cameras": {
            "base": {"geometry_validated": True, "depth_available": False, "capture_us": 100},
            "left_arm": {"geometry_validated": True, "depth_available": True, "nonzero_fraction": 0.91, "median_depth_m": 0.34, "capture_us": 104},
        },
    }
    table = operator_cli.format_health_table(sample_health)
    assert "EVO HEALTH: OK" in table and "left_arm" in table and "91.0%" in table

    seen = []

    def stub_runner(cmd, *, capture_output=False):
        seen.append(cmd)
        if any("rax.operator.health" in str(c) for c in cmd):
            return SimpleNamespace(returncode=0, stdout=json.dumps(sample_health), stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    assert operator_cli.main(["health"], runner=stub_runner) == 0
    assert "EVO HEALTH: OK" in capsys.readouterr().out
    opts_file = tmp_path / "backend-options.json"
    opts_file.write_text("{}")
    assert operator_cli.main(["health", "--backend-options", str(opts_file)], runner=stub_runner) == 0
    assert "--backend-options" in seen[-1] and str(opts_file) in seen[-1]
    assert "EVO HEALTH: OK" in capsys.readouterr().out
    assert operator_cli.main(["status"], runner=stub_runner) == 0
    assert "rax.operator.controls" in seen[-1] and "status" in seen[-1]
    assert operator_cli.main(["ship", "--dry-run"], runner=stub_runner) == 0
    assert "rax.operator.controls" in seen[-1] and seen[-1][-2:] == ["ship", "--dry-run"]
    assert operator_cli.main(["start", "--config", str(tmp_path / "operator-input.json")], runner=stub_runner) == 0
    assert "rax.harness.session_launcher" in seen[-1] and "--config" in seen[-1]
    assert operator_cli.main(["dashboard", "--port", "9000"], runner=stub_runner) == 0
    assert "rax.dashboard.server" in seen[-1] and "--port" in seen[-1]


def test_rax_cli_run_preflights_required_wrist_captures(tmp_path):
    left_file = tmp_path / "shm-left" / "capture"
    opts_file = tmp_path / "backend-options.json"
    opts_file.write_text(json.dumps({
        "wrist_captures": {
            "left": {"file": str(left_file), "serial": "SN-L"},
            "required": True,
        }
    }))

    calls = []

    def stub_runner(cmd, *, capture_output=False):
        calls.append(cmd)
        if "rax.operator.configure" in cmd:
            cfg = tmp_path / "operator-input.json"
            cfg.write_text("{}")
            return SimpleNamespace(returncode=0, stdout=str(cfg) + "\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    # Missing required snapshot fails immediately before configure_session/start_session.
    args = operator_cli.build_parser().parse_args(["run", "fold_towel", "--backend-options", str(opts_file)])
    with pytest.raises(RuntimeError, match="Required host wrist RGB-D capture preflight failed"):
        operator_cli.cmd_run(args, runner=stub_runner, project_root=tmp_path)
    assert calls == []

    # --dry-run and --prepare-only bypass live host snapshot preflight.
    dry_args = operator_cli.build_parser().parse_args([
        "run", "fold_towel", "--backend-options", str(opts_file), "--dry-run",
    ])
    assert operator_cli.cmd_run(dry_args, runner=stub_runner, project_root=tmp_path)["dry_run"] is True

    prep_args = operator_cli.build_parser().parse_args([
        "run", "fold_towel", "--backend-options", str(opts_file), "--prepare-only",
    ])
    assert operator_cli.cmd_run(prep_args, runner=stub_runner, project_root=tmp_path)["ok"] is True
    assert len(calls) == 2

    # Once a fresh valid EVR1 snapshot exists, live run proceeds normally.
    left_file.parent.mkdir(parents=True)
    w, h = 8, 6
    meta = {
        "serial": "SN-L",
        "registered": True,
        "width": w,
        "height": h,
        "depth_scale_m": 0.001,
        "capture_ns": time.monotonic_ns() - 2_000_000,
        "sequence": 1,
        "color_us": 100,
        "depth_us": 100,
    }
    mb = json.dumps(meta).encode()
    yuy2 = np.full((h, w, 2), 128, dtype=np.uint8)
    depth = np.full((h, w), 300, dtype="<u2")
    left_file.write_bytes(
        struct.pack("<4I", 0x31525645, len(mb), yuy2.nbytes, depth.nbytes) + mb + yuy2.tobytes() + depth.tobytes()
    )
    calls.clear()
    res = operator_cli.cmd_run(args, runner=stub_runner, project_root=tmp_path)
    assert res["ok"] is True and len(calls) == 2


def test_scripts_rax_wrapper_help_smoke():
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [str(repo_root / "scripts" / "rax"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for cmd in ("run", "learn", "configure", "start", "capture", "digest", "health", "arm", "disarm", "ship", "dashboard"):
        assert cmd in proc.stdout


def test_operator_controls_requests_reply_and_configure_subcommand(tmp_path, monkeypatch, capsys):
    from rax.operator import controls
    from rax.service import requests as operator_requests

    monkeypatch.setenv("RAX_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    assert operator_cli.main([
        "configure",
        "--task", "inspect",
        "--task-text", "Check status.",
        "--robot", "evo-v3",
    ]) == 0
    cfg_path = Path(capsys.readouterr().out.strip().splitlines()[-1])
    assert cfg_path.is_file()
    session_root = cfg_path.parent

    req = operator_requests.open_request(session_root, "help", "Confirm table is clear.")
    assert controls.main(["requests"]) == 0
    assert "Confirm table is clear." in capsys.readouterr().out

    assert controls.main(["reply", "Table", "is", "clear."]) == 0
    assert req["id"] in capsys.readouterr().out
    assert operator_requests.pending(session_root) == []

    assert controls.main(["status"]) == 0
    assert session_root.name in capsys.readouterr().out


def test_policy_contract_rehash_cli_and_sdk_station_helpers(tmp_path, capsys):
    from sdk import evo as evo_sdk
    from sdk.policy_contract import PolicyBundle, file_sha256, main as contract_main, rehash_bundle

    bdir = tmp_path / "demo_policy"
    bdir.mkdir()
    pol_py = bdir / "policy.py"
    pol_py.write_text("def run(ctx, parameters):\n    return {'ok': True}\n", encoding="utf-8")
    manifest = {
        "schema": "rax.policy-bundle/1",
        "task": "demo",
        "status": "draft",
        "entrypoint": "policy.py:run",
        "parameters": {"k": 1},
        "provenance": {"origin": "test"},
        "source_hashes": {"policy.py": file_sha256(pol_py)},
    }
    (bdir / "policy.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Mutate policy.py so hash becomes stale, then refresh via CLI.
    pol_py.write_text("def run(ctx, parameters):\n    return {'ok': bool(parameters.get('k'))}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        PolicyBundle.load(bdir).verify_sources()

    assert contract_main(["rehash", str(bdir)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and "policy.py" in out["updated"]
    assert PolicyBundle.load(bdir).verify_sources()["policy.py"] == file_sha256(pol_py)
    assert rehash_bundle(bdir)["updated"] == []

    # Verify new sdk.evo helpers.
    assert evo_sdk.check_station_ready({"feedback_fresh": True, "armed": True, "motion_blocked": False, "state": {"fault": None}, "active_action": None}) is None
    assert evo_sdk.check_station_ready({"feedback_fresh": True, "armed": False, "motion_blocked": False}) == "robot_not_armed"
    assert evo_sdk.extract_workspace_xy({"workspace": {"frame": "base_link", "min": [0.1, -0.5, 0.2], "max": [0.9, 0.5, 1.2]}}) == ((0.1, 0.9), (-0.5, 0.5))
    assert evo_sdk.station_supports_tool({"tools": [{"name": "evo_ik"}]}, "evo_ik") is True


def test_digest_keyframe_overlays_and_learn_triggers_on_gate_bypassed_and_always_revise(tmp_path, monkeypatch):
    monkeypatch.setattr("rax.operator.learn._validate_revised_policy", lambda *a, **kw: {"ok": True, "status": "passed"})
    # 1. Verify build_digest renders observe/hover/post_lift/post_fold overlays and summarizes trace.json.
    trial_dir = tmp_path / "trial_evidence"
    ws = trial_dir / "agent-workspace"
    bgr = _textured_bgr(120, 160, seed=7)
    depth = np.full((120, 160), 400, dtype=np.uint16)
    _save_workspace_frame(ws, "f0", "obs-0", "left_arm", bgr, depth)
    # Inject calibrated camera_to_base so 3D grasp projection draws onto the keyframe.
    meta0_path = ws / "runtime" / "frames" / "f0" / "meta.json"
    meta0 = json.loads(meta0_path.read_text())
    meta0["cameras"]["left_arm"]["camera_to_base"] = [
        [1.0, 0.0, 0.0, 0.50],
        [0.0, -1.0, 0.0, 0.00],
        [0.0, 0.0, -1.0, 1.05],
        [0.0, 0.0, 0.0, 1.0],
    ]
    meta0_path.write_text(json.dumps(meta0))
    time.sleep(0.02)
    _save_workspace_frame(ws, "f1", "obs-1", "left_arm", bgr, depth)
    meta1_path = ws / "runtime" / "frames" / "f1" / "meta.json"
    meta1 = json.loads(meta1_path.read_text())
    meta1["cameras"]["left_arm"]["camera_to_base"] = meta0["cameras"]["left_arm"]["camera_to_base"]
    meta1_path.write_text(json.dumps(meta1))

    trace_payload = {
        "measured": {"mode": "fold1_only", "fold1_verification": {"ok": False, "area_ratio": 0.95}},
        "trace": [
            {
                "event": "keyframe", "tag": "observe", "observation_id": "obs-0",
                "corners_base": {
                    "near_left": [0.45, 0.10, 0.65], "near_right": [0.45, -0.10, 0.65],
                    "far_right": [0.60, -0.10, 0.65], "far_left": [0.60, 0.10, 0.65],
                },
                "planned_grasps": {"left": [0.45, 0.07, 0.65], "right": [0.45, -0.07, 0.65]},
                "planned_receives": {"left": [0.60, 0.07, 0.65], "right": [0.60, -0.07, 0.65]},
            },
            {
                "event": "keyframe", "tag": "fold1_pickup_approach_gather_hover", "stage": "fold1_pickup_approach_gather",
                "observation_id": "obs-1",
                "planned_grasps": {"left": [0.45, 0.07, 0.65], "right": [0.45, -0.07, 0.65]},
            },
            {
                "event": "hover_refine", "stage": "fold1_pickup_approach_gather", "applied": True,
                "sides": {"left": {"applied": True, "delta_t_mm": 12.0, "delta_z_mm": 4.0, "delta_base": [0.012, 0.0, 0.004]}},
            },
            {"event": "keyframe", "tag": "fold1_pickup_post_lift", "observation_id": "obs-1"},
            {"event": "proof_lift", "stage": "fold1_pickup", "ok": False, "reason": "insufficient_rgbd_cloth_evidence"},
            {"event": "gate_bypassed", "gate": "proof_lift", "stage": "fold1_pickup", "reason": "insufficient_rgbd_cloth_evidence"},
            {
                "event": "laydown_check", "reason": "completed", "left_error_m": 0.012, "right_error_m": 0.015,
                "left_planned_palm": [0.55, 0.1, 0.72], "left_actual_palm": [0.54, 0.1, 0.72],
            },
            {"event": "keyframe", "tag": "post_fold1", "observation_id": "obs-1"},
        ],
    }
    ep_dir = trial_dir / "episode-001"
    ep_dir.mkdir(parents=True)
    (ep_dir / "trace.json").write_text(json.dumps(trace_payload))
    (trial_dir / "result.json").write_text(json.dumps({"ok": True, "episodes_completed": 1}))

    dig = build_digest(trial_dir)
    assert dig["ok"] is True
    assert "post_fold" not in dig["keyframes"]
    for kname in ("observe_overlay", "hover_closeup", "post_lift", "post_fold1"):
        assert kname in dig["keyframes"] and Path(dig["keyframes"][kname]).is_file()
    ts = dig["trace_summary"]
    assert ts["goal_achieved"] is False
    assert len(ts["gate_bypassed"]) == 1 and ts["gate_bypassed"][0]["gate"] == "proof_lift"
    assert ts["first_divergence"]["source"] == "proof_lift"
    assert len(ts["planned_vs_actual_palms"]) == 1
    assert len(ts["hover_refinements"]) == 1

    # 2. Verify learn --mode revise-between wakes LLM when ok=True but gate_bypassed is non-empty!
    session_root = tmp_path / "sess_bypass"
    session_root.mkdir()
    cfg_file = session_root / "operator-input.json"
    cfg_file.write_text("{}")
    policy_dir = tmp_path / "pol_bypass"
    policy_dir.mkdir()
    rev_prompts: list[str] = []

    def bypass_runner(cmd, *, capture_output=False):
        if any("rax.operator.configure" in str(c) for c in cmd):
            return SimpleNamespace(returncode=0, stdout=str(cfg_file) + "\n", stderr="")
        if "--run-policy" in cmd:
            run_idx = len([p for p in (session_root / "policy-runs").glob("run-*")]) + 1 if (session_root / "policy-runs").exists() else 1
            run_dir = session_root / "policy-runs" / f"run-{run_idx}"
            (run_dir / "episode-001").mkdir(parents=True, exist_ok=True)
            (run_dir / "result.json").write_text(json.dumps({"ok": True, "episodes_completed": 1}))
            # Trial 1 bypasses proof_lift (bring-up ok=True, goal_achieved=False); Trial 2 achieves goal.
            tr = {"measured": {"mode": "fold1_only"}, "trace": [{"event": "gate_bypassed", "gate": "proof_lift", "stage": "fold1", "reason": "missed"}]} if run_idx == 1 else {"measured": {"mode": "fold1_only", "execute": True, "fold1_verification": {"ok": True}}, "trace": []}
            (run_dir / "episode-001" / "trace.json").write_text(json.dumps(tr))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if "--revision" in cmd:
            rev_prompts.append(cmd[cmd.index("--exec-prompt") + 1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    args = operator_cli.build_parser().parse_args([
        "learn", "fold_towel", "--trials", "2", "--mode", "revise-between",
        "--policy", str(policy_dir), "--stop-on-success",
    ])
    summary = cmd_learn(args, runner=bypass_runner)
    assert summary["trials_completed"] == 2
    assert summary["trials"][0]["ok"] is True and summary["trials"][0]["goal_achieved"] is False
    assert summary["trials"][0]["revision"] is not None
    assert "api.policy_contract rehash" in rev_prompts[0]
    assert "api.check" in rev_prompts[0]
    assert "proof_lift" in rev_prompts[0]
    assert summary["trials"][1]["goal_achieved"] is True and summary["trials"][1]["revision"] is None

    # 3. Verify --always-revise wakes LLM even when Trial 1 is fully ok + goal_achieved.
    session_root2 = tmp_path / "sess_always"
    session_root2.mkdir()
    cfg_file2 = session_root2 / "operator-input.json"
    cfg_file2.write_text("{}")
    always_revs = {"n": 0}

    def always_runner(cmd, *, capture_output=False):
        if any("rax.operator.configure" in str(c) for c in cmd):
            return SimpleNamespace(returncode=0, stdout=str(cfg_file2) + "\n", stderr="")
        if "--run-policy" in cmd:
            run_idx = len([p for p in (session_root2 / "policy-runs").glob("run-*")]) + 1 if (session_root2 / "policy-runs").exists() else 1
            run_dir = session_root2 / "policy-runs" / f"run-{run_idx}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "result.json").write_text(json.dumps({"ok": True, "episodes_completed": 1}))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if "--revision" in cmd:
            always_revs["n"] += 1
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    args_always = operator_cli.build_parser().parse_args([
        "learn", "fold_towel", "--trials", "2", "--mode", "revise-between",
        "--policy", str(policy_dir), "--always-revise", "--stop-on-success",
    ])
    summary2 = cmd_learn(args_always, runner=always_runner)
    assert summary2["trials_completed"] == 2 and always_revs["n"] == 1
    assert summary2["always_revise"] is True


def test_cli_rejects_empty_and_directory_backend_options(tmp_path, capsys):
    from rax.operator import configure as operator_configure
    from rax.operator.learn import cmd_learn

    # Empty string (e.g. unset $BACKEND_OPTS) fails at parse time instead of becoming Path('.').
    with pytest.raises(SystemExit) as exc:
        operator_cli.build_parser().parse_args([
            "learn", "fold_towel", "--trials", "1", "--backend-options", "",
        ])
    assert exc.value.code == 2
    assert "cannot be empty" in capsys.readouterr().err

    # Passing a directory fails with a clear message instead of IsADirectoryError.
    with pytest.raises(SystemExit) as exc2:
        operator_configure.main([
            "--task", "fold_towel", "--backend-options", str(tmp_path),
        ])
    assert exc2.value.code == 2
    assert "expected a JSON file, got directory" in capsys.readouterr().err

    args_dir = operator_cli.build_parser().parse_args([
        "learn", "fold_towel", "--trials", "1", "--backend-options", str(tmp_path),
    ])
    with pytest.raises(ValueError, match="expected a JSON file, got directory"):
        cmd_learn(args_dir)
