"""Unit tests for tabletop reprojection overlay, one-command pre-flight CLI, and live motion_blocked status."""
import fcntl
import json
from pathlib import Path

import cv2
import numpy as np
from rax.robots.evo_v3.run_binding import bind_evo_run
import pytest

from rax.operator import arming, cli as operator_cli
from rax.workspace.build import build
from rax.workspace.recipes import recipe_for
from rax.workspace.setup import Setup
from sdk import check as preflight_check
from sdk import perception


def _synthetic_intrinsics(w=160, h=120, f=160.0):
    return [f, 0.0, w / 2.0, 0.0, f, h / 2.0, 0.0, 0.0, 1.0]


def _save_frame(ws: Path, frame_id: str, obs_id: str, cam: str, bgr: np.ndarray, depth_u16: np.ndarray):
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
                "geometry_validated": True,
                "camera_to_base": {
                    "position": [0.0, 0.0, 0.5],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                },
            }
        },
    }
    (folder / "meta.json").write_text(json.dumps(meta))
    return meta


# ---------------------------------------------------------------------------
# 1. Pure-OpenCV 3D->2D tabletop geometry overlay (`sdk.perception`)
# ---------------------------------------------------------------------------

def test_render_table_geometry_overlay_and_cli_offline(tmp_path, capsys):
    bgr = np.full((120, 160, 3), 120, dtype=np.uint8)
    k = _synthetic_intrinsics(160, 120, 160.0)
    # Plane at camera z = 0.320 m with normal pointing toward camera (-Z).
    plane = {"origin": [0.0, 0.0, 0.320], "normal": [0.0, 0.0, -1.0], "mad_m": 0.0012}
    out_png = tmp_path / "overlay.png"
    res = perception.render_table_geometry_overlay(
        bgr,
        k=k,
        plane=plane,
        output_path=out_png,
        points_cam={
            "jaw_tip": [0.0, 0.0, 0.302],      # +18.0 mm above plane
            "cloth_corner": [0.02, 0.0, 0.319],  # +1.0 mm above plane
            "below_plane": [-0.02, 0.0, 0.325],  # -5.0 mm below plane
        },
        points_base={"fk_pad": [0.0, 0.0, 0.810]},  # base z=0.810 -> cam z=0.310 (+10.0 mm)
        camera_to_base={"position": [0.0, 0.0, 0.5], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]},
        waypoints_base=[[0.0, 0.0, 0.800], [0.02, 0.0, 0.815]],
    )
    assert res["ok"] is True
    assert out_png.is_file()
    rendered = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
    assert rendered is not None and rendered.shape == bgr.shape
    assert not np.array_equal(rendered, bgr)

    by_label = {p["label"]: p for p in res["points"]}
    assert by_label["jaw_tip"]["height_above_plane_mm"] == pytest.approx(18.0, abs=0.05)
    assert by_label["jaw_tip"]["uv"] == pytest.approx([80.0, 60.0], abs=0.5)
    assert by_label["cloth_corner"]["height_above_plane_mm"] == pytest.approx(1.0, abs=0.05)
    assert by_label["below_plane"]["height_above_plane_mm"] == pytest.approx(-5.0, abs=0.05)
    assert by_label["fk_pad"]["height_above_plane_mm"] == pytest.approx(10.0, abs=0.05)
    assert len(res["waypoints"]) == 2
    assert res["latency_ms"] < 250.0

    # CLI overlay subcommand works offline against saved workspace frames.
    ws = tmp_path / "ws"
    depth = np.full((120, 160), 320, dtype=np.uint16)
    depth[55:65, 75:85] = 304  # 16 mm raised patch around center pixel (80, 60)
    _save_frame(ws, "f0", "obs-ovl", "left_arm", bgr, depth)
    cli_png = ws / "output" / "check.png"

    def _no_socket():
        raise AssertionError("overlay should resolve saved workspace frames without opening socket")

    rc = perception.main(
        [
            "overlay",
            "--obs", "obs-ovl",
            "--camera", "left_arm",
            "--workspace", str(ws),
            "--output", str(cli_png),
            "--pixels", "jaw_tip:80,60", "table_ref:20,20",
            "--points-base", "fk_target:0.0,0.0,0.810",
            "--stride", "2",
        ],
        context_factory=_no_socket,
    )
    assert rc == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["ok"] is True and cli_png.is_file()
    cli_pts = {p["label"]: p for p in cli_res["points"]}
    assert cli_pts["jaw_tip"]["height_above_plane_mm"] == pytest.approx(16.0, abs=1.0)
    assert cli_pts["table_ref"]["height_above_plane_mm"] == pytest.approx(0.0, abs=1.0)
    assert cli_pts["fk_target"]["height_above_plane_mm"] == pytest.approx(10.0, abs=1.0)


def test_overlay_surfaces_plane_warnings_on_narrow_support(tmp_path):
    bgr = np.full((120, 160, 3), 120, dtype=np.uint8)
    k = _synthetic_intrinsics(160, 120, 160.0)
    narrow_plane = {
        "origin": [0.0, 0.0, 0.320],
        "normal": [0.0, 0.0, -1.0],
        "mad_m": 0.001,
        "span_major_m": 0.25,
        "span_minor_m": 0.03,
        "grazing_angle_deg": 12.0,
        "broad_support": False,
        "warnings": ["narrow_support", "grazing_angle"],
    }
    out_png = tmp_path / "narrow.png"
    res = perception.render_table_geometry_overlay(bgr, k=k, plane=narrow_plane, output_path=out_png)
    assert res["ok"] is True
    assert res["plane_warnings"] == ["narrow_support", "grazing_angle"]
    assert res["broad_support"] is False
    assert out_png.is_file()


# ---------------------------------------------------------------------------
# 2. One-command pre-flight check CLI (`sdk.check` + `scripts/rax check`)
# ---------------------------------------------------------------------------

def _make_clean_helper_dir(bdir: Path) -> Path:
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "helper.py").write_text(
        '"""Clean sample helper."""\n'
        "def run(ctx, parameters, *, execute=False):\n"
        '    obs = ctx.value("evo_observe")\n'
        '    return {"ok": bool(obs), "execute": execute, "keys": sorted(parameters)}\n'
    )
    (bdir / "calibration.json").write_text(
        json.dumps(
            {
                "table_normal": [0.0, 0.0, 1.0],
                "grasp_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                "camera_R_table": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "T_base_cam": [
                    [1.0, 0.0, 0.0, 0.25],
                    [0.0, 1.0, 0.0, -0.10],
                    [0.0, 0.0, 1.0, 0.55],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "k": [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
                "rest_pose": {
                    "left_joint2": 0.20,
                    "right_joint2": -0.45,
                    "left_finger_joint1": 0.0,
                    "carriage_joint": 0.25,
                },
                "joint_deltas": {"right_joint2": 0.50},  # ignored because parent is a delta dict
            }
        )
    )
    return bdir


def test_preflight_check_passes_clean_helper_and_via_rax_cli(tmp_path, capsys):
    bdir = _make_clean_helper_dir(tmp_path / "clean_helper")
    rc = preflight_check.main([str(bdir), "--skip-lint", "--skip-types", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["summary"]["failed"] == 0
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["syntax"]["ok"] is True
    assert by_name["paradigm"]["ok"] is True
    assert by_name["policy_hygiene"]["ok"] is True
    assert by_name["geometry"]["ok"] is True
    assert by_name["joint_limits"]["ok"] is True

    # Host `scripts/rax check` delegates cleanly to sdk.check.
    rc_host = operator_cli.main(["check", str(bdir), "--skip-lint", "--skip-types"])
    assert rc_host == 0
    out_text = capsys.readouterr().out
    assert "RAX PRE-FLIGHT CHECK: PASS" in out_text


def test_preflight_check_catches_geometry_limits_hygiene_and_paradigm(tmp_path):
    bdir = _make_clean_helper_dir(tmp_path / "broken_helper")

    # 1. Paradigm bypass import + contact-only impedance violation (evo_set_impedance paired with evo_probe_surface).
    (bdir / "helper.py").write_text(
        "import rclpy\n"
        'SOCK = "~/.local/evo/agent/agent.sock"\n'
        "def run(ctx):\n"
        '    ctx.value("evo_set_impedance", side="left", preset="compliant_surface")\n'
        '    ctx.value("evo_probe_surface", side="left", contact_in_palm_m=[0.0, 0.0, -0.04])\n'
    )
    # 2. Write bad calibration/geometry JSON (non-unit quat, reflection R, bad SE3, mirrored right_joint2, soft margin).
    bad_json = bdir / "calibration.json"
    bad_json.write_text(
        json.dumps(
            {
                "bad_quaternion_xyzw": [1.0, 1.0, 0.0, 0.0],
                "bad_normal": [0.0, 0.0, 2.0],
                "bad_rotation": [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "bad_transform": [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.5, 1.0],
                ],
                "k": [-100.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0],
                "targets": {
                    "right_joint2": 0.50,   # copied left angle -> exceeds right hard limit +0.20
                    "left_joint2": 1.39,    # within 0.015 rad of the v3 upper limit
                },
            }
        )
    )

    report = preflight_check.run_preflight_checks(
        [bdir],
        skip_lint=True,
        skip_types=True,
    )
    assert report["ok"] is False
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["paradigm"]["ok"] is False
    assert any("rclpy" in d for d in by_name["paradigm"]["details"])
    assert any(".local/evo/agent" in d for d in by_name["paradigm"]["details"])
    assert by_name["policy_hygiene"]["ok"] is False
    assert any("evo_set_impedance" in d for d in by_name["policy_hygiene"]["details"])
    assert by_name["geometry"]["ok"] is False
    assert len(by_name["geometry"]["details"]) >= 5
    assert by_name["joint_limits"]["ok"] is False
    assert any("right_joint2" in d and "hard limit" in d for d in by_name["joint_limits"]["details"])
    assert any("left_joint2" in d and "soft-limit margin" in d for d in by_name["joint_limits"]["details"])


def test_preflight_contact_only_impedance_respects_statement_order(tmp_path):
    # 1. Valid multi-phase helper: free-space move_eef + probe_surface, then confirmed-contact impedance + follow_path, then free-space withdraw.
    ok_py = tmp_path / "sequential_ok.py"
    ok_py.write_text(
        "def run(ctx, hover, gather_wps, withdraw):\n"
        "    ctx.value('evo_observe', include_images=False)\n"
        "    ctx.value('evo_move_eef', frame='base_link', left=hover)\n"
        "    ctx.value('evo_probe_surface', side='left', max_descent_m=0.05, contact_in_palm_m=[0.0, 0.0, -0.04])\n"
        "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface', valid_for_s=10.0)\n"
        "    ctx.value('evo_follow_path', frame='base_link', waypoints=gather_wps)\n"
        "    ctx.value('evo_move_eef', frame='base_link', left=withdraw)\n"
    )
    ok_rep = preflight_check.run_preflight_checks([ok_py], skip_lint=True, skip_types=True)
    assert ok_rep["ok"] is True, ok_rep

    # 2. Invalid bypass cases: free-space impedance before guarded_touchdown, nominal before probe,
    # unconfirmed hover follow_path / move_pair / move_body, and helper leaving impedance active.
    invalid_scripts = {
        "bad_touchdown.py": (
            "def run(ctx, evo, pose, plane, profile):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface', valid_for_s=10.0)\n"
            "    guarded_touchdown(evo, 'left', pose, [0, 0, 0, 1], plane, profile)\n"
        ),
        "nominal_before_probe.py": (
            "def run(ctx):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side='left', preset='nominal', valid_for_s=5.0)\n"
            "    ctx.value('evo_probe_surface', side='left', max_descent_m=0.05, contact_in_palm_m=[0.0, 0.0, -0.04])\n"
        ),
        "hover_follow_path.py": (
            "def run(ctx, wps):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface')\n"
            "    ctx.value('evo_follow_path', frame='base_link', waypoints=wps)\n"
        ),
        "withdraw_move_pair.py": (
            "def run(ctx, wps):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface')\n"
            "    ctx.value('evo_move_pair', frame='base_link', waypoints=wps)\n"
        ),
        "imp_before_move_body.py": (
            "def run(ctx, targets):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_probe_surface', side='left', contact_in_palm_m=[0.0, 0.0, -0.04])\n"
            "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface')\n"
            "    ctx.value('evo_move_body', targets=targets)\n"
        ),
        "dangling_helper_imp.py": (
            "def enable(ctx):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_probe_surface', side='left', contact_in_palm_m=[0.0, 0.0, -0.04])\n"
            "    ctx.value('evo_set_impedance', side='left', preset='compliant_surface')\n"
        ),
    }
    for fname, code in invalid_scripts.items():
        path = tmp_path / fname
        path.write_text(code)
        rep = preflight_check.run_preflight_checks([path], skip_lint=True, skip_types=True)
        assert rep["ok"] is False, f"{fname} should have been rejected"

    # 3. run_sequence & guarded_touchdown open-loop/hardcoded checks, observation ordering, and per-file scoping.
    open_seq = tmp_path / "open_seq.py"
    open_seq.write_text(
        "def run(evo):\n"
        "    evo.run_sequence([{'kind': 'move_body', 'targets': {'left_joint1': 0.1, 'left_joint2': 0.2}}])\n"
    )
    rep_seq = preflight_check.run_preflight_checks([open_seq], skip_lint=True, skip_types=True)
    assert rep_seq["ok"] is False
    seq_details = "\n".join({c["name"]: c for c in rep_seq["checks"]}["policy_hygiene"]["details"])
    assert "hardcoded literal joint targets" in seq_details and "open-loop motion" in seq_details

    open_td = tmp_path / "open_td.py"
    open_td.write_text(
        "def run(evo, plane, profile):\n"
        "    guarded_touchdown(evo, 'left', [0.5, 0.1, 0.7], [0, 0, 0, 1], plane, profile)\n"
    )
    rep_td = preflight_check.run_preflight_checks([open_td], skip_lint=True, skip_types=True)
    assert rep_td["ok"] is False
    td_details = "\n".join({c["name"]: c for c in rep_td["checks"]}["policy_hygiene"]["details"])
    assert "hardcoded literal 'palm_position'" in td_details and "open-loop motion" in td_details

    late_obs = tmp_path / "late_obs.py"
    late_obs.write_text(
        "def run(ctx, pose):\n"
        "    ctx.value('evo_move_eef', frame='base_link', left=pose)\n"
        "    ctx.value('evo_observe', include_images=False)\n"
    )
    assert preflight_check.run_preflight_checks([late_obs], skip_lint=True, skip_types=True)["ok"] is False

    # Cross-file isolation: an observation in sibling obs.py must not excuse open-loop move.py.
    pair_dir = tmp_path / "pair_scope"
    pair_dir.mkdir()
    (pair_dir / "obs.py").write_text("def check(ctx):\n    return ctx.value('evo_observe')\n")
    (pair_dir / "move.py").write_text("def go(ctx, targets):\n    return ctx.value('evo_move_body', targets=targets)\n")
    assert preflight_check.run_preflight_checks([pair_dir], skip_lint=True, skip_types=True)["ok"] is False


def test_preflight_check_live_limits_reads_evo_capabilities(tmp_path):
    cfg_json = tmp_path / "pose.json"
    cfg_json.write_text(json.dumps({"targets": {"left_joint1": 0.99}}))

    class _FakeCapsCtx:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def value(self, tool):
            assert tool == "evo_capabilities"
            return {
                "motion": {"arm_soft_limit_margin_rad": 0.02},
                "model": {"limits": {"left_joint1": {"lower": -1.0, "upper": 1.0}}},
            }

    report = preflight_check.run_preflight_checks(
        [cfg_json],
        live_limits=True,
        skip_lint=True,
        skip_types=True,
        context_factory=_FakeCapsCtx,
    )
    assert report["ok"] is False
    jl = {c["name"]: c for c in report["checks"]}["joint_limits"]
    assert jl["ok"] is False
    assert any("left_joint1" in d and "0.020 rad" in d for d in jl["details"])


def test_preflight_check_enforces_fixed_sim_joints_and_joint_bounds(tmp_path):
    ws = tmp_path / "agent-workspace"
    ws.mkdir()
    (ws / "MCP_CONTRACT.json").write_text(
        json.dumps(
            {
                "fixed_sim_joints": ["carriage_joint", "neck_pitch_joint"],
                "joint_bounds": {"left_joint1": [0.0, 0.35]},
            }
        )
    )
    sub = _make_clean_helper_dir(ws / "code" / "fold")
    (sub / "calibration.json").write_text(
        json.dumps({"targets": {"carriage_joint": 0.25, "left_joint1": 0.50}})
    )
    sub_report = preflight_check.run_preflight_checks([sub], skip_lint=True, skip_types=True)
    assert sub_report["ok"] is False
    sub_checks = {c["name"]: c for c in sub_report["checks"]}
    assert sub_checks["joint_limits"]["ok"] is False
    assert any("carriage_joint" in d and "fixed_sim_joints" in d for d in sub_checks["joint_limits"]["details"])
    assert any("left_joint1" in d and "configured joint_bounds" in d for d in sub_checks["joint_limits"]["details"])
    assert sub_checks["wrist_targets"]["status"] == "warn"
    assert any("without left_joint5" in d for d in sub_checks["wrist_targets"]["details"])


# ---------------------------------------------------------------------------
# 3. Host `rax status` & `rax health` live `motion_blocked` check
# ---------------------------------------------------------------------------

def test_arming_live_status_surfaces_motion_blocked_and_degrades_offline(tmp_path):
    evo_dir = tmp_path / "evo"
    evo_dir.mkdir(mode=0o700)
    evo_dir.chmod(0o700)
    run_dir = evo_dir / "motion-run-Ab12Cd"
    run_dir.mkdir(mode=0o700)
    run_dir.chmod(0o700)
    owner_file = run_dir / "owner"
    owner_file.write_bytes(b"evo")

    session_root = tmp_path / "20261207_fold_towel_demo"
    (session_root / "operator").mkdir(parents=True)
    (session_root / "operator-input.json").write_text(json.dumps({"robot": "evo-v3"}))

    with owner_file.open("rb") as lock_fh:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            bind_evo_run(session_root, evo_dir / "agent.sock", run_dir.name)
            arming.arm_evo_session(session_root)
            assert arming.read(session_root)["armed"] is True

            # 1. Evo latched motion_blocked=True -> status line MUST warn instead of saying ARMED.
            blocked_state = arming.read_live_status(
                session_root,
                status_reader=lambda _sock: {
                    "motion_run": run_dir.name,
                    "motion_blocked": True,
                    "armed": False,
                },
            )
            assert blocked_state["armed"] is False
            assert blocked_state["motion_blocked"] is True
            line_blocked = arming.format_status_line(
                session_root,
                status_reader=lambda _sock: {
                    "motion_run": run_dir.name,
                    "motion_blocked": True,
                    "armed": False,
                },
            )
            assert "MOTION_BLOCKED (restart Evo required)" in line_blocked
            assert session_root.name in line_blocked

            # 2. Healthy live Evo -> ARMED.
            line_ok = arming.format_status_line(
                session_root,
                status_reader=lambda _sock: {
                    "motion_run": run_dir.name,
                    "motion_blocked": False,
                    "armed": True,
                },
            )
            assert line_ok.startswith("ARMED")

            # 3. Socket unreachable -> graceful degradation to file state without raising.
            def _unreachable(_sock):
                raise ConnectionRefusedError("evo down")

            line_offline = arming.format_status_line(session_root, status_reader=_unreachable)
            assert line_offline.startswith("ARMED")
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)


def test_health_table_and_inspector_surface_motion_blocked():
    from rax.operator import health as mod

    class _BlockedClient:
        def read(self, method, **_kw):
            if method == "capabilities":
                return {
                    "robot": "evo-v3",
                    "control": "exclusive_agent",
                    "simulated": False,
                    "depth": False,
                    "depth_cameras": [],
                    "sam": {"configured": False},
                    "scene": {"configured": False},
                }
            if method == "status":
                return {
                    "armed": False,
                    "motion_blocked": True,
                    "feedback_fresh": True,
                    "recording": True,
                    "owner": None,
                    "active_action": None,
                    "state": {"positions": {"left_joint1": 0.0}},
                }
            if method == "observe":
                return {"observation_id": "o1", "cameras": {}, "ok": False, "errors": {}}
            raise AssertionError(method)

    report = mod.inspect(_BlockedClient())
    assert report["ok"] is False
    assert report["status"]["motion_blocked"] is True
    assert any("motion_blocked" in err for err in report["errors"])
    table = operator_cli.format_health_table(report)
    assert "MOTION_BLOCKED(restart_evo)" in table


# ---------------------------------------------------------------------------
# 4. Workspace prompt rendering (vision latency menu + api/check.py)
# ---------------------------------------------------------------------------

def test_workspace_renders_vision_latency_menu_conditionally_and_provisions_check(tmp_path):
    ws_on = tmp_path / "ws_on"
    build(recipe_for(), Setup("evo-v3", local_vision=True), ws_on)
    agents_on = (ws_on / "AGENTS.md").read_text()
    assert "local-vision/SKILL.md" in agents_on
    assert "vision_status" in agents_on
    assert "python -m api.check" in agents_on
    assert "camera-inspection/SKILL.md#check-the-overlay" in agents_on
    assert (ws_on / "api" / "check.py").is_file()
    assert (ws_on / ".agents" / "skills" / "local-vision" / "SKILL.md").is_file()

    ws_off = tmp_path / "ws_off"
    build(recipe_for(), Setup("evo-v3", local_vision=False), ws_off)
    agents_off = (ws_off / "AGENTS.md").read_text()
    assert "local-vision/SKILL.md" not in agents_off
    assert "vision_status" not in agents_off
    assert "vision_detect" not in agents_off
    assert "python -m api.check" in agents_off
    assert (ws_off / "api" / "check.py").is_file()
    assert not (ws_off / ".agents" / "skills" / "local-vision" / "SKILL.md").exists()
