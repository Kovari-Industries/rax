"""Offline tests for MappingRuntime, EvoV4Backend mapping routing, and Frontend preview gates."""
import base64
import json
import struct
import threading
from types import SimpleNamespace
import zlib

import pytest

from rax.robots.evo_v4.backend import BY_NAME, EvoV4Backend, validate_value
from rax.robots.evo_v4.mapping import MappingRuntime
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.service.session import Session


def _minimal_png() -> bytes:
    """Create a valid 2x2 RGB PNG without external libraries."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\xff\xff\x00\x00\x00\x00\xff\x00\x00\x00\x00\xff"
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _runtime(tmp_path, step, *, stopped=True, drive=None):
    calls = []
    root = tmp_path / "session"
    (root / "agent-workspace").mkdir(parents=True, exist_ok=True)
    backend = SimpleNamespace(
        _stop=threading.Event(),
        _failure=None,
        config=SimpleNamespace(root=root),
    )

    def rpc(method, params, **kwargs):
        calls.append((method, params))
        if method == "drive":
            if drive:
                drive()
            return {"state": "accepted", "action_id": "pulse-1"}
        if method == "hold":
            return {"state": "accepted", "action_id": "stop-1"}
        if method == "action_status":
            return {
                "state": "succeeded",
                "physical_stop_verified": stopped,
                "final_state": {"source_us": 456789},
            }
        raise AssertionError(method)

    backend._rpc = rpc
    worker = MappingRuntime(backend)

    def local(method, params, timeout=2.0):
        del timeout
        if method == "begin":
            return {"goal_id": "map-goal-1"}
        if method == "abort":
            return {"aborted": True}
        if method == "step":
            return step(params)
        raise AssertionError(method)

    worker.rpc = local
    return worker, calls


def _finish(worker, ident):
    worker._thread.join(timeout=2)
    assert not worker._thread.is_alive()
    return worker.result(ident)


def test_mapping_tool_schemas_enforce_oneof_and_strict_fields():
    validate_value({"include_png": True, "planned_path": [[0.0, 0.0], [1.0, 0.5]]}, BY_NAME["rax_map_state"]["inputSchema"])
    validate_value({"goal": [1.0, 2.0]}, BY_NAME["rax_map_plan"]["inputSchema"])
    validate_value({"frontier_id": "f0"}, BY_NAME["rax_map_plan"]["inputSchema"])
    validate_value({"delta": [0.5, 0.0, 0.0]}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"waypoints": [[1.0, 0.0]], "final_yaw_rad": 0.0}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"name": "lab_room_1"}, BY_NAME["rax_map_export"]["inputSchema"])

    for tool, bad in [
        ("rax_map_plan", {}),
        ("rax_map_plan", {"goal": [1.0, 0.0], "frontier_id": "f0"}),
        ("rax_map_move", {}),
        ("rax_map_move", {"delta": [1.0, 0.0, 0.0], "waypoints": [[1.0, 0.0]]}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "require_known_free": False}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "align_heading_first": False}),
        ("rax_map_preview", {"delta": [0.5, 0.0, 0.0], "require_known_free": False}),
        ("rax_map_preview", {"delta": [0.5, 0.0, 0.0], "align_heading_first": False}),
        ("rax_map_state", {"unknown": 1}),
    ]:
        with pytest.raises(ValueError):
            validate_value(bad, BY_NAME[tool]["inputSchema"])


def test_mapping_runtime_executes_bounded_pulses_and_succeeds(tmp_path):
    steps = []
    pulse = {"velocity": [0.1, 0.0, 0.0], "duration_s": 0.1, "valid_until_us": 999999}

    def step(params):
        steps.append(params)
        if len(steps) == 1:
            return pulse
        return {
            "done": True,
            "map_result": {"final_pose": [0.5, 0.0, 0.0], "distance_travelled_m": 0.5, "angle_travelled_rad": 0.0},
        }

    worker, calls = _runtime(tmp_path, step)
    ident = worker.start({"delta": [0.5, 0.0, 0.0]})["action_id"]
    assert ident.startswith("rax-map-")
    result = _finish(worker, ident)
    assert result["state"] == "succeeded"
    assert result["physical_stop_verified"] is True
    assert result["map_result"]["distance_travelled_m"] == 0.5
    assert steps == [{"goal_id": "map-goal-1", "after_us": 0}, {"goal_id": "map-goal-1", "after_us": 456789}]
    assert [p for m, p in calls if m == "drive"] == [pulse]


def test_mapping_runtime_handles_dynamic_obstacle_block_cleanly(tmp_path):
    block_info = {"kind": "obstacle", "message": "obstacle within footprint clearance", "nearest_obstacle_m": 0.35}
    worker, _ = _runtime(
        tmp_path,
        lambda _: {
            "blocked": True,
            "block": block_info,
            "map_result": {"final_pose": [0.2, 0.0, 0.0], "distance_travelled_m": 0.2, "angle_travelled_rad": 0.0},
        },
    )
    ident = worker.start({"waypoints": [[1.0, 0.0]]})["action_id"]
    result = _finish(worker, ident)
    assert result["state"] == "blocked"
    assert result["physical_stop_verified"] is True
    assert result["block"] == block_info
    assert not worker.backend._stop.is_set()


def test_mapping_runtime_cancel_and_unverified_stop_safety(tmp_path):
    entered, release = threading.Event(), threading.Event()

    def drive():
        entered.set()
        assert release.wait(2)

    worker, calls = _runtime(
        tmp_path,
        lambda _: {"velocity": [0.1, 0.0, 0.0], "duration_s": 0.1, "valid_until_us": 999999},
        stopped=True,
        drive=drive,
    )
    ident = worker.start({"delta": [0.5, 0.0, 0.0]})["action_id"]
    assert entered.wait(2)
    worker.cancel(ident)
    release.set()
    result = _finish(worker, ident)
    assert result["state"] == "cancelled"
    assert result["physical_stop_verified"] is True
    assert sum(m == "hold" for m, _ in calls) >= 2

    # Unverified stop latches backend failure & stops heartbeat lease.
    worker_bad, _ = _runtime(
        tmp_path,
        lambda _: {"velocity": [0.1, 0.0, 0.0], "duration_s": 0.1, "valid_until_us": 999999},
        stopped=False,
    )
    ident2 = worker_bad.start({"delta": [0.5, 0.0, 0.0]})["action_id"]
    result2 = _finish(worker_bad, ident2)
    assert result2["state"] == "failed"
    assert result2["physical_stop_verified"] is False
    assert worker_bad.backend._stop.is_set()


def test_state_png_and_export_artifacts_stay_confined_to_workspace(tmp_path):
    png = _minimal_png()
    png_b64 = base64.b64encode(png).decode()
    pgm = b"P5\n2 2\n255\n\xfe\x00\xcd\xfe"
    ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n"

    root = tmp_path / "session"
    workspace = root / "agent-workspace"
    workspace.mkdir(parents=True)
    backend = SimpleNamespace(_stop=threading.Event(), _failure=None, config=SimpleNamespace(root=root))

    def rpc(method, params, timeout=2.0):
        del timeout
        assert method == "mapping"
        op = params["operation"]
        if op == "state":
            return {"pose": [0.0, 0.0, 0.0], "sensors_fresh": True, "map_png": png_b64}
        if op == "export":
            name = params["params"]["name"]
            return {
                "name": name,
                "width": 2,
                "height": 2,
                "resolution_m": 0.05,
                "origin": [-0.05, -0.05, 0.0],
                "voxel_count": 0,
                "pgm_base64": base64.b64encode(pgm).decode(),
                "yaml": f"image: {name}.pgm\nresolution: 0.05\n",
                "ply_base64": base64.b64encode(ply).decode(),
                "preview_png_base64": png_b64,
                "metadata": {"scan_count": 3},
            }
        raise AssertionError(op)

    backend._rpc = rpc
    worker = MappingRuntime(backend)

    state, images = worker.state({"include_png": True})
    assert "map_png" not in state
    assert len(images) == 1 and images[0]["mimeType"] == "image/png"
    png_file = workspace / state["map_png_path"]
    assert png_file.is_file() and png_file.read_bytes() == png

    # Reject path-traversal names.
    with pytest.raises(ValueError):
        worker.export({"name": "../escape"})

    summary, exp_images = worker.export({"name": "office_1"})
    assert len(exp_images) == 1
    for key in ("pgm", "yaml", "ply", "preview_png", "metadata_json"):
        rel = summary["files"][key]
        assert rel.startswith("maps/office_1/")
        assert (workspace / rel).is_file()
    meta = json.loads((workspace / summary["files"]["metadata_json"]).read_text())
    assert meta["scan_count"] == 3 and meta["files"]["pgm"] == "maps/office_1/office_1.pgm"


def test_frontend_read_only_allows_map_reads_and_refuses_map_move_and_wait_handles_blocked(tmp_path):
    cfg = Configuration(
        root=tmp_path / "sessions" / "s1",
        task="map_room",
        robot="evo-v4",
        backend_options={"control_socket": str(tmp_path / "unused.sock")},
    )
    cfg.root.mkdir(parents=True)
    (cfg.root / "agent-workspace").mkdir(parents=True)
    session = Session(cfg)
    backend = EvoV4Backend(cfg)

    def fake_rpc(method, params, **kwargs):
        del kwargs
        if method == "mapping" and params["operation"] == "state":
            return {"pose": [0.0, 0.0, 0.0], "sensors_fresh": True, "frontiers": []}
        raise AssertionError((method, params))

    backend._rpc = fake_rpc

    # Read-only preview frontend exposes rax_map_state/plan/preview/export, hides/refuses rax_map_move.
    ro = Frontend(session, backend, read_only=True, vision=False)
    ro_names = {t["name"] for t in ro.tools()}
    assert {"rax_map_state", "rax_map_plan", "rax_map_preview", "rax_map_export"} <= ro_names
    assert "rax_map_move" not in ro_names

    ok_res = ro.call("rax_map_state", {})
    assert not ok_res.get("isError")
    blocked_res = ro.call("rax_map_move", {"delta": [0.2, 0.0, 0.0]})
    assert blocked_res.get("isError") is True

    # Full frontend rax_wait_action returns immediately on terminal state == "blocked".
    rw = Frontend(session, backend, read_only=False, vision=False)
    backend.mapping._results["rax-map-abc"] = {
        "action_id": "rax-map-abc",
        "state": "blocked",
        "physical_stop_verified": True,
        "block": {"kind": "obstacle", "message": "chair ahead"},
    }
    wait_res = rw.call("rax_wait_action", {"action_id": "rax-map-abc", "wait_s": 5.0})
    payload = json.loads(wait_res["content"][0]["text"])
    assert payload["state"] == "blocked"
    assert payload["timed_out"] is False
    assert payload["waited_s"] < 1.0
