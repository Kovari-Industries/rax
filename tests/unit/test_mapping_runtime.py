"""Offline tests for continuous MappingRuntime, EvoV4Backend mapping routing, and Frontend preview gates."""
import base64
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock
import zlib

import pytest

from rax.robots.evo_v4.contract import BY_NAME, validate_value
from rax.robots.evo_v4.client import EvoRefused
from rax.robots.evo_v4.backend import EvoV4Backend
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


def _runtime(tmp_path, status_seq, *, on_navigate=None, on_retarget=None, on_cancel=None):
    calls = []
    statuses = list(status_seq)
    root = tmp_path / "session"
    (root / "agent-workspace").mkdir(parents=True, exist_ok=True)
    def rpc(method, params, **kwargs):
        del kwargs
        calls.append((method, params))
        if method == "mapping":
            op = params["operation"]
            if op == "navigate":
                if on_navigate is not None:
                    return on_navigate(params["params"])
                return {
                    "state": "accepted",
                    "action_id": "evo-nav-1",
                    "goal_id": "mapping-nav-0",
                    "continuous": True,
                }
            if op == "retarget":
                if on_retarget is not None:
                    return on_retarget(params["params"])
                return {"retargeted": True, "goal_id": "mapping-nav-0"}
            raise AssertionError((method, params))
        if method == "action_status":
            assert params["action_id"] == "evo-nav-1"
            cur = statuses.pop(0) if len(statuses) > 1 else statuses[0]
            return dict(cur)
        if method == "cancel":
            if on_cancel is not None:
                return on_cancel(params)
            return {"action_id": params["action_id"], "state": "stopping", "physical_stop_verified": False}
        if method == "hold":
            return {"action_id": "hold-1", "state": "stopping", "physical_stop_verified": False}
        raise AssertionError((method, params))

    return MappingRuntime(SimpleNamespace(rpc=rpc, withdraw=Mock()), root / "agent-workspace"), calls


def test_mapping_tool_schemas_enforce_oneof_and_strict_fields():
    validate_value({"include_png": True, "planned_path": [[0.0, 0.0], [1.0, 0.5]]}, BY_NAME["rax_map_state"]["inputSchema"])
    validate_value({"goal": [1.0, 2.0]}, BY_NAME["rax_map_plan"]["inputSchema"])
    validate_value({"frontier_id": "f0"}, BY_NAME["rax_map_plan"]["inputSchema"])
    validate_value({"delta": [0.5, 0.0, 0.0], "speed_mps": 0.28}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"waypoints": [[1.0, 0.0]], "final_yaw_rad": 0.0}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"velocity": [0.25, 0.0, 0.1], "duration_s": 5.0}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"velocity": [0.25, 0.0, 0.0], "duration_s": 5.0, "retarget": True, "action_id": "rax-map-abc"}, BY_NAME["rax_map_move"]["inputSchema"])
    validate_value({"velocity": [0.25, 0.0, 0.0], "duration_s": 5.0}, BY_NAME["rax_map_preview"]["inputSchema"])
    validate_value({"name": "lab_room_1"}, BY_NAME["rax_map_export"]["inputSchema"])

    for tool, bad in [
        ("rax_map_plan", {}),
        ("rax_map_plan", {"goal": [1.0, 0.0], "frontier_id": "f0"}),
        ("rax_map_move", {}),
        ("rax_map_move", {"delta": [1.0, 0.0, 0.0], "waypoints": [[1.0, 0.0]]}),
        ("rax_map_move", {"velocity": [0.25, 0.0, 0.0]}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "velocity": [0.25, 0.0, 0.0], "duration_s": 5.0}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "speed_mps": 0.50}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "require_known_free": False}),
        ("rax_map_move", {"delta": [0.5, 0.0, 0.0], "align_heading_first": False}),
        ("rax_map_preview", {"delta": [0.5, 0.0, 0.0], "require_known_free": False}),
        ("rax_map_preview", {"delta": [0.5, 0.0, 0.0], "align_heading_first": False}),
        ("rax_map_preview", {"velocity": [0.25, 0.0, 0.0], "duration_s": 5.0, "retarget": True, "action_id": "rax-map-abc"}),
        ("rax_map_state", {"unknown": 1}),
    ]:
        with pytest.raises(ValueError):
            validate_value(bad, BY_NAME[tool]["inputSchema"])


@pytest.mark.parametrize("active,other_tool", [("mapping", "rax_move_base"), ("elevator", "rax_map_move")])
def test_active_base_goal_excludes_other_motion_and_receives_hold(tmp_path, active, other_tool):
    backend = EvoV4Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    runtime = Mock(active=True)
    setattr(backend, active, runtime)
    backend.lease.rpc = Mock(side_effect=AssertionError("unexpected native RPC"))
    with pytest.raises(EvoRefused, match="goal is active"):
        backend.call(other_tool, {"delta": [0.1, 0., 0.]})
    with pytest.raises(EvoRefused, match="goal is active"):
        backend.call("evo_move_neck", {"pitch_rad": 0.1, "yaw_rad": 0.0})
    runtime.cancel.return_value = {"state": "stopping"}
    assert backend.call("evo_hold", {}) == ({"state": "stopping"}, [])
    runtime.cancel.assert_called_once()
    backend.lease.rpc.assert_not_called()

    runtime.cancel.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        backend.call("evo_hold", {})
    runtime.active = False
    with pytest.raises(ConnectionError, match="start a new session"):
        backend.call(other_tool, {"delta": [0.1, 0., 0.]})
    backend.lease.rpc.assert_not_called()


def test_mapping_runtime_dispatches_continuous_navigate_and_retarget(tmp_path):
    worker, calls = _runtime(
        tmp_path,
        [
            {"state": "running", "physical_stop_verified": False},
            {
                "state": "succeeded",
                "physical_stop_verified": True,
                "map_result": {"final_pose": [1.2, 0.0, 0.0], "distance_travelled_m": 1.2, "angle_travelled_rad": 0.0},
            },
        ],
    )
    accepted = worker.start({"velocity": [0.25, 0.0, 0.0], "duration_s": 5.0})
    ident = accepted["action_id"]
    assert ident.startswith("rax-map-") and accepted["continuous"] is True

    # Mid-flight retarget seamlessly updates active Evo goal without stopping.
    rt = worker.start({"delta": [1.2, 0.0, 0.0], "speed_mps": 0.28, "retarget": True, "action_id": ident})
    assert rt == {"action_id": ident, "state": "running", "retargeted": True}
    assert calls[-1] == ("mapping", {
        "operation": "retarget", "params": {"action_id": "evo-nav-1", "goal": {
            "delta": [1.2, 0.0, 0.0], "speed_mps": 0.28,
        }},
    })

    running = worker.result(ident)
    assert running["state"] == "running" and running["action_id"] == ident
    done = worker.result(ident)
    assert done["state"] == "succeeded"
    assert done["physical_stop_verified"] is True
    assert done["map_result"]["distance_travelled_m"] == 1.2
    assert not worker.active
    assert [p["operation"] for m, p in calls if m == "mapping"] == ["navigate", "retarget"]


def test_mapping_runtime_handles_dynamic_obstacle_block_cleanly(tmp_path):
    block_info = {"kind": "obstacle", "message": "obstacle in swept robot footprint", "nearest_obstacle_m": 0.35}
    worker, _ = _runtime(
        tmp_path,
        [
            {
                "state": "blocked",
                "reason": block_info["message"],
                "physical_stop_verified": True,
                "block": block_info,
                "map_result": {"final_pose": [0.4, 0.0, 0.0], "distance_travelled_m": 0.4, "angle_travelled_rad": 0.0},
            }
        ],
    )
    ident = worker.start({"waypoints": [[1.5, 0.0]]})["action_id"]
    result = worker.result(ident)
    assert result["state"] == "blocked"
    assert result["physical_stop_verified"] is True
    assert result["block"] == block_info
    worker.motion.withdraw.assert_not_called()
    assert not worker.active


@pytest.mark.parametrize("operation", ["navigate", "retarget"])
@pytest.mark.parametrize("fault", ["lost_reply", "invalid_reply", "lost_hold_reply"])
def test_unknown_mapping_motion_withdraws_lease_and_requests_priority_hold(tmp_path, operation, fault):
    cfg = Configuration(
        root=tmp_path / "session",
        task="map_room",
        robot="evo-v4",
        backend_options={"control_socket": str(tmp_path / "unused.sock")},
    )
    backend = EvoV4Backend(cfg)
    backend.lease.session_id = "mock-owner"
    calls = []

    def rpc(method, params, *, timeout):
        if method == "hold":
            calls.append("hold")
            assert backend.lease._stop.is_set() and timeout == 0.2
            if fault == "lost_hold_reply":
                raise TimeoutError("hold reply missing")
            return {"state": "stopping", "action_id": "evo-nav-1"}
        assert method == "mapping"
        op = params["operation"]
        calls.append(op)
        if op != operation:
            return {"state": "accepted", "action_id": "evo-nav-1"}
        if fault == "invalid_reply":
            return {"state": "accepted"}
        # A transport error is not a confirmed refusal, even if its text matches.
        raise TimeoutError("scan too old")

    backend.lease.rpc = rpc
    goal = {"delta": [0.5, 0.0, 0.0]}
    if operation == "retarget":
        started, _ = backend.call("rax_map_move", goal)
        goal.update(retarget=True, action_id=started["action_id"])
    with pytest.raises(ConnectionError, match=f"{operation} outcome unknown"):
        backend.call("rax_map_move", goal)
    assert backend.lease._stop.is_set()
    assert ("priority hold failed" in backend.lease._failure) == (fault == "lost_hold_reply")
    with pytest.raises(ConnectionError, match="start a new session"):
        backend.call("rax_map_move", goal)
    assert calls == (["navigate"] if operation == "retarget" else []) + [operation, "hold"]


def test_mapping_runtime_cancel_and_unverified_stop_safety(tmp_path):
    worker, calls = _runtime(
        tmp_path,
        [
            {"state": "cancelled", "physical_stop_verified": True},
        ],
    )
    ident = worker.start({"delta": [1.5, 0.0, 0.0]})["action_id"]
    cancelling = worker.cancel(ident)
    assert cancelling["action_id"] == ident and cancelling["state"] == "stopping"
    result = worker.result(ident)
    assert result["state"] == "cancelled"
    assert result["physical_stop_verified"] is True
    assert any(m == "cancel" and p["action_id"] == "evo-nav-1" for m, p in calls)

    # Unverified stop latches backend failure & stops heartbeat lease.
    worker_bad, _ = _runtime(
        tmp_path,
        [{"state": "failed", "physical_stop_verified": False, "reason": "stop timeout"}],
    )
    ident2 = worker_bad.start({"delta": [0.5, 0.0, 0.0]})["action_id"]
    result2 = worker_bad.result(ident2)
    assert result2["state"] == "failed"
    assert result2["physical_stop_verified"] is False
    worker_bad.motion.withdraw.assert_called_once_with("RAX mapping stop is unconfirmed")


def test_state_png_and_export_artifacts_stay_confined_to_workspace(tmp_path):
    png = _minimal_png()
    png_b64 = base64.b64encode(png).decode()
    pgm = b"P5\n2 2\n255\n\xfe\x00\xcd\xfe"
    ply = b"ply\nformat binary_little_endian 1.0\nelement vertex 0\nend_header\n"

    root = tmp_path / "session"
    workspace = root / "agent-workspace"
    workspace.mkdir(parents=True)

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

    worker = MappingRuntime(SimpleNamespace(rpc=rpc, withdraw=Mock()), workspace)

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

    backend.lease.rpc = fake_rpc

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


@pytest.mark.parametrize("terminal", ["succeeded", "blocked", "cancelled"])
def test_retarget_never_promotes_an_ended_move_to_navigate(tmp_path, terminal):
    def refuse_ended(_):
        raise EvoRefused("requested mapping action is no longer active")

    worker, calls = _runtime(
        tmp_path, [{"state": terminal, "physical_stop_verified": True}],
        on_retarget=refuse_ended,
    )
    first = worker.start({"delta": [1.5, 0, 0]})
    retarget = {"delta": [1.0, 0, 0], "retarget": True, "action_id": first["action_id"]}
    with pytest.raises(EvoRefused, match="no longer active"):
        worker.start(retarget)
    assert worker.result(first["action_id"])["state"] == terminal
    worker.motion.rpc("hold", {}, timeout=0.2)
    with pytest.raises(EvoRefused, match="not active"):
        worker.start(retarget)
    worker.start({"delta": [1.0, 0, 0]})
    with pytest.raises(EvoRefused, match="not active"):
        worker.start(retarget)
    assert [p["operation"] for m, p in calls if m == "mapping"] == ["navigate", "retarget", "navigate"]


def test_mapping_requires_an_action_id_only_for_retarget(tmp_path):
    worker, calls = _runtime(tmp_path, [])
    with pytest.raises(ValueError, match="requires.*action_id"):
        worker.start({"delta": [1.0, 0, 0], "retarget": True})
    with pytest.raises(ValueError, match="only valid for retarget"):
        worker.start({"delta": [1.0, 0, 0], "action_id": "rax-map-unrelated"})
    assert calls == []
