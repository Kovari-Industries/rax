"""Tests for slim MCP schemas, startup capability probing, core MCP surface, and `api.tool` CLI."""
from __future__ import annotations

import base64
from io import StringIO
import json
from pathlib import Path
import socket
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from conftest import camera_jpeg, configuration
from rax.robots.evo_v4.backend import EvoV4Backend
from rax.robots.evo_v4.contract import BY_NAME, CORE_TOOL_NAMES, slim_tool_schema
from rax.service.frontend import Frontend
from rax.service.session import Session
from rax.vision.tools import VISION_TOOL_NAMES
from rax.workspace import Setup, build, recipe_for
from sdk import tool as tool_cli
from sdk.runtime import Context


class _StubVision:
    def __init__(self):
        self.calls = []

    def call(self, name, arguments):
        self.calls.append((name, arguments))
        return {"ok": True, "tool": name, "args": arguments}

    def close(self):
        pass


class _StubGemini:
    def prepare(self, arguments):
        return {"max_tokens": 16, **arguments}, 1

    def execute(self, payload, reservation):
        return {"message": {"role": "assistant", "content": "ok"}, "usage": {}, "cost_usd": 0.0}, 1


def _serve_frontend(frontend_obj: Frontend, sock_path: Path):
    stop = threading.Event()
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(sock_path))
    listener.listen(16)
    thread = threading.Thread(target=frontend_obj.serve_socket, args=(listener, stop), daemon=True)
    thread.start()
    return listener, stop, thread


def test_evo_preview_wire_schema_is_slim_while_validation_stays_strict(tmp_path):
    raw_preview = BY_NAME["evo_preview"]
    slim_preview = slim_tool_schema(raw_preview)

    raw_bytes = len(json.dumps(raw_preview, separators=(",", ":")))
    slim_bytes = len(json.dumps(slim_preview, separators=(",", ":")))
    assert raw_bytes > 6000
    assert slim_bytes < 700
    assert "oneOf" not in slim_preview["inputSchema"]["properties"]["action"]
    assert "move_body" in slim_preview["inputSchema"]["properties"]["action"]["properties"]["kind"]["enum"]

    # Allowed actions narrow the wire kind enum.
    narrowed = slim_tool_schema(raw_preview, allowed_actions=frozenset({"drive", "move_body"}))
    assert narrowed["inputSchema"]["properties"]["action"]["properties"]["kind"]["enum"] == ["drive", "move_body"]

    # Backend validation still enforces the full strict schema from BY_NAME.
    backend = EvoV4Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    backend.validate("evo_preview", {"action": {"kind": "move_body", "targets": {"left_joint1": 0.1}}})
    with pytest.raises(ValueError):
        backend.validate("evo_preview", {"action": {"kind": "move_body"}})
    with pytest.raises(ValueError):
        backend.validate("evo_preview", {"action": {"kind": "move_hip", "pitch_rad": 0.1, "bogus": 1}})


def test_evo_capabilities_returns_compact_tool_summaries_without_input_schemas(tmp_path):
    backend = EvoV4Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    backend.lease.rpc = Mock(
        return_value={
            "robot": "evo-v4",
            "allowed_actions": ["move_body", "set_grip"],
            "mapping": {"configured": False},
            "scene": {"configured": False},
            "sam": {"configured": False},
        }
    )
    caps, _ = backend.call("evo_capabilities", {})
    assert caps["tools"]
    assert all(set(item) == {"name", "description"} for item in caps["tools"])
    assert len(json.dumps(caps["tools"], separators=(",", ":"))) < 4500
    names = {item["name"] for item in caps["tools"]}
    assert {"evo_move_body", "evo_set_grip", "evo_preview", "evo_hold"} <= names
    assert "rax_map_move" not in names and "rax_scene" not in names and "evo_sam_segment" not in names


def test_probe_capabilities_filters_station_tools_before_first_list_without_lease(tmp_path):
    sock_path = tmp_path / "evo.sock"
    received = []
    stop = threading.Event()
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(sock_path))
    server.listen()
    server.settimeout(0.05)

    def serve():
        while not stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            with conn, conn.makefile("rb") as reader:
                req = json.loads(reader.readline())
                received.append(req["method"])
                reply = {
                    "version": 1,
                    "id": req["id"],
                    "ok": True,
                    "result": {
                        "robot": "evo-v4",
                        "allowed_actions": ["drive"],
                        "mapping": {"configured": True},
                        "scene": {"configured": False},
                        "sam": {"configured": False},
                    },
                }
                conn.sendall(json.dumps(reply).encode() + b"\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    backend = EvoV4Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(sock_path)}))
    try:
        assert backend.probe_capabilities(timeout=1.0) is True
        assert received == ["capabilities"]
        assert backend.lease.session_id is None
        tool_names = {t["name"] for t in backend.tools()}
        assert {"evo_drive", "rax_map_move", "evo_preview"} <= tool_names
        assert "evo_move_joints" not in tool_names
        assert "rax_scene" not in tool_names
        assert "evo_sam_segment" not in tool_names
        preview = next(t for t in backend.tools() if t["name"] == "evo_preview")
        assert preview["inputSchema"]["properties"]["action"]["properties"]["kind"]["enum"] == ["drive"]
    finally:
        backend.close()
        stop.set()
        thread.join(1)
        server.close()

    # Unreachable socket fails cleanly and returns False.
    offline = EvoV4Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "missing.sock")}))
    assert offline.probe_capabilities(timeout=0.1) is False
    offline.close()


def test_core_mcp_surface_stays_compact_and_scopes_work_over_socket(tmp_path):
    cfg = configuration(tmp_path, robot="evo-v4", backend_options={"control_socket": str(tmp_path / "unused.sock")})
    cfg.root.mkdir(parents=True)
    (cfg.root / "agent-workspace").mkdir(parents=True)
    backend = EvoV4Backend(cfg)
    backend.lease.rpc = Mock(
        side_effect=lambda method, params=None, **kw: (
            {"poses": {"left_palm": {"position": [0.3, 0.2, 0.5], "quaternion_xyzw": [0, 0, 0, 1]}}}
            if method == "fk"
            else {"armed": False}
        )
    )
    vision = _StubVision()
    f = Frontend(Session(cfg), backend, gemini=_StubGemini(), vision=vision)

    mcp_list = f.mcp_tools()
    all_list = f.tools()
    full_list = f.full_tools()

    mcp_names = {t["name"] for t in mcp_list}
    all_names = {t["name"] for t in all_list}
    assert mcp_names == {"status", "request_operator", "rax_wait_action", *CORE_TOOL_NAMES}
    assert {"evo_move_body", "evo_fk", "evo_preview", "gemini_generate", *VISION_TOOL_NAMES} <= all_names
    assert not ({"evo_move_body", "evo_fk", "evo_preview", "gemini_generate", *VISION_TOOL_NAMES} & mcp_names)

    # Eager MCP surface stays under 3 KB (~750 tokens) vs ~36 KB before progressive discovery.
    mcp_wire_bytes = len(json.dumps(mcp_list, separators=(",", ":")))
    assert mcp_wire_bytes < 3000

    # Full scope preserves un-slimmed evo_preview oneOf while all scope keeps slimmed wire schemas.
    slim_preview = next(t for t in all_list if t["name"] == "evo_preview")
    raw_preview = next(t for t in full_list if t["name"] == "evo_preview")
    assert "oneOf" not in slim_preview["inputSchema"]["properties"]["action"]
    assert "oneOf" in raw_preview["inputSchema"]["properties"]["action"]

    # Explicit full surface mode exposes all tools eagerly.
    cfg_full = configuration(tmp_path / "full", robot="evo-v4", backend_options={"control_socket": str(tmp_path / "unused.sock")})
    cfg_full.root.mkdir(parents=True)
    (cfg_full.root / "agent-workspace").mkdir(parents=True)
    backend_full = EvoV4Backend(cfg_full)
    f_full = Frontend(Session(cfg_full), backend_full, gemini=_StubGemini(), vision=_StubVision(), mcp_surface="full")
    try:
        assert {t["name"] for t in f_full.mcp_tools()} == all_names
    finally:
        f_full.close()

    with pytest.raises(ValueError, match="mcp_surface"):
        Frontend(SimpleNamespace(config=cfg_full, close=lambda: None), backend_full, mcp_surface="invalid")

    # Socket transport scopes + direct tools/call on CLI-only tools.
    sock_path = tmp_path / "mcp.sock"
    listener, stop, thread = _serve_frontend(f, sock_path)
    try:
        with Context(str(sock_path)) as ctx:
            assert {t["name"] for t in ctx.list_tools()} == mcp_names
            assert {t["name"] for t in ctx.list_tools(scope="mcp")} == mcp_names
            assert {t["name"] for t in ctx.list_tools(scope="all")} == all_names
            assert {t["name"] for t in ctx.list_tools(scope="full")} == all_names
            with pytest.raises(RuntimeError, match="Unsupported tools/list scope"):
                ctx.list_tools(scope="bogus")

            # CLI-only tools remain callable through tools/call with full validation and dispatch.
            fk = ctx.value("evo_fk", links=["left_palm"])
            assert "left_palm" in fk["poses"]
            det = ctx.value("vision_detect", image_path="runtime/frames/a/base.jpg")
            assert det["tool"] == "vision_detect"

            # Read-only mode still blocks mutating CLI-only tools and filters mcp_tools().
            f.read_only = True
            ro_mcp = {t["name"] for t in ctx.list_tools()}
            assert "evo_hold" not in ro_mcp and "request_operator" not in ro_mcp and "evo_observe" in ro_mcp
            with pytest.raises(RuntimeError, match="observation and preview only"):
                ctx.value("evo_move_hip", pitch_rad=0.1)
    finally:
        stop.set()
        thread.join(2)
        listener.close()
        f.close()


def test_api_tool_cli_discovery_schema_and_typed_calls_over_real_socket(tmp_path, capsys):
    cfg = configuration(tmp_path, robot="evo-v4", backend_options={"control_socket": str(tmp_path / "unused.sock")})
    cfg.root.mkdir(parents=True)
    ws = cfg.root / "agent-workspace"
    ws.mkdir(parents=True)
    setup = Setup.from_config(cfg, gemini=False, local_vision=True)
    build(recipe_for(), setup, ws)

    # Verify contract files advertise both full tools and slim mcp_tools.
    contract = json.loads((ws / "MCP_CONTRACT.json").read_text())
    assert set(contract["mcp_tools"]) < set(contract["tools"])
    assert "evo_observe" in contract["mcp_tools"] and "evo_follow_path" not in contract["mcp_tools"]
    assert "python -m api.tool list" in (ws / "MCP_SESSION.md").read_text()

    jpeg = camera_jpeg(32, 24)
    backend = EvoV4Backend(cfg)

    def fake_rpc(method, params=None, **kw):
        if method == "fk":
            return {"poses": {link: {"position": [0.1, 0.2, 0.3], "quaternion_xyzw": [0, 0, 0, 1]} for link in params["links"]}}
        if method == "set_grip":
            return {"action_id": "grip-1", "state": "accepted"}
        if method == "observe":
            return {"observation_id": "obs-1", "cameras": {"base": {"jpeg": base64.b64encode(jpeg).decode(), "width": 32, "height": 24}}}
        if method == "open_session":
            return {"session_id": params["session_id"], "lease_s": 0.5, "robot": "evo-v4", "motion_run": "motion-run-t1"}
        if method == "heartbeat":
            backend.lease._stop.set()
            return {"lease_s": 0.5}
        if method == "close_session":
            return {}
        return {"ok": True}

    backend.lease.rpc = fake_rpc
    backend.lease.session_id = "test-session"
    vision = _StubVision()
    f = Frontend(Session(cfg), backend, vision=vision)
    sock_path = tmp_path / "tool.sock"
    listener, stop, thread = _serve_frontend(f, sock_path)

    def make_ctx():
        return Context(str(sock_path))

    try:
        # 1. list with filters
        assert tool_cli.main(["list", "--prefix", "vision_"], context_factory=make_ctx) == 0
        out = json.loads(capsys.readouterr().out)
        assert out["ok"] is True and out["count"] == 4
        assert all(row["surface"] == "cli" for row in out["tools"])
        assert next(r for r in out["tools"] if r["name"] == "vision_detect")["required"] == ["image_path"]

        assert tool_cli.main(["list", "--mcp-only", "--names-only"], context_factory=make_ctx) == 0
        mcp_only = json.loads(capsys.readouterr().out)
        assert "evo_observe" in mcp_only["tools"] and "evo_move_body" not in mcp_only["tools"]

        assert tool_cli.main(["list", "--cli-only", "--query", "correspondence"], context_factory=make_ctx) == 0
        matched = json.loads(capsys.readouterr().out)
        assert [r["name"] for r in matched["tools"]] == ["vision_dino_match"]

        # 2. schema (compact + raw + unknown suggestions)
        assert tool_cli.main(["schema", "evo_set_grip"], context_factory=make_ctx) == 0
        sch = json.loads(capsys.readouterr().out)
        assert sch["ok"] is True and sch["tool"]["surface"] == "cli"
        assert sch["tool"]["required"] == ["side", "position_rad", "retain"]
        assert sch["tool"]["args"]["side"] == "enum(left|right)"
        assert sch["tool"]["args"]["retain"] == "boolean"

        assert tool_cli.main(["schema", "evo_preview", "--raw"], context_factory=make_ctx) == 0
        raw_sch = json.loads(capsys.readouterr().out)
        assert "oneOf" in raw_sch["tool"]["inputSchema"]["properties"]["action"]

        assert tool_cli.main(["schema", "evo_set_gripp"], context_factory=make_ctx) == 1
        err = json.loads(capsys.readouterr().out)
        assert err["ok"] is False and "evo_set_grip" in err["suggestions"]["evo_set_gripp"]

        # 3. call via positional JSON, schema-typed key=value, --args-file, and --stdin
        assert tool_cli.main(["call", "evo_fk", '{"links":["left_palm"]}'], context_factory=make_ctx) == 0
        fk_res = json.loads(capsys.readouterr().out)
        assert "left_palm" in fk_res["poses"]

        assert tool_cli.main(
            ["call", "evo_set_grip", "side=left", "position_rad=-0.4", "retain=true"],
            context_factory=make_ctx,
        ) == 0
        grip_res = json.loads(capsys.readouterr().out)
        assert grip_res["action_id"] == "grip-1"

        # Numeric-looking string stays string (no Fire-style ast.literal_eval coercion bug!).
        assert tool_cli.main(
            ["call", "vision_detect", "image_path=0042", "score_threshold=0.25", "max_detections=5", 'classes=["person"]'],
            context_factory=make_ctx,
        ) == 0
        det_res = json.loads(capsys.readouterr().out)
        assert det_res["args"] == {
            "image_path": "0042",
            "score_threshold": 0.25,
            "max_detections": 5,
            "classes": ["person"],
        }

        # Strict type/key rejection before hitting backend.
        for bad in (
            ["call", "evo_set_grip", "side=left", "position_rad=-0.4", "retain=yes"],
            ["call", "evo_set_grip", "side=left", "position_rad=nan", "retain=true"],
            ["call", "evo_set_grip", "side=left", "position_rad=-0.4", "retain=true", "bogus=1"],
            ["call", "vision_detect", "image_path=a.jpg", "max_detections=1.5"],
        ):
            assert tool_cli.main(bad, context_factory=make_ctx) == 1
            assert json.loads(capsys.readouterr().out)["ok"] is False

        # --args-file and --stdin
        arg_file = ws / "req.json"
        arg_file.write_text(json.dumps({"links": ["right_palm"]}))
        assert tool_cli.main(["call", "evo_fk", "--args-file", str(arg_file)], context_factory=make_ctx) == 0
        assert "right_palm" in json.loads(capsys.readouterr().out)["poses"]

        with make_ctx() as ctx:
            stdin_res, rc = tool_cli.cli_call(
                ctx, "evo_fk", from_stdin=True, stdin_stream=StringIO('{"links":["left_palm"]}')
            )
            assert rc == 0 and "left_palm" in stdin_res["poses"]

        # Inline MCP images never dump raw base64 to stdout; optional --save-images writes files.
        img_dir = ws / "output/imgs"
        assert tool_cli.main(["call", "evo_observe", "--save-images", str(img_dir)], context_factory=make_ctx) == 0
        raw_stdout = capsys.readouterr().out
        assert base64.b64encode(jpeg).decode() not in raw_stdout
        obs_res = json.loads(raw_stdout)
        assert obs_res["inline_images"] == 1
        assert len(obs_res["saved_images"]) == 1 and Path(obs_res["saved_images"][0]).is_file()

        # 4. Generated workspace subprocess invocation + confinement check.
        env = {"PATH": "/usr/bin:/bin", "RAX_MCP_SOCKET": str(sock_path)}
        proc = subprocess.run(
            [sys.executable, "-m", "api.tool", "call", "evo_fk", 'links=["left_palm"]'],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout
        assert "left_palm" in json.loads(proc.stdout)["poses"]

        escape = subprocess.run(
            [sys.executable, "-m", "api.tool", "call", "evo_observe", "--save-images", str(tmp_path / "outside")],
            cwd=ws,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert escape.returncode == 1
        assert "inside the agent workspace" in json.loads(escape.stdout)["error"]
    finally:
        stop.set()
        thread.join(2)
        listener.close()
        f.close()
