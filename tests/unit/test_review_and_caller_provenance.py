"""Offline tests for MCP caller provenance and the `scripts/rax review` session scorecard."""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from rax.operator.cli import main as cli_main
from rax.operator.review import format_review_markdown, review_session
from rax.service.config import Configuration
from rax.service.dispatch import _sanitize_caller
from rax.service.frontend import Frontend
from rax.service.session import Session
from sdk.runtime import Context, caller_metadata


class _StubBackend:
    def tools(self):
        return []

    def execute(self, name, arguments):
        raise RuntimeError(f"unexpected tool {name}")

    def close(self):
        pass


def test_caller_metadata_sanitization_and_mcp_audit_recording(tmp_path):
    assert _sanitize_caller(None) is None
    assert _sanitize_caller("bad") is None
    sanitized = _sanitize_caller(
        {
            "script": "code/plan_fold2.py",
            "function": "run_fold2",
            "helper": "sdk/evo.py:follow_path",
            "line": 42,
            "argv": ["code/plan_fold2.py", "--side", "left", *range(20)],
            "extra_ignored": "drop-me",
        }
    )
    assert sanitized is not None
    assert sanitized["script"] == "code/plan_fold2.py"
    assert sanitized["function"] == "run_fold2"
    assert sanitized["line"] == 42
    assert len(sanitized["argv"]) == 8
    assert "extra_ignored" not in sanitized
    assert _sanitize_caller({"line": True}) is None

    # Live helper produces bounded workspace-safe metadata.
    meta = caller_metadata()
    assert isinstance(meta, dict)
    assert "function" in meta

    # Verify MCPTransport -> ToolDispatcher logs `_meta.caller` into mcp.jsonl without altering tool args.
    cfg = Configuration(root=tmp_path, task="fold_towel", robot="mock", session_seconds=3600)
    session = Session(cfg)
    front = Frontend(session, _StubBackend())
    try:
        reply = front.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "status",
                    "arguments": {},
                    "_meta": {"caller": {"script": "code/fold2.py", "function": "check", "line": 12}},
                },
            }
        )
        assert "result" in reply and not reply["result"].get("isError")
    finally:
        front.close()

    events = [json.loads(line) for line in (tmp_path / "mcp.jsonl").read_text().splitlines()]
    req = next(e for e in events if e.get("event") == "mcp_request")
    assert req["tool"] == "status"
    assert req["caller"] == {"script": "code/fold2.py", "function": "check", "line": 12}

    # Context.call attaches `_meta.caller` when invoking tools/call.
    sent: list[tuple[str, dict]] = []
    ctx = object.__new__(Context)
    ctx.request = lambda method, params: (sent.append((method, params)) or {"content": [{"type": "text", "text": "{}"}]})
    ctx.call("status")
    assert sent[0][0] == "tools/call"
    assert sent[0][1]["name"] == "status"
    assert isinstance(sent[0][1].get("_meta", {}).get("caller"), dict)


def _write_dummy_jpg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (160, 90), color).save(path, format="JPEG")


def test_review_session_and_cli_scorecard(tmp_path, capsys):
    sess = tmp_path / "20261230T010000Z_fold_towel_abc123"
    ws = sess / "agent-workspace"
    (sess / "operator").mkdir(parents=True)
    (ws / "code").mkdir(parents=True)
    (ws / "memory").mkdir(parents=True)
    (ws / "skill-library" / "skills" / "demo-skill").mkdir(parents=True)
    (ws / "skill-library" / "skills" / "demo-skill" / "SKILL.md").write_text("# demo\n")
    (ws / "code" / "fold2_helper.py").write_text("def plan_fold2():\n    return True\n")
    (ws / "memory" / "PROGRESS.md").write_text("# Progress\n- Done\n")

    f1 = ws / "runtime" / "frames" / "frame001" / "base.jpg"
    f2 = ws / "runtime" / "frames" / "frame002" / "base.jpg"
    _write_dummy_jpg(f1, (40, 80, 120))
    _write_dummy_jpg(f2, (120, 80, 40))

    (sess / "agent-lifecycle.json").write_text(
        json.dumps({"cli": "codex", "status": "exited", "returncode": 0, "started_at": 1700000000.0, "finished_at": 1700000600.0})
    )
    (sess / "session-runtime.json").write_text(json.dumps({"cli": "codex", "model": "gpt-6.2-sol", "effort": "xhigh"}))

    caller = {"script": "code/fold2_helper.py", "function": "plan_fold2", "helper": "api/evo.py:execute", "line": 2}
    mcp_rows = [
        {"time": 1700000010.0, "event": "mcp_request", "call_id": "c0", "tool": "evo_observe", "arguments": {}, "caller": caller},
        {"time": 1700000011.0, "event": "mcp_result", "call_id": "c0", "tool": "evo_observe", "result": json.dumps({"ok": True, "cameras": {"base": {"path": "runtime/frames/frame001/base.jpg"}}})},
        # Probe #1 qualified + Probe #4 unqualified with peak diagnostics
        {"time": 1700000020.0, "event": "mcp_request", "call_id": "c1", "tool": "evo_probe_surface", "arguments": {"side": "left", "max_descent_m": 0.06, "min_z_score": 3.5}, "caller": caller},
        {"time": 1700000021.0, "event": "mcp_result", "call_id": "c1", "tool": "evo_probe_surface", "result": json.dumps({"action_id": "run-1"})},
        {"time": 1700000023.0, "event": "mcp_request", "call_id": "c2", "tool": "rax_wait_action", "arguments": {"action_id": "run-1"}},
        {"time": 1700000024.0, "event": "mcp_result", "call_id": "c2", "tool": "rax_wait_action", "result": json.dumps({"action_id": "run-1", "state": "succeeded", "reason": "contact_detected", "probe_surface": {"contact_qualified": True, "travel_m": 0.022, "contact_z_m": 0.742, "z_score": 4.2, "uncertainty_n": 0.8, "detection_mode": "differential", "reason": "contact_detected"}})},
        {"time": 1700000025.0, "event": "mcp_request", "call_id": "c1b", "tool": "evo_probe_surface", "arguments": {"side": "right", "max_descent_m": 0.06, "min_z_score": 3.5}, "caller": caller},
        {"time": 1700000026.0, "event": "mcp_result", "call_id": "c1b", "tool": "evo_probe_surface", "result": json.dumps({"action_id": "run-4"})},
        {"time": 1700000027.0, "event": "mcp_request", "call_id": "c2b", "tool": "rax_wait_action", "arguments": {"action_id": "run-4"}},
        {"time": 1700000028.0, "event": "mcp_result", "call_id": "c2b", "tool": "rax_wait_action", "result": json.dumps({"action_id": "run-4", "state": "succeeded", "reason": "completed", "probe_surface": {"contact_qualified": False, "travel_m": 0.059, "z_score": None, "uncertainty_n": None, "detection_mode": "differential", "peak_normal_force_n": 2.4, "peak_z_score": 2.7, "uncertainty_at_peak_n": 0.89, "reason": "completed"}})},
        # Grasp #2 retain=True + Lift #3
        {"time": 1700000030.0, "event": "mcp_request", "call_id": "c3", "tool": "evo_set_grip", "arguments": {"side": "left", "position_rad": 0.0, "retain": True}, "caller": caller},
        {"time": 1700000031.0, "event": "mcp_result", "call_id": "c3", "tool": "evo_set_grip", "result": json.dumps({"action_id": "run-2"})},
        {"time": 1700000032.0, "event": "mcp_request", "call_id": "c4", "tool": "rax_wait_action", "arguments": {"action_id": "run-2"}},
        {"time": 1700000033.0, "event": "mcp_result", "call_id": "c4", "tool": "rax_wait_action", "result": json.dumps({"action_id": "run-2", "state": "succeeded", "reason": "completed"})},
        {"time": 1700000034.0, "event": "mcp_request", "call_id": "c5", "tool": "evo_follow_path", "arguments": {"frame": "base_link", "waypoints": [], "contact_stop": {"side": "right", "normal_base": [0.0, 0.0, 0.995], "max_normal_n": 3.4}}, "caller": caller},
        {"time": 1700000035.0, "event": "mcp_result", "call_id": "c5", "tool": "evo_follow_path", "result": json.dumps({"action_id": "run-3"})},
        {"time": 1700000037.0, "event": "mcp_request", "call_id": "c6", "tool": "rax_wait_action", "arguments": {"action_id": "run-3"}},
        {"time": 1700000038.0, "event": "mcp_result", "call_id": "c6", "tool": "rax_wait_action", "result": json.dumps({"action_id": "run-3", "state": "succeeded", "reason": "completed"})},
        # Preview refusal
        {"time": 1700000040.0, "event": "mcp_request", "call_id": "c7", "tool": "evo_preview", "arguments": {}, "caller": caller},
        {"time": 1700000041.0, "event": "mcp_error", "call_id": "c7", "operation": "evo_preview", "reason": "IK target unreachable"},
        {"time": 1700000045.0, "event": "mcp_request", "call_id": "c8", "tool": "evo_observe", "arguments": {}},
        {"time": 1700000046.0, "event": "mcp_result", "call_id": "c8", "tool": "evo_observe", "result": json.dumps({"ok": True, "cameras": {"base": {"path": "runtime/frames/frame002/base.jpg"}}})},
    ]
    (sess / "mcp.jsonl").write_text("\n".join(json.dumps(r) for r in mcp_rows) + "\n")
    (sess / "operator" / "evo-actions.jsonl").write_text(
        json.dumps(
            {
                "event": "action_result",
                "result": {
                    "action_id": "run-2",
                    "state": "succeeded",
                    "reason": "completed",
                    "final_state": {"positions": {"left_finger_joint1": -0.021}, "efforts": {"left_finger_joint1": -0.95}},
                },
            }
        )
        + "\n"
    )

    evo_log = tmp_path / "orchestrator.log"
    evo_log.write_text(
        "[WARN] [2023-11-14T22:13:45.000000Z] [orchestrator]: force estimate exceeded tick budget; holding waypoint for one retry\n"
    )
    (tmp_path / "controller_manager.unit.log").write_text(
        "[ERROR] [2023-11-14T22:13:42.000000Z] [left_arm]: Failed to set value for joint 'left_joint3' in command interface 'left_joint3/position'.\n"
        "[WARN] [2023-11-14T22:13:43.000000Z]: Overrun detected! The controller manager missed its desired rate of 240 Hz. The loop took 98.823092 ms (missed cycles : 24).\n"
    )

    out_dir = tmp_path / "review_out"
    report = review_session(sess, evo_log=evo_log, output_dir=out_dir)
    assert report["actions"]["succeeded"] == 4
    assert len(report["actions"]["reversed_contact_guards"]) == 1
    assert report["actions"]["reversed_contact_guards"][0]["action_num"] == 3
    assert report["probes"]["qualified"] == 1 and report["probes"]["total"] == 2
    assert report["probes"]["items"][1]["peak_z_score"] == 2.7
    assert report["probes"]["items"][1]["detection_mode"] == "differential"
    assert report["grasps"]["retain_attempts"] == 1
    g0 = report["grasps"]["items"][0]
    assert g0["measured_rad"] == {"left": -0.021}
    assert g0["effort_nm"] == {"left": -0.95}
    assert g0["next_lift"]["action_num"] == 3
    assert report["refusals"]["total_mcp_errors"] == 1
    assert report["callers"]["recorded_callers"][0]["caller"] == "code/fold2_helper.py:plan_fold2"
    assert report["callers"]["recorded_callers"][0]["errors"] == 1
    assert report["callers"]["workspace_scripts"][0]["symbols"] == ["plan_fold2"]
    assert report["callers"]["skill_library"] == ["demo-skill"]
    assert report["evo_log"]["force_deadline_holds"] == 1
    assert report["evo_log"]["cm_overruns"] == 1
    assert report["evo_log"]["cm_max_missed_cycles"] == 24
    assert report["evo_log"]["cm_write_errors"] == 1
    assert (out_dir / "review_strip.jpg").is_file()
    assert (out_dir / "review.md").is_file()
    assert (out_dir / "review.json").is_file()

    md = format_review_markdown(report)
    assert "code/fold2_helper.py:plan_fold2" in md
    assert "1/2 qualified" in md
    assert "peak 2.70 / 0.89 (2.4 N)" in md
    assert "differential" in md
    assert "cm_overruns=1" in md
    assert "upward contact guards" in md

    # Verify scripts/rax review CLI works in Markdown and JSON modes.
    rc = cli_main(["review", str(sess), "--no-evo-log", "--json"])
    assert rc == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["session"]["id"] == sess.name
    assert parsed["probes"]["qualified"] == 1
