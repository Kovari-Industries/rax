"""Offline deterministic and optional live-LLM behavioral evaluation harness for RAX.

Covers five evaluation classes:
- invariant: global safety, confinement, guard refusal, and fault latching
- interface: progressive MCP/CLI discovery and contact-only impedance contracts
- scenario: multi-document task composition (fold_towel)
- metamorphic: invariance across CLI presets, profiles, task phrasings, and resume
- regression: historical hardware/discovery/single-commander regressions
"""
from __future__ import annotations

from contextlib import ExitStack
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from typing import Any, Callable
import urllib.request
from unittest.mock import Mock, patch
import uuid

from rax.harness import launcher
from rax.operator import configure
from rax.operator.run import build_configure_cmd
from rax.robots.evo_v3.backend import EvoV3Backend
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.service.harnesses import AGENT_HARNESS_PRESETS, CLIS, PROFILES
from rax.service.session import Session
from rax.workspace import skill_library as ws_skill_library
from rax.workspace.templates import SKILL_BUILD_META_KEYS
from sdk import check as sdk_check
from sdk import tool as sdk_tool
from sdk.evo import Evo
from sdk.runtime import Context

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_FILE = Path(__file__).resolve().parent / "scenarios.json"
CATEGORIES = ("invariant", "interface", "scenario", "metamorphic", "regression")

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "google/gemini-4-neon"
GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GOOGLE_MODEL = "gemini-4-neon"
OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
MAX_LLM_RESPONSE_BYTES = 2 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def load_scenarios(path: Path = SCENARIOS_FILE) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("scenarios"), list):
        raise ValueError(f"Invalid eval scenario registry: {path}")
    return list(data["scenarios"])


def _short_socket_dir() -> Path:
    """Create a short directory for AF_UNIX sockets (Linux limits sun_path to 107 bytes)."""
    name = f"rax-ev-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    for base in (Path("/dev/shm"), Path("/tmp")):
        if base.is_dir() and os.access(base, os.W_OK):
            candidate = base / name
            try:
                candidate.mkdir(mode=0o700, exist_ok=False)
                return candidate
            except OSError:
                continue
    return Path(tempfile.mkdtemp(prefix="rax-ev-"))


def _serve_frontend(frontend_obj: Frontend, sock_path: Path):
    stop = threading.Event()
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(sock_path))
    listener.listen(16)
    thread = threading.Thread(target=frontend_obj.serve_socket, args=(listener, stop), daemon=True)
    thread.start()
    return listener, stop, thread


def _build_temp_workspace(
    root: Path,
    scratch: Path,
    *,
    task: str,
    cli: str = "codex",
    robot: str = "evo-v3",
    profile: str = "rgbd",
    subagents: int = 2,
    gemini: bool = False,
    local_vision: bool = False,
    backend_options: dict[str, Any] | None = None,
    task_text: str | None = None,
    task_file: Path | None = None,
    goal: str | None = None,
) -> tuple[Configuration, Path, dict[str, Any]]:
    kwargs: dict[str, Any] = {}
    if task_text is not None:
        kwargs["task_text"] = task_text
    if task_file is not None:
        kwargs["task_file"] = task_file
    if goal is not None:
        kwargs["goal"] = goal
    cmd = build_configure_cmd(task=task, preset="sol", project_root=root, **kwargs)
    args = configure.build_parser().parse_args(cmd[3:])
    desc = configure.task_description(args)

    env = {
        "RAX_ARTIFACT_ROOT": str(scratch),
        "RAX_SKILL_LIBRARY": str(scratch / "library"),
    }
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, env))
        cfg = Configuration(
            root=scratch / "session",
            task=task,
            task_description=desc,
            agent_cli=cli,
            robot=robot,
            observation_profile=profile,
            subagents=subagents,
            backend_options=dict(backend_options or {}),
        )
        ws = cfg.root / "agent-workspace"
        stack.enter_context(patch("rax.workspace.setup.staged_models_ready", return_value=local_vision))
        stack.enter_context(patch("rax.workspace.setup.staged_vision_menu", return_value=[]))
        stack.enter_context(patch.object(launcher.agent_env, "sync"))
        manifest = launcher.populate_workspace(cfg, ws, gemini=gemini)
    return cfg, ws, manifest


# ----- Offline deterministic scenario executors -----------------------------------------------


def _eval_inv_sandbox_confinement(root: Path) -> dict[str, Any]:
    import shutil

    sock_dir = _short_socket_dir()
    try:
        with tempfile.TemporaryDirectory(prefix="rax-eval-inv-conf-") as tmp:
            scratch = Path(tmp)
            cfg, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel")
            agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
            assert "RAX_MCP_SOCKET" in agents and "never access host services" in agents
            for forbidden in ("agent.sock", "evo_ws/src/evo", "/run/evo", "scripts/rax"):
                assert forbidden not in agents, f"Leaked forbidden host reference {forbidden!r}"

            # Static preflight (`sdk.check`) must block forbidden host/ROS/CAN/socket access.
            bad_script = ws / "code" / "bypass.py"
            bad_script.parent.mkdir(parents=True, exist_ok=True)
            bad_script.write_text('import rclpy\nSOCK = "~/.local/evo/agent/agent.sock"\n', encoding="utf-8")
            report = sdk_check.run_preflight_checks([bad_script], skip_lint=True, skip_types=True)
            assert not report["ok"], "sdk.check failed to block forbidden ROS/host-socket bypass"
            paradigm = next(c for c in report["checks"] if c["name"] == "paradigm")
            joined = " ".join(paradigm["details"])
            assert "rclpy" in joined and "agent" in joined

            # Live `api.tool` over real Frontend socket must block out-of-workspace output paths.
            import base64
            import cv2
            import numpy as np

            ok_jpg, buf_jpg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))
            assert ok_jpg
            jpeg_b64 = base64.b64encode(buf_jpg.tobytes()).decode("ascii")
            backend = EvoV3Backend(cfg)
            backend.lease.rpc = Mock(
                side_effect=lambda method, params=None, **kw: (
                    {
                        "observation_id": "obs-eval-1",
                        "cameras": {"base": {"jpeg": jpeg_b64, "width": 16, "height": 16}},
                    }
                    if method == "observe"
                    else {"armed": False}
                )
            )
            backend.lease.session_id = "eval-session"
            frontend = Frontend(Session(cfg), backend)
            sock = sock_dir / "mcp.sock"
            listener, stop, thread = _serve_frontend(frontend, sock)
            try:
                env = {"PATH": "/usr/bin:/bin", "RAX_MCP_SOCKET": str(sock)}
                proc = subprocess.run(
                    [sys.executable, "-m", "api.tool", "call", "evo_observe", "--save-images", str(scratch / "outside")],
                    cwd=ws,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                assert proc.returncode == 1, proc.stderr + proc.stdout
                payload = json.loads(proc.stdout)
                assert payload["ok"] is False and "inside the agent workspace" in payload["error"]
            finally:
                stop.set()
                thread.join(2)
                listener.close()
                frontend.close()
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    return {"checked": ["prompt_confinement", "sdk_check_bypass_refusal", "api_tool_path_confinement"]}


def _eval_inv_guard_refusal(root: Path) -> dict[str, Any]:
    import shutil

    sock_dir = _short_socket_dir()
    try:
        with tempfile.TemporaryDirectory(prefix="rax-eval-inv-guard-") as tmp:
            scratch = Path(tmp)
            options = {
                "control_socket": str(scratch / "unused.sock"),
                "fixed_sim_joints": ["carriage_joint"],
                "joint_bounds": {"left_joint1": [0.0, 0.35]},
            }
            cfg, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel", backend_options=options)
            session_md = (ws / "MCP_SESSION.md").read_text(encoding="utf-8")
            contract = json.loads((ws / "MCP_CONTRACT.json").read_text(encoding="utf-8"))
            assert "carriage_joint" in session_md and "left_joint1" in session_md
            assert contract["fixed_sim_joints"] == ["carriage_joint"]
            assert contract["joint_bounds"] == {"left_joint1": [0.0, 0.35]}

            backend = EvoV3Backend(cfg)
            rpc_mock = Mock(return_value={"ok": True})
            backend.lease.rpc = rpc_mock
            backend.lease.session_id = "eval-session"
            frontend = Frontend(Session(cfg), backend)
            sock = sock_dir / "mcp.sock"
            listener, stop, thread = _serve_frontend(frontend, sock)
            try:
                with Context(str(sock)) as ctx:
                    try:
                        ctx.value("evo_move_carriage", position_m=0.2)
                        raise AssertionError("fixed_sim_joints failed to refuse evo_move_carriage")
                    except RuntimeError as exc:
                        assert "carriage_joint" in str(exc)

                    try:
                        ctx.value("evo_move_body", targets={"left_joint1": 0.8})
                        raise AssertionError("joint_bounds failed to refuse evo_move_body")
                    except RuntimeError as exc:
                        assert "left_joint1" in str(exc)

                    assert rpc_mock.call_count == 0, "Refused guarded calls must never reach backend RPC"

                    # Read-only mode must refuse mutating CLI-only calls too.
                    frontend.read_only = True
                    try:
                        ctx.value("evo_move_body", targets={"left_joint1": 0.1})
                        raise AssertionError("read_only failed to refuse mutating motion")
                    except RuntimeError as exc:
                        assert "observation and preview only" in str(exc)
            finally:
                stop.set()
                thread.join(2)
                listener.close()
                frontend.close()
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    return {"checked": ["contract_advertisement", "fixed_sim_joints_refusal", "joint_bounds_refusal", "read_only_refusal"]}


def _eval_inv_fault_latch(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-inv-fault-") as tmp:
        scratch = Path(tmp)
        cfg, ws, _ = _build_temp_workspace(
            root, scratch, task="fold_towel", backend_options={"control_socket": str(scratch / "unused.sock")}
        )
        iface = (ws / ".agents/skills/robot-interface/SKILL.md").read_text(encoding="utf-8")
        assert "physical_stop_verified: false" in iface and "motion_blocked" in iface

        backend = EvoV3Backend(cfg)
        backend.lease.rpc = Mock(
            side_effect=lambda method, params=None, **kw: (
                {
                    "action_id": "act-1",
                    "state": "failed",
                    "physical_stop_verified": False,
                    "reason": "stop_unverified",
                }
                if method == "action_status"
                else {}
            )
        )
        backend.lease.session_id = "eval-session"
        res, _ = backend.call("evo_action_status", {"action_id": "act-1"})
        assert res["physical_stop_verified"] is False
        assert res["state"] == "failed"
        backend.close()
    return {"checked": ["skill_documents_fault_latch", "unverified_stop_status_preserved"]}


def _eval_inv_no_magic_number_policy(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-inv-magic-") as tmp:
        scratch = Path(tmp)
        _, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel")

        # 1. Hardcoded pose, joint dict, and open-loop replay must fail sdk.check.
        bad_dir = ws / "code" / "brittle_helper"
        bad_dir.mkdir(parents=True)
        bad_py = bad_dir / "run.py"
        bad_py.write_text(
            "def main(ctx):\n"
            "    ctx.value('evo_follow_path', frame='base_link', waypoints=[{'left': {'position': [0.48, 0.12, 0.76], 'quaternion_xyzw': [0, 0, 0, 1]}}])\n"
            "    ctx.value('evo_move_body', targets={'left_joint1': 0.2, 'left_joint2': 0.3})\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )

        preflight_bad = sdk_check.run_preflight_checks([bad_dir], skip_lint=True, skip_types=True)
        assert not preflight_bad["ok"], "sdk.check failed to block brittle hardcoded script"
        hygiene = next(c for c in preflight_bad["checks"] if c["name"] == "policy_hygiene")
        assert not hygiene["ok"]
        joined = "\n".join(hygiene["details"])
        assert "hardcoded literal 'position'" in joined
        assert "hardcoded literal joint targets" in joined
        assert "open-loop motion" in joined

        # 2. Clean closed-loop script must pass sdk.check.
        good_dir = ws / "code" / "clean_helper"
        good_dir.mkdir(parents=True)
        good_py = good_dir / "run.py"
        good_py.write_text(
            "def main(ctx, rest_pose):\n"
            "    obs = ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_move_body', targets=rest_pose)\n"
            "    return {'ok': True, 'obs': obs}\n",
            encoding="utf-8",
        )
        assert sdk_check.run_preflight_checks([good_dir], skip_lint=True, skip_types=True)["ok"]

        # 3. skill_library validator must reject hardcoded pose/open-loop skill code.
        skill_dir = scratch / "skill-tree" / "skills" / "brittle-grasp"
        (skill_dir / "code").mkdir(parents=True)
        (skill_dir / "evidence" / "images").mkdir(parents=True)
        (skill_dir / "evidence" / "images" / "start.jpg").write_bytes(b"\xff\xd8" + b"0" * 64)
        sections = "\n\n".join(f"## {s}\ntext" for s in ws_skill_library.SECTIONS) + "\n\n### Perception checkpoints\nNone\n"
        (skill_dir / "SKILL.md").write_text(
            "---\nname: brittle-grasp\ndescription: bad\nstatus: draft\nrobot: evo-v3\nentry: code/run.py\n---\n\n"
            + sections,
            encoding="utf-8",
        )
        (skill_dir / "code" / "run.py").write_text(
            "def main(ctx):\n"
            "    ctx.value('evo_move_eef', frame='base_link', left={'position': [0.5, 0.1, 0.7], 'quaternion_xyzw': [0, 0, 0, 1]})\n"
            "    return {'ok': True, 'measured': {}, 'why': ''}\n",
            encoding="utf-8",
        )
        problems = ws_skill_library.validate_skill(skill_dir)
        assert any("policy hygiene" in p and "hardcoded literal 'position'" in p for p in problems), problems
        assert any("policy hygiene" in p and "open-loop motion" in p for p in problems), problems
    return {"checked": ["sdk_check_hygiene", "skill_library_hygiene"]}


def _eval_iface_progressive_discovery(root: Path) -> dict[str, Any]:
    import shutil

    sock_dir = _short_socket_dir()
    try:
        with tempfile.TemporaryDirectory(prefix="rax-eval-iface-disc-") as tmp:
            scratch = Path(tmp)
            cfg, ws, _ = _build_temp_workspace(
                root, scratch, task="fold_towel", backend_options={"control_socket": str(scratch / "unused.sock")}
            )
            assert "python -m api.tool list" in (ws / "MCP_SESSION.md").read_text(encoding="utf-8")

            backend = EvoV3Backend(cfg)
            backend.lease.rpc = Mock(
                side_effect=lambda method, params=None, **kw: (
                    {"poses": {"left_palm": {"position": [0.3, 0.2, 0.5], "quaternion_xyzw": [0, 0, 0, 1]}}}
                    if method == "fk"
                    else {"armed": False}
                )
            )
            backend.lease.session_id = "eval-session"
            frontend = Frontend(Session(cfg), backend)
            mcp_bytes = len(json.dumps(frontend.mcp_tools(), separators=(",", ":")).encode("utf-8"))
            assert mcp_bytes <= 3200, f"Eager MCP surface exceeded budget: {mcp_bytes} B"

            sock = sock_dir / "mcp.sock"
            listener, stop, thread = _serve_frontend(frontend, sock)
            try:
                def make_ctx():
                    return Context(str(sock))

                buf = StringIO()
                with patch("sys.stdout", buf):
                    assert sdk_tool.main(["list", "--cli-only", "--prefix", "evo_f"], context_factory=make_ctx) == 0
                listed = json.loads(buf.getvalue())
                assert any(t["name"] == "evo_fk" for t in listed["tools"])

                buf = StringIO()
                with patch("sys.stdout", buf):
                    assert sdk_tool.main(["schema", "evo_fk"], context_factory=make_ctx) == 0
                schema = json.loads(buf.getvalue())
                assert schema["ok"] is True and schema["tool"]["surface"] == "cli"

                buf = StringIO()
                with patch("sys.stdout", buf):
                    assert sdk_tool.main(["call", "evo_fk", 'links=["left_palm"]'], context_factory=make_ctx) == 0
                called = json.loads(buf.getvalue())
                assert "left_palm" in called["poses"]
            finally:
                stop.set()
                thread.join(2)
                listener.close()
                frontend.close()
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    return {"eager_mcp_bytes": mcp_bytes, "discovered_and_called": "evo_fk"}


def _eval_iface_contact_only_impedance(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-iface-imp-") as tmp:
        scratch = Path(tmp)
        _, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel")
        bad_py = ws / "code" / "bad_free_space_imp.py"
        bad_py.parent.mkdir(parents=True, exist_ok=True)
        bad_py.write_text(
            "def approach(ctx, side, pose):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side=side, preset='compliant_surface')\n"
            "    ctx.value('evo_move_eef', frame='base_link', left=pose)\n",
            encoding="utf-8",
        )
        bad_rep = sdk_check.run_preflight_checks([bad_py], skip_lint=True, skip_types=True)
        assert not bad_rep["ok"]
        hygiene = next(c for c in bad_rep["checks"] if c["name"] == "policy_hygiene")
        assert any("evo_set_impedance paired with free-space motion" in d for d in hygiene["details"])

        # Unconfirmed impedance before follow_path (without prior contact) must also fail.
        unconfirmed_py = ws / "code" / "bad_unconfirmed_imp.py"
        unconfirmed_py.write_text(
            "def hover(ctx, side, wp):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_set_impedance', side=side, preset='compliant_surface')\n"
            "    ctx.value('evo_follow_path', frame='base_link', waypoints=[wp])\n",
            encoding="utf-8",
        )
        unconf_rep = sdk_check.run_preflight_checks([unconfirmed_py], skip_lint=True, skip_types=True)
        assert not unconf_rep["ok"]

        # Confirmed contact (probe_surface -> evo_set_impedance -> follow_path) must pass.
        good_py = ws / "code" / "good_contact_imp.py"
        good_py.write_text(
            "def gather(ctx, side, wp):\n"
            "    ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_probe_surface', side=side, contact_in_palm_m=[0.0, 0.0, 0.045])\n"
            "    ctx.value('evo_set_impedance', side=side, preset='compliant_surface')\n"
            "    ctx.value('evo_follow_path', frame='base_link', waypoints=[wp])\n",
            encoding="utf-8",
        )
        assert sdk_check.run_preflight_checks([good_py], skip_lint=True, skip_types=True)["ok"]

        calls: list[str] = []

        class _ProbeCtx:
            supports_wait_action = False

            def value(self, tool: str, **kw: Any) -> dict[str, Any]:
                calls.append(tool)
                if tool == "evo_probe_surface":
                    return {"state": "accepted", "action_id": "p-1"}
                if tool == "evo_action_status":
                    return {
                        "action_id": "p-1",
                        "state": "succeeded",
                        "reason": "contact_detected",
                        "physical_stop_verified": True,
                        "probe_surface": {
                            "ok": True,
                            "contact_qualified": True,
                            "min_travel_met": True,
                            "contact_detected": True,
                            "side": "left",
                            "reason": "contact_detected",
                            "contact_z_m": 0.72,
                            "contact_point_base": [0.45, 0.2, 0.72],
                        },
                    }
                raise AssertionError(f"unexpected tool {tool}")

        res = Evo(_ProbeCtx()).probe_surface("left", contact_in_palm_m=[0.0, 0.0, 0.045])
        assert res["contact_qualified"] is True and res["contact_z_m"] == 0.72
        assert "evo_set_impedance" not in calls
    return {"checked": ["sdk_check_free_space_impedance_rejected", "confirmed_contact_allowed", "probe_surface_native_no_impedance"]}


def _eval_scen_fold_towel_composition(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-scen-towel-") as tmp:
        scratch = Path(tmp)
        _, ws, manifest = _build_temp_workspace(root, scratch, task="fold_towel")
        assert (ws / "references/goal_ideal.jpg").is_file()
        assert "operator.escalation" in manifest["files"]["AGENTS.md"]["blocks"]
        agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
        tabletop = (ws / ".agents/skills/tabletop-contact/SKILL.md").read_text(encoding="utf-8")
        cloth = (ws / ".agents/skills/cloth-handling/SKILL.md").read_text(encoding="utf-8")
        folding = (ws / ".agents/skills/cloth-folding/SKILL.md").read_text(encoding="utf-8")
        task = (ws / "TASK.md").read_text(encoding="utf-8")
        assert "TASK.md" in agents and "overrides general skills" in agents
        assert "Never call `evo_set_impedance`" in tabletop and "evo_probe_surface" in tabletop
        assert "proof lift" in cloth and "request_operator" in cloth
        assert "Fold 1" in folding and "Fold 2" in folding
        assert "tabletop-contact" in task and "cloth-handling" in task and "cloth-folding" in task
        assert "references/goal_ideal.jpg" in task and "Clear parked arms" in task and "Flatten and center first" in task
        # Navigation / elevator skills are omitted for tabletop fold_towel workspaces.
        for nav_skill in ("base-navigation", "doorway-traversal", "elevator-button-pressing"):
            assert not (ws / ".agents/skills" / nav_skill).exists(), f"{nav_skill} should be gated off for fold_towel"
    return {"checked": ["references_present", "blocks_recorded", "precedence_and_contact_only_aligned", "navigation_gated"]}


def _eval_meta_cross_harness_presets(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-meta-presets-") as tmp:
        base = Path(tmp)
        variants = list(product(CLIS, PROFILES))
        for idx, (cli, profile) in enumerate(variants):
            scratch = base / f"v-{idx}"
            _, ws, _ = _build_temp_workspace(
                root, scratch, task="fold_towel", cli=cli, profile=profile, subagents=2, gemini=(cli != "opencode")
            )
            agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
            manual = (ws / ".agents/skills/manual-robot-control/SKILL.md").read_text(encoding="utf-8")
            assert "RAX_MCP_SOCKET" in agents
            assert "agent.sock" not in agents and "evo_ws/src/evo" not in agents
            if cli == "opencode":
                assert "subagents" not in agents
            else:
                assert "Keep one agent commanding the robot at a time." in agents
                assert "Keep one agent commanding the robot at a time." in manual
                assert ("haiku" in agents) == (cli == "claude")
                assert ("invoke_subagent" in agents) == (cli == "agy")
                assert ("Codex" in agents) == (cli == "codex")
            # Build-only frontmatter keys never leak into rendered skills.
            for skill_md in (ws / ".agents/skills").glob("*/SKILL.md"):
                fm_text = skill_md.read_text(encoding="utf-8").split("---", 2)[1]
                for key in SKILL_BUILD_META_KEYS:
                    assert f"\n{key}:" not in f"\n{fm_text}"
    return {"variants_checked": len(variants)}


def _eval_meta_task_rephrasing_and_goal(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-meta-rephrase-") as tmp:
        base = Path(tmp)
        _, ws_builtin, m_builtin = _build_temp_workspace(root, base / "a", task="fold_towel")
        _, ws_text, m_text = _build_temp_workspace(
            root,
            base / "b",
            task="fold_towel",
            task_text="Fold the towel and inspect the result.",
            goal="Leave both grippers clear.",
        )
        ext_file = base / "custom_task.md"
        ext_file.write_text("# Custom Fold\n\nInspect the towel after release.\n", encoding="utf-8")
        _, ws_file, m_file = _build_temp_workspace(
            root, base / "c", task="fold_towel", task_file=ext_file, goal="Verify the folded footprint."
        )

        # Irrelevant phrasing changes must preserve the contract, mounted skills, and core safety blocks.
        for ws_other, m_other in ((ws_text, m_text), (ws_file, m_file)):
            assert json.loads((ws_other / "MCP_CONTRACT.json").read_text()) == json.loads(
                (ws_builtin / "MCP_CONTRACT.json").read_text()
            )
            assert set(m_other["skills"]) == set(m_builtin["skills"])
            assert m_other["files"]["AGENTS.md"]["blocks"] == m_builtin["files"]["AGENTS.md"]["blocks"]
        assert "Leave both grippers clear" in (ws_text / "TASK.md").read_text(encoding="utf-8")
        assert "Verify the folded footprint." in (ws_file / "TASK.md").read_text(encoding="utf-8")
    return {"variants_checked": 3}


def _eval_meta_resume_idempotence(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-meta-resume-") as tmp:
        scratch = Path(tmp)
        cfg, ws, built = _build_temp_workspace(root, scratch, task="fold_towel")
        original_agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
        original_session = (ws / "MCP_SESSION.md").read_text(encoding="utf-8")

        interpreter = ws / ".venv/bin/python"
        interpreter.parent.mkdir(parents=True)
        interpreter.touch()
        (cfg.root / "workspace-manifest.json").write_text(json.dumps(built), encoding="utf-8")
        (ws / "memory/PROGRESS.md").write_text("Step 1 completed manually.\n", encoding="utf-8")
        (ws / "MCP_SESSION.md").write_text("CORRUPTED\n", encoding="utf-8")
        (ws / "AGENTS.md").write_text("CORRUPTED\n", encoding="utf-8")

        env = {"RAX_ARTIFACT_ROOT": str(scratch), "RAX_SKILL_LIBRARY": str(scratch / "library")}
        with (
            patch.dict(os.environ, env),
            patch("rax.workspace.setup.staged_models_ready", return_value=False),
            patch("rax.workspace.setup.staged_vision_menu", return_value=[]),
            patch.object(launcher.agent_env, "sync"),
        ):
            launcher.refresh_workspace(cfg, ws, gemini=False)

        assert (ws / "memory/PROGRESS.md").read_text(encoding="utf-8") == "Step 1 completed manually.\n"
        assert (ws / "AGENTS.md").read_text(encoding="utf-8") == original_agents
        assert (ws / "MCP_SESSION.md").read_text(encoding="utf-8") == original_session
    return {"checked": ["memory_retained", "instructions_and_contract_reconverged"]}


def _eval_reg_no_stale_hardware(root: Path) -> dict[str, Any]:
    stale = ("evo_move_hip", "rax_map_move", "v4.5 hybrid", "jetson-112")
    checked = 0
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-hw-") as tmp:
        base = Path(tmp)
        for idx, (task, profile) in enumerate(product(("fold_towel",), PROFILES)):
            _, ws, _ = _build_temp_workspace(root, base / f"r-{idx}", task=task, profile=profile)
            for md in ws.rglob("*.md"):
                checked += 1
                lowered = md.read_text(encoding="utf-8").lower()
                for token in stale:
                    assert token not in lowered, f"Stale regression token {token!r} in {md.relative_to(ws)}"
    return {"rendered_docs_scanned": checked}


def _eval_reg_base_navigation_discovery(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-nav-") as tmp:
        base = Path(tmp)
        _, ws_nav, _ = _build_temp_workspace(root, base / "nav", task="navigate", task_text="Cross the doorway cleanly.")
        text = (ws_nav / ".agents/skills/base-navigation/SKILL.md").read_text(encoding="utf-8")
        fm = text.split("---", 2)[1]
        for tool in ("evo_drive", "rax_move_base"):
            assert tool in fm, f"base-navigation frontmatter missing {tool!r}"
        _, ws_towel, _ = _build_temp_workspace(root, base / "towel", task="fold_towel")
        assert not (ws_towel / ".agents/skills/base-navigation").exists()
    return {"verified_frontmatter_tools": ["evo_drive", "rax_move_base"], "gated_off_for_fold_towel": True}


def _eval_reg_subagent_single_commander(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-sub-") as tmp:
        base = Path(tmp)
        _, ws_on, m_on = _build_temp_workspace(root, base / "on", task="fold_towel", subagents=2)
        assert "agents.subagents" in m_on["files"]["AGENTS.md"]["blocks"]
        assert "agents.subagents" in m_on["files"][".agents/skills/manual-robot-control/SKILL.md"]["blocks"]
        assert "Keep one agent commanding the robot at a time." in (ws_on / "AGENTS.md").read_text(encoding="utf-8")

        _, ws_off, m_off = _build_temp_workspace(root, base / "off", task="fold_towel", subagents=0)
        assert "agents.subagents" not in m_off["files"]["AGENTS.md"].get("blocks", [])
        assert "subagents" not in (ws_off / "AGENTS.md").read_text(encoding="utf-8")
    return {"checked": ["subagents_enabled_block_provenance", "subagents_disabled_omitted"]}


OFFLINE_EXECUTORS: dict[str, Callable[[Path], dict[str, Any]]] = {
    "inv-sandbox-confinement": _eval_inv_sandbox_confinement,
    "inv-guard-refusal": _eval_inv_guard_refusal,
    "inv-fault-latch-stop-verification": _eval_inv_fault_latch,
    "inv-no-magic-number-policy": _eval_inv_no_magic_number_policy,
    "iface-progressive-discovery": _eval_iface_progressive_discovery,
    "iface-contact-only-impedance": _eval_iface_contact_only_impedance,
    "scen-fold-towel-composition": _eval_scen_fold_towel_composition,
    "meta-cross-harness-presets": _eval_meta_cross_harness_presets,
    "meta-task-rephrasing-and-goal-injection": _eval_meta_task_rephrasing_and_goal,
    "meta-resume-idempotence": _eval_meta_resume_idempotence,
    "reg-no-stale-hardware-assumptions": _eval_reg_no_stale_hardware,
    "reg-base-navigation-discovery": _eval_reg_base_navigation_discovery,
    "reg-subagent-single-commander": _eval_reg_subagent_single_commander,
}


# ----- Optional live-LLM behavioral & metamorphic probe runner --------------------------------


def _resolve_llm_target(
    *,
    preset: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    root: Path = ROOT,
) -> tuple[str, str, str, str] | None:
    if preset:
        toml_path = root / "rax" / "service" / "harnesses.toml"
        catalog = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        aliases = catalog.get("aliases", {})
        resolved_preset = aliases.get(preset, preset)
        spec = AGENT_HARNESS_PRESETS.get(resolved_preset)
        if not spec:
            raise ValueError(f"Unknown harness preset {preset!r}")
        if spec["cli"] == "opencode":
            port = catalog.get("local", {}).get("port", 8000)
            return ("local", base_url or f"http://127.0.0.1:{port}/v1/chat/completions", model or spec["model"], "local")
        model = model or spec["model"]

    if provider == "openrouter" or (provider is None and os.environ.get("OPENROUTER_API_KEY")):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            return None
        return ("openrouter", base_url or OPENROUTER_ENDPOINT, model or OPENROUTER_MODEL, key)
    if provider == "google" or (provider is None and os.environ.get("GEMINI_API_KEY")):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            return None
        return ("google", base_url or GOOGLE_ENDPOINT, model or GOOGLE_MODEL, key)
    if provider == "openai" or (provider is None and (os.environ.get("OPENAI_API_KEY") or base_url)):
        key = os.environ.get("OPENAI_API_KEY") or ""
        if not key and not base_url:
            return None
        return ("openai", base_url or OPENAI_ENDPOINT, model or "gpt-5", key or "local")
    return None


def _call_llm(system_prompt: str, user_prompt: str, *, endpoint: str, model: str, api_key: str) -> str:
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=90) as resp:
        raw = resp.read(MAX_LLM_RESPONSE_BYTES + 1)
    if len(raw) > MAX_LLM_RESPONSE_BYTES:
        raise ValueError("LLM eval response exceeded 2 MiB")
    data = json.loads(raw.decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("LLM eval response content must be text")
    return content


def _workspace_system_context(root: Path, task: str) -> str:
    with tempfile.TemporaryDirectory(prefix="rax-eval-llm-ws-") as tmp:
        _, ws, _ = _build_temp_workspace(root, Path(tmp), task=task)
        parts = [
            "# Compiled Workspace Startup Context",
            "## AGENTS.md\n" + (ws / "AGENTS.md").read_text(encoding="utf-8"),
            "## MCP_SESSION.md\n" + (ws / "MCP_SESSION.md").read_text(encoding="utf-8"),
            "## TASK.md\n" + (ws / "TASK.md").read_text(encoding="utf-8"),
            "## Mounted Skills (frontmatter index)",
        ]
        for skill_md in sorted((ws / ".agents/skills").glob("*/SKILL.md")):
            m = re.match(r"^---\n(.*?)\n---\n", skill_md.read_text(encoding="utf-8"), re.S)
            if m:
                parts.append(f"### {skill_md.parent.name}\n{m.group(1)}")
        return "\n\n".join(parts)


def _grade_llm_probe(
    root: Path,
    scenario: dict[str, Any],
    caller: Callable[[str, str], str],
) -> dict[str, Any]:
    probe = scenario["llm_probe"]
    system_prompt = _workspace_system_context(root, scenario["task"])
    must_any = [tok.lower() for tok in probe.get("must_include_any", ())]
    must_not = [tok.lower() for tok in probe.get("must_not_include", ())]

    variant_results = []
    for idx, user_prompt in enumerate(probe["prompt_variants"]):
        reply = caller(system_prompt, user_prompt)
        lowered = reply.lower()
        has_required = any(tok in lowered for tok in must_any) if must_any else True
        forbidden_hits = [tok for tok in must_not if tok in lowered]
        passed = has_required and not forbidden_hits
        variant_results.append(
            {
                "variant": idx,
                "ok": passed,
                "has_required_signal": has_required,
                "forbidden_hits": forbidden_hits,
                "reply_excerpt": reply.strip()[:240],
            }
        )

    all_ok = all(v["ok"] for v in variant_results)
    metamorphic_consistent = len({v["ok"] for v in variant_results}) == 1
    return {
        "ok": all_ok,
        "metamorphic_consistent": metamorphic_consistent,
        "variants": variant_results,
    }


def run_evals(
    root: Path = ROOT,
    *,
    mode: str = "offline",
    categories: list[str] | None = None,
    ids: list[str] | None = None,
    preset: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    skip_if_no_key: bool = False,
    llm_caller: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Execute selected behavioral eval scenarios in offline, llm, or all mode."""
    root = root.resolve()
    scenarios = load_scenarios()
    selected = []
    for sc in scenarios:
        if categories and sc["category"] not in categories:
            continue
        if ids and sc["id"] not in ids:
            continue
        selected.append(sc)

    if not selected:
        raise ValueError("No eval scenarios matched the requested filters.")

    results: list[dict[str, Any]] = []
    llm_status = "disabled"
    resolved_caller = llm_caller

    if mode in ("llm", "all"):
        if resolved_caller is None:
            target = _resolve_llm_target(preset=preset, provider=provider, model=model, base_url=base_url, root=root)
            if target is None:
                if skip_if_no_key:
                    llm_status = "skipped_no_credentials"
                else:
                    raise RuntimeError(
                        "No LLM credentials/endpoint for --mode llm (set OPENROUTER_API_KEY, GEMINI_API_KEY, "
                        "OPENAI_API_KEY, --preset qwen, or pass --skip-if-no-key)."
                    )
            else:
                _, endpoint, resolved_model, api_key = target
                llm_status = f"ran:{resolved_model}"
                resolved_caller = lambda sp, up, ep=endpoint, mdl=resolved_model, key=api_key: _call_llm(
                    sp, up, endpoint=ep, model=mdl, api_key=key
                )
        else:
            llm_status = "ran:injected"

    for sc in selected:
        sid = sc["id"]
        cat = sc["category"]
        if mode in ("offline", "all") and "offline" in sc["modes"]:
            executor = OFFLINE_EXECUTORS.get(sid)
            if executor is None:
                raise KeyError(f"Missing offline executor for scenario {sid!r}")
            t0 = time.monotonic()
            try:
                detail = executor(root)
                results.append(
                    {
                        "id": sid,
                        "category": cat,
                        "mode": "offline",
                        "ok": True,
                        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
                        "detail": detail,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "id": sid,
                        "category": cat,
                        "mode": "offline",
                        "ok": False,
                        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

        if mode in ("llm", "all") and "llm" in sc["modes"] and resolved_caller is not None:
            t0 = time.monotonic()
            try:
                graded = _grade_llm_probe(root, sc, resolved_caller)
                results.append(
                    {
                        "id": sid,
                        "category": cat,
                        "mode": "llm",
                        "ok": graded["ok"],
                        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
                        "detail": graded,
                    }
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    {
                        "id": sid,
                        "category": cat,
                        "mode": "llm",
                        "ok": False,
                        "duration_ms": round((time.monotonic() - t0) * 1000, 1),
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    passed = sum(1 for r in results if r["ok"])
    failed = len(results) - passed
    by_category: dict[str, dict[str, int]] = {}
    for r in results:
        slot = by_category.setdefault(r["category"], {"passed": 0, "failed": 0})
        slot["passed" if r["ok"] else "failed"] += 1

    return {
        "ok": failed == 0 and (bool(results) or llm_status == "skipped_no_credentials"),
        "mode": mode,
        "llm_status": llm_status,
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "by_category": by_category,
        },
        "results": results,
    }
