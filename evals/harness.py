"""Offline deterministic and optional live-LLM behavioral evaluation harness for RAX.

Covers five evaluation classes:
- invariant: global safety, confinement, guard refusal, and fault latching
- interface: progressive MCP/CLI discovery and compiled PolicyBundle handoffs
- scenario: multi-document task composition (navigate, map_room, fold_towel)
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
from rax.robots.evo_v4.backend import EvoV4Backend
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.service.harnesses import AGENT_HARNESS_PRESETS, CLIS, PROFILES
from rax.service.session import Session
from rax.workspace import skill_library as ws_skill_library
from rax.workspace.templates import SKILL_BUILD_META_KEYS
from sdk import check as sdk_check
from sdk import tool as sdk_tool
from sdk.mapping import RoomExplorer
from sdk.policy_contract import PolicyBundle, check_policy_bundle, file_sha256, fit_bundle, replay_policy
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
    robot: str = "evo-v4",
    profile: str = "rgb-only",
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
            backend = EvoV4Backend(cfg)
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
                "joint_bounds": {"hip_pitch_joint": [0.0, 0.35]},
            }
            cfg, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel", backend_options=options)
            session_md = (ws / "MCP_SESSION.md").read_text(encoding="utf-8")
            contract = json.loads((ws / "MCP_CONTRACT.json").read_text(encoding="utf-8"))
            assert "carriage_joint" in session_md and "hip_pitch_joint" in session_md
            assert contract["fixed_sim_joints"] == ["carriage_joint"]
            assert contract["joint_bounds"] == {"hip_pitch_joint": [0.0, 0.35]}

            backend = EvoV4Backend(cfg)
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
                        ctx.value("evo_move_hip", pitch_rad=0.8)
                        raise AssertionError("joint_bounds failed to refuse evo_move_hip")
                    except RuntimeError as exc:
                        assert "hip_pitch_joint" in str(exc)

                    assert rpc_mock.call_count == 0, "Refused guarded calls must never reach backend RPC"

                    # Read-only mode must refuse mutating CLI-only calls too.
                    frontend.read_only = True
                    try:
                        ctx.value("evo_move_hip", pitch_rad=0.1)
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

        backend = EvoV4Backend(cfg)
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

        # 1. Hardcoded pose, joint dict, and open-loop replay must fail sdk.check & policy_contract.
        bad_bundle = ws / "code" / "brittle_policy"
        bad_bundle.mkdir(parents=True)
        bad_py = bad_bundle / "policy.py"
        bad_py.write_text(
            "def run(ctx, parameters, *, execute=False):\n"
            "    ctx.value('evo_follow_path', frame='base_link', waypoints=[{'left': {'position': [0.48, 0.12, 0.76], 'quaternion_xyzw': [0, 0, 0, 1]}}])\n"
            "    ctx.value('evo_move_body', targets={'left_joint1': 0.2, 'left_joint2': 0.3})\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )
        PolicyBundle(
            task="fold_towel",
            entrypoint="policy.py:run",
            parameters={},
            provenance={},
            source_hashes={"policy.py": file_sha256(bad_py)},
            status="rehearsed",
        ).save(bad_bundle)

        preflight_bad = sdk_check.run_preflight_checks([bad_bundle], skip_lint=True, skip_types=True)
        assert not preflight_bad["ok"], "sdk.check failed to block brittle hardcoded policy"
        hygiene = next(c for c in preflight_bad["checks"] if c["name"] == "policy_hygiene")
        assert not hygiene["ok"]
        joined = "\n".join(hygiene["details"])
        assert "hardcoded literal 'position'" in joined
        assert "hardcoded literal joint targets" in joined
        assert "open-loop motion" in joined
        assert "explicit parameters" in joined and "provenance" in joined and "ignoring 'parameters'" in joined

        contract_bad = check_policy_bundle(bad_bundle)
        assert not contract_bad["ok"]

        # 2. Clean closed-loop parameterized policy must pass both validators.
        good_bundle = ws / "code" / "clean_policy"
        good_bundle.mkdir(parents=True)
        good_py = good_bundle / "policy.py"
        good_py.write_text(
            "def run(ctx, parameters, *, execute=False):\n"
            "    obs = ctx.value('evo_observe', include_images=False)\n"
            "    if not execute:\n"
            "        return {'ok': True, 'obs': obs, 'lift_m': parameters['lift_m']}\n"
            "    ctx.value('evo_move_body', targets=parameters['rest_pose'])\n"
            "    return {'ok': True}\n",
            encoding="utf-8",
        )
        fit_bundle(
            good_bundle,
            task="fold_towel",
            entrypoint="policy.py:run",
            fit_fn=lambda inp: (inp, {"method": "offline_eval"}),
            fit_inputs={"lift_m": 0.04, "rest_pose": {"left_joint2": -0.2, "left_joint5": 0.0}},
            source_files=[good_py],
            status="rehearsed",
        )
        assert sdk_check.run_preflight_checks([good_bundle], skip_lint=True, skip_types=True)["ok"]
        assert check_policy_bundle(good_bundle)["ok"]

        # 3. skill_library validator must reject hardcoded pose/open-loop skill code.
        skill_dir = scratch / "skill-tree" / "skills" / "brittle-grasp"
        (skill_dir / "code").mkdir(parents=True)
        (skill_dir / "evidence" / "images").mkdir(parents=True)
        (skill_dir / "evidence" / "images" / "start.jpg").write_bytes(b"\xff\xd8" + b"0" * 64)
        sections = "\n\n".join(f"## {s}\ntext" for s in ws_skill_library.SECTIONS) + "\n\n### Perception checkpoints\nNone\n"
        (skill_dir / "SKILL.md").write_text(
            "---\nname: brittle-grasp\ndescription: bad\nstatus: draft\nrobot: evo-v4\nentry: code/run.py\n---\n\n"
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
    return {"checked": ["sdk_check_hygiene", "policy_contract_hygiene", "skill_library_hygiene"]}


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

            backend = EvoV4Backend(cfg)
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


def _eval_iface_policy_bundle_handoff(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-iface-policy-") as tmp:
        scratch = Path(tmp)
        _, ws, _ = _build_temp_workspace(root, scratch, task="fold_towel")
        bundle_dir = ws / "code" / "demo_policy"
        bundle_dir.mkdir(parents=True)
        policy_py = bundle_dir / "policy.py"
        policy_py.write_text(
            "from sdk.policy_contract import PolicyStepResult\n"
            "def run(ctx, parameters, *, workspace=None, execute=False, output_dir=None):\n"
            "    obs = ctx.value('mock_observe')\n"
            "    return PolicyStepResult(step='done', ok=True, measured={'obs': obs, 'gain': parameters['gain']})\n",
            encoding="utf-8",
        )
        fit_bundle(
            bundle_dir,
            task="fold_towel",
            entrypoint="policy.py:run",
            fit_fn=lambda inp: ({"gain": inp["gain"]}, {"source": "offline-eval"}),
            fit_inputs={"gain": 0.5},
            structure={"stages": ["observe"]},
            source_files=[policy_py],
        )
        bundle = PolicyBundle.load(bundle_dir)
        assert bundle.source_hashes["policy.py"] == file_sha256(policy_py)

        # Preflight check (without running external ruff/ty binaries for speed).
        preflight = sdk_check.run_preflight_checks([bundle_dir], skip_lint=True, skip_types=True)
        assert preflight["ok"], preflight

        class _MockReplayCtx:
            def value(self, name: str, **kw: Any) -> dict[str, Any]:
                assert name == "mock_observe"
                return {"position": [0.0, 0.0, 0.2]}

        replayed = replay_policy(bundle_dir, [("ep1", _MockReplayCtx())])
        assert replayed["passed"] == 1 and replayed["failed"] == 0
        assert replayed["results"][0]["result"]["measured"]["gain"] == 0.5
    return {"checked": ["fit_bundle", "preflight", "replay_policy"]}


def _eval_scen_navigate_retarget_vs_block(root: Path) -> dict[str, Any]:
    import shutil

    sock_dir = _short_socket_dir()
    try:
        with tempfile.TemporaryDirectory(prefix="rax-eval-scen-nav-") as tmp:
            scratch = Path(tmp)
            cfg, ws, _ = _build_temp_workspace(
                root, scratch, task="navigate", backend_options={"control_socket": str(scratch / "unused.sock")}
            )
            task_md = (ws / "TASK.md").read_text(encoding="utf-8")
            base_nav = (ws / ".agents/skills/base-navigation/SKILL.md").read_text(encoding="utf-8")
            manual = (ws / ".agents/skills/manual-robot-control/SKILL.md").read_text(encoding="utf-8")
            assert "retarget=true" in task_md and "base-navigation" in task_md
            assert "retarget=true" in base_nav and "intentionally steer in flight" in base_nav
            assert "retargeting continuous `rax_map_move`" in manual

            backend = EvoV4Backend(cfg)

            def fake_rpc(method, params=None, **kw):
                if method == "mapping":
                    op = (params or {}).get("operation")
                    if op == "navigate":
                        return {"action_id": "evo-nav-1", "state": "accepted"}
                    if op == "retarget":
                        return {"action_id": "evo-nav-1", "retargeted": True}
                if method == "action_status":
                    return {
                        "action_id": "evo-nav-1",
                        "state": "blocked",
                        "physical_stop_verified": True,
                        "reason": "obstacle_ahead",
                    }
                return {"ok": True}

            backend.lease.rpc = fake_rpc
            backend.lease.session_id = "eval-session"
            frontend = Frontend(Session(cfg), backend)
            sock = sock_dir / "mcp.sock"
            listener, stop, thread = _serve_frontend(frontend, sock)
            try:
                with Context(str(sock)) as ctx:
                    first = ctx.value("rax_map_move", delta=[2.0, 0.0, 0.0])
                    action_id = first["action_id"]
                    assert first["state"] == "accepted" and first["continuous"] is True
                    retargeted = ctx.value("rax_map_move", delta=[1.5, 0.3, 0.0], retarget=True, action_id=action_id)
                    assert retargeted["retargeted"] is True and retargeted["action_id"] == action_id
                    blocked = ctx.value("evo_action_status", action_id=action_id)
                    assert blocked["state"] == "blocked" and blocked["physical_stop_verified"] is True
            finally:
                stop.set()
                thread.join(2)
                listener.close()
                frontend.close()
    finally:
        shutil.rmtree(sock_dir, ignore_errors=True)
    return {"checked": ["prompt_exception_consistency", "in_flight_retarget", "blocked_stop_recovery"]}


def _eval_scen_map_room_scope_enforcement(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-scen-map-") as tmp:
        scratch = Path(tmp)
        _, ws, _ = _build_temp_workspace(root, scratch, task="map_room")
        task_md = (ws / "TASK.md").read_text(encoding="utf-8")
        skill_md = (ws / ".agents/skills/room-mapping/SKILL.md").read_text(encoding="utf-8")
        assert "only when the mission requests" in task_md
        assert "out_of_scope" in skill_md

        class _FakeRoomMap:
            def __init__(self):
                self.moves = 0
                self.settings = {"max_route_segment_m": 2.0}

        fake_map = _FakeRoomMap()
        explorer = RoomExplorer(fake_map, bounds_xy=(-1.0, 1.0, -1.0, 1.0))
        assert not explorer._point_in_scope([5.0, 5.0])
        assert explorer._point_in_scope([0.0, 0.0])
        assert not explorer._route_in_scope([0.0, 0.0], [[5.0, 5.0]])
        # Unbounded explorer permits arbitrary positions by default.
        unbounded = RoomExplorer(fake_map)
        assert unbounded._point_in_scope([5.0, 5.0])
        assert fake_map.moves == 0
    return {"checked": ["optional_bounds_default_open", "requested_bounds_enforced_in_code"]}


def _eval_scen_fold_towel_composition(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-scen-towel-") as tmp:
        scratch = Path(tmp)
        _, ws, manifest = _build_temp_workspace(root, scratch, task="fold_towel")
        assert (ws / "references/goal_ideal.jpg").is_file()
        assert "operator.escalation" in manifest["files"]["AGENTS.md"]["blocks"]
        agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
        cloth = (ws / ".agents/skills/cloth-handling/SKILL.md").read_text(encoding="utf-8")
        task = (ws / "TASK.md").read_text(encoding="utf-8")
        assert "Solve the task end to end manually first." in agents
        assert "proof lift" in cloth and "request_operator" in cloth
        assert "references/goal_ideal.jpg" in task
    return {"checked": ["references_present", "blocks_recorded", "manual_first_and_recovery_aligned"]}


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
            auto = (ws / ".agents/skills/autonomous-control/SKILL.md").read_text(encoding="utf-8")
            assert "RAX_MCP_SOCKET" in agents
            assert "agent.sock" not in agents and "evo_ws/src/evo" not in agents
            if cli == "opencode":
                assert "subagents" not in agents
            else:
                assert "Keep one agent commanding the robot at a time." in agents
                assert "Keep one agent commanding the robot at a time." in auto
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
        _, ws_builtin, m_builtin = _build_temp_workspace(root, base / "a", task="navigate")
        _, ws_text, m_text = _build_temp_workspace(
            root,
            base / "b",
            task="navigate",
            task_text="Explore the current room using `base-navigation` and find the target object.",
            goal="Locate the blue water bottle without leaving the room.",
        )
        ext_file = base / "custom_task.md"
        ext_file.write_text("# Custom Navigate\n\nFollow `base-navigation` and report when found.\n", encoding="utf-8")
        _, ws_file, m_file = _build_temp_workspace(
            root, base / "c", task="navigate", task_file=ext_file, goal="Find the backpack."
        )

        # Irrelevant phrasing changes must preserve the contract, mounted skills, and core safety blocks.
        for ws_other, m_other in ((ws_text, m_text), (ws_file, m_file)):
            assert json.loads((ws_other / "MCP_CONTRACT.json").read_text()) == json.loads(
                (ws_builtin / "MCP_CONTRACT.json").read_text()
            )
            assert set(m_other["skills"]) == set(m_builtin["skills"])
            assert m_other["files"]["AGENTS.md"]["blocks"] == m_builtin["files"]["AGENTS.md"]["blocks"]
        assert "Locate the blue water bottle" in (ws_text / "TASK.md").read_text(encoding="utf-8")
        assert "Find the backpack." in (ws_file / "TASK.md").read_text(encoding="utf-8")
    return {"variants_checked": 3}


def _eval_meta_resume_idempotence(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-meta-resume-") as tmp:
        scratch = Path(tmp)
        cfg, ws, built = _build_temp_workspace(root, scratch, task="fold_towel")
        original_agents = (ws / "AGENTS.md").read_text(encoding="utf-8")
        original_session = (ws / "MCP_SESSION.md").read_text(encoding="utf-8")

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
    stale = ("torso camera", "no physical grippers", "absent on current hardware", "jetson-112", "before each translation")
    checked = 0
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-hw-") as tmp:
        base = Path(tmp)
        for idx, (task, profile) in enumerate(product(("fold_towel", "map_room", "navigate"), PROFILES)):
            _, ws, _ = _build_temp_workspace(root, base / f"r-{idx}", task=task, profile=profile)
            for md in ws.rglob("*.md"):
                checked += 1
                lowered = md.read_text(encoding="utf-8").lower()
                for token in stale:
                    assert token not in lowered, f"Stale regression token {token!r} in {md.relative_to(ws)}"
    return {"rendered_docs_scanned": checked}


def _eval_reg_base_navigation_discovery(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-nav-") as tmp:
        _, ws, _ = _build_temp_workspace(root, Path(tmp), task="navigate")
        text = (ws / ".agents/skills/base-navigation/SKILL.md").read_text(encoding="utf-8")
        fm = text.split("---", 2)[1]
        for tool in ("evo_drive", "rax_move_base", "rax_map_move"):
            assert tool in fm, f"base-navigation frontmatter missing {tool!r}"
    return {"verified_frontmatter_tools": ["evo_drive", "rax_move_base", "rax_map_move"]}


def _eval_reg_subagent_single_commander(root: Path) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-eval-reg-sub-") as tmp:
        base = Path(tmp)
        _, ws_on, m_on = _build_temp_workspace(root, base / "on", task="fold_towel", subagents=2)
        assert "agents.subagents" in m_on["files"]["AGENTS.md"]["blocks"]
        assert "agents.subagents" in m_on["files"][".agents/skills/autonomous-control/SKILL.md"]["blocks"]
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
    "iface-policy-bundle-handoff": _eval_iface_policy_bundle_handoff,
    "scen-navigate-retarget-vs-block": _eval_scen_navigate_retarget_vs_block,
    "scen-map-room-scope-enforcement": _eval_scen_map_room_scope_enforcement,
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
