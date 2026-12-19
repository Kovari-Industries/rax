"""Unit tests for Pixel-Code-Policy contract, generic --run-policy, safe_park, and agent_limits."""
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from types import SimpleNamespace
import threading

import pytest

from rax.operator.learn import cmd_learn
from rax.robots.mock import MockBackend
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.harness.policy_runner import run_policy_bundle
from rax.robots.evo_v3.safe_park import safe_park
from rax.service.session import Session
from sdk.evo import Evo
from sdk.policy_contract import (
    BUNDLE_SCHEMA,
    PolicyBundle,
    fit_bundle,
    check_policy_bundle,
    file_sha256,
    main as contract_main,
    load_policy,
    replay_policy,
    write_failure_bundle,
)


def _write_sample_policy(bundle_dir: Path, body: str) -> Path:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    entry = bundle_dir / "policy.py"
    entry.write_text(body)
    return entry


@pytest.mark.parametrize("key", ["fk_joint_map", "wrist_model_map", "arm_joint_calibration", "tracking_references"])
def test_policy_parameters_reject_joint_overrides(key):
    from sdk.policy_contract import apply_param_overrides

    params = {"observe": {"waypoints": [{key: {}}]}}
    with pytest.raises(ValueError, match=key):
        PolicyBundle(task="demo", entrypoint="policy.py:run", parameters=params)
    with pytest.raises(ValueError, match=key):
        apply_param_overrides({}, ["observe=" + json.dumps(params["observe"])])


def test_fit_load_verify_and_replay_policy(tmp_path):
    bdir = tmp_path / "demo_policy"
    _write_sample_policy(
        bdir,
        """
from sdk.policy_contract import PolicyStepResult

def run(ctx, params):
    val = ctx.value("observe")
    ok = val["x"] >= params["min_x"]
    return PolicyStepResult(
        step="check",
        ok=ok,
        measured={"x": val["x"], "min_x": params["min_x"]},
        why="" if ok else "below threshold",
        observation_ids=(val["obs_id"],),
    )
""",
    )

    def fit_fn(samples):
        return (
            {"min_x": min(samples)},
            {"source_trials": ["t1", "t2"], "count": len(samples)},
        )

    bundle = fit_bundle(
        bdir,
        task="demo_task",
        entrypoint="policy.py:run",
        fit_fn=fit_fn,
        fit_inputs=[0.25, 0.30, 0.40],
        structure={"steps": ["observe", "check"]},
    )
    assert bundle.schema == BUNDLE_SCHEMA
    assert (bdir / "policy.json").is_file()
    assert (bdir / "structure.json").is_file()
    assert bundle.parameters == {"min_x": 0.25}
    assert "policy.py" in bundle.source_hashes

    loaded, fn = load_policy(bdir)
    assert loaded.content_hash() == bundle.content_hash()

    class ReplayCtx:
        def __init__(self, x, obs_id):
            self._x = x
            self._obs = obs_id

        def value(self, tool):
            assert tool == "observe"
            return {"x": self._x, "obs_id": self._obs}

    report = replay_policy(
        bdir,
        [("ep_pass", ReplayCtx(0.30, "o1")), ("ep_fail", ReplayCtx(0.10, "o2"))],
    )
    assert report["episodes"] == 2
    assert report["passed"] == 1
    assert report["failed"] == 1
    assert report["pass_rate"] == pytest.approx(0.5)
    assert report["results"][0]["ok"] is True
    assert report["results"][1]["ok"] is False

    # Tampering with source code must fail hash verification.
    (bdir / "policy.py").write_text("def run(ctx, params):\n    return {'ok': True}\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_policy(bdir, verify_hashes=True)


def test_write_failure_bundle_copies_workspace_frames(tmp_path):
    ws = tmp_path / "agent-workspace"
    frame = ws / "runtime" / "frames" / "f1" / "base.jpg"
    frame.parent.mkdir(parents=True)
    frame.write_bytes(b"\xff\xd8demo\xff\xd9")

    out = tmp_path / "fail"
    target = write_failure_bundle(
        out,
        bundle_hash="a" * 64,
        step="grasp",
        error="zero_gather",
        observation_ids=["obs-1"],
        measured={"delta_p99_mm": 0.4},
        frames=["runtime/frames/f1/base.jpg"],
        workspace=ws,
    )
    data = json.loads(target.read_text())
    assert data["schema"] == "rax.failure-bundle/1"
    assert data["step"] == "grasp"
    assert data["frames"] == ["frames/base.jpg"]
    assert (out / "frames" / "base.jpg").read_bytes() == b"\xff\xd8demo\xff\xd9"


def test_policy_runner_over_real_rax_mcp_socket(tmp_path, monkeypatch):
    monkeypatch.setenv("RAX_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    session_root = tmp_path / "artifacts" / "sessions" / "policy-test"
    ws = session_root / "agent-workspace"
    ws.mkdir(parents=True)
    shutil.copytree(Path(__file__).resolve().parents[2] / "sdk", ws / "api")
    monkeypatch.syspath_prepend(str(ws))
    cfg = Configuration(root=session_root, task="demo_policy", robot="mock")
    session = Session(cfg)
    frontend = Frontend(session, MockBackend(cfg))

    sock_path = tmp_path / "rax.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(sock_path))
    listener.listen(8)
    stop = threading.Event()
    server = threading.Thread(target=frontend.serve_socket, args=(listener, stop), daemon=True)
    server.start()
    monkeypatch.setenv("RAX_MCP_SOCKET", str(sock_path))

    try:
        # 1. Passing policy talking through RAX MCP socket
        ok_dir = tmp_path / "ok_bundle"
        _write_sample_policy(
            ok_dir,
            """
def run(ctx, params, execute=False):
    st = ctx.value("status")
    return {"ok": st["task"] == params["expected_task"], "step": "status", "measured": {"execute": execute}}
""",
        )
        fit_bundle(
            ok_dir,
            task="demo_policy",
            entrypoint="policy.py:run",
            fit_fn=lambda _: ({"expected_task": "demo_policy"}, {"method": "test"}),
            fit_inputs=None,
        )
        summary = run_policy_bundle(ok_dir, ws, tmp_path / "run_ok", execute=True, episodes=2)
        assert summary["ok"] is True
        assert summary["episodes_completed"] == 2
        assert (tmp_path / "run_ok" / "result.json").is_file()

        # 2. Failing policy automatically emits a structured failure bundle
        fail_dir = tmp_path / "fail_bundle"
        _write_sample_policy(
            fail_dir,
            """
from api.policy_contract import PolicyStepResult

def run(ctx, params):
    ctx.value("status")
    return PolicyStepResult(step="verify", ok=False, why="target_missing", measured={"area": 0})
""",
        )
        fit_bundle(
            fail_dir,
            task="demo_policy",
            entrypoint="policy.py:run",
            fit_fn=lambda _: ({}, {"method": "test"}),
            fit_inputs=None,
        )
        fail_summary = run_policy_bundle(fail_dir, ws, tmp_path / "run_fail", episodes=1)
        assert fail_summary["ok"] is False
        fb = Path(fail_summary["outcomes"][0]["failure_bundle"])
        assert fb.is_file()
        fb_data = json.loads(fb.read_text())
        assert fb_data["step"] == "verify" and fb_data["error"] == "target_missing"
        replay = replay_policy(fail_dir, [SimpleNamespace(value=lambda name: {})])
        assert replay["failed"] == 1
        assert replay["results"][0]["result"] == fail_summary["outcomes"][0]["result"]
    finally:
        stop.set()
        server.join(timeout=3.0)
        listener.close()
        frontend.close()
        # Removing the workspace from sys.path alone leaves its API cached.
        # Later offline policies would raise a different EvoActionFailed class.
        for name, module in tuple(sys.modules.items()):
            if name == "api" or name.startswith("api."):
                source = getattr(module, "__file__", None)
                if source and Path(source).is_relative_to(ws / "api"):
                    del sys.modules[name]


def test_session_launcher_run_policy_cli_and_env(tmp_path, monkeypatch, mock_uv_sync):
    from rax.harness import session_launcher

    monkeypatch.setenv("RAX_ARTIFACT_ROOT", str(tmp_path / "artifacts"))
    root = tmp_path / "artifacts" / "sessions" / "s1"
    root.mkdir(parents=True)
    cfg = Configuration(root=root, task="demo", robot="mock")
    cfg_path = root / "configuration.json"
    cfg_path.write_text(json.dumps(cfg.to_dict()))

    bundle_dir = tmp_path / "bundle"
    _write_sample_policy(bundle_dir, "def run(ctx, params):\n    return {'ok': True}\n")
    fit_bundle(
        bundle_dir,
        task="demo",
        entrypoint="policy.py:run",
        fit_fn=lambda _: ({}, {"method": "test"}),
        fit_inputs=None,
    )

    captured = {}

    def fake_launch(config, runtime, command, remaining):
        captured["runtime"] = dict(runtime)
        captured["command"] = list(command)
        return 0

    monkeypatch.setenv("RAX_SHIP", "0")
    monkeypatch.setattr(session_launcher, "launch", fake_launch)
    monkeypatch.setattr(session_launcher.policy_sandbox, "which", lambda name: "/usr/bin/bwrap")
    with pytest.raises(SystemExit) as exc_info:
        session_launcher.main([
            "--config", str(cfg_path),
            "--no-gemini",
            "--run-policy", str(bundle_dir),
            "--policy-execute",
            "--policy-episodes", "3",
        ])
    assert exc_info.value.code == 0
    assert captured["runtime"]["policy_bundle"] == str(bundle_dir.resolve())
    assert captured["command"][0] == "/usr/bin/bwrap"
    assert "rax.harness.policy_runner" in captured["command"]
    command = captured["command"]
    checkout = Path(__file__).resolve().parents[2]
    mounted = {(command[i + 1], command[i + 2]) for i, flag in enumerate(command) if flag == "--ro-bind"}
    assert {(src, dst) for src, dst in mounted if Path(src).is_relative_to(checkout / "rax")} == {
        (str(checkout / "rax/json_io.py"), "/runtime/rax/json_io.py"),
        (str(checkout / "rax/harness/policy_runner.py"), "/runtime/rax/harness/policy_runner.py"),
    }
    assert "--execute" in captured["command"]
    assert captured["command"][captured["command"].index("--episodes") + 1] == "3"


def test_safe_park_host_and_sdk():
    class FakeEvoBackend:
        def __init__(self, *, armed=True, fault=None, active=None, preview_valid=True):
            self.armed = armed
            self.fault = fault
            self.active = active
            self.preview_valid = preview_valid
            self.calls = []
            self._counter = 0

        def call(self, name, args):
            self.calls.append((name, args))
            if name == "evo_status":
                return {
                    "feedback_fresh": True,
                    "armed": self.armed,
                    "motion_blocked": False,
                    "active_action": self.active,
                    "state": {"fault": self.fault},
                }, []
            if name == "evo_preview":
                return {"valid": self.preview_valid}, []
            if name in ("evo_hold", "evo_set_grip", "evo_move_body"):
                self._counter += 1
                if name == "evo_hold":
                    self.active = None
                return {"state": "accepted", "action_id": f"act-{self._counter}"}, []
            if name == "evo_action_status":
                return {"action_id": args["action_id"], "state": "succeeded", "physical_stop_verified": True}, []
            raise AssertionError(f"Unexpected call: {name}")

    rest = {"left": {"left_joint1": 0.0, "left_joint2": 0.1}, "right": {"right_joint1": 0.0}}
    backend = FakeEvoBackend(active="old-act")
    with pytest.raises(RuntimeError, match="active"):
        safe_park(backend, rest)

    receipt = safe_park(backend, rest, release_grippers=True, cancel_active=True, duration_s=2.0)
    assert receipt["ok"] is True and receipt["parked"] is True
    assert receipt["released_grippers"] == ["left", "right"]
    names = [n for n, _ in backend.calls]
    assert "evo_hold" in names and "evo_set_grip" in names and "evo_preview" in names and "evo_move_body" in names

    # Refuses when unarmed or faulted
    with pytest.raises(RuntimeError, match="not armed"):
        safe_park(FakeEvoBackend(armed=False), rest)
    with pytest.raises(RuntimeError, match="active fault"):
        safe_park(FakeEvoBackend(fault="overcurrent"), rest)

    # SDK Evo.safe_park over a Context-like wrapper
    class FakeCtx:
        def __init__(self, b):
            self.b = b

        def value(self, tool, **kwargs):
            return self.b.call(tool, kwargs)[0]

    sdk_backend = FakeEvoBackend()
    sdk_receipt = Evo(FakeCtx(sdk_backend)).safe_park(rest, release_grippers=True, duration_s=2.5)
    assert sdk_receipt["ok"] is True and sdk_receipt["released_grippers"] == ["left", "right"]


@pytest.mark.parametrize("execute", [False, True])
def test_managed_policy_series(tmp_path, monkeypatch, execute):
    from rax.harness import session_launcher
    from rax.operator import cli as operator_cli

    if not shutil.which("bwrap"):
        pytest.skip("Bubblewrap unavailable")
    probe = subprocess.run(["bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
                            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
                            "--ro-bind-try", "/lib64", "/lib64", "/usr/bin/true"], capture_output=True)
    if probe.returncode:
        pytest.skip(f"User namespaces unavailable: {probe.stderr!r}")
    monkeypatch.setenv("RAX_PYTHON", sys.executable)
    monkeypatch.setenv("RAX_SHIP", "0")
    source = tmp_path / "bundle"
    marker = tmp_path / "host-only"
    marker.touch()
    _write_sample_policy(source, """
from pathlib import Path

def run(ctx, params, workspace):
    assert not Path(params['marker']).exists()
    assert Path('/proc/self/ns/net').stat().st_ino != params['host_net']
    try:
        (workspace / 'write-test').touch()
    except PermissionError:
        pass
    except OSError as exc:
        assert exc.errno == 30
    else:
        raise AssertionError('workspace is writable')
    try:
        ctx.value('mock_move', position=[1, 0, 0])
    except RuntimeError as exc:
        assert 'preview only' in str(exc)
    assert ctx.value('mock_observe')['position'][0] == int(params['execute'])
    return {'ok': params['revised'], 'step': 'checked'}
""")
    params = dict(marker=str(marker), host_net=Path('/proc/self/ns/net').stat().st_ino,
                  execute=execute, revised=False)
    fit_bundle(source, task="demo", entrypoint="policy.py:run", fit_fn=lambda _: (params, {}), fit_inputs=None)

    def runner(cmd, *, capture_output=False):
        if "--revision" in cmd:
            with pytest.raises(SystemExit) as exit_info:
                session_launcher.main(cmd[3:])
            return SimpleNamespace(returncode=exit_info.value.code)
        return subprocess.run(cmd, text=True, capture_output=capture_output)

    def revise(config, runtime, command, seconds):
        assert runtime["revision"] and "resume" not in command
        workspace = config.root / "agent-workspace"
        assert (workspace / "learn-trial-001/digest/digest.json").is_file()
        fit_bundle(workspace / "learn-policy", task="demo", entrypoint="policy.py:run",
                   fit_fn=lambda _: (dict(params, revised=True), {}), fit_inputs=None)
        return 0

    monkeypatch.setattr(session_launcher, "launch", revise)
    args = operator_cli.build_parser().parse_args([
        "learn", "demo", "--robot", "mock", "--mode", "revise-between", "--trials", "2",
        "--policy", str(source), *(["--policy-execute"] if execute else []),
    ])
    result = cmd_learn(args, runner=runner)
    assert [row["ok"] for row in result["trials"]] == [False, True]
    assert not PolicyBundle.load(source).parameters["revised"]


def test_policy_requires_sandbox(tmp_path, monkeypatch):
    from rax.harness import policy_sandbox

    monkeypatch.setattr(policy_sandbox, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="require Bubblewrap"):
        policy_sandbox.command(tmp_path, tmp_path/"socket", tmp_path/"bundle", tmp_path/"out", 1, True)


def test_rejected_launch_cannot_reuse_a_previous_receipt(tmp_path):
    from rax.operator import cli as operator_cli

    source = tmp_path / "bundle"
    source.mkdir()
    root = tmp_path / "session"
    previous = root / "policy-runs/run-old"
    previous.mkdir(parents=True)
    (previous / "result.json").write_text(json.dumps({"episodes_completed": 1, "ok": True}))

    def runner(cmd, *, capture_output=False):
        if capture_output:
            return SimpleNamespace(returncode=0, stdout=str(root / "operator-input.json"))
        return SimpleNamespace(returncode=int("--run-policy" in cmd))

    args = operator_cli.build_parser().parse_args([
        "learn", "demo", "--robot", "mock", "--mode", "revise-between", "--trials", "1",
        "--policy", str(source),
    ])
    with pytest.raises(RuntimeError, match="did not produce a unique policy run"):
        cmd_learn(args, runner=runner)


def _preflight_manifest(root, *, source=None, parameters=None, **fields):
    entry = _write_sample_policy(root, source or "def run(ctx, parameters):\n    raise AssertionError('called')\n")
    manifest = {"schema": BUNDLE_SCHEMA, "task": "inspection", "status": "draft",
                "entrypoint": "policy.py:run", "source_hashes": {"policy.py": file_sha256(entry)},
                "parameters": {} if parameters is None else parameters, **fields}
    (root / "policy.json").write_text(json.dumps(manifest))
    return manifest


def test_preflight_binds_runner_options_checks_geometry_and_reports_margins(tmp_path):
    transform = [[1, 0, 0, .3], [0, 0, -1, -.2], [0, 1, 0, .1], [0, 0, 0, 1]]
    params = {"frame": "base_link", "waypoints": [{"j1": .7, "j2": -.2, "position": [0, 0, .1]}],
              "left_quaternion_xyzw": {"w": 1, "y": 0, "x": 0, "z": 0}, "quat_xyzw": [0, 0, 0, 1.0004],
              "T_cam_from_world": transform, "R": [row[:3] for row in transform[:3]]}
    _preflight_manifest(tmp_path, parameters=params, source=(
        "def run(ctx, bundle, *, workspace, output_dir, execute):\n    raise AssertionError('ran the policy')\n"))
    caps = {"model": {"limits": {"j1": {"lower": -1, "upper": 2}, "j2": {"lower": -3, "upper": 3}}},
            "joint_limits": {"j1": {"lower": 0, "upper": .8}, "j2": {"velocity": 5}},
            "workspace": {"min": [-2, -1, 0], "max": [2, 1, 1]}}
    report = check_policy_bundle(tmp_path, capabilities=caps)
    assert report["ok"] and report["errors"] == []
    assert report["summary"] == {"min_joint_margin_rad": pytest.approx(.1), "tightest_joint": "j1",
                                 "min_workspace_margin_m": pytest.approx(.1)}
    assert report["bundle_hash"] == PolicyBundle.load(tmp_path).content_hash()
    assert report == check_policy_bundle(tmp_path / "policy.json", capabilities=caps)
    assert not (tmp_path / "__pycache__").exists()


def test_preflight_reports_each_nested_failure_and_serializes_strict_json(tmp_path):
    _preflight_manifest(tmp_path, parameters={"postures": [{"yaw": 1.01, "frame": "base_link", "position": [0, 2, 0]}],
        "hidden": [{"x.y": float("nan")}, -float("inf"), float("inf")],
        "bad_quat_xyzw": {"w": 2, "z": 0, "y": 0, "x": 0}, "quaternion_xyzw": [0, 0, 1],
        "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, -1]], "R": [[1, 1, 0], [0, 1, 0], [0, 0, 1]],
        "T_camera": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 1]], "transform": [[1]]})
    caps = {"joint_limits": {"yaw": [-1, 1]}, "workspace": {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]}}
    report = check_policy_bundle(tmp_path, capabilities=caps)
    assert not report["ok"] and report["bundle_hash"] is None
    assert report["summary"]["min_joint_margin_rad"] == pytest.approx(-.01)
    assert report["summary"]["min_workspace_margin_m"] == -1
    errors = " ".join(report["errors"])
    for path in ('hidden[0]["x.y"]', "hidden[1]", "hidden[2]", "postures[0].yaw", "postures[0].position.y",
                 "bad_quat_xyzw", "quaternion_xyzw", "rotation", "R", "T_camera", "transform"):
        assert f"$.parameters.{path}:" in errors
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("field,value", [("schema", "old"), ("status", "done"), ("task", " "),
    ("entrypoint", "not-a-function"), ("entrypoint", "policy.py:bad-name"), ("source_hashes", {"a": "z" * 64})])
def test_preflight_invalid_manifest(tmp_path, field, value):
    _preflight_manifest(tmp_path, **{field: value})
    report = check_policy_bundle(tmp_path)
    assert not report["ok"] and report["checks"][-1] == {"name": "manifest", "status": "failed"}


@pytest.mark.parametrize("change", ["missing schema", "missing source", "hash mismatch", "escaping source",
    "absolute source", "symlink file", "symlink directory", "symlink manifest", "symlink entrypoint"])
def test_preflight_integrity_blocks_bad_sources_before_import(tmp_path, change):
    root = tmp_path / "bundle"
    raw = _preflight_manifest(root, source="raise AssertionError('should not import')\n")
    file = root / "policy.py"
    digest = file_sha256(file)
    if change == "missing schema":
        del raw["schema"]
    elif change == "missing source":
        raw["source_hashes"] = {}
    elif change == "hash mismatch":
        file.write_text("raise AssertionError('tampered')\n")
    elif change == "escaping source":
        raw["source_hashes"]["../outside.py"] = digest
    elif change == "absolute source":
        raw["source_hashes"][str(file)] = digest
    elif change == "symlink directory":
        (root / "linked").symlink_to(root, target_is_directory=True)
        raw["source_hashes"]["linked/policy.py"] = digest
    elif change in ("symlink file", "symlink entrypoint"):
        (root / "link.py").symlink_to(file)
        raw["source_hashes"]["link.py"] = digest
        if change == "symlink entrypoint":
            raw["entrypoint"] = "link.py:run"
    (root / "policy.json").write_text(json.dumps(raw))
    if change == "symlink manifest":
        (root / "policy.json").rename(tmp_path / "real.json")
        (root / "policy.json").symlink_to(tmp_path / "real.json")
    report = check_policy_bundle(root)
    assert not report["ok"] and all(c["name"] != "entrypoint" for c in report["checks"])
    if "symlink" in change or "escaping" in change or "absolute" in change:
        assert not check_policy_bundle(root, verify_hashes=False)["ok"]


@pytest.mark.parametrize("source,message", [
    ("def run(ctx): pass", "positional arguments"),
    ("def run(ctx, params, *, required): pass", "required"),
    ("run = 42", "not callable"),
    ("def run(:", "SyntaxError"),
    ("import missing_policy_dependency_for_test", "ModuleNotFoundError"),
])
def test_preflight_checks_import_and_signature(tmp_path, source, message):
    _preflight_manifest(tmp_path, source=source)
    report = check_policy_bundle(tmp_path)
    assert not report["ok"] and message in report["errors"][0]


def test_preflight_inspects_source_without_executing_module_or_defaults(tmp_path):
    _preflight_manifest(tmp_path, source=(
        "raise AssertionError('module executed')\n"
        "def run(ctx, parameters, *, execute=1/0): raise AssertionError('entrypoint called')\n"))
    assert check_policy_bundle(tmp_path)["ok"]


def test_preflight_checks_carriage_in_metres_and_rejects_malformed_targets(tmp_path):
    caps = {"model": {"limits": {"hip_pitch_joint": [0, 1.5708], "carriage_joint": [0, .3634]}}}
    _preflight_manifest(tmp_path, parameters={"carriage_joint": .4, "hip_pitch_joint": .2})
    report = check_policy_bundle(tmp_path, capabilities=caps)
    assert not report["ok"] and report["summary"]["min_joint_margin_m"] == pytest.approx(-.0366)
    assert report["summary"]["min_joint_margin_rad"] == .2
    _preflight_manifest(tmp_path, parameters={"hip_pitch_joint": [], "t_cam_from_world": [[1]]})
    errors = check_policy_bundle(tmp_path, capabilities=caps)["errors"]
    assert any("hip_pitch_joint" in e for e in errors) and any("t_cam_from_world" in e for e in errors)


def test_preflight_rejects_symlink_ancestor(tmp_path):
    root = tmp_path / "real" / "bundles" / "trial"
    _preflight_manifest(root)
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    assert not check_policy_bundle(tmp_path / "alias/bundles/trial/policy.json")["ok"]


def test_preflight_hashes_nested_helper_imports_without_executing_them(tmp_path):
    package = tmp_path / "helpers"
    package.mkdir()
    init = package / "__init__.py"
    init.write_text("from .policy import run\n")
    helper = package / "policy.py"
    helper.write_text("raise AssertionError('helper executed')\ndef run(ctx, params): pass\n")
    manifest = _preflight_manifest(tmp_path, source="from helpers import run\n")
    manifest["source_hashes"]["helpers/__init__.py"] = file_sha256(init)
    (tmp_path / "policy.json").write_text(json.dumps(manifest))
    assert "helpers/policy.py is missing from source_hashes" in check_policy_bundle(tmp_path)["errors"][0]
    manifest["source_hashes"]["helpers/policy.py"] = file_sha256(helper)
    (tmp_path / "policy.json").write_text(json.dumps(manifest))
    assert check_policy_bundle(tmp_path)["ok"]


def test_preflight_cli_live_reads_once_without_importing_bundle(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from sdk import runtime

    _preflight_manifest(tmp_path, source=(
        "import os\nassert 'RAX_MCP_SOCKET' not in os.environ\n"
        "def run(ctx, params, **kwargs): raise AssertionError('called')\n"), parameters={"j1": 1.1})
    monkeypatch.setenv("RAX_MCP_SOCKET", "unused-test-path")
    calls = []
    class Session:
        def value(self, name):
            calls.append(name)
            return {"joint_limits": {"j1": [-1, 1]}}
    monkeypatch.setattr(runtime, "Context", lambda: nullcontext(Session()))
    assert contract_main(["check", str(tmp_path), "--live"]) == 1
    assert json.loads(capsys.readouterr().out)["summary"]["tightest_joint"] == "j1"
    assert calls == ["evo_capabilities"]
    caps = tmp_path / "caps.json"
    caps.write_text('{"model":{"limits":{}}}')
    assert contract_main(["check", str(tmp_path), "--capabilities", str(caps)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] and calls == ["evo_capabilities"]
    caps.write_text("not json")
    assert contract_main(["check", str(tmp_path), "--capabilities", str(caps)]) == 1
    assert json.loads(capsys.readouterr().out)["errors"]


def test_preflight_lint_reports_output_and_missing_binary(tmp_path, monkeypatch):
    _preflight_manifest(tmp_path)
    (tmp_path / "extra.py").write_text("x = 2\n")
    lint = tmp_path / "ruff"
    lint.write_text('#!/bin/sh\ncase "$*" in "check "*extra.py*"policy.py") echo fixture-output; exit 1;; esac\nexit 2\n')
    lint.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    report = check_policy_bundle(tmp_path, run_lint=True)
    assert not report["ok"]
    assert {"name": "ruff", "status": "failed", "output": "fixture-output"} in report["checks"]
    assert {"name": "ty", "status": "skipped"} in report["checks"] and report["warnings"]
    lint.write_text("#!/bin/sh\necho passed\n")
    assert check_policy_bundle(tmp_path, run_lint=True)["ok"]
    (tmp_path / "policy.py").write_text("def run(ctx, params): pass")
    assert check_policy_bundle(tmp_path, verify_hashes=False)["ok"]


def test_preflight_hygiene_blocks_magic_numbers_open_loop_and_missing_rehearsed_metadata(tmp_path):
    # Hardcoded pose via module constant + hardcoded pixel + open-loop + ignored parameters + rehearsed missing metadata.
    bad = tmp_path / "bad_bundle"
    _preflight_manifest(
        bad,
        status="rehearsed",
        parameters={},
        provenance={},
        source=(
            "GRASP_POSE = {'position': [0.42, 0.11, 0.76], 'quaternion_xyzw': [0, 0, 0, 1]}\n"
            "JOINT_TARGET = {'left_joint1': 0.25, 'left_joint2': 0.15}\n"
            "def run(ctx, parameters, *, execute=False):\n"
            "    ctx.value('evo_move_eef', frame='base_link', left=GRASP_POSE)\n"
            "    ctx.value('evo_move_body', targets=JOINT_TARGET)\n"
            "    return {'ok': True}\n"
        ),
    )
    rep_bad = check_policy_bundle(bad)
    assert not rep_bad["ok"]
    assert {"name": "hygiene", "status": "failed"} in rep_bad["checks"]
    joined = "\n".join(rep_bad["errors"])
    for expected in (
        "hardcoded literal 'position'",
        "hardcoded literal joint targets",
        "open-loop motion",
        "explicit parameters",
        "provenance",
        "ignoring 'parameters'",
    ):
        assert expected in joined, joined

    # Hardcoded pixel crop/coordinate in localization call is rejected even with observation.
    pix = tmp_path / "pixel_bundle"
    _preflight_manifest(
        pix,
        status="rehearsed",
        parameters={"radius": 3},
        provenance={"method": "test"},
        source=(
            "def run(ctx, parameters, *, execute=False):\n"
            "    obs = ctx.value('evo_observe', include_images=False)\n"
            "    ctx.value('evo_pixel_to_position', observation_id=obs['id'], camera='left_arm', pixels=[[320, 240]], radius=parameters['radius'])\n"
            "    return {'ok': True}\n"
        ),
    )
    rep_pix = check_policy_bundle(pix)
    assert not rep_pix["ok"]
    assert any("hardcoded literal 'pixels'" in err for err in rep_pix["errors"])

    # Clean observation-driven parameterized policy passes.
    good = tmp_path / "good_bundle"
    _preflight_manifest(
        good,
        status="rehearsed",
        parameters={"hover_z_m": 0.05, "rest_pose": {"left_joint2": 0.2, "left_joint5": 0.0}},
        provenance={"method": "trial_fit"},
        source=(
            "def run(ctx, parameters, *, execute=False):\n"
            "    obs = ctx.value('evo_observe', include_images=False)\n"
            "    target = [obs['x'], obs['y'], obs['z'] + parameters['hover_z_m']]\n"
            "    if execute:\n"
            "        ctx.value('evo_follow_path', frame='base_link', waypoints=[{'left': {'position': target, 'quaternion_xyzw': [0, 0, 0, 1]}}])\n"
            "    return {'ok': True}\n"
        ),
    )
    rep_good = check_policy_bundle(good)
    assert rep_good["ok"], rep_good
    assert {"name": "hygiene", "status": "passed"} in rep_good["checks"]


def test_policy_contract_run_cli_emits_handoff_tracking_summary_and_param_overrides(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from sdk import runtime

    bundle_dir = tmp_path / "demo_policy"
    _preflight_manifest(
        bundle_dir,
        parameters={"mode": "full_quarter_fold", "pickup": {"touch_nip_height_m": 0.01}},
        source=(
            "import json\n"
            "from pathlib import Path\n"
            "from sdk.policy_contract import PolicyStepResult\n"
            "def run(ctx, parameters, *, execute=False, workspace=None, output_dir=None, bundle=None):\n"
            "    tr = {\n"
            "        'measured': {'mode': parameters['mode'], 'execute': execute, 'goal_achieved': False},\n"
            "        'trace': [\n"
            "            {'event': 'keyframe', 'tag': 'observe', 'cameras': {'left_arm': 'f.jpg'}},\n"
            "            {'event': 'pickup_endpoint', 'stage': 'fold1_pickup_left_descend', 'side': 'left', 'phase': 'descend',\n"
            "             'palm_error_m': 0.012, 'nip_error_m': 0.013, 'hand_clearance_m': 0.004,\n"
            "             'target': {'position': [0.55, 0.15, 0.71], 'quaternion_xyzw': [0, 0, 0, 1]},\n"
            "             'actual_palm': [0.549, 0.151, 0.698], 'tracking_rms_rad': 0.019},\n"
            "        ],\n"
            "    }\n"
            "    (Path(output_dir) / 'trace.json').write_text(json.dumps(tr))\n"
            "    return PolicyStepResult(step='fold1_pickup', ok=False, why='fold1_pickup_left_descend_endpoint_missed:left',\n"
            "                            measured={'mode': parameters['mode'], 'touch_z': parameters['pickup']['touch_nip_height_m'], 'goal_achieved': False})\n"
        ),
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr(runtime, "Context", lambda: nullcontext(object()))
    rc = contract_main([
        "run", str(bundle_dir), "--execute", "--output-dir", str(out_dir),
        "--param", "mode=fold1_only", "--param", "pickup.touch_nip_height_m=0.008",
    ])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["handoff_required"] is True
    assert payload["step"] == "fold1_pickup"
    assert payload["measured"]["mode"] == "fold1_only"
    assert payload["tracking_summary"]["mean_delta_xyz_mm"]["left"] == [-1.0, 1.0, -12.0]
    assert payload["tracking_summary"]["max_palm_error_mm"] == 12.0
    assert (out_dir / "handoff.json").is_file()


def test_seed_policy_install_and_rax_run_dry_run(tmp_path):
    from rax.harness.launcher import install_seed_policy
    from rax.operator import cli

    ws = tmp_path / "agent-workspace"
    (ws / "code").mkdir(parents=True)
    (ws / "TASK.md").write_text("# Task: fold_towel\n\nFold the towel.\n")
    src = Path(__file__).resolve().parents[2] / "tasks" / "fold_towel" / "policy"
    dest = install_seed_policy(ws, src, "fold_towel")
    assert dest == ws / "code" / "fold_towel_policy"
    assert (dest / "policy.json").is_file()
    task_md = (ws / "TASK.md").read_text()
    assert "## Seed policy & live handoff" in task_md
    assert "python -m api.policy_contract run code/fold_towel_policy --execute" in task_md
    # Re-running install_seed_policy preserves edits (resume-safe).
    (dest / "policy.json").write_text('{"edited": true}')
    install_seed_policy(ws, src, "fold_towel")
    assert json.loads((dest / "policy.json").read_text()) == {"edited": True}
    # CLI --seed-policy dry-run wires --seed-policy to session_launcher and rejects --policy combination.
    parser = cli.build_parser()
    args = parser.parse_args(["run", "fold_towel", "--seed-policy", str(src), "--dry-run"])
    from rax.operator.run import cmd_run
    res = cmd_run(args)
    assert res["ok"] and "--seed-policy" in res["start_cmd"]
    bad_args = parser.parse_args(["run", "fold_towel", "--seed-policy", str(src), "--policy", str(src), "--dry-run"])
    with pytest.raises(ValueError, match="cannot be combined"):
        cmd_run(bad_args)
