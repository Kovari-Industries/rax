"""The RAX adapter talks only to the versioned Evo service."""
import base64
import contextlib
from io import BytesIO
import hashlib
import json
from pathlib import Path
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

from rax.robots.evo_v3.run_binding import bind_evo_run
import pytest
from PIL import Image
from conftest import camera_jpeg
from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.client import EvoRefused
from rax.robots.evo_v3.contract import TOOLS


@contextlib.contextmanager
def service(tmp_path, handler, *, robot="evo-v3"):
    path = tmp_path / "evo.sock"
    import fcntl
    directory = tmp_path / "motion-run-test01"
    directory.mkdir(mode=0o700)
    owner = (directory / "owner").open("w")
    fcntl.flock(owner, fcntl.LOCK_EX)
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    server.listen()
    server.settimeout(0.05)
    stop = threading.Event()
    received = []

    workers = []

    def handle(connection):
        with connection, connection.makefile("rb") as reader:
            request = json.loads(reader.readline())
            received.append(request)
            method = request["method"]
            if method == "open_session":
                result = {
                    "session_id": request["params"]["session_id"],
                    "lease_s": 0.5,
                    **({"robot": robot} if robot != "evo-v3" else {}),
                    "motion_run": "motion-run-test01",
                }
            elif method == "heartbeat":
                result = {"lease_s": 0.5}
            elif method == "close_session":
                result = {"state": "stopping", "physical_stop_verified": False}
            else:
                result = handler(request)
            if result is None:
                return  # Drop the response after the request reached the server.
            if isinstance(result, bytes):
                connection.sendall(result)
            else:
                response = {
                    "version": 1,
                    "id": request["id"],
                    "ok": True,
                    "result": result,
                }
                if isinstance(result, EvoRefused):
                    response.update(
                        ok=False, error={"code": "refused", "message": str(result)}
                    )
                    response.pop("result")
                connection.sendall(json.dumps(response).encode() + b"\n")

    def serve():
        while not stop.is_set():
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            worker = threading.Thread(target=handle, args=(connection,), daemon=True)
            workers.append(worker)
            worker.start()

    thread = threading.Thread(target=serve)
    thread.start()
    client = EvoV3Backend(
        SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(path)})
    )
    try:
        yield client, received
    finally:
        try:
            client.close()
        finally:
            stop.set()
            thread.join(1)
            server.close()
            owner.close()
            for worker in workers:
                worker.join(1)


def test_constructor_and_idle_close_do_not_connect(tmp_path):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.close()
    client.close()
    assert client.lease.session_id is None
    with pytest.raises(ValueError, match="unknown Evo options"):
        EvoV3Backend(
            SimpleNamespace(
                root=tmp_path, backend_options={"camera_directory": "/obsolete"}
            )
        )


@pytest.mark.parametrize("store", ["frames", "sam"])
def test_artifact_store_requires_a_real_workspace_directory(tmp_path, store):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    runtime = tmp_path / "agent-workspace/runtime"
    runtime.mkdir(parents=True)
    other = runtime / "other"
    other.mkdir()
    (runtime / store).symlink_to(other, target_is_directory=True)
    with pytest.raises(OSError):
        if store == "frames":
            client.artifacts.save_observation({"cameras": {}})
        else:
            client.artifacts.save_sam({"state": "succeeded", "frame": {}})
    assert not list(other.iterdir())


@pytest.mark.parametrize("name,args", [
    pytest.param("evo_status", {"speed": 1}, id="unknown-status-argument"),
    pytest.param("evo_observe", {"include_images": 0}, id="nonboolean-include-images"),
    pytest.param("evo_preview", {"action": {"kind": "move_body", "targets": {"left_joint1": 0}},
                                "include_trajectory": "false"}, id="nonboolean-include-trajectory"),
    pytest.param("evo_towel_align", {}, id="unknown-tool"),
    pytest.param("evo_drive", {"velocity": [1, 2], "duration_s": 1}, id="short-velocity"),
    pytest.param("evo_drive", {"velocity": [0, 0, 0], "duration_s": 11}, id="long-drive"),
    pytest.param("evo_move_joints", {"targets": {"left_joint1": float("nan")}}, id="nan-joint"),
    pytest.param("evo_move_joints", {"targets": {"left_joint1": True}}, id="boolean-joint"),
    pytest.param("evo_move_hip", {"pitch_rad": 0.03, "speed_scale": 0}, id="zero-hip-speed"),
    pytest.param("evo_preview", {"action": {"kind": "move_hip", "duration_s": 2}}, id="missing-hip-target"),
    pytest.param("evo_gripper", {"side": "left", "position_m": 0.1}, id="gripper-position-in-metres"),
    pytest.param("evo_move_eef", {"frame": "world", "left": {
        "position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]}}, id="world-frame"),
    *(pytest.param("evo_set_grip", {"side": "left", "position_rad": 0.1, "retain": value},
                   id=f"retain-{value!r}") for value in (1, "yes")),
    *(pytest.param("evo_sam_result", {"job_id": "j", "frame_index": value},
                   id=f"frame-index-{value}") for value in (True, 0.5, -1, 64)),
])
def test_invalid_request_is_rejected_before_rpc(tmp_path, monkeypatch, name, args):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))

    def unexpected_rpc(method, *args, **kwargs):
        pytest.fail(f"Invalid {name} request sent {method} to Evo")

    monkeypatch.setattr(client.lease, "rpc", unexpected_rpc)
    with pytest.raises(ValueError):
        client.call(name, args)


@pytest.mark.parametrize("name", ["evo_follow_path", "evo_preview"])
def test_follow_path_checks_each_waypoint(tmp_path, name):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.rpc = Mock(side_effect=AssertionError("unexpected RPC"))
    pose = {"position": [0.2, 0.1, 0.3], "quaternion_xyzw": [0, 0, 0, 1]}

    def arguments(*waypoints):
        path = {"frame": "base_link", "waypoints": list(waypoints)}
        return {"action": {"kind": "follow_path", **path}} if name == "evo_preview" else path

    for waypoint in ({"duration_s": -1}, {"speed_scale": 1.1}, {"carriage_position_m": "bad"},
                     {"left": dict(pose, contact_in_palm_m=[0, 0])}):
        with pytest.raises(ValueError):
            client.call(name, arguments({"carriage_position_m": 0.1}, waypoint))
    client.lease.rpc.assert_not_called()
    for waypoint in ({"left": pose}, {"right": pose}, {"carriage_position_m": 0},
                     {"left": dict(pose, contact_in_palm_m=[0, 0, .05])},
                     {"neck_yaw_pitch_rad": [0, 0]}, {"left": pose, "right": pose, "duration_s": 1.0}):
        client.validate(name, arguments(waypoint))


def test_zero_duration_drive_sends_no_socket_request(tmp_path):
    with service(tmp_path, lambda _: {}) as (client, received):
        with pytest.raises(ValueError):
            client.call("evo_drive", {"velocity": [0, 0, 0], "duration_s": 0})
        assert not received


@pytest.mark.parametrize(
    "name,args,rpc_kwargs",
    [
        (
            "evo_preview",
            {"action": {"kind": "move_body", "targets": {"left_joint1": 0}, "duration_s": 10}},
            {"timeout": 20.0},
        ),
        (
            "evo_preview",
            {"action": {"kind": "follow_path", "frame": "base_link", "waypoints": [
                {"left": {"position": [x, 0.1, 0.6], "quaternion_xyzw": [0, 0, 0, 1]}} for x in (0.4, 0.45)
            ]}},
            {"timeout": 60.0},
        ),
        (
            "evo_move_body",
            {"targets": {"left_joint1": 0}, "duration_s": 10},
            {"timeout": 20.0},
        ),
        ("evo_move_neck", {"yaw_rad": 0.1, "pitch_rad": 0}, {"timeout": 20.0}),
        ("evo_hold", {}, {"timeout": 0.2}),
        ("evo_cancel", {"action_id": "action-a"}, {"timeout": 0.2}),
        ("evo_status", {}, {}),
        ("evo_fk", {"links": ["left_palm"]}, {"timeout": 20.0}),
        ("evo_ik", {"frame": "base_link", "left": {"position": [0.4, 0.1, 0.6], "quaternion_xyzw": [0, 0, 0, 1]}}, {"timeout": 20.0}),
    ],
)
def test_tool_rpc_timeout(tmp_path, monkeypatch, name, args, rpc_kwargs):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    rpc = Mock(return_value={"state": "accepted", "action_id": "action-a"})
    monkeypatch.setattr(client.lease, "rpc", rpc)

    client.call(name, args)

    if name in ("evo_move_body", "evo_move_neck"):
        rpc_kwargs = dict(rpc_kwargs, request_id=ANY)
    rpc.assert_called_once_with(name.removeprefix("evo_"), args, **rpc_kwargs)


@pytest.mark.parametrize("kind", ["follow_path", "move_pair"])
@pytest.mark.parametrize("count,timeout", [(1, 20.0), (3, 60.0)])
def test_path_preparation_has_identical_deadlines(tmp_path, kind, count, timeout):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    client.lease.rpc = Mock(return_value={"state": "accepted", "action_id": "a"})
    args = {"frame": "base_link", "waypoints": [{}] * count}
    client._native_call("evo_preview", {"action": {"kind": kind, **args}})
    client._native_call("evo_" + kind, args)
    assert [c.kwargs["timeout"] for c in client.lease.rpc.call_args_list] == [timeout, timeout]


def test_retention_survives_other_hand_retry_and_is_not_restored_after_a_stop(tmp_path):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    rpc = client.lease.rpc = Mock(return_value={"state": "accepted", "action_id": "a"})
    client.call("evo_set_grip", {"side": "right", "position_rad": 0., "retain": True})
    release = {"side": "left", "position_rad": -.2, "retain": False}
    client.call("evo_set_grip", release)
    assert rpc.call_args.kwargs["required_grips"] == {"right_finger_joint1": 0.}
    rpc.side_effect = EvoRefused("missing or changed retained grip: right_finger_joint1")
    with pytest.raises(EvoRefused, match="retained grip"):
        client.call("evo_move_neck", {"yaw_rad": 0., "pitch_rad": 0.})
    assert rpc.call_args.kwargs["required_grips"] == {"right_finger_joint1": 0.}
    rpc.side_effect = None
    client.call("evo_hold", {})
    assert rpc.call_args.kwargs == {"timeout": .2}
    assert not client._required_grips
    client.call("evo_set_grip", dict(release, side="right"))
    assert "required_grips" not in rpc.call_args.kwargs
    assert not client._required_grips


def test_explicit_stop_clears_required_grips_for_both_hands_while_unexpected_loss_stays_locked(tmp_path):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    rpc = client.lease.rpc = Mock(return_value={"state": "accepted", "action_id": "a"})
    client.call("evo_set_grip", {"side": "both", "position_rad": 0., "retain": True})
    assert client._required_grips == {"left_finger_joint1": 0., "right_finger_joint1": 0.}
    # Unexpected loss on Evo still fails closed before explicit stop/release.
    rpc.side_effect = EvoRefused("missing or changed retained grip: left_finger_joint1")
    with pytest.raises(EvoRefused, match="retained grip"):
        client.call("evo_set_grip", {"side": "left", "position_rad": -0.3, "retain": False})
    assert client._required_grips == {"left_finger_joint1": 0., "right_finger_joint1": 0.}
    # Explicit evo_hold or evo_cancel clears local tracking so subsequent re-grasp/release works.
    rpc.side_effect = None
    client.call("evo_hold", {})
    assert not client._required_grips
    client.call("evo_set_grip", {"side": "left", "position_rad": -0.3, "retain": False})
    assert "required_grips" not in rpc.call_args.kwargs
    client.call("evo_set_grip", {"side": "both", "position_rad": 0., "retain": True})
    assert "required_grips" not in rpc.call_args.kwargs
    client.call("evo_cancel", {"action_id": "a"})
    assert not client._required_grips


def test_fk_batch_chunks_and_validates_schema(tmp_path):
    from sdk.evo import Evo

    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.validate("evo_fk", {"links": ["left_palm"], "states": [{"left_joint1": 0.1}, {"left_joint1": 0.2}]})
    with pytest.raises(ValueError):
        client.validate("evo_fk", {"links": ["left_palm"], "states": []})

    calls = []

    class FakeCtx:
        def value(self, tool, **kwargs):
            calls.append((tool, kwargs))
            assert tool == "evo_fk"
            return {
                "frame": "base_link",
                "states": [{"poses": {"left_palm": {"position": [s["left_joint1"], 0.0, 0.0]}}} for s in kwargs["states"]],
            }

    evo = Evo(FakeCtx())
    assert evo.fk_batch(["left_palm"], []) == []
    assert not calls
    states = [{"left_joint1": i * 0.01} for i in range(130)]
    out = evo.fk_batch(["left_palm"], states)
    assert len(out) == 130
    assert [len(c[1]["states"]) for c in calls] == [128, 2]
    assert out[0]["left_palm"]["position"][0] == 0.0
    assert out[129]["left_palm"]["position"][0] == pytest.approx(1.29)


@pytest.mark.parametrize("last", [None, {"action_id": "prior"}, {"action_id": "old", "start_source_us": 1}])
def test_motion_timeout_verified_idle(tmp_path, last):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    args = {"targets": {"left_joint1": 0}, "duration_s": 10}
    client.lease.rpc = Mock(return_value={"state": "accepted", "action_id": "prior"})
    if last and last["action_id"] == "prior":
        client.call("evo_move_body", args)
        assert client.lease.last_action_id == "prior"
    client.lease.rpc.side_effect = [TimeoutError(), dict(active_action=None, last_action=last,
                               motion_blocked=False, feedback_fresh=True, state={"fault": None})]
    with pytest.raises(EvoRefused, match="robot verified idle"):
        client.call("evo_move_body", args)
    motion, status = client.lease.rpc.call_args_list[-2:]
    assert status.args == ("status", {"discard_preparation": motion.kwargs["request_id"]})
    assert status.kwargs == {"timeout": 1.0}
    assert client.lease._failure is None and not client.lease._stop.is_set()


@pytest.mark.parametrize(("prior_id", "change"), [
    ("prior", {"active_action": {"action_id": "running"}}),
    ("prior", {"last_action": {"action_id": "new"}}),
    ("prior", {"motion_blocked": True}),
    ("prior", {"state": {"fault": "drive fault"}}),
    ("prior", {"feedback_fresh": False}),
    ("prior", {"last_action": {"action_id": "prior", "physical_stop_verified": False}}),
    (None, {"last_action": {"action_id": "recent", "start_source_us": 10**18}}),
    (None, TimeoutError("status timed out")),
    (None, EvoRefused("timed-out motion was accepted")),
])
def test_motion_timeout_unknown_or_fault_latches(tmp_path, prior_id, change):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    client.lease.last_action_id = prior_id
    status = dict(active_action=None, last_action=None, motion_blocked=False, feedback_fresh=True, state={})
    probe = status | change if isinstance(change, dict) else change
    client.lease.rpc = Mock(side_effect=[TimeoutError("motion timed out"), probe])
    with pytest.raises(TimeoutError, match="motion timed out"):
        client.call("evo_move_body", {"targets": {"left_joint1": 0}, "duration_s": 10})
    assert client.lease.rpc.call_count == 2
    assert client.lease._failure and client.lease._stop.is_set()


@pytest.mark.parametrize(("name", "params", "latches"), [
    ("evo_hold", {}, True),
    ("evo_cancel", {"action_id": "a"}, True),
    ("evo_preview",
     {"action": {"kind": "move_body", "targets": {"left_joint1": 0}, "duration_s": 10}}, False),
])
def test_timeout_probe_is_only_for_motion(tmp_path, name, params, latches):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.session_id = "test-session"
    client.lease.rpc = Mock(side_effect=TimeoutError("timeout"))
    with pytest.raises(TimeoutError):
        client.call(name, params)
    client.lease.rpc.assert_called_once()
    assert client.lease._stop.is_set() is latches
    assert bool(client.lease._failure) is latches


def test_motion_has_identity_and_independent_lease(tmp_path):
    with service(
        tmp_path, lambda r: {"action_id": "action-a", "state": "accepted"}
    ) as (client, received):
        result, _ = client.call("evo_move_neck", {"yaw_rad": 0.1, "pitch_rad": 0})
        assert result == {"action_id": "action-a", "state": "accepted"}
        deadline = time.monotonic() + 1
        while (
            sum(r["method"] == "heartbeat" for r in received) < 2
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        actions = [r for r in received if r["method"] == "move_neck"]
        assert len(actions) == 1 and actions[0]["session_id"] == client.lease.session_id
        assert sum(r["method"] == "heartbeat" for r in received) >= 2
        assert len({r["id"] for r in received}) == len(received)


@pytest.mark.parametrize(
    "response",
    [None, {}, b'{"version":9,"id":"wrong","ok":true,"result":{}}\n', b"not-json\n"],
)
def test_uncertain_motion_is_never_retried_and_lease_is_withdrawn(tmp_path, response):
    with service(tmp_path, lambda _: response) as (client, received):
        with pytest.raises((ConnectionError, ValueError)):
            client.call("evo_move_carriage", {"position_m": 0.2})
        assert client.lease._stop.is_set()
        with pytest.raises(ConnectionError, match="start a new session"):
            client.call("evo_move_carriage", {"position_m": 0.2})
        assert sum(r["method"] == "move_carriage" for r in received) == 1


def test_confirmed_refusal_preserves_session(tmp_path):
    with service(tmp_path, lambda _: EvoRefused("joint limit: left_joint1")) as (
        client,
        received,
    ):
        with pytest.raises(EvoRefused, match="joint limit"):
            client.call("evo_move_joints", {"targets": {"left_joint1": 99}})
        assert not client.lease._stop.is_set()


def test_partial_observation_is_saved_without_invented_geometry(tmp_path):
    jpeg = camera_jpeg(960, 540)
    observation = {
        "ok": False,
        "observation_id": "capture-a",
        "cameras": {
            "base": {
                "jpeg": base64.b64encode(jpeg).decode(),
                "width": 960,
                "height": 540,
                "capture_us": 123,
                "geometry_validated": False,
                "camera_to_base": None,
            }
        },
        "errors": {"left_arm": "camera unavailable", "right_arm": "camera unavailable"},
    }
    with service(tmp_path, lambda _: observation) as (client, received):
        value, images = client.call("evo_observe", {})
        assert not value["ok"] and len(images) == 1 and client.lease.session_id is None
        metadata = (
            tmp_path
            / "agent-workspace/runtime/frames"
            / value["frame_id"]
            / "meta.json"
        )
        assert json.loads(metadata.read_text()) == value
        assert (
            tmp_path / "agent-workspace" / value["cameras"]["base"]["path"]
        ).read_bytes() == jpeg
        assert not value["cameras"]["base"]["geometry_validated"]


@pytest.mark.parametrize("limit", [-1, True, 32.5, "768"])
def test_inline_image_limit_requires_nonnegative_integer_or_null(tmp_path, limit):
    with pytest.raises(ValueError, match="inline_image_max_dim"):
        EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"inline_image_max_dim": limit}))


@pytest.mark.parametrize("limit,expected", [(96, (60, 96)), (0, (800, 1280)), (None, (800, 1280)),
                                            (1280, (800, 1280)), (1600, (800, 1280))])
@pytest.mark.parametrize("include_images", [True, False])
def test_native_wrist_rgbd_keeps_original_files_and_coordinates(tmp_path, limit, expected, include_images):
    from rax.service.frontend import Frontend

    jpeg = camera_jpeg(800, 1280)
    output = BytesIO()
    Image.new("I;16", (800, 1280), 1000).save(output, format="PNG")
    depth = output.getvalue()
    camera = {"width": 800, "height": 1280, "k": [100, 0, 400, 0, 100, 640, 0, 0, 1],
              "jpeg": base64.b64encode(jpeg).decode(), "depth_png": base64.b64encode(depth).decode()}
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"inline_image_max_dim": limit}))
    backend.lease.rpc = Mock(return_value={"observation_id": "wrist", "cameras": {"right_arm": camera}})
    with contextlib.closing(Frontend(SimpleNamespace(config=backend.config, audit=Mock(), close=Mock()), backend)) as frontend:
        reply = frontend.call("evo_observe", {"include_images": include_images})
    assert not reply.get("isError"), reply["content"][0]
    metadata, *images = reply["content"]
    obs = json.loads(metadata["text"])
    backend.lease.rpc.assert_called_once_with("observe", {})
    saved = obs["cameras"]["right_arm"]
    assert (saved["width"], saved["height"], saved["k"]) == (800, 1280, camera["k"])
    workspace = tmp_path / "agent-workspace"
    assert (workspace / saved["path"]).read_bytes() == jpeg
    assert (saved["rgb_bytes"], saved["rgb_sha256"]) == (len(jpeg), hashlib.sha256(jpeg).hexdigest())
    assert (workspace / saved["depth_path"]).read_bytes() == depth
    assert json.loads((workspace / saved["path"]).with_name("meta.json").read_text()) == obs
    if include_images:
        block, = images
        inline = base64.b64decode(block["data"], validate=True)
        assert block["type"] == "image" and block["mimeType"] == "image/jpeg"
        with Image.open(BytesIO(inline)) as image:
            assert image.size == expected
        if expected == (800, 1280):
            assert inline == jpeg
    else:
        assert images == []


@pytest.mark.parametrize("include_images", [True, False])
def test_observe_rejects_corrupt_original_before_publication(tmp_path, include_images):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.lease.rpc = Mock(return_value={"cameras": {"base": {"jpeg": base64.b64encode(b"\xff\xd8bad\xff\xd9").decode()}}})
    with pytest.raises(ValueError, match="camera JPEG"):
        client.call("evo_observe", {"include_images": include_images})
    assert not list((tmp_path / "agent-workspace/runtime/frames").iterdir())
    client.lease.rpc.reset_mock()
    with pytest.raises(ValueError, match="MCP"):
        client.read("observe", include_images=include_images)
    client.lease.rpc.assert_not_called()


@pytest.mark.parametrize("field,count", [("points", "point_count"), ("trajectory", "trajectory_count"),
                                         ("samples", "sample_count")])
@pytest.mark.parametrize("length", [0, 1, 2, 30])
def test_preview_preserves_summaries_and_offers_full_samples(tmp_path, field, count, length):
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    samples = [{"t": i, "positions": {"left_joint1": i / 100}} for i in range(length)]
    action = {"kind": "move_body", "targets": {"left_joint1": 0.1}}
    safety = {"valid": True, "min_duration_s": 2, "min_limit_margin_rad": 0.01, "tightest_joint": "left_joint1",
              "collision": {"points": [1, 2, 3]}, "endpoint": [1, 2, 3]}
    full = {**safety, "plan": {"duration_s": 4, "trajectory": {field: samples}}}
    client.lease.rpc = Mock(return_value=full)
    for options in ({}, {"include_trajectory": False}, {"include_trajectory": True}):
        args = {"action": action, **options}
        value, images = client.call("evo_preview", args)
        client.lease.rpc.assert_called_with("preview", {"action": action}, timeout=20.0)
        assert args == {"action": action, **options} and images == []
        expected = {field: samples}
        if length > 2 and not options.get("include_trajectory"):
            expected = {field: [samples[0], samples[-1]], count: length}
        assert value == {**safety, "plan": {"duration_s": 4, "trajectory": expected}}
        assert full["plan"]["trajectory"] == {field: samples}


def test_preview_keeps_reported_counts_and_segment_safety_data(tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    segment = {"trajectory": {"samples": [0, 1, 2]}, "collision": {"points": [3, 4, 5]}}
    backend.lease.rpc = Mock(return_value={"plan": {"points": [0, 5, 10], "point_count": 101, "segments": [segment]}})
    value, _ = backend.call("evo_preview", {"action": {"kind": "move_joints", "targets": {"left_joint1": 0}}})
    assert value["plan"] == {"points": [0, 10], "point_count": 101, "segments": [
        {"trajectory": {"samples": [0, 2], "sample_count": 3}, "collision": {"points": [3, 4, 5]}}]}


def test_rgbd_observation_saves_depth_png_and_validates_format(tmp_path):
    import struct
    import zlib

    def make_png(width, height, bit_depth=16, color_type=0):
        def chunk(tag, body):
            return (
                struct.pack(">I", len(body))
                + tag
                + body
                + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
            )

        ihdr = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
        row_bytes = width * (2 if bit_depth == 16 else 1)
        raw = b"".join(b"\x00" + b"\x01\xf4" * (row_bytes // 2) for _ in range(height))
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

    jpeg = camera_jpeg(4, 3)
    depth_png = make_png(4, 3, bit_depth=16, color_type=0)
    observation = {
        "ok": True,
        "observation_id": "capture-rgbd",
        "depth_available": True,
        "cameras": {
            "left_arm": {
                "jpeg": base64.b64encode(jpeg).decode(),
                "depth_png": base64.b64encode(depth_png).decode(),
                "width": 4,
                "height": 3,
                "capture_us": 456,
                "geometry_validated": True,
                "depth_available": True,
                "depth_units": "mm",
                "depth_scale_m": 0.001,
                "registered": True,
                "camera_to_base": {"position": [0, 0, 0], "quaternion_xyzw": [0, 0, 0, 1]},
            }
        },
        "errors": {},
    }
    with service(tmp_path, lambda _: observation) as (client, _):
        value, images = client.call("evo_observe", {})
        assert value["ok"] and value["depth_available"] is True and len(images) == 1
        cam = value["cameras"]["left_arm"]
        assert "depth_png" not in cam and cam["depth_path"].endswith("left_arm_depth.png")
        assert (tmp_path / "agent-workspace" / cam["depth_path"]).read_bytes() == depth_png
        metadata = json.loads(
            (tmp_path / "agent-workspace/runtime/frames" / value["frame_id"] / "meta.json").read_text()
        )
        assert metadata == value
        client.validate(
            "evo_pixel_to_position",
            {"observation_id": "capture-rgbd", "camera": "left_arm", "pixels": [[1, 2]], "radius": 3},
        )
        with pytest.raises(ValueError):
            client.validate(
                "evo_pixel_to_position",
                {"observation_id": "capture-rgbd", "camera": "left_arm", "pixels": []},
            )
        with pytest.raises(ValueError):
            client.validate(
                "evo_pixel_to_position",
                {"observation_id": "capture-rgbd", "camera": "left_arm", "pixels": [[1, 2]], "radius": 20},
            )

    bad = json.loads(json.dumps(observation))
    bad["cameras"]["left_arm"]["depth_png"] = base64.b64encode(make_png(4, 3, bit_depth=8, color_type=0)).decode()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    with service(bad_dir, lambda _: bad) as (client, _):
        with pytest.raises(ValueError, match="depth PNG"):
            client.call("evo_observe", {})
        frames_dir = bad_dir / "agent-workspace/runtime/frames"
        assert list(frames_dir.iterdir()) == []


def test_shared_contract_fixture():
    fixtures = json.loads(Path("rax/robots/evo_v3/protocol_fixtures.json").read_text())
    assert fixtures["capabilities_request"]["version"] == 1
    assert fixtures["accepted_response"]["result"]["state"] == "accepted"
    names = {tool["name"] for tool in TOOLS}
    assert names == {
        "evo_camera_geometry",
        "evo_capabilities",
        "evo_status",
        "evo_observe",
        "evo_history",
        "evo_fk",
        "evo_ik",
        "evo_dynamics",
        "evo_set_impedance",
        "evo_preview",
        "evo_camera_ray",
        "evo_pixel_to_position",
        "evo_move_body",
        "evo_follow_path",
        "evo_move_pair",
        "evo_normal_slide",
        "evo_probe_surface",
        "evo_set_grip",
        "evo_move_joints",
        "evo_move_eef",
        "evo_gripper",
        "evo_move_carriage",
        "evo_move_neck",
        "evo_drive",
        "evo_action_status",
        "evo_cancel",
        "evo_hold",
        "evo_sam_segment",
        "evo_sam_track",
        "evo_sam_result",
        "evo_sam_cancel",
    }


def test_registry_workspace_and_python_helpers(tmp_path):
    from rax.robots.registry import BACKENDS, backend_class
    from rax.workspace import ROBOT_FACTS, Setup, build, recipe_for

    assert set(BACKENDS) == set(ROBOT_FACTS) == {"evo-v3", "mock"}
    assert backend_class("evo-v3") is EvoV3Backend
    with pytest.raises(ValueError, match="Unknown robot backend"):
        backend_class("evo-v4")
    assert Setup(robot="mock").observation_profile == "rgbd"
    setup = Setup(robot="evo-v3", gemini=False)
    assert setup.observation_profile == "rgbd" and setup.camera_geometry
    assert {t["name"] for t in TOOLS} <= set(setup.tools)
    workspace = tmp_path / "ws"
    manifest = build(recipe_for(), setup, workspace)
    assert manifest["contract"]["robot"] == "evo-v3"
    assert manifest["contract"]["observation_profile"] == "rgbd"
    agents = (workspace / "AGENTS.md").read_text()
    assert "Kovari Evo v3" in agents
    assert "mock_move" not in (workspace / "MCP_CONTRACT.json").read_text()
    for name in ("robot-interface", "whole-body-control", "live-stream"):
        assert f"(.agents/skills/{name}/SKILL.md)" in agents
    assert ".agents/skills/cloth-handling/" not in agents
    assert ".agents/skills/cloth-folding/" not in agents
    skills = workspace / ".agents/skills"
    for name in (
        "robot-interface", "whole-body-control", "grasping", "tabletop-contact",
        "base-navigation", "elevator-button-pressing", "doorway-traversal",
        "cloth-handling", "cloth-folding", "object-localization", "live-stream",
    ):
        assert (skills / name / "SKILL.md").is_file()
    assert not (skills / "towel-perception-trials").exists()
    text = (skills / "robot-interface/SKILL.md").read_text()
    assert "evo_action_status" in text and "position_rad" in text and "evo_pixel_to_position" in text
    loc = (skills / "object-localization/SKILL.md").read_text()
    assert "registered" in loc
    assert (workspace / "api/evo.py").is_file()
    assert (workspace / "api/geometry.py").is_file()
    assert (workspace / "api/runtime.py").is_file()
    assert not (workspace / "api/cloth.py").exists()

    depth_ws = tmp_path / "ws-rgb"
    depth_setup = Setup(robot="evo-v3", observation_profile="rgb-only", gemini=False)
    depth_manifest = build(recipe_for(), depth_setup, depth_ws)
    assert depth_manifest["contract"]["observation_profile"] == "rgb-only"
    depth_skill = (depth_ws / ".agents/skills/object-localization/SKILL.md").read_text()
    assert "In an `rgb-only` session" in depth_skill


def test_evo_runtime_paths_and_arming_are_protected(tmp_path):
    from rax.harness.launcher import protected_paths, denied_hosts

    config = SimpleNamespace(
        root=tmp_path,
        robot="evo-v3",
        backend_options={"control_socket": "/tmp/operator-evo/evo.sock"},
    )
    protected = protected_paths(config)
    assert {"localhost", "127.0.0.1", "::1"} <= set(denied_hosts(config))
    for path in [
        Path("/tmp/operator-evo/evo.sock"),
        Path("/tmp/operator-evo"),
        Path.home() / ".local/evo",
        Path.home() / "evo_ws",
        tmp_path / "operator",
    ]:
        assert path in protected
    config.backend_options["control_socket"] = str(tmp_path / "agent/agent.sock")
    with pytest.raises(ValueError, match="outside the private Evo"):
        protected_paths(config)


def test_wait_helper_returns_only_terminal_result():
    from sdk.evo import Evo

    class Context:
        calls = []

        def value(self, name, **args):
            self.calls.append((name, args))
            return {
                "state": "running" if len(self.calls) == 1 else "succeeded",
                "physical_stop_verified": True,
            }

    context = Context()
    result = Evo(context).wait({"action_id": "a"})
    assert result["state"] == "succeeded"
    assert all(
        name == "evo_action_status" and args == {"action_id": "a"}
        for name, args in context.calls
    )


@pytest.mark.parametrize(
    ("active_action", "verified", "expected_calls"),
    [
        (None, True, ["evo_status", "evo_hold", "evo_action_status"]),
        (None, False, ["evo_status", "evo_hold", "evo_action_status"]),
        ("motion", True, ["evo_status"]),
    ],
)
def test_initialize_hold_uses_the_measured_pose(active_action, verified, expected_calls):
    from sdk.evo import Evo

    calls = []

    class HoldContext:
        def value(self, name, **args):
            calls.append(name)
            if name == "evo_status":
                return {"active_action": active_action, "state": {"positions": {"left_joint5": 1.65}}}
            if name == "evo_hold":
                assert args == {}
                return {"action_id": "hold-1"}
            assert name == "evo_action_status" and args == {"action_id": "hold-1"}
            return {"state": "succeeded", "physical_stop_verified": verified}

    client = Evo(HoldContext())
    if active_action is not None or not verified:
        with pytest.raises(RuntimeError):
            client.initialize_hold()
    else:
        assert client.initialize_hold()["physical_stop_verified"]
    assert calls == expected_calls


def test_evo_history_skill_matches_the_tool_contract(tmp_path):
    from rax.workspace import Setup, build, recipe_for

    workspace = tmp_path / "ws"
    build(
        recipe_for(),
        Setup(robot="evo-v3", observation_profile="rgb-only", gemini=False),
        workspace,
    )
    skill = (workspace / ".agents/skills/live-stream/SKILL.md").read_text()
    assert "evo_history {}" in skill
    assert 'ctx.value("evo_history")' in skill
    assert "runtime/frames/" in skill
    for unsupported in (
        "seconds_ago",
        "contact sheet",
        "runtime/stream/",
        "api.stream",
    ):
        assert unsupported not in skill
    client = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    client.validate("evo_history", {})
    with pytest.raises(ValueError, match="unknown arguments"):
        client.validate("evo_history", {"seconds_ago": [0]})


def test_gripper_discovery_uses_joint_angle_units():
    gripper = next(tool for tool in TOOLS if tool["name"] == "evo_gripper")
    assert (
        "radians" in gripper["description"] and "metres" not in gripper["description"]
    )
    assert "position_rad" in gripper["inputSchema"]["required"]


@contextlib.contextmanager
def frontend_socket(client, tmp_path, audit=lambda _: None):
    from rax.service.frontend import Frontend

    frontend = Frontend(
        SimpleNamespace(config=client.config, audit=audit, close=lambda: None),
        client,
    )
    path = tmp_path / "mcp.sock"
    stop = threading.Event()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        listener.bind(str(path))
        listener.listen()
        thread = threading.Thread(
            target=frontend.serve_socket, args=(listener, stop), daemon=True
        )
        thread.start()
        try:
            yield path
        finally:
            stop.set()
            thread.join(2)
            frontend.close()
            assert not thread.is_alive()


@pytest.mark.parametrize("stop_tool", ["evo_cancel", "evo_hold"])
@pytest.mark.parametrize("slow_tool", ["evo_observe", "evo_fk"])
def test_frontend_socket_stop_bypasses_slow_request(tmp_path, stop_tool, slow_tool):
    from concurrent.futures import ThreadPoolExecutor
    from sdk.runtime import Context

    blocked = threading.Event()
    release = threading.Event()

    def handler(request):
        if request["method"] == slow_tool.removeprefix("evo_"):
            blocked.set()
            assert release.wait(3), "test did not release ordinary request"
            return {"cameras": {}} if slow_tool == "evo_observe" else {"poses": {}}
        if request["method"] in ("cancel", "hold"):
            return {"action_id": "action-a", "state": "stopping"}
        if request["method"] == "action_status":
            return {
                "action_id": "action-a",
                "state": "cancelled",
                "physical_stop_verified": True,
            }
        return {"action_id": "action-a", "state": "accepted"}

    with service(tmp_path, handler) as (client, received), frontend_socket(
        client, tmp_path
    ) as path:
        with Context(str(path)) as ordinary, ThreadPoolExecutor(max_workers=1) as pool:
            action = ordinary.value(
                "evo_follow_path",
                frame="base_link",
                waypoints=[
                    {
                        "duration_s": 3.0,
                        "left": {
                            "position": [0.4, 0.2, 0.6],
                            "quaternion_xyzw": [0, 0, 0, 1],
                        },
                    }
                ],
            )
            params = {"evo_observe": {}, "evo_fk": {"links": ["left_palm"]}}[slow_tool]
            pending = pool.submit(ordinary.value, slow_tool, **params)
            try:
                assert blocked.wait(1)
                # Establish a new MCP connection while an ordinary request is blocked.
                with Context(str(path)) as urgent:
                    urgent._socket.settimeout(1)
                    args = (
                        {"action_id": action["action_id"]}
                        if stop_tool == "evo_cancel"
                        else {}
                    )
                    # Refuse ordinary work instead of letting it run after this stop.
                    with pytest.raises(RuntimeError, match="Frontend workers busy"):
                        urgent.value("evo_move_neck", yaw_rad=0.2, pitch_rad=0)
                    assert urgent.value(stop_tool, **args)["state"] == "stopping"
                    assert urgent.value(
                        "evo_action_status", action_id=action["action_id"]
                    )["physical_stop_verified"]
                assert not pending.done()
                assert any(
                    r["method"] == stop_tool.removeprefix("evo_") for r in received
                )
                assert (
                    not client.lease._stop.is_set()
                ), "stop must reach Evo while its lease remains live"
            finally:
                release.set()
            pending.result(timeout=2)
            assert sum(r["method"] == "follow_path" for r in received) == 1
            assert not any(r["method"] == "move_neck" for r in received)


def test_frontend_socket_stop_bypasses_blocked_image_write(tmp_path):
    from sdk.runtime import Context

    observed = threading.Event()
    import numpy as np
    # Keep the real response larger than the socket buffer, even with the default inline cap.
    output = BytesIO()
    noise = np.random.default_rng(0).integers(0, 256, (768, 768, 3), dtype=np.uint8)
    Image.fromarray(noise).save(output, format="JPEG", quality=95)
    encoded = base64.b64encode(output.getvalue()).decode()

    def handler(request):
        if request["method"] == "observe":
            observed.set()
            return {"cameras": {"base": {"jpeg": encoded}}}
        if request["method"] == "hold":
            return {"state": "stopping"}
        return {"action_id": "action-a", "state": "accepted"}

    with service(tmp_path, handler) as (client, received), frontend_socket(
        client, tmp_path
    ) as path:
        with Context(str(path)) as urgent, socket.socket(
            socket.AF_UNIX
        ) as image_reader:
            urgent.value("evo_move_neck", yaw_rad=0.1, pitch_rad=0)
            image_reader.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            image_reader.connect(str(path))
            image_reader.sendall(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": "image",
                        "method": "tools/call",
                        "params": {"name": "evo_observe", "arguments": {}},
                    }
                ).encode()
                + b"\n"
            )
            assert observed.wait(1)
            # Wait for a response byte but do not consume it. The full image cannot fit.
            image_reader.settimeout(2)
            assert image_reader.recv(1, socket.MSG_PEEK)
            urgent._socket.settimeout(1)
            assert urgent.value("evo_hold")["state"] == "stopping"
            assert any(r["method"] == "hold" for r in received)


@pytest.mark.parametrize("stop_tool", ["evo_cancel", "evo_hold"])
@pytest.mark.parametrize("audit_fault", ["blocked", "failed"])
def test_socket_stop_bypasses_status_and_audit(tmp_path, stop_tool, audit_fault):
    from concurrent.futures import ThreadPoolExecutor
    from sdk.runtime import Context

    entered, release = threading.Event(), threading.Event()

    def audit(event):
        if event["tool"] == "evo_status":
            entered.set()
            assert release.wait(3)
        elif audit_fault == "failed":
            raise OSError("audit storage full")

    with service(tmp_path, lambda _: {"state": "stopping"}) as (client, received):
        client.lease.ensure()
        with frontend_socket(client, tmp_path, audit=audit) as path:
            with Context(str(path)) as status, Context(str(path)) as stopper:
                with ThreadPoolExecutor() as pool:
                    pending = pool.submit(status.value, "evo_status")
                    try:
                        assert entered.wait(1)
                        stopper._socket.settimeout(1)
                        args = {"action_id": "a"} if stop_tool == "evo_cancel" else {}
                        assert stopper.value(stop_tool, **args)["state"] == "stopping"
                        assert not pending.done()
                        assert any(
                            r["method"] == stop_tool.removeprefix("evo_")
                            for r in received
                        )
                    finally:
                        release.set()
                    pending.result(timeout=2)


@pytest.mark.parametrize("stop_tool", ["evo_cancel", "evo_hold"])
@pytest.mark.parametrize("response", [None, EvoRefused("server busy")])
def test_failed_stop_withdraws_lease_through_frontend_socket(
    tmp_path, stop_tool, response
):
    from sdk.runtime import Context

    with service(tmp_path, lambda _: response) as (client, received):
        client.lease.ensure()
        with frontend_socket(client, tmp_path) as path, Context(str(path)) as context:
            args = {"action_id": "a"} if stop_tool == "evo_cancel" else {}
            with pytest.raises(Exception):
                context.value(stop_tool, **args)
            assert client.lease._stop.is_set()
            assert client.lease._failure
            with pytest.raises(ConnectionError):
                client.lease.ensure()
            assert (
                len(
                    [
                        r
                        for r in received
                        if r["method"] == stop_tool.removeprefix("evo_")
                    ]
                )
                == 1
            )


@pytest.mark.parametrize("stop_tool", ["evo_cancel", "evo_hold"])
def test_socket_stop_timeout_withdraws_lease(tmp_path, stop_tool):
    from sdk.runtime import Context

    release = threading.Event()

    def handler(_):
        assert release.wait(3)
        return None

    with service(tmp_path, handler) as (client, received):
        client.options["socket_timeout_s"] = 30
        client.lease.ensure()
        with frontend_socket(client, tmp_path) as path, Context(str(path)) as context:
            context._socket.settimeout(1)
            try:
                args = {"action_id": "a"} if stop_tool == "evo_cancel" else {}
                with pytest.raises(Exception):
                    context.value(stop_tool, **args)
                assert client.lease._stop.is_set()
                assert client.lease._failure
            finally:
                release.set()
            assert (
                len(
                    [
                        r
                        for r in received
                        if r["method"] == stop_tool.removeprefix("evo_")
                    ]
                )
                == 1
            )


def test_session_refuses_wrong_robot_before_motion(tmp_path):
    with service(tmp_path, lambda _: {}, robot="other") as (client, received):
        with pytest.raises(ValueError, match="unexpected Evo session contract"):
            client.call("evo_move_carriage", {"position_m": 0.03})
        assert [r["method"] for r in received] == ["open_session"]
        assert "robot" not in received[0]["params"]
        assert client.lease.session_id is None


def test_cloth_action_fixtures_cross_the_adapter_with_session_ownership(tmp_path):
    fixtures = json.loads(Path("rax/robots/evo_v3/protocol_fixtures.json").read_text())
    assert len(fixtures["cloth_actions"]) == 10
    with service(tmp_path, lambda r: {"action_id": r["id"], "state": "accepted"}) as (
        client,
        received,
    ):
        for action in fixtures["cloth_actions"]:
            args = {k: v for k, v in action.items() if k != "kind"}
            client.call("evo_preview", {"action": action})
            client.call("evo_" + action["kind"], args)
        for action in fixtures["cloth_actions"]:
            args = {k: v for k, v in action.items() if k != "kind"}
            assert any(r["method"] == "preview" and r["params"] == {"action": action} for r in received)
            assert any(r["method"] == action["kind"] and r["params"] == args
                       and r["session_id"] == client.lease.session_id for r in received)


def test_sdk_sends_contract_actions_with_identical_preview_and_dispatch():
    from sdk.evo import Evo

    fixtures = json.loads(Path("rax/robots/evo_v3/protocol_fixtures.json").read_text())
    normal_slide = {"kind": "normal_slide", "side": "left", "setup": "table-fixture", "inward_base": [0, 0, -1],
                    "travel_m": 0.02, "duration_s": 2.0, "target_n": 1.0}
    ctx = Mock()
    evo = Evo(ctx)
    for action in [*fixtures["cloth_actions"], normal_slide]:
        kind = action["kind"]
        args = {key: value for key, value in action.items() if key != "kind"}
        ctx.value.side_effect = [{"valid": True}, {"action_id": "a"},
                                 {"state": "succeeded", "physical_stop_verified": True}]
        getattr(evo, kind)(**args, preview=True)
        assert ctx.value.call_args_list == [
            call("evo_preview", action=action), call("evo_" + kind, **args),
            call("evo_action_status", action_id="a"),
        ]
        ctx.value.reset_mock()


@pytest.mark.parametrize("args", [
    {"targets": {}}, {"targets": {"left_joint1": True}}, {"targets": {"left_joint1": float("inf")}},
    {"targets": {"left_joint1": 10**400}}, {"targets": {1: 0}}, {"targets": {"left_joint1": 0}, "speed_scale": 0},
    {"targets": {"left_joint1": 0}, "duration_s": 30}, {"waypoints": [{"targets": {"left_joint1": 0}}]},
])
def test_move_body_rejects_invalid_requests_before_preview(args):
    from sdk.evo import Evo

    ctx = Mock()
    with pytest.raises((ValueError, TypeError)):
        Evo(ctx).move_body(preview=True, **args)
    ctx.value.assert_not_called()


def test_image_history_retrieval_saves_artifact_and_keeps_capture_identity(tmp_path):
    original = camera_jpeg(960, 540)
    capture = {
        "observation_id": "old-capture",
        "cameras": {
            "base": {
                "jpeg": base64.b64encode(original).decode(),
                "capture_us": 42,
                "geometry_validated": False,
            }
        },
    }
    with service(tmp_path, lambda _: capture) as (client, received):
        value, images = client.call("evo_history", {"observation_id": "old-capture"})
        assert value["observation_id"] == "old-capture"
        assert value["cameras"]["base"]["capture_us"] == 42
        assert (
            images
            and (
                tmp_path / "agent-workspace" / value["cameras"]["base"]["path"]
            ).read_bytes()
            == original
        )
        assert received[0]["params"] == {"observation_id": "old-capture"}

def test_operator_permission_follows_the_evo_run(tmp_path):
    import fcntl
    from rax.operator import arming

    directory = tmp_path / "private"
    directory.mkdir(mode=0o700)
    run = directory / "motion-run-test01"
    run.mkdir(mode=0o700)
    first, second = tmp_path / "first", tmp_path / "second"
    with (run / "owner").open("w") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        for root in (first, second):
            bind_evo_run(root, directory / "evo.sock", run.name)
        arming.write(first, True, minutes=1)
        assert arming.read(second)["armed"]
        arming.write(second, False)
        assert not arming.read(first)["armed"]
        arming.write(second, True)
    assert not arming.read(first)["armed"]
    with pytest.raises(FileNotFoundError):
        arming.write(first, True)
    with pytest.raises(ValueError):
        bind_evo_run(second, directory / "evo.sock", "../other")


def test_evo_operator_control_before_connection(tmp_path):
    from rax.operator import arming

    (tmp_path / "operator-input.json").write_text('{"robot":"evo-v3"}')
    assert not arming.read(tmp_path)["armed"]
    with pytest.raises(FileNotFoundError):
        arming.write(tmp_path, True)


def test_status_discovers_run_without_claiming_or_enabling_motion(tmp_path):
    from rax.operator import arming

    with service(tmp_path, lambda request: {"armed": False, "owner": None, "motion_run": "motion-run-test01"}) as (client, calls):
        reply, _ = client.call("evo_status", {})
        assert reply["armed"] is False
        assert [call["method"] for call in calls] == ["status"]
        assert arming.arm_file(tmp_path) == tmp_path / "motion-run-test01/armed.json"
        assert not arming.read(tmp_path)["armed"]


@pytest.mark.parametrize("old_run_state", ["missing", "unlocked"])
def test_status_rebinds_ended_run_without_claiming_or_enabling_motion(tmp_path, old_run_state):
    import fcntl
    from rax.operator import arming

    old_run = tmp_path / "motion-run-test00"
    old_run.mkdir(mode=0o700)
    with (old_run / "owner").open("w") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX)
        bind_evo_run(tmp_path, tmp_path / "evo.sock", old_run.name)
    if old_run_state == "missing":
        (old_run / "owner").unlink()
        old_run.rmdir()
    with pytest.raises(FileNotFoundError):
        arming.arm_file(tmp_path)

    new_run = tmp_path / "motion-run-test01"
    with service(tmp_path, lambda _: {"motion_run": new_run.name}) as (client, calls):
        client.call("evo_status", {})
        assert [(call["method"], call["session_id"]) for call in calls] == [("status", None)]
        assert arming.arm_file(tmp_path) == new_run / "armed.json"
        assert not (new_run / "armed.json").exists()
        assert arming.read(tmp_path)["armed"] is False


def test_delayed_heartbeat_ack_uses_send_cadence(monkeypatch, tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    clock = iter([0., .24, .24, .25])
    monkeypatch.setattr("rax.robots.evo_v3.lease.time.monotonic", lambda: next(clock))
    delays = []
    monkeypatch.setattr(backend.lease._stop, "wait", delays.append)
    def rpc(method, args, *, timeout):
        assert method == "heartbeat"
        assert .24 < timeout < .5
        if args["sequence"] == 2:
            backend.lease._stop.set()
        return {"lease_s": .5}
    monkeypatch.setattr(backend.lease, "rpc", rpc)
    backend.lease._heartbeat()
    assert delays == pytest.approx([0., .09])
    assert backend.lease._failure is None


def test_heartbeat_recovers_from_single_timeout_when_evo_confirms_lease(monkeypatch, tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    calls = []
    def rpc(method, args, *, timeout):
        assert method == "heartbeat" and .4 <= timeout < .5
        calls.append(args["sequence"])
        if len(calls) == 1:
            raise TimeoutError("timed out")
        backend.lease._stop.set()
        return {"lease_s": .5}
    monkeypatch.setattr(backend.lease, "rpc", rpc)
    backend.lease._heartbeat()
    assert calls == [1, 2]
    assert backend.lease._failure is None


def test_ik_forwards_requested_joint_clearance(tmp_path):
    args = {"frame": "base_link", "left": {"position": [0.2, 0.2, 0.4],
            "quaternion_xyzw": [0, 0, 0, 1]}, "joint_margin_rad": 0.03}
    with service(tmp_path, lambda _: {"joints": {}}) as (client, received):
        client.call("evo_ik", args)
        assert received[-1]["method"] == "ik"
        assert received[-1]["params"] == args


def test_heartbeat_lease_loss_auto_reconnects_when_robot_verified_idle(monkeypatch, tmp_path):
    monkeypatch.setattr("rax.robots.evo_v3.run_binding.bind_evo_run", lambda *args, **kwargs: None)
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease.session_id = "old-session"
    backend.lease._motion_run = "motion-run-test01"
    backend.lease.last_action_id = "a-1"
    # Simulate both heartbeat attempts failing -> marks _lease_lost without latching fatal _failure.
    monkeypatch.setattr(backend.lease, "rpc", Mock(side_effect=TimeoutError("timed out")))
    backend.lease._heartbeat()
    assert backend.lease._failure is None
    assert backend.lease._lease_lost is not None
    assert backend.lease.session_id is None and backend.lease._stop_owner == "old-session"
    assert backend.lease._stop.is_set()

    # Next motion call probes status, verifies idle + armed + verified stop, and opens a fresh session.
    open_ids = []
    def rpc(method, params=None, **kwargs):
        if method == "status":
            return {
                "motion_run": "motion-run-test01",
                "active_action": None,
                "owner": None,
                "armed": True,
                "feedback_fresh": True,
                "motion_blocked": False,
                "state": {"fault": None},
                "last_action": {"action_id": "a-1", "physical_stop_verified": True},
            }
        if method == "open_session":
            open_ids.append(params["session_id"])
            return {"robot": "evo-v3", "session_id": params["session_id"], "lease_s": 0.5, "motion_run": "motion-run-test01"}
        if method == "heartbeat":
            backend.lease._stop.set()
            return {"lease_s": 0.5}
        if method == "set_grip":
            return {"action_id": "a-2", "state": "accepted"}
        if method == "close_session":
            return {}
        raise AssertionError(f"unexpected rpc {method}")

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    res, _ = backend.call("evo_set_grip", {"side": "left", "position_rad": -0.5, "retain": False})
    backend.close()
    assert res == {"action_id": "a-2", "state": "accepted"}
    assert len(open_ids) == 1
    assert backend.lease._lease_lost is None
    assert backend.lease._failure is None


@pytest.mark.parametrize("bad_status", [
    {"active_action": {"action_id": "running"}},
    {"owner": "other-client"},
    {"motion_run": "motion-run-other1"},
    {"last_action": None},
    {"last_action": {"action_id": "unrelated", "physical_stop_verified": True}},
    {"armed": False},
    {"feedback_fresh": False},
    {"motion_blocked": True},
    {"state": {"fault": "drive fault"}},
    {"last_action": {"action_id": "a-1", "physical_stop_verified": False}},
])
def test_heartbeat_lease_loss_refuses_reconnect_until_safe(monkeypatch, tmp_path, bad_status):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease._motion_run = "motion-run-test01"
    backend.lease.last_action_id = "a-1"
    backend.lease._lease_lost = "timed out"
    backend.lease._stop.set()
    base_status = {
        "motion_run": "motion-run-test01",
        "active_action": None,
        "owner": None,
        "armed": True,
        "feedback_fresh": True,
        "motion_blocked": False,
        "state": {"fault": None},
        "last_action": {"action_id": "a-1", "physical_stop_verified": True},
    }
    monkeypatch.setattr(backend.lease, "rpc", lambda method, params=None, **kw: base_status | bad_status)
    with pytest.raises(ConnectionError, match="cannot reconnect yet"):
        backend.lease.ensure()
    assert backend.lease._failure is None
    assert backend.lease._lease_lost == "timed out"


@pytest.mark.parametrize(("tool", "params"), [("evo_hold", {}), ("evo_cancel", {"action_id": "a-1"})])
def test_lost_heartbeat_preserves_priority_stop(tmp_path, tool, params):
    with service(tmp_path, lambda req: {"state": "stopping", "action_id": "a-1"}) as (backend, received):
        backend.lease.session_id = "old-session"
        with patch.object(backend.lease, "rpc", side_effect=TimeoutError()):
            backend.lease._heartbeat()
        assert backend.lease._lease_lost and backend.lease.session_id is None
        result, _ = backend.call(tool, params)
        assert result["state"] == "stopping"
        assert [(r["method"], r["session_id"]) for r in received] == [(tool.removeprefix("evo_"), "old-session")]


def test_failed_reopen_rechecks_status_before_retry(monkeypatch, tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    backend.lease._lease_lost = "timeout"
    backend.lease._stop.set()
    backend.lease._motion_run = "motion-run-test01"
    status = {"motion_run": backend.lease._motion_run, "active_action": None, "owner": None, "armed": True,
              "feedback_fresh": True, "motion_blocked": False, "state": {"fault": None}, "last_action": None}
    calls = []

    def rpc(method, params, **kw):
        calls.append(method)
        if method == "status":
            return status
        assert method == "open_session"
        raise EvoRefused("already owned")

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    with pytest.raises(EvoRefused):
        backend.lease.ensure()
    status["owner"] = "other"
    with pytest.raises(ConnectionError, match="owned"):
        backend.lease.ensure()
    assert calls == ["status", "open_session", "status"]
    assert backend.lease._lease_lost and backend.lease._stop.is_set()


def test_no_active_session_refusal_triggers_lease_recovery_on_next_call(monkeypatch, tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease.session_id = "stale-session"
    monkeypatch.setattr(
        backend.lease,
        "rpc",
        Mock(side_effect=EvoRefused('Evo refused operation: {"code": "refused", "message": "no active session"}')),
    )
    with pytest.raises(EvoRefused, match="no active session"):
        backend.call("evo_set_grip", {"side": "left", "position_rad": 0.0, "retain": False})
    assert backend.lease._failure is None
    assert backend.lease._lease_lost is not None
    assert backend.lease.session_id is None
    assert backend.lease._stop.is_set()


def test_fixed_sim_joints_refuses_simulated_carriage_and_neck_commands(tmp_path):
    backend = EvoV3Backend(
        SimpleNamespace(
            root=tmp_path,
            backend_options={
                "control_socket": str(tmp_path / "evo.sock"),
                "fixed_sim_joints": ["carriage_joint", "neck_yaw_joint", "neck_pitch_joint", "left_joint1", "left_finger_joint1"],
            },
        )
    )
    backend.lease.rpc = Mock(side_effect=AssertionError("should be refused before RPC"))

    with pytest.raises(EvoRefused, match="left_joint1"):
        backend.call("evo_move_body", {"targets": {"left_joint1": 0.15}})
    with pytest.raises(EvoRefused, match="left_finger_joint1"):
        backend.call("evo_set_grip", {"side": "left", "position_rad": -0.1, "retain": False})
    with pytest.raises(EvoRefused, match="left_finger_joint1"):
        backend.call("evo_set_grip", {"side": "both", "position_rad": -0.1, "retain": False})
    with pytest.raises(EvoRefused, match="carriage_joint"):
        backend.call("evo_move_carriage", {"position_m": 0.2})
    with pytest.raises(EvoRefused, match="neck_pitch_joint"):
        backend.call("evo_move_neck", {"yaw_rad": 0.0, "pitch_rad": 0.1})
    with pytest.raises(EvoRefused, match="carriage_joint"):
        backend.call("evo_move_body", {"targets": {"carriage_joint": 0.18, "left_joint1": 0.1}})
    with pytest.raises(EvoRefused, match="carriage_joint"):
        backend.call(
            "evo_preview",
            {"action": {"kind": "move_body", "targets": {"carriage_joint": 0.18}}},
        )
    with pytest.raises(EvoRefused, match="carriage_joint"):
        backend.call(
            "evo_follow_path",
            {
                "frame": "base_link",
                "waypoints": [{"carriage_position_m": 0.2, "left": {"position": [0.5, 0.2, 0.8], "quaternion_xyzw": [0, 0, 0, 1]}}],
            },
        )
    with pytest.raises(EvoRefused, match="neck_yaw_joint"):
        backend.call(
            "evo_follow_path",
            {
                "frame": "base_link",
                "waypoints": [{"neck_yaw_pitch_rad": [0.0, 0.1], "left": {"position": [0.5, 0.2, 0.8], "quaternion_xyzw": [0, 0, 0, 1]}}],
            },
        )

    with pytest.raises(ValueError, match="fixed_sim_joints"):
        EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"fixed_sim_joints": "carriage_joint"}))


def test_initialize_hold_refuses_while_grips_are_retained():
    from sdk.evo import Evo

    calls = []

    class FakeCtx:
        def value(self, tool, **kwargs):
            calls.append((tool, kwargs))
            if tool == "evo_status":
                return {"retained_grips": {"left": {"position_rad": -0.3}}}
            if tool == "evo_hold":
                return {"action_id": "hold-1", "state": "stopping"}
            if tool == "evo_action_status":
                return {"action_id": "hold-1", "state": "succeeded", "physical_stop_verified": True}
            raise AssertionError((tool, kwargs))

    evo = Evo(FakeCtx())
    with pytest.raises(RuntimeError, match="retained_grips"):
        evo.initialize_hold()
    assert [t for t, _ in calls] == ["evo_status"]
    assert evo.initialize_hold(allow_clear_retained_grips=True)["physical_stop_verified"] is True


def test_fixed_sim_joints_blocks_drivetrain_and_joint_bounds_enforced_and_advertised(tmp_path):
    backend = EvoV3Backend(
        SimpleNamespace(
            root=tmp_path,
            backend_options={
                "control_socket": str(tmp_path / "evo.sock"),
                "fixed_sim_joints": ["drivetrain"],
                "joint_bounds": {
                    "left_joint1": [0.0, 0.3],
                    "left_joint2": [-0.2, 0.3],
                    "left_finger_joint1": [-0.5, 0.5],
                },
            },
        )
    )
    backend.lease.rpc = Mock(side_effect=AssertionError("should be refused before RPC"))

    with pytest.raises(EvoRefused, match="drivetrain"):
        backend.call("evo_drive", {"velocity": [0.1, 0.0, 0.0], "duration_s": 0.2})
    with pytest.raises(EvoRefused, match="drivetrain"):
        backend.call("rax_move_base", {"delta": [0.2, 0.0, 0.0]})
    with pytest.raises(EvoRefused, match="drivetrain"):
        backend.call("evo_preview", {"action": {"kind": "drive", "velocity": [0.1, 0.0, 0.0], "duration_s": 0.2}})

    with pytest.raises(EvoRefused, match="joint_bounds.*left_joint1"):
        backend.call("evo_move_body", {"targets": {"left_joint1": 0.5}})
    with pytest.raises(EvoRefused, match="joint_bounds.*left_joint2"):
        backend.call("evo_move_body", {"targets": {"left_joint2": 0.5}})
    with pytest.raises(EvoRefused, match="joint_bounds.*left_joint2"):
        backend.call("evo_move_joints", {"targets": {"left_joint2": -0.5}})
    with pytest.raises(EvoRefused, match="joint_bounds.*left_finger_joint1"):
        backend.call("evo_set_grip", {"side": "left", "position_rad": 0.7, "retain": False})
    with pytest.raises(EvoRefused, match="joint_bounds.*left_finger_joint1"):
        backend.call("evo_set_grip", {"side": "both", "position_rad": 0.7, "retain": False})
    with pytest.raises(EvoRefused, match="joint_bounds.*left_joint2"):
        backend.call("evo_preview", {"action": {"kind": "move_body", "targets": {"left_joint2": 0.4}}})

    backend.lease.rpc = Mock(return_value={"robot": "evo-v3", "allowed_actions": ["move_body", "drive"]})
    caps, _ = backend.call("evo_capabilities", {})
    assert caps["fixed_sim_joints"] == ["drivetrain"]
    assert caps["joint_bounds"]["left_joint1"] == [0.0, 0.3]

    for bad_bounds in (
        "bad",
        {"left_joint1": [0.5, 0.2]},
        {"left_joint1": [0.0]},
        {"left_joint1": [0.0, float("nan")]},
    ):
        with pytest.raises(ValueError, match="joint_bounds"):
            EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"joint_bounds": bad_bounds}))


def test_allowed_actions_and_unconfigured_extensions_filter_tools_and_refuse_calls(tmp_path):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease.rpc = Mock(
        return_value={
            "robot": "evo-v3",
            "allowed_actions": ["drive"],
            "mapping": {"configured": True},
            "scene": {"configured": False},
            "sam": {"configured": False},
        }
    )
    caps, _ = backend.call("evo_capabilities", {})
    tool_names = {t["name"] for t in caps["tools"]}
    assert "evo_drive" in tool_names
    assert "evo_hold" in tool_names
    assert "evo_cancel" in tool_names
    for hidden in ("evo_move_joints", "evo_move_body", "evo_move_hip", "evo_move_neck", "evo_set_grip", "rax_scene", "rax_move_base", "evo_sam_segment"):
        assert hidden not in tool_names

    backend.lease.rpc = Mock(side_effect=AssertionError("disallowed call must not reach RPC"))
    with pytest.raises(EvoRefused, match="not permitted.*allowed_actions"):
        backend.call("evo_move_joints", {"targets": {"left_joint1": 0.0}})
    with pytest.raises(EvoRefused, match="not permitted.*allowed_actions"):
        backend.call("evo_preview", {"action": {"kind": "move_joints", "targets": {"left_joint1": 0.0}}})
    with pytest.raises(EvoRefused, match="not configured"):
        backend.call("rax_scene", {})
    with pytest.raises(EvoRefused, match="not configured"):
        backend.call("evo_sam_segment", {"observation_id": "o1", "camera": "base", "prompt": "towel"})


@pytest.mark.parametrize("failure", ["run_changed", "bind_failed"])
def test_recovery_stays_pending_if_new_session_cannot_bind(tmp_path, monkeypatch, failure):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={}))
    backend.lease._lease_lost = "timed out"
    backend.lease._motion_run = "motion-run-test01"
    backend.lease._stop.set()
    status = {"motion_run": backend.lease._motion_run, "active_action": None, "owner": None, "armed": True,
              "feedback_fresh": True, "motion_blocked": False, "state": {"fault": None}, "last_action": None}

    def rpc(method, params, **kw):
        if method == "status":
            return status
        assert method == "open_session"
        run = "motion-run-other1" if failure == "run_changed" else backend.lease._motion_run
        return {"robot": "evo-v3", "session_id": params["session_id"], "lease_s": .5, "motion_run": run}

    bind = Mock(side_effect=OSError("run binding failed"))
    monkeypatch.setattr(backend.lease, "rpc", rpc)
    monkeypatch.setattr("rax.robots.evo_v3.run_binding.bind_evo_run", bind)
    with pytest.raises(OSError):
        backend.lease.ensure()
    assert bind.call_count == (failure == "bind_failed")
    assert backend.lease.session_id is None and backend.lease._lease_lost and backend.lease._stop.is_set()


def test_heartbeat_lease_loss_recovers_after_synthetic_retained_grip_stop(monkeypatch, tmp_path):
    monkeypatch.setattr("rax.robots.evo_v3.run_binding.bind_evo_run", lambda *args, **kwargs: None)
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease.session_id = "old-session"
    backend.lease._motion_run = "motion-run-test01"
    backend.lease.last_action_id = "old-session-97"
    monkeypatch.setattr(backend.lease, "rpc", Mock(side_effect=TimeoutError("timed out")))
    backend.lease._heartbeat()
    assert backend.lease._lease_lost is not None
    assert backend.lease._lost_session_id == "old-session"

    synthetic_stop = {
        "action_id": "old-session-98",
        "state": "failed",
        "reason": "client lease expired",
        "physical_stop_verified": True,
    }
    open_ids = []

    def rpc(method, params=None, **kwargs):
        if method == "status":
            return {
                "motion_run": "motion-run-test01",
                "active_action": None,
                "owner": None,
                "armed": True,
                "feedback_fresh": True,
                "motion_blocked": False,
                "state": {"fault": None},
                "last_action": synthetic_stop,
            }
        if method == "open_session":
            open_ids.append(params["session_id"])
            return {"session_id": params["session_id"], "lease_s": 0.5, "motion_run": "motion-run-test01"}
        if method == "heartbeat":
            backend.lease._stop.set()
            return {"lease_s": 0.5}
        if method == "action_status":
            return synthetic_stop
        if method == "close_session":
            return {}
        raise AssertionError(f"unexpected rpc {method}")

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    res, _ = backend.call("evo_action_status", {"action_id": "old-session-98"})
    assert res == synthetic_stop
    assert len(open_ids) == 1
    assert backend.lease.last_action_id == "old-session-98"
    assert backend.lease._lost_session_id is None
    assert backend.lease._lease_lost is None

    # A second lease loss before dispatching any new motion still recovers because
    # _last_action_id advanced to the verified synthetic stop id.
    backend.lease._heartbeat_thread.join(timeout=1.0)
    backend.lease._stop.clear()
    backend.lease._heartbeat_lost(TimeoutError("timed out again"))
    assert backend.lease._lease_lost is not None and backend.lease.session_id is None
    res2, _ = backend.call("evo_action_status", {"action_id": "old-session-98"})
    backend.close()
    assert res2 == synthetic_stop
    assert len(open_ids) == 2


@pytest.mark.parametrize("bad_last", [
    {"action_id": "other-session-98", "state": "failed", "reason": "client lease expired", "physical_stop_verified": True},
    {"action_id": "old-session-96", "state": "failed", "reason": "client lease expired", "physical_stop_verified": True},
    {"action_id": "old-session-98", "state": "succeeded", "reason": "completed", "physical_stop_verified": True},
    {"action_id": "old-session-98", "state": "failed", "reason": "client lease expired", "physical_stop_verified": False},
    {"action_id": "old-session-bad", "state": "failed", "reason": "client lease expired", "physical_stop_verified": True},
])
def test_synthetic_lease_expiry_stop_rejects_untrusted_last_action(monkeypatch, tmp_path, bad_last):
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease._motion_run = "motion-run-test01"
    backend.lease.last_action_id = "old-session-97"
    backend.lease._stop_owner = "old-session"
    backend.lease._lost_session_id = "old-session"
    backend.lease._lease_lost = "timed out"
    backend.lease._stop.set()
    status = {
        "motion_run": "motion-run-test01",
        "active_action": None,
        "owner": None,
        "armed": True,
        "feedback_fresh": True,
        "motion_blocked": False,
        "state": {"fault": None},
        "last_action": bad_last,
    }
    monkeypatch.setattr(backend.lease, "rpc", lambda method, params=None, **kw: status)
    with pytest.raises(ConnectionError, match="cannot reconnect yet"):
        backend.lease.ensure()
    assert backend.lease.last_action_id == "old-session-97"
    assert backend.lease._lost_session_id == "old-session"


def test_lease_expired_refusal_preserves_lost_session_for_recovery(monkeypatch, tmp_path):
    monkeypatch.setattr("rax.robots.evo_v3.run_binding.bind_evo_run", lambda *args, **kwargs: None)
    backend = EvoV3Backend(SimpleNamespace(root=tmp_path, backend_options={"control_socket": str(tmp_path / "evo.sock")}))
    backend.lease.session_id = "stale-session"
    backend.lease._motion_run = "motion-run-test01"
    backend.lease.last_action_id = "stale-session-12"
    monkeypatch.setattr(
        backend.lease,
        "rpc",
        Mock(side_effect=EvoRefused('Evo refused operation: {"code": "refused", "message": "client lease expired"}')),
    )
    with pytest.raises(EvoRefused, match="client lease expired"):
        backend.call("evo_set_grip", {"side": "left", "position_rad": 0.0, "retain": False})
    assert backend.lease._failure is None
    assert backend.lease._lease_lost is not None
    assert backend.lease._lost_session_id == "stale-session"
    assert backend.lease.session_id is None

    def rpc(method, params=None, **kwargs):
        if method == "status":
            return {
                "motion_run": "motion-run-test01",
                "active_action": None,
                "owner": None,
                "armed": True,
                "feedback_fresh": True,
                "motion_blocked": False,
                "state": {"fault": None},
                "last_action": {
                    "action_id": "stale-session-13",
                    "state": "failed",
                    "reason": "client lease expired",
                    "physical_stop_verified": True,
                },
            }
        if method == "open_session":
            return {"session_id": params["session_id"], "lease_s": 0.5, "motion_run": "motion-run-test01"}
        if method == "heartbeat":
            backend.lease._stop.set()
            return {"lease_s": 0.5}
        if method == "set_grip":
            return {"action_id": f"{params['side']}-ok", "state": "accepted"}
        if method == "close_session":
            return {}
        raise AssertionError(f"unexpected rpc {method}")

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    res, _ = backend.call("evo_set_grip", {"side": "left", "position_rad": 0.0, "retain": False})
    backend.close()
    assert res == {"action_id": "left-ok", "state": "accepted"}
    assert backend.lease.last_action_id == "left-ok"


def test_ik_merges_station_joint_bounds_and_validates_orientation_tolerance(monkeypatch, tmp_path):
    backend = EvoV3Backend(
        SimpleNamespace(
            root=tmp_path,
            backend_options={
                "control_socket": str(tmp_path / "evo.sock"),
                "joint_bounds": {"left_joint6": [-0.8, 0.75], "right_joint7": [-1.57, 1.12]},
            },
        )
    )
    seen = []

    def rpc(method, params=None, **kwargs):
        seen.append((method, params))
        if method == "capabilities":
            return {
                "tools": [],
                "model": {
                    "joint_bounds": {"left_joint6": [-0.7, 0.8], "left_joint4": [0.1, 2.0]},
                },
            }
        return {"joints": {"left_joint6": 0.0}}

    monkeypatch.setattr(backend.lease, "rpc", rpc)
    caps, _ = backend.call("evo_capabilities", {})
    # Native Evo model.joint_bounds intersects tighter with RAX station joint_bounds.
    assert caps["joint_bounds"] == {
        "left_joint4": [0.1, 2.0],
        "left_joint6": [-0.7, 0.75],
        "right_joint7": [-1.57, 1.12],
    }

    pose = {
        "position": [0.5, 0.2, 0.8],
        "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
        "orientation_tolerance_rad": [0.05, 0.55, 0.05],
    }
    backend.call("evo_ik", {"frame": "base_link", "left": pose, "joint_bounds": {"left_joint6": [-0.9, 0.5]}})
    method, ik_params = seen[-1]
    assert method == "ik"
    assert ik_params["left"]["orientation_tolerance_rad"] == [0.05, 0.55, 0.05]
    # Single-arm left IK injects ONLY left-arm station bounds (omitting inactive right_joint7).
    assert ik_params["joint_bounds"] == {
        "left_joint4": [0.1, 2.0],
        "left_joint6": [-0.7, 0.5],
    }
    # Dual-arm IK includes both arms' station bounds.
    backend.call("evo_ik", {"frame": "base_link", "left": pose, "right": pose})
    assert seen[-1][1]["joint_bounds"] == {
        "left_joint4": [0.1, 2.0],
        "left_joint6": [-0.7, 0.75],
        "right_joint7": [-1.57, 1.12],
    }
    # Disjoint caller joint_bounds vs station bounds is refused before RPC.
    with pytest.raises(EvoRefused, match="intersection"):
        backend.call("evo_ik", {"frame": "base_link", "left": pose, "joint_bounds": {"left_joint6": [0.8, 1.2]}})
    # Schema rejects out-of-range orientation_tolerance_rad.
    with pytest.raises(ValueError):
        backend.call(
            "evo_ik",
            {
                "frame": "base_link",
                "left": {**pose, "orientation_tolerance_rad": [-0.1, 0.2, 0.0]},
            },
        )
    # move_pair schema accepts left/right orientation_tolerance_rad.
    backend.validate(
        "evo_move_pair",
        {
            "frame": "base_link",
            "waypoints": [
                {
                    "midpoint": [0.55, 0.0, 0.8],
                    "separation": [0.0, 0.3, 0.0],
                    "left_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "right_quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "left_orientation_tolerance_rad": [0.05, 0.5, 0.05],
                    "right_orientation_tolerance_rad": [0.05, 0.5, 0.05],
                }
            ],
        },
    )


def test_evo_wait_prefers_rax_wait_action_and_falls_back_cleanly():
    from sdk.evo import Evo

    class WaitCtx:
        supports_wait_action = True

        def __init__(self, fail_wait_tool=False):
            self.calls = []
            self.fail_wait_tool = fail_wait_tool
            self._polls = 0

        def value(self, name, **args):
            self.calls.append((name, args))
            if name == "rax_wait_action":
                if self.fail_wait_tool:
                    raise RuntimeError("unknown tool: rax_wait_action")
                self._polls += 1
                return {
                    "state": "running" if self._polls == 1 else "succeeded",
                    "physical_stop_verified": True,
                }
            if name == "evo_action_status":
                return {"state": "succeeded", "physical_stop_verified": True}
            raise AssertionError(f"unexpected tool {name}")

    ctx = WaitCtx()
    res = Evo(ctx).wait({"action_id": "a1"}, timeout_s=15)
    assert res["state"] == "succeeded"
    assert [name for name, _ in ctx.calls] == ["rax_wait_action", "rax_wait_action"]
    assert all(0.1 <= args["wait_s"] <= 10.0 for _, args in ctx.calls)

    # Falls back to evo_action_status if rax_wait_action is unavailable.
    ctx_fb = WaitCtx(fail_wait_tool=True)
    res_fb = Evo(ctx_fb).wait({"action_id": "a2"}, timeout_s=5)
    assert res_fb["state"] == "succeeded"
    assert [name for name, _ in ctx_fb.calls] == ["rax_wait_action", "evo_action_status"]


def test_evo_run_sequence_batches_without_double_preview_and_supports_cli(tmp_path, monkeypatch, capsys):
    import sdk.evo as evo_mod
    from sdk.evo import Evo

    class SeqCtx:
        supports_wait_action = True

        def __init__(self, *, fail_step_tool=None):
            self.calls = []
            self.fail_step_tool = fail_step_tool
            self._seq = 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def close(self):
            pass

        def value(self, name, **args):
            self.calls.append((name, args))
            if name == "evo_status":
                return {"armed": True, "feedback_fresh": True, "motion_blocked": False, "active_action": None, "state": {}}
            if name == "evo_preview":
                return {"valid": True, "duration_s": 2.1, "min_limit_margin_rad": 0.2, "tightest_joint": "left_joint4"}
            if name == "evo_observe":
                return {"ok": True, "observation_id": "obs-1", "cameras": {"base": {"path": "runtime/frames/1/base.jpg"}}}
            if name in ("evo_set_grip", "evo_follow_path", "evo_move_body"):
                self._seq += 1
                return {"action_id": f"act-{self._seq}"}
            if name == "rax_wait_action":
                if self.fail_step_tool and args["action_id"] == self.fail_step_tool:
                    return {"action_id": args["action_id"], "state": "failed", "reason": "target tracking stalled", "physical_stop_verified": True}
                return {"action_id": args["action_id"], "state": "succeeded", "reason": "completed", "physical_stop_verified": True}
            raise AssertionError(f"unexpected tool {name}")

    steps = [
        {"kind": "set_grip", "side": "left", "position_rad": -0.52, "retain": False},
        {"kind": "move_body", "targets": {"left_joint1": -0.3}, "speed_scale": 0.52},
        {"kind": "observe", "label": "seated"},
        {"kind": "set_grip", "side": "left", "position_rad": 0.0, "retain": True},
        {"kind": "follow_path", "frame": "base_link", "waypoints": [{"left": {"position": [0.45, 0.18, 0.80], "quaternion_xyzw": [0, 0, 0, 1]}, "speed_scale": 0.45}]},
    ]

    # 1. Batched execution: zero evo_preview calls, one evo_status, rax_wait_action waiting, one final observe.
    ctx = SeqCtx()
    out = Evo(ctx).run_sequence(steps)
    assert out["ok"] is True and out["completed"] == 5
    names = [n for n, _ in ctx.calls]
    assert "evo_preview" not in names
    assert "evo_action_status" not in names
    assert names.count("evo_status") == 1
    assert names.count("rax_wait_action") == 4
    assert names.count("evo_observe") == 2  # mid-sequence 'seated' + final
    assert out["observation"]["label"] == "final"

    # 2. Dry-run: lightweight evo_preview (no include_trajectory by default), no motion dispatched.
    ctx_dry = SeqCtx()
    dry = Evo(ctx_dry).run_sequence(steps, dry_run=True)
    assert dry["ok"] is True and dry["dry_run"] is True
    preview_calls = [args for n, args in ctx_dry.calls if n == "evo_preview"]
    assert len(preview_calls) == 2
    assert all("include_trajectory" not in args for args in preview_calls)
    assert not any(n in ("evo_move_body", "evo_follow_path", "evo_set_grip") for n, _ in ctx_dry.calls)

    # 3. Mid-sequence failure halts immediately and captures post-failure observation.
    ctx_fail = SeqCtx(fail_step_tool="act-2")
    failed = Evo(ctx_fail).run_sequence(steps)
    assert failed["ok"] is False and failed["failed_step"] == 1 and failed["failed_kind"] == "move_body"
    assert failed["failure_result"]["reason"] == "target tracking stalled"
    assert failed["observation"]["label"] == "post_failure"

    # 4. CLI `python -m api.evo run <file> --dry-run` works cleanly.
    spec_file = tmp_path / "steps.json"
    spec_file.write_text(json.dumps(steps))
    monkeypatch.setattr(evo_mod, "Context", lambda: SeqCtx())
    rc = evo_mod.main(["run", str(spec_file), "--dry-run"])
    assert rc == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["ok"] is True and cli_out["dry_run"] is True


def test_probe_surface_capability_gating_and_arm_fixed_sim_joints(tmp_path):
    backend = EvoV3Backend(
        SimpleNamespace(
            root=tmp_path,
            backend_options={
                "control_socket": str(tmp_path / "evo.sock"),
                "fixed_sim_joints": ["left_joint4"],
            },
        )
    )
    # 1. Older Evo runtime omitting evo_probe_surface must NOT advertise or accept evo_probe_surface.
    backend.lease.rpc = Mock(return_value={"robot": "evo-v3", "tools": [{"name": "evo_status"}]})
    caps_old, _ = backend.call("evo_capabilities", {})
    assert "evo_probe_surface" not in {t["name"] for t in caps_old["tools"]}
    preview_schema = next(t for t in backend.tools() if t["name"] == "evo_preview")
    assert "probe_surface" not in preview_schema["inputSchema"]["properties"]["action"]["properties"]["kind"]["enum"]
    with pytest.raises(ValueError, match="unknown Evo tool"):
        backend.call("evo_probe_surface", {"side": "right", "max_descent_m": 0.05, "contact_in_palm_m": [0, 0, -0.04]})

    # 2. Current Evo runtime advertising evo_probe_surface exposes it and still enforces fixed_sim_joints on left arm.
    backend.lease.rpc = Mock(return_value={"robot": "evo-v3", "tools": ["evo_probe_surface"]})
    caps_new, _ = backend.call("evo_capabilities", {})
    assert "evo_probe_surface" in {t["name"] for t in caps_new["tools"]}

    backend.lease.rpc = Mock(side_effect=AssertionError("fixed arm joint must refuse before RPC"))
    pose = {"position": [0.5, 0.2, 0.8], "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0]}
    with pytest.raises(EvoRefused, match="left_joint4"):
        backend.call("evo_probe_surface", {"side": "left", "max_descent_m": 0.05, "contact_in_palm_m": [0, 0, -0.04]})
    with pytest.raises(EvoRefused, match="left_joint4"):
        backend.call("evo_preview", {"action": {"kind": "probe_surface", "side": "left", "max_descent_m": 0.05, "contact_in_palm_m": [0, 0, -0.04]}})
    with pytest.raises(EvoRefused, match="left_joint4"):
        backend.call("evo_move_eef", {"frame": "base_link", "left": pose})
    with pytest.raises(EvoRefused, match="left_joint4"):
        backend.call("evo_follow_path", {"frame": "base_link", "waypoints": [{"left": pose}]})
