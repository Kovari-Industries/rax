"""Thin RAX client for Evo's exclusive agent backend.

Evo owns arming checks, motion preparation, limits, execution, and measured stops.
Evo also owns optional local elevator perception. RAX supplies Python wrappers.
"""
import base64
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import shutil
import threading
import time
import uuid

from .camera_images import decode_camera_jpeg, inline_jpeg

OPTIONAL_DYNAMICS = {"evo_dynamics", "evo_set_impedance"}


def contract_tools():
    """Use optional schemas from the packaged Evo contract or its RAX mirror."""
    tools = json.loads(Path(__file__).with_name("tools.json").read_text())
    contract = Path(__file__).parent / "contract" / "tools.json"
    if contract.is_file():
        optional = [t for t in json.loads(contract.read_text()) if t["name"] in OPTIONAL_DYNAMICS]
        tools = [t for t in tools if t["name"] not in {x["name"] for x in optional}] + optional
    return tools


TOOLS = contract_tools()
ELEVATOR_TOOLS = json.loads(Path(__file__).with_name("elevator_tools.json").read_text())
CLIENT_TOOLS = TOOLS + ELEVATOR_TOOLS
CAMERAS = ("base", "left_arm", "right_arm")
BY_NAME = {tool["name"]: tool for tool in CLIENT_TOOLS}
MOTION = frozenset(
    "evo_" + name
    for name in (
        "move_joints",
        "move_eef",
        "gripper",
        "move_carriage",
        "move_neck",
        "drive",
        "move_body",
        "follow_path",
        "move_pair",
        "set_grip",
        "normal_slide",
    )
)
DEFAULTS = {
    "control_socket": str(Path.home() / ".local/evo/agent/agent.sock"),
    "socket_timeout_s": 5.0,
    "inline_image_max_dim": 768,
    "wrist_captures": None,
    "fixed_sim_joints": None,
    "joint_bounds": None,
}
MAX_RESPONSE = 40 * 1024 * 1024


def _compact_preview(plan):
    """Keep sample endpoints and counts. Preserve independent safety and timing data."""
    compact = plan.copy()
    for key, count in (("points", "point_count"), ("samples", "sample_count"), ("trajectory", "trajectory_count")):
        samples = plan.get(key)
        if isinstance(samples, list) and len(samples) > 2:
            compact[key] = [samples[0], samples[-1]]
            compact.setdefault(count, len(samples))
    for key in ("plan", "trajectory"):
        if isinstance(plan.get(key), dict):
            compact[key] = _compact_preview(plan[key])
    if isinstance(plan.get("segments"), list):
        compact["segments"] = [_compact_preview(item) if isinstance(item, dict) else item for item in plan["segments"]]
    return compact


def validate_value(value, schema):
    """Validate the restricted, checked-in tool schema without a runtime dependency."""
    if "oneOf" in schema:
        matches = 0
        for choice in schema["oneOf"]:
            try:
                validate_value(value, choice)
                matches += 1
            except ValueError:
                pass
        if matches != 1:
            raise ValueError("arguments must match exactly one action schema")
        return
    if "const" in schema and value != schema["const"]:
        raise ValueError("invalid action kind")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("value is not an allowed choice")
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        properties = schema.get("properties", {})
        if set(schema.get("required", ())) - value.keys():
            raise ValueError("missing required arguments")
        extra = schema.get("additionalProperties", True)
        if extra is False and value.keys() - properties.keys():
            raise ValueError("unknown arguments")
        if (
            not schema.get("minProperties", 0)
            <= len(value)
            <= schema.get("maxProperties", 128)
        ):
            raise ValueError("invalid object size")
        for key, item in value.items():
            if not isinstance(key, str) or len(key) > 128:
                raise ValueError("invalid field name")
            validate_value(
                item, properties.get(key, extra if isinstance(extra, dict) else {})
            )
    elif kind == "array":
        if not isinstance(value, (list, tuple)) or not schema.get("minItems", 0) <= len(
            value
        ) <= schema.get("maxItems", 128):
            raise ValueError("invalid array size")
        for item in value:
            validate_value(item, schema["items"])
    elif kind in ("number", "integer"):
        if kind == "integer" and (
            not isinstance(value, int) or isinstance(value, bool)
        ):
            raise ValueError("expected an integer")
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("expected a finite number")
        if "minimum" in schema and value < schema["minimum"]:
            raise ValueError("number is below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValueError("number exceeds maximum")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise ValueError("number is below minimum")
    elif kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError("expected a boolean")
    elif kind == "string":
        if not isinstance(value, str) or not schema.get("minLength", 1) <= len(
            value
        ) <= schema.get("maxLength", 1024):
            raise ValueError("expected a nonempty bounded string")


class EvoRefused(ValueError):
    """A validated server response confirms that the request was refused."""


class EvoReader:
    """Operator read-only queries. No session directory, lease or heartbeat is needed."""
    def __init__(self, options):
        unknown = set(options) - DEFAULTS.keys()
        if unknown:
            raise ValueError(f"unknown Evo options: {sorted(unknown)}")
        self.options = {**DEFAULTS, **options}
        max_dim = self.options["inline_image_max_dim"]
        if max_dim is not None and (type(max_dim) is not int or max_dim < 0):
            raise ValueError("inline_image_max_dim must be a nonnegative integer or null")
        path = self.options["control_socket"]
        timeout = self.options["socket_timeout_s"]
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError("control_socket must be an absolute operator path")
        if (
            type(timeout) not in (int, float)
            or not math.isfinite(timeout)
            or not 0 < timeout <= 30
        ):
            raise ValueError("invalid socket_timeout_s")
        wrist_cfg = self.options.get("wrist_captures")
        if wrist_cfg is not None:
            from .wrist_captures import validate_wrist_captures
            self._wrist_captures = validate_wrist_captures(wrist_cfg)
        else:
            self._wrist_captures = None
        fixed_sim = self.options.get("fixed_sim_joints")
        if fixed_sim is not None:
            if (
                not isinstance(fixed_sim, (list, tuple))
                or not all(isinstance(j, str) and j.strip() for j in fixed_sim)
            ):
                raise ValueError("fixed_sim_joints must be a list of nonempty joint names")
            self._fixed_sim_joints = frozenset(fixed_sim)
        else:
            self._fixed_sim_joints = frozenset()
        joint_bounds = self.options.get("joint_bounds")
        if joint_bounds is not None:
            if not isinstance(joint_bounds, dict):
                raise ValueError("joint_bounds must be an object mapping joint names to [lower, upper]")
            parsed_bounds = {}
            for joint, limits in joint_bounds.items():
                if (
                    not isinstance(joint, str)
                    or not joint.strip()
                    or not isinstance(limits, (list, tuple))
                    or len(limits) != 2
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in limits)
                    or not float(limits[0]) < float(limits[1])
                ):
                    raise ValueError(f"joint_bounds[{joint!r}] must be [lower, upper] with finite lower < upper")
                parsed_bounds[joint] = (float(limits[0]), float(limits[1]))
            self._joint_bounds = parsed_bounds
        else:
            self._joint_bounds = {}
        self.session_id = None
        self._stop_owner = None

    def read(self, method, **params):
        if (method not in ('status', 'capabilities', 'observe', 'pixel_to_position', 'camera_ray', 'dynamics')
                or 'evo_' + method not in BY_NAME):
            raise ValueError('Unsupported read-only operation')
        if "include_images" in params:
            raise ValueError("include_images applies only to MCP observations")
        validate_value(params, BY_NAME['evo_' + method]['inputSchema'])
        return self._rpc(method, params)

    def _rpc(self, method, params, *, timeout=None, request_id=None):
        request_id = request_id or uuid.uuid4().hex
        owner = self.session_id
        if owner is None and method in ("hold", "cancel", "close_session"):
            owner = self._stop_owner
        request = {
            "version": 1,
            "id": request_id,
            "session_id": owner,
            "method": method,
            "params": params,
        }
        encoded = (json.dumps(request, allow_nan=False) + "\n").encode()
        if len(encoded) > 64 * 1024:
            raise ValueError("Evo request too large")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(timeout or self.options["socket_timeout_s"])
            connection.connect(self.options["control_socket"])
            connection.sendall(encoded)
            with connection.makefile("rb") as reader:
                line = reader.readline(MAX_RESPONSE + 1)
        if len(line) > MAX_RESPONSE or not line.endswith(b"\n"):
            raise ConnectionError("Evo response is incomplete or too large")
        value = json.loads(
            line,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ValueError("nonfinite response")
            ),
        )
        if (
            not isinstance(value, dict)
            or value.get("version") != 1
            or not isinstance(value.get("version"), int)
            or isinstance(value.get("version"), bool)
            or value.get("id") != request_id
            or not isinstance(value.get("ok"), bool)
        ):
            raise ValueError("invalid Evo response identity or version")
        expected = {"version", "id", "ok", "result" if value["ok"] else "error"}
        if set(value) != expected:
            raise ValueError("invalid Evo response fields")
        if not value["ok"]:
            error = value.get("error")
            if (
                not isinstance(error, dict)
                or not isinstance(error.get("code"), str)
                or not isinstance(error.get("message"), str)
                or "result" in value
            ):
                raise ValueError("invalid Evo error response")
            raise EvoRefused("Evo refused operation: " + json.dumps(value.get("error")))
        if not isinstance(value.get("result"), dict):
            raise ValueError("invalid Evo result")
        return value["result"]


class EvoV3Backend(EvoReader):
    stop_tools = frozenset({"evo_cancel", "evo_hold"})
    cancel_tools = frozenset({"evo_sam_cancel"})
    mutating = MOTION | {"rax_move_base", "evo_set_impedance"}
    priority_tools = frozenset(
        {"evo_cancel", "evo_hold", "evo_action_status", "evo_status", "evo_sam_cancel"}
    )

    def __init__(self, config):
        super().__init__(config.backend_options)
        self._schemas = dict(BY_NAME)
        self.config = config
        self.closed = False
        self._session_lock = threading.Lock()
        self._stop = threading.Event()
        self._heartbeat_thread = None
        self._failure = None
        self._lease_lost = None
        self._lost_session_id = None
        self._motion_run = None
        self._last_action_id = None
        from .elevator import ElevatorRuntime
        self.elevator = ElevatorRuntime(self)

    def tools(self):
        return copy.deepcopy(list(self._schemas.values()))

    def validate(self, name, arguments):
        if name not in self._schemas or not isinstance(arguments, dict):
            raise ValueError("unknown Evo tool or arguments")
        validate_value(arguments, self._schemas[name]["inputSchema"])
        if self.closed:
            raise RuntimeError("Evo adapter closed")

    @staticmethod
    def _session_action_sequence(action_id, session_id):
        if not isinstance(action_id, str) or not isinstance(session_id, str) or not session_id:
            return None
        prefix = session_id + "-"
        if not action_id.startswith(prefix):
            return None
        suffix = action_id[len(prefix):]
        if not suffix.isascii() or not suffix.isdigit():
            return None
        return int(suffix)

    def _is_own_lease_expiry_stop(self, last):
        """Accept Evo's verified synthetic stop action created when a retained-grip lease expires."""
        owner = self._lost_session_id or self._stop_owner
        if not isinstance(last, dict) or not owner:
            return False
        if last.get("state") != "failed" or last.get("reason") != "client lease expired":
            return False
        if last.get("physical_stop_verified") is not True:
            return False
        last_seq = self._session_action_sequence(last.get("action_id"), owner)
        if last_seq is None:
            return False
        prev_seq = self._session_action_sequence(self._last_action_id, owner)
        if prev_seq is not None and last_seq <= prev_seq:
            return False
        return True

    def _probe_reopen_after_lease_loss(self):
        """Confirm Evo is idle, armed, healthy, and unowned before re-opening a lost lease."""
        try:
            status = self._rpc("status", {}, timeout=1.0)
        except Exception as error:
            return False, f"status probe failed: {error}", None
        if not self._motion_run or status.get("motion_run") != self._motion_run:
            return False, "cannot verify the original Evo motion run", None
        if "active_action" not in status or status["active_action"] is not None:
            return False, "active action still running", None
        if "owner" not in status or status["owner"] is not None:
            return False, f"session owned by {status.get('owner')}", None
        if status.get("armed") is not True:
            return False, "robot is not armed", None
        if status.get("feedback_fresh") is not True:
            return False, "robot feedback is not fresh", None
        if status.get("motion_blocked") is not False:
            return False, "motion is blocked", None
        state = status.get("state")
        if not isinstance(state, dict) or "fault" not in state or state["fault"] is not None:
            return False, "cannot verify fault-free feedback", None
        last = status.get("last_action")
        if "last_action" not in status or (last is not None and not isinstance(last, dict)):
            return False, "missing action history", None
        if self._last_action_id and (
            last is None
            or (
                last.get("action_id") != self._last_action_id
                and not self._is_own_lease_expiry_stop(last)
            )
        ):
            return False, "missing stop evidence for the last accepted action", None
        if last is not None and last.get("physical_stop_verified") is not True:
            return False, "last action physical stop is not verified", None
        verified_id = last.get("action_id") if isinstance(last, dict) else None
        return True, "", verified_id

    def _can_reopen_after_lease_loss(self):
        """Confirm Evo is idle, armed, healthy, and unowned before re-opening a lost lease."""
        ok, detail, _ = self._probe_reopen_after_lease_loss()
        return ok, detail

    def _ensure_session(self):
        with self._session_lock:
            if self._failure:
                raise ConnectionError(
                    f"Evo session lost; start a new session: {self._failure}"
                )
            verified_last_id = None
            if self._lease_lost:
                thread = self._heartbeat_thread
                if thread is not None and thread is not threading.current_thread():
                    thread.join(timeout=0.5)
                    if thread.is_alive():
                        raise ConnectionError("previous heartbeat has not exited")
                ok, detail, verified_last_id = self._probe_reopen_after_lease_loss()
                if not ok:
                    raise ConnectionError(
                        f"Evo session lost ({self._lease_lost}); cannot reconnect yet: {detail}"
                    )
            elif self.session_id:
                return
            operator = self.config.root / "operator"
            operator.mkdir(mode=0o700, exist_ok=True)
            ident = uuid.uuid4().hex
            value = self._rpc(
                "open_session",
                {"session_id": ident, "directory": str(self.config.root.resolve()), "motion_scope": "evo_run"},
            )
            if value.get("session_id") != ident or value.get("lease_s") != 0.5:
                raise ValueError("unexpected Evo session contract")
            if self._lease_lost and value.get("motion_run") != self._motion_run:
                raise ConnectionError("Evo motion run changed during lease recovery")
            from rax.service.arming import bind_evo_run
            bind_evo_run(self.config.root, self.options["control_socket"], value.get("motion_run"))
            if self._failure or self.closed:
                raise ConnectionError("Evo adapter stopped during session open")
            self._motion_run = value["motion_run"]
            self.session_id = ident
            if self._lease_lost and isinstance(verified_last_id, str):
                self._last_action_id = verified_last_id
            self._stop_owner = None
            self._lost_session_id = None
            self._lease_lost = None
            self._stop.clear()
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat, name="evo-session-lease", daemon=True
            )
            self._heartbeat_thread.start()

    def _heartbeat_lost(self, error):
        if not self._stop.is_set():
            # A lost reply does not prove Evo released the owner. Keep its ID
            # exclusively for priority stops while the watchdog expires.
            self._stop_owner = self.session_id
            self._lost_session_id = self.session_id
            self._lease_lost = str(error) or type(error).__name__
            self.session_id = None
            self._stop.set()

    def _heartbeat(self):
        sequence = 0
        while not self._stop.is_set():
            sequence += 1
            sent = time.monotonic()
            try:
                # Schedule from transmission. Leave time for Evo to receive the
                # next heartbeat inside its 500 ms lease after a delayed reply.
                self._rpc("heartbeat", {"sequence": sequence}, timeout=0.48)
            except TimeoutError:
                if self._stop.is_set():
                    return
                # Confirm directly with Evo whether the lease survived a transient socket stall.
                sequence += 1
                try:
                    self._rpc("heartbeat", {"sequence": sequence}, timeout=0.48)
                except Exception as retry_error:
                    self._heartbeat_lost(retry_error)
                    return  # Evo's own lease watchdog withdraws motion.
            except Exception as error:
                self._heartbeat_lost(error)
                return  # Evo's own lease watchdog withdraws motion.
            self._stop.wait(max(0.0, 0.1 - (time.monotonic() - sent)))

    def status(self):
        return self._rpc("status", {})

    def _resolve_wrist_camera_to_base(self, observation, devices, wrists):
        """Use measured feedback within Evo's 20 ms capture-state matching window."""
        from .wrist_captures import apply_fk_joint_map, compose_pose

        def match(state, stamp, side):
            if not isinstance(state, dict) or type(state.get("source_us")) is not int:
                return False
            positions = state.get("positions")
            # Evo FK fills omitted joints from its live state. Require the entire
            # palm chain before calling it with a historical configuration.
            chain = {"carriage_joint", *(f"{side}_joint{i}" for i in range(1, 8))}
            return (abs(state["source_us"] - stamp) <= 20_000 and isinstance(positions, dict)
                    and all(type(positions.get(j)) in (float, int) and math.isfinite(positions[j])
                            for j in chain | set(devices[side].get("fk_joint_map", {}))))

        base = observation["cameras"]["base"].get("capture_time_state")
        history = None
        groups = {}
        for side, dev in devices.items():
            name = f"{side}_arm"
            if "camera_in_palm" not in dev or not dev["geometry_validated"] or name not in wrists:
                continue
            stamp = wrists[name][1]
            state = base
            if not match(state, stamp, side):
                if history is None:
                    try:
                        history = self._rpc("history", {}, timeout=1.0).get("states")
                    except (OSError, ValueError):
                        history = None
                    if not isinstance(history, list):
                        history = []
                state = min((s for s in history if match(s, stamp, side)),
                            key=lambda s: abs(s["source_us"] - stamp), default=None)
                if state is None:
                    continue
            link = dev["palm_link"]
            rules = dev.get("fk_joint_map", {})
            # Batch only the same measured state and disjoint arm corrections.
            local = link == f"{side}_palm" and all(j.startswith(f"{side}_joint") for j in rules)
            group = groups.setdefault((id(state), None if local else side),
                                      (state["positions"], {}, {}))
            group[1].update(rules)
            group[2][name] = (link, dev["camera_in_palm"])

        result = {}
        for positions, rules, mounted in groups.values():
            links = sorted({link for link, _ in mounted.values()})
            try:
                fk = self._rpc("fk", {"joints": apply_fk_joint_map(positions, rules), "links": links},
                               timeout=1.0)
            except (OSError, ValueError):
                continue
            for name, (link, mount) in mounted.items():
                try:
                    result[name] = compose_pose(fk["poses"][link], mount)
                except (KeyError, TypeError, ValueError):
                    continue
        return result

    def _save_observation(self, value, *, attach_live_wrists=False, include_images=True, inline_image_max_dim=None):
        value = copy.deepcopy(value)
        workspace = self.config.root / "agent-workspace"
        root = workspace / "runtime" / "frames" / uuid.uuid4().hex
        root.mkdir(parents=True, exist_ok=False)
        images = []
        try:
            for camera, metadata in value.get("cameras", {}).items():
                if camera not in CAMERAS or not isinstance(metadata, dict):
                    raise ValueError("invalid camera identity")
                encoded = metadata.pop("jpeg")
                jpeg = base64.b64decode(encoded, validate=True)
                with decode_camera_jpeg(jpeg) as pixels:
                    if include_images:
                        images.append(inline_jpeg(jpeg, pixels, inline_image_max_dim))
                target = root / (camera + ".jpg")
                temporary = target.with_suffix(".tmp")
                temporary.write_bytes(jpeg)
                os.replace(temporary, target)
                metadata["path"] = str(
                    target.relative_to(self.config.root / "agent-workspace")
                )
                metadata["rgb_sha256"] = hashlib.sha256(jpeg).hexdigest()
                metadata["rgb_bytes"] = len(jpeg)
                if "depth_png" in metadata:
                    encoded_depth = metadata.pop("depth_png")
                    if encoded_depth is not None:
                        if not isinstance(encoded_depth, str):
                            raise ValueError("invalid camera depth PNG")
                        depth_png = base64.b64decode(encoded_depth, validate=True)
                        if (
                            not 33 <= len(depth_png) <= 8 * 1024 * 1024
                            or not depth_png.startswith(b"\x89PNG\r\n\x1a\n")
                            or depth_png[12:16] != b"IHDR"
                        ):
                            raise ValueError("invalid camera depth PNG")
                        width = int.from_bytes(depth_png[16:20], "big")
                        height = int.from_bytes(depth_png[20:24], "big")
                        if (
                            (width, height) != (metadata.get("width"), metadata.get("height"))
                            or depth_png[24] != 16
                            or depth_png[25] != 0
                        ):
                            raise ValueError("camera depth PNG format or dimensions mismatch")
                        depth_target = root / (camera + "_depth.png")
                        depth_tmp = depth_target.with_suffix(".tmp")
                        depth_tmp.write_bytes(depth_png)
                        os.replace(depth_tmp, depth_target)
                        metadata["depth_path"] = str(
                            depth_target.relative_to(self.config.root / "agent-workspace")
                        )
            value["frame_id"] = root.name
            if attach_live_wrists and self._wrist_captures and "base" in value.get("cameras", {}):
                missing = {
                    side: dev
                    for side, dev in self._wrist_captures["devices"].items()
                    if f"{side}_arm" not in value["cameras"]
                }
                if missing:
                    from .wrist_captures import attach_wrist_frames, read_paired_wrists
                    try:
                        wrists = read_paired_wrists(
                            missing,
                            value["cameras"]["base"]["capture_us"],
                            max_age_ms=self._wrist_captures["max_age_ms"],
                            max_skew_ms=self._wrist_captures["max_skew_ms"],
                            timeout_s=self._wrist_captures["timeout_s"],
                        )
                        camera_to_base_by_name = self._resolve_wrist_camera_to_base(value, missing, wrists)
                        attach_wrist_frames(
                            workspace,
                            root,
                            value,
                            images if include_images else None,
                            wrists,
                            inline_image_max_dim=inline_image_max_dim,
                            include_depth_png=self._wrist_captures["include_depth_png"],
                            include_evr_snapshot=self._wrist_captures["include_evr_snapshot"],
                            write_meta=False,
                            devices=missing,
                            camera_to_base_by_name=camera_to_base_by_name,
                        )
                    except (OSError, ValueError) as exc:
                        if self._wrist_captures["required"]:
                            raise
                        value.setdefault("errors", {})["wrist_captures"] = str(exc)
            temporary = root / "meta.tmp"
            temporary.write_text(json.dumps(value, allow_nan=False, indent=2))
            os.replace(temporary, root / "meta.json")
            return value, images
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise

    def _save_sam(self, value):
        """Persist bounded PNG data. Never use server-provided file names."""
        value = copy.deepcopy(value)
        frame = value.get("frame")
        if frame is None:
            return value, []
        if value.get("state") != "succeeded" or not isinstance(frame, dict):
            raise ValueError("invalid SAM result frame")
        root = (
            self.config.root / "agent-workspace" / "runtime" / "sam" / uuid.uuid4().hex
        )
        root.mkdir(parents=True, exist_ok=False)
        try:
            images = []
            objects = frame.get("objects")
            if not isinstance(objects, list) or len(objects) > 16:
                raise ValueError("invalid SAM object count")
            artifacts = [(f"mask-{i}", obj["mask"]) for i, obj in enumerate(objects)]
            artifacts.append(("overlay", frame["overlay"]))
            for name, artifact in artifacts:
                data = base64.b64decode(artifact.pop("data"), validate=True)
                if (
                    artifact.get("mime_type") != "image/png"
                    or not 24 <= len(data) <= 8 * 1024 * 1024
                    or not data.startswith(b"\x89PNG\r\n\x1a\n")
                    or hashlib.sha256(data).hexdigest() != artifact.get("sha256")
                ):
                    raise ValueError("invalid SAM PNG or digest")
                width, height = (
                    int.from_bytes(data[16:20], "big"),
                    int.from_bytes(data[20:24], "big"),
                )
                transform = frame["transform"]
                if (width, height) != (transform["width"], transform["height"]) or not (
                    16 <= width <= 4096 and 16 <= height <= 4096
                ):
                    raise ValueError(
                        "SAM artifact dimensions differ from pixel mapping"
                    )
                target = root / (name + ".png")
                target.write_bytes(data)
                artifact["path"] = str(
                    target.relative_to(self.config.root / "agent-workspace")
                )
                if name == "overlay":
                    images.append(
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(data).decode(),
                        }
                    )
            (root / "meta.json").write_text(
                json.dumps(value, allow_nan=False, indent=2)
            )
            return value, images
        except BaseException:
            shutil.rmtree(root)
            raise

    def _idle_after_timeout(self, request_id, last_id, before_us):
        try:
            status = self._rpc("status", {"discard_preparation": request_id}, timeout=1.0)
            last = status["last_action"]
            if (status["active_action"] is not None or status["motion_blocked"] is not False
                    or status["feedback_fresh"] is not True or status["state"].get("fault") is not None):
                return False
            if last is None:
                return True
            if last.get("physical_stop_verified") is False:
                return False
            if last_id is not None:
                return last["action_id"] == last_id
            return 0 < last["start_source_us"] < before_us - 500_000
        except Exception:
            # Missing evidence or an accepted request leaves the outcome unknown.
            return False

    def _check_fixed_sim_joints(self, name, arguments):
        if not self._fixed_sim_joints:
            return
        if name == "evo_preview":
            action = arguments.get("action")
            if isinstance(action, dict) and isinstance(action.get("kind"), str):
                self._check_fixed_sim_joints("evo_" + action["kind"], action)
            return
        blocked = set()
        if name == "evo_move_carriage" and "carriage_joint" in self._fixed_sim_joints:
            blocked.add("carriage_joint")
        elif name == "evo_move_neck":
            blocked |= {"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints
        elif name in ("evo_drive", "rax_move_base"):
            blocked |= {"drivetrain", "base"} & self._fixed_sim_joints
        elif name in ("evo_move_body", "evo_move_joints"):
            targets = arguments.get("targets")
            if isinstance(targets, dict):
                blocked |= set(targets) & self._fixed_sim_joints
        elif name in ("evo_follow_path", "evo_move_pair"):
            for wp in arguments.get("waypoints") or ():
                if not isinstance(wp, dict):
                    continue
                if "carriage_position_m" in wp and "carriage_joint" in self._fixed_sim_joints:
                    blocked.add("carriage_joint")
                if "neck_yaw_pitch_rad" in wp and ({"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints):
                    blocked |= {"neck_yaw_joint", "neck_pitch_joint"} & self._fixed_sim_joints
        if blocked:
            names = ", ".join(sorted(blocked))
            raise EvoRefused(
                f"{names} configured as fixed/simulated on this station "
                "(backend_options.fixed_sim_joints); do not command simulated joints"
            )

    def _check_joint_bounds(self, name, arguments):
        if not self._joint_bounds:
            return
        if name == "evo_preview":
            action = arguments.get("action")
            if isinstance(action, dict) and isinstance(action.get("kind"), str):
                self._check_joint_bounds("evo_" + action["kind"], action)
            return
        commanded = {}
        if name in ("evo_move_body", "evo_move_joints"):
            targets = arguments.get("targets")
            if isinstance(targets, dict):
                commanded.update(targets)
        elif name == "evo_move_carriage" and "position_m" in arguments:
            commanded["carriage_joint"] = arguments["position_m"]
        elif name == "evo_move_neck":
            if "yaw_rad" in arguments:
                commanded["neck_yaw_joint"] = arguments["yaw_rad"]
            if "pitch_rad" in arguments:
                commanded["neck_pitch_joint"] = arguments["pitch_rad"]
        elif name in ("evo_gripper", "evo_set_grip") and arguments.get("side") in ("left", "right"):
            commanded[f"{arguments['side']}_finger_joint1"] = arguments["position_rad"]
        elif name in ("evo_follow_path", "evo_move_pair"):
            for wp in arguments.get("waypoints") or ():
                if not isinstance(wp, dict):
                    continue
                if "carriage_position_m" in wp:
                    commanded["carriage_joint"] = wp["carriage_position_m"]
                if "neck_yaw_pitch_rad" in wp and len(wp["neck_yaw_pitch_rad"]) == 2:
                    commanded["neck_yaw_joint"] = wp["neck_yaw_pitch_rad"][0]
                    commanded["neck_pitch_joint"] = wp["neck_yaw_pitch_rad"][1]
                for joint, val in list(commanded.items()):
                    if joint in self._joint_bounds:
                        lo, hi = self._joint_bounds[joint]
                        if not lo <= float(val) <= hi:
                            raise EvoRefused(
                                f"{joint}={float(val):+.4f} exceeds configured backend_options.joint_bounds [{lo:+.4f}, {hi:+.4f}]"
                            )
                commanded.clear()
            return
        violations = []
        for joint, val in sorted(commanded.items()):
            if joint in self._joint_bounds:
                lo, hi = self._joint_bounds[joint]
                if not lo <= float(val) <= hi:
                    violations.append(f"{joint}={float(val):+.4f} outside [{lo:+.4f}, {hi:+.4f}]")
        if violations:
            raise EvoRefused(
                "target exceeds configured backend_options.joint_bounds: " + "; ".join(violations)
            )

    def call(self, name, arguments):
        self.validate(name, arguments)
        self._check_fixed_sim_joints(name, arguments)
        self._check_joint_bounds(name, arguments)
        if name.startswith("rax_"):
            if self.elevator is None:
                raise EvoRefused("elevator adapter is unavailable")
            if name == "rax_move_base":
                self._ensure_session()
                return self.elevator.start(arguments), []
            method = {"rax_scene":"scene", "rax_base_preview":"preview",
                      "rax_detect_buttons":"detect", "rax_camera_ray":"ray"}[name]
            value = self.elevator.rpc(method, arguments, timeout=5 if method == "detect" else 0.5)
            return self._save_observation(value) if method == "detect" else (value, [])
        local_id = arguments.get("action_id", "").startswith("rax-base-")
        if local_id and name in {"evo_action_status", "evo_cancel"}:
            if self.elevator is None:
                raise EvoRefused("unknown RAX base action")
            if name == "evo_action_status":
                return self.elevator.result(arguments["action_id"]), []
            try:
                return self.elevator.cancel(arguments["action_id"]), []
            except Exception as error:
                self._failure = str(error)
                self._stop.set()
                raise
        if self.elevator is not None and self.elevator.active:
            if name in self.mutating:
                raise EvoRefused("RAX base goal is active; cancel and verify stop first")
            if name == "evo_hold":
                try:
                    return self.elevator.cancel(), []
                except Exception as error:
                    self._failure = str(error)
                    self._stop.set()
                    raise
        if name in self.mutating or name in ("evo_action_status", "evo_cancel", "evo_hold"):
            if not (name in self.stop_tools and (self.session_id or self._stop_owner)):
                self._ensure_session()
        rpc_options = {}
        if name in MOTION:
            motion_id = uuid.uuid4().hex
            rpc_options["request_id"] = motion_id
            last_id = self._last_action_id
            before_us = time.time_ns() // 1000
        try:
            if name in self.stop_tools:
                rpc_options["timeout"] = 0.2
            elif name == "evo_preview" or name in MOTION:
                rpc_options["timeout"] = 20.0
            params = arguments
            if name == "evo_observe":
                params = {k: v for k, v in arguments.items() if k != "include_images"}
            elif name == "evo_preview":
                params = {k: v for k, v in arguments.items() if k != "include_trajectory"}
            value = self._rpc(name.removeprefix("evo_"), params, **rpc_options)
            if name in MOTION and (
                value.get("state") != "accepted"
                or not isinstance(value.get("action_id"), str)
                or not value["action_id"]
            ):
                raise ValueError("invalid Evo action acceptance")
            if name in MOTION or (name in self.stop_tools and isinstance(value.get("action_id"), str)):
                self._last_action_id = value["action_id"]
        except EvoRefused as error:
            if name in self.stop_tools:
                self._failure = str(error)
                self._stop.set()
            elif self.session_id and (
                "no active session" in str(error).lower()
                or "lease expired" in str(error).lower()
            ):
                with self._session_lock:
                    if self.session_id:
                        self._lost_session_id = self.session_id
                        self._lease_lost = str(error)
                        self.session_id = None
                        self._stop.set()
            raise
        except Exception as error:
            if (isinstance(error, TimeoutError) and name in MOTION
                    and self._idle_after_timeout(motion_id, last_id, before_us) and not self._stop.is_set()):
                raise EvoRefused(f"{name} timed out before starting motion; robot verified idle") from error
            if name in self.mutating or name in self.stop_tools:
                self._failure = str(error) or type(error).__name__
                self._stop.set()  # No retry of an action with an unknown result.
            raise
        if name == "evo_status" and value.get("motion_run"):
            from rax.service.arming import arm_file, bind_evo_run

            binding = self.config.root / "operator/evo-run.json"
            needs_binding = not binding.exists()
            if not needs_binding:
                try:
                    arm_file(self.config.root)
                except FileNotFoundError:
                    needs_binding = True
            if needs_binding:
                bind_evo_run(self.config.root, self.options["control_socket"], value["motion_run"])
        if name == "evo_capabilities":
            # Evo publishes contract/tools.json on discovery. Accept only the two
            # known extensions and continue to validate against their input schemas.
            self._schemas = {n: t for n, t in BY_NAME.items() if n not in OPTIONAL_DYNAMICS}
            for tool in value.get("tools", ()):
                if isinstance(tool, str):
                    tool = BY_NAME.get(tool, {})
                if (tool.get("name") in OPTIONAL_DYNAMICS and
                        tool.get("inputSchema", {}).get("type") == "object"):
                    self._schemas[tool["name"]] = copy.deepcopy(tool)
            value["tools"] = self.tools()
            if self._fixed_sim_joints:
                value["fixed_sim_joints"] = sorted(self._fixed_sim_joints)
            if self._joint_bounds:
                value["joint_bounds"] = {k: [lo, hi] for k, (lo, hi) in sorted(self._joint_bounds.items())}
        if name == "evo_sam_result":
            if value.get("job_id") != arguments["job_id"]:
                raise ValueError("SAM job identity mismatch")
            return self._save_sam(value)
        if name == "evo_observe":
            return self._save_observation(value, attach_live_wrists=True,
                                          include_images=arguments.get("include_images", True),
                                          inline_image_max_dim=self.options["inline_image_max_dim"])
        if name == "evo_history" and "observation_id" in arguments:
            return self._save_observation(value)
        if name == "evo_preview" and not arguments.get("include_trajectory", False):
            return _compact_preview(value), []
        return value, []

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.elevator is not None:
            self.elevator.close()
        try:
            if self.session_id or self._stop_owner:
                self._rpc("close_session", {}, timeout=0.2)
        except Exception as error:
            self._failure = self._failure or str(error)
        finally:
            self._stop.set()
            if self._heartbeat_thread:
                self._heartbeat_thread.join(timeout=0.5)
