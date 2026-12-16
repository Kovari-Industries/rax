"""Thin RAX client for Evo's exclusive agent backend.

Evo owns arming checks, motion preparation, limits, execution, and measured stops.
Evo also owns optional local elevator perception. RAX supplies Python wrappers.
"""
import time
import uuid

from .artifacts import ObservationStore
from .client import EvoRefused, read_query
from .contract import CORE_TOOL_NAMES, MOTION, validate_value
from .elevator import ElevatorRuntime
from .lease import EvoLease
from .options import EvoOptions
from .run_binding import ensure_run_binding
from .station import StationProfile


def _compact_preview(plan):
    """Keep trajectory endpoints and counts. Preserve safety and timing data."""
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


class EvoV3Backend:
    core_tools = CORE_TOOL_NAMES
    stop_tools = frozenset({"evo_cancel", "evo_hold"})
    cancel_tools = frozenset({"evo_sam_cancel"})
    mutating = MOTION | {"rax_move_base", "evo_set_impedance"}
    priority_tools = frozenset(
        {"evo_cancel", "evo_hold", "evo_action_status", "evo_status", "evo_sam_cancel"}
    )

    def __init__(self, config):
        self.config = config
        options = EvoOptions(config.backend_options)
        self.options = options.values
        self.station = StationProfile(options)
        devices = (options.wrist_captures or {}).get("devices", {})
        self._wrist_maps = [dev["fk_joint_map"] for dev in devices.values() if dev.get("fk_joint_map")]
        self._model_seen = False
        self.lease = EvoLease(config.root, self.options)
        workspace = config.root / "agent-workspace"
        self.artifacts = ObservationStore(workspace, options.wrist_captures, self.lease)
        self.elevator = ElevatorRuntime(self.lease)

    def tools(self):
        return self.station.tools()

    def full_tools(self):
        return self.station.full_tools()

    def _apply_capabilities(self, value):
        self.station.apply_capabilities(value)
        self._model_seen = True
        self.artifacts.arm_joint_calibration = (value.get("model") or {}).get("arm_joint_calibration") or {}

    def probe_capabilities(self, *, timeout=1.0):
        """Best-effort read-only capabilities probe before advertising tools/list."""
        try:
            value = self.lease.rpc("capabilities", {}, timeout=timeout)
        except Exception:
            return False
        if isinstance(value, dict):
            self._apply_capabilities(value)
            return True
        return False

    def read(self, method, **params):
        return read_query(self.lease.rpc, method, params)

    def validate(self, name, arguments):
        if name not in self.station.schemas or not isinstance(arguments, dict):
            raise ValueError("unknown Evo tool or arguments")
        validate_value(arguments, self.station.schemas[name]["inputSchema"])
        if self.lease.closed:
            raise RuntimeError("Evo adapter closed")

    def status(self):
        return self.lease.rpc("status", {})

    def call(self, name, arguments):
        self.validate(name, arguments)
        arm_motion = name in {"evo_move_joints", "evo_move_body", "evo_move_eef",
                              "evo_follow_path", "evo_move_pair", "evo_normal_slide"}
        if self._wrist_maps and (name == "evo_observe" or arm_motion):
            if not self._model_seen and not self.probe_capabilities():
                raise EvoRefused("Cannot verify wrist calibration without Evo capabilities")
            if arm_motion and any(
                self.artifacts.arm_joint_calibration.get(joint) != rule
                for mapping in self._wrist_maps for joint, rule in mapping.items()
            ):
                raise EvoRefused("Wrist calibration does not match the active Evo arm model")
        self.station.check(name, arguments)
        if name.startswith("rax_"):
            return self._call_extension(name, arguments)
        action_id = arguments.get("action_id", "")
        if action_id.startswith("rax-base-") and name in {"evo_action_status", "evo_cancel"}:
            if self.elevator is None:
                raise EvoRefused("unknown RAX base action")
            if name == "evo_action_status":
                return self.elevator.result(action_id), []
            return self._cancel_local(self.elevator, action_id)
        if self.elevator is not None and self.elevator.active:
            if name in self.mutating:
                raise EvoRefused("RAX base goal is active; cancel and verify stop first")
            if name == "evo_hold":
                return self._cancel_local(self.elevator)

        value = self._native_call(name, arguments)
        return self._result(name, arguments, value)

    def _cancel_local(self, runtime, action_id=None):
        try:
            return runtime.cancel(action_id), []
        except Exception as error:
            self.lease.withdraw(str(error) or type(error).__name__)
            raise

    def _call_extension(self, name, arguments):
        if self.elevator is None:
            raise EvoRefused("elevator adapter is unavailable")
        if name == "rax_move_base":
            self.lease.ensure()
            return self.elevator.start(arguments), []
        method = {"rax_scene":"scene", "rax_base_preview":"preview",
                  "rax_detect_buttons":"detect", "rax_camera_ray":"ray"}[name]
        value = self.elevator.rpc(method, arguments, timeout=5 if method == "detect" else 0.5)
        return self.artifacts.save_observation(value) if method == "detect" else (value, [])

    def _native_call(self, name, arguments):
        if name in self.mutating or name in ("evo_action_status", "evo_cancel", "evo_hold"):
            if not (name in self.stop_tools and self.lease.has_stop_owner):
                self.lease.ensure()
        rpc_options = {}
        if name in MOTION:
            motion_id = uuid.uuid4().hex
            rpc_options["request_id"] = motion_id
            last_id = self.lease.last_action_id
            before_us = time.time_ns() // 1000
        try:
            if name in self.stop_tools:
                rpc_options["timeout"] = 0.2
            elif name == "evo_preview" and len(arguments["action"].get("waypoints", ())) > 1:
                # A full path solves IK at each interpolation tick. Allow
                # more time only for this read-only, pre-dispatch operation.
                rpc_options["timeout"] = 60.0
            elif name in ("evo_preview", "evo_ik", "evo_fk") or name in MOTION:
                rpc_options["timeout"] = 20.0
            params = arguments
            if name == "evo_observe":
                params = {k: v for k, v in arguments.items() if k != "include_images"}
            elif name == "evo_preview":
                params = {k: v for k, v in arguments.items() if k != "include_trajectory"}
            value = self.lease.rpc(name.removeprefix("evo_"), params, **rpc_options)
            if name in MOTION and (
                value.get("state") != "accepted"
                or not isinstance(value.get("action_id"), str)
                or not value["action_id"]
            ):
                raise ValueError("invalid Evo action acceptance")
            if name in MOTION or (name in self.stop_tools and isinstance(value.get("action_id"), str)):
                self.lease.last_action_id = value["action_id"]
        except EvoRefused as error:
            if name in self.stop_tools:
                self.lease.withdraw(str(error))
            elif self.lease.session_id and any(
                reason in str(error).lower() for reason in ("no active session", "lease expired")
            ):
                self.lease.note_missing_session(error)
            raise
        except Exception as error:
            if (isinstance(error, TimeoutError) and name in MOTION
                    and self.lease.idle_after_timeout(motion_id, last_id, before_us) and not self.lease.stopped):
                raise EvoRefused(f"{name} timed out before starting motion; robot verified idle") from error
            if name in self.mutating or name in self.stop_tools:
                self.lease.withdraw(str(error) or type(error).__name__)  # No retry of an action with an unknown result.
            raise
        return value

    def _result(self, name, arguments, value):
        if name == "evo_status" and value.get("motion_run"):
            ensure_run_binding(self.config.root, self.options["control_socket"], value["motion_run"])
        if name == "evo_capabilities":
            self._apply_capabilities(value)
        if name == "evo_sam_result":
            if value.get("job_id") != arguments["job_id"]:
                raise ValueError("SAM job identity mismatch")
            return self.artifacts.save_sam(value)
        if name == "evo_observe":
            return self.artifacts.save_observation(
                value, attach_live_wrists=True, include_images=arguments.get("include_images", True),
                inline_image_max_dim=self.options["inline_image_max_dim"],
            )
        if name == "evo_history" and "observation_id" in arguments:
            return self.artifacts.save_observation(value)
        if name == "evo_preview" and not arguments.get("include_trajectory", False):
            return _compact_preview(value), []
        return value, []

    def close(self):
        if self.lease.closed:
            return
        self.lease.closed = True
        if self.elevator is not None:
            self.elevator.close()
        self.lease.close()
