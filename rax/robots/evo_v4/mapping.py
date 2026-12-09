"""Python wrapper for Evo continuous obstacle-avoiding base navigation and mapping services.

Evo owns point-cloud ingestion, local obstacle avoidance, 50 Hz continuous base control,
and actuator execution. This adapter dispatches continuous navigation goals through the
existing Evo session and persists validated map artifacts strictly inside agent-workspace/.
"""
import base64
import copy
import json
import re
import threading
import time
import uuid

from rax.service.vision_files import new_output_directory, write_bytes

from .backend import EvoRefused

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_MAX_ARTIFACT_BYTES = 24 * 1024 * 1024
_MAX_TRANSIENT_START_RETRIES = 4
_TRANSIENT_START_REFUSALS = (
    "during preparation",
    "validity expired",
    "still moving",
    "scan too old",
    "sensors became stale",
)
_TERMINAL_STATES = frozenset({"succeeded", "blocked", "cancelled", "failed"})


_RETARGET_ENDED_MARKERS = (
    "no active mapping base goal",
    "ended before retarget",
    "changed or invalidated",
)


def _is_transient_refusal(error: EvoRefused) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _TRANSIENT_START_REFUSALS)


def _is_retarget_ended_refusal(error: EvoRefused) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _RETARGET_ENDED_MARKERS)


class MappingRuntime:
    def __init__(self, backend):
        self.backend = backend
        self._lock = threading.Lock()
        self._active = None  # (rax_ident, evo_action_id)
        self._native = {}    # rax_ident -> evo_action_id
        self._results = {}   # rax_ident -> cached terminal result
        self._last_terminal = None  # most recent terminal status dict

    def rpc(self, method, params, timeout=2.0):
        return self.backend._rpc("mapping", {"operation": method, "params": params}, timeout=timeout)

    @property
    def active(self):
        with self._lock:
            active = self._active
        if active is None:
            return False
        # Refresh terminal state so a completed native Evo action never blocks a new start.
        try:
            status = self.result(active[0])
            return status.get("state") not in _TERMINAL_STATES
        except Exception:
            return True

    def state(self, arguments):
        value = self.rpc("state", arguments, timeout=5.0)
        return self._save_state_png(value)

    def plan(self, arguments):
        return self.rpc("plan", arguments, timeout=2.0), []

    def preview(self, arguments):
        return self.rpc("preview", arguments, timeout=2.0), []

    def export(self, arguments):
        name = arguments.get("name", "room_map")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise ValueError("invalid map export name; use 1..64 of [A-Za-z0-9_-]")
        value = self.rpc("export", {"name": name}, timeout=15.0)
        return self._save_export(name, value)

    def _unknown_motion_outcome(self, operation, error):
        failure = f"Evo mapping {operation} outcome unknown: {error or type(error).__name__}"
        self.backend._failure = failure
        self.backend._stop.set()  # Withdraw the lease even if the priority hold cannot reach Evo.
        try:
            self.backend._rpc("hold", {}, timeout=0.2)
        except Exception as hold_error:
            self.backend._failure = f"{failure}; priority hold failed: {hold_error}"
        return ConnectionError(self.backend._failure + "; check the measured stop before a new session")

    def start(self, arguments):
        retarget = bool(arguments.get("retarget", False))
        goal_args = {k: v for k, v in arguments.items() if k != "retarget"}
        promoted_from_succeeded = False
        if retarget:
            with self._lock:
                active = self._active
                last_terminal = self._last_terminal
            if active is None:
                if (
                    last_terminal is not None
                    and last_terminal.get("state") == "succeeded"
                    and last_terminal.get("physical_stop_verified") is True
                ):
                    promoted_from_succeeded = True
                else:
                    raise RuntimeError("no active RAX mapping base goal to retarget")
            else:
                try:
                    response = self.rpc("retarget", goal_args, timeout=2.0)
                    if response.get("retargeted") is not True:
                        raise ValueError("invalid Evo continuous navigation retarget reply")
                except EvoRefused as error:
                    if not _is_retarget_ended_refusal(error):
                        raise
                    # Prior move ended in Evo right before retarget arrived: inspect its terminal state.
                    # Only promote to a fresh navigate if it succeeded cleanly with verified stop;
                    # never auto-start past a block or failure without letting the caller observe first.
                    prev = self.result(active[0])
                    if (
                        prev.get("state") == "succeeded"
                        and prev.get("physical_stop_verified") is True
                    ):
                        promoted_from_succeeded = True
                    else:
                        prev_state = prev.get("state", "unknown")
                        reason = prev.get("reason") or (prev.get("block") or {}).get("message") or str(error)
                        raise EvoRefused(
                            f"cannot retarget because previous move ended with state={prev_state}: {reason}"
                        ) from error
                except Exception as error:
                    raise self._unknown_motion_outcome("retarget", error) from error
                else:
                    reply = {"action_id": active[0], "state": "running", "retargeted": True}
                    if isinstance(response.get("navigation"), dict):
                        reply["navigation"] = response["navigation"]
                    return reply

        if self.active:
            raise RuntimeError("RAX mapping base goal is already active")

        accepted = None
        for attempt in range(_MAX_TRANSIENT_START_RETRIES + 1):
            try:
                accepted = self.rpc("navigate", goal_args, timeout=5.0)
                evo_action_id = accepted.get("action_id")
                if accepted.get("state") != "accepted" or not isinstance(evo_action_id, str) or not evo_action_id:
                    raise ValueError("invalid Evo continuous navigation acceptance")
                break
            except EvoRefused as error:
                if _is_transient_refusal(error) and attempt < _MAX_TRANSIENT_START_RETRIES:
                    time.sleep(0.15)
                    continue
                raise
            except Exception as error:
                raise self._unknown_motion_outcome("navigate", error) from error
        assert accepted is not None

        ident = "rax-map-" + uuid.uuid4().hex
        with self._lock:
            self._active = (ident, evo_action_id)
            self._native[ident] = evo_action_id
            self._last_terminal = None
            self._trim_maps()
        reply = {"action_id": ident, "state": "accepted", "continuous": True}
        if promoted_from_succeeded:
            reply["retargeted"] = False
            reply["previous_state"] = "succeeded"
        return reply

    def result(self, ident):
        with self._lock:
            if ident in self._results:
                return dict(self._results[ident])
            evo_action_id = self._native.get(ident)
        if evo_action_id is None:
            raise ValueError("unknown RAX mapping action")

        status = copy.deepcopy(
            self.backend._rpc("action_status", {"action_id": evo_action_id}, timeout=1.0)
        )
        status["action_id"] = ident
        state = status.get("state")
        if state in _TERMINAL_STATES:
            stopped = status.get("physical_stop_verified") is True
            if not stopped:
                self.backend._failure = "RAX mapping stop is unconfirmed"
                self.backend._stop.set()
            with self._lock:
                self._results[ident] = status
                self._last_terminal = dict(status)
                if self._active is not None and self._active[0] == ident:
                    self._active = None
                self._trim_maps()
        return dict(status)

    def cancel(self, ident=None):
        with self._lock:
            if self._active is None:
                if ident is not None:
                    if ident in self._results:
                        return dict(self._results[ident])
                    if ident in self._native:
                        evo_action_id = self._native[ident]
                    else:
                        raise ValueError("unknown RAX mapping action")
                else:
                    raise ValueError("no active RAX mapping action")
                active_ident = ident
            else:
                active_ident, evo_action_id = self._active
                if ident is not None and ident != active_ident:
                    raise ValueError("RAX mapping action is not active")

        try:
            res = copy.deepcopy(
                self.backend._rpc("cancel", {"action_id": evo_action_id}, timeout=0.5)
            )
            res["action_id"] = active_ident
            return res
        except Exception:
            self.backend._rpc("hold", {}, timeout=0.5)
            return self.result(active_ident)

    def _save_state_png(self, value):
        value = copy.deepcopy(value)
        encoded = value.pop("map_png", None)
        if encoded is None:
            return value, []
        if not isinstance(encoded, str):
            raise ValueError("invalid map_png encoding")
        png = base64.b64decode(encoded, validate=True)
        if not 33 <= len(png) <= 8 * 1024 * 1024 or not png.startswith(_PNG_SIG):
            raise ValueError("invalid map PNG payload")
        workspace = self.backend.config.root / "agent-workspace"
        root = workspace / "runtime" / "maps" / uuid.uuid4().hex
        with new_output_directory(workspace, root):
            target = root / "map.png"
            write_bytes(workspace, target, png)
            value["map_png_path"] = str(target.relative_to(workspace))
        images = [{"type": "image", "mimeType": "image/png", "data": encoded}]
        return value, images

    def _save_export(self, name, value):
        if value.get("name") != name:
            raise ValueError("map export name mismatch")
        pgm = base64.b64decode(value.get("pgm_base64", ""), validate=True)
        ply = base64.b64decode(value.get("ply_base64", ""), validate=True)
        preview_b64 = value.get("preview_png_base64", "")
        preview_png = base64.b64decode(preview_b64, validate=True)
        yaml_text = value.get("yaml")
        metadata = copy.deepcopy(value.get("metadata") or {})
        if (
            not pgm.startswith(b"P5\n")
            or len(pgm) > _MAX_ARTIFACT_BYTES
            or not ply.startswith(b"ply\nformat binary_little_endian 1.0\n")
            or len(ply) > _MAX_ARTIFACT_BYTES
            or not preview_png.startswith(_PNG_SIG)
            or len(preview_png) > 8 * 1024 * 1024
            or not isinstance(yaml_text, str)
            or not yaml_text.strip()
        ):
            raise ValueError("invalid map export artifact payloads")

        workspace = self.backend.config.root / "agent-workspace"
        workspace.mkdir(mode=0o700, parents=True, exist_ok=True)
        export_dir = workspace / "maps" / name
        pgm_path = export_dir / f"{name}.pgm"
        yaml_path = export_dir / f"{name}.yaml"
        ply_path = export_dir / f"{name}.ply"
        preview_path = export_dir / f"{name}_preview.png"
        meta_path = export_dir / f"{name}_metadata.json"

        write_bytes(workspace, pgm_path, pgm)
        write_bytes(workspace, yaml_path, yaml_text.encode("utf-8"))
        write_bytes(workspace, ply_path, ply)
        write_bytes(workspace, preview_path, preview_png)
        files = {
            "pgm": str(pgm_path.relative_to(workspace)),
            "yaml": str(yaml_path.relative_to(workspace)),
            "ply": str(ply_path.relative_to(workspace)),
            "preview_png": str(preview_path.relative_to(workspace)),
            "metadata_json": str(meta_path.relative_to(workspace)),
        }
        metadata["files"] = files
        write_bytes(
            workspace,
            meta_path,
            json.dumps(metadata, allow_nan=False, indent=2).encode("utf-8"),
        )
        summary = {
            "name": name,
            "width": value.get("width"),
            "height": value.get("height"),
            "resolution_m": value.get("resolution_m"),
            "origin": value.get("origin"),
            "voxel_count": value.get("voxel_count"),
            "files": files,
            "metadata": metadata,
        }
        images = [{"type": "image", "mimeType": "image/png", "data": preview_b64}]
        return summary, images

    def _trim_maps(self):
        while len(self._results) > 256:
            oldest = next(iter(self._results))
            self._results.pop(oldest, None)
            self._native.pop(oldest, None)
        while len(self._native) > 512:
            oldest = next(iter(self._native))
            if self._active is not None and self._active[0] == oldest:
                break
            self._native.pop(oldest, None)

    def close(self):
        with self._lock:
            active = self._active
        if active is not None:
            try:
                self.cancel(active[0])
            except Exception:
                self.backend._stop.set()
