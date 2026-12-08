"""Python wrapper for Evo live room-mapping services and obstacle-avoiding drive pulses.

Evo owns point-cloud ingestion, occupancy mapping, scan-to-map registration,
clearance verification, and actuator execution. This adapter executes bounded
drive pulses through the existing Evo session and persists validated map
artifacts strictly inside agent-workspace/.
"""
import base64
import copy
import json
import re
import threading
import time
import uuid

from rax.service.vision_files import new_output_directory, write_bytes

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_MAX_ARTIFACT_BYTES = 24 * 1024 * 1024
_MAX_TRANSIENT_PULSE_RETRIES = 4
_TRANSIENT_PULSE_REFUSALS = (
    "during preparation",
    "validity expired",
    "still moving",
    "scan too old",
    "sensors became stale",
)


def _is_transient_refusal(error: Exception) -> bool:
    text = str(error).lower()
    return any(marker in text for marker in _TRANSIENT_PULSE_REFUSALS)


class MappingRuntime:
    def __init__(self, backend):
        self.backend = backend
        self._lock = threading.Lock()
        self._active = None
        self._results = {}
        self._thread = None

    def rpc(self, method, params, timeout=2.0):
        return self.backend._rpc("mapping", {"operation": method, "params": params}, timeout=timeout)

    @property
    def active(self):
        with self._lock:
            return self._active is not None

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

    def start(self, arguments):
        with self._lock:
            if self._active is not None:
                raise RuntimeError("RAX mapping base goal is already active")
            goal = self.rpc("begin", arguments, timeout=2.0)["goal_id"]
            ident = "rax-map-" + uuid.uuid4().hex
            cancelled = threading.Event()
            self._active = (ident, cancelled)
            self._results[ident] = {"action_id": ident, "state": "accepted"}
            self._thread = threading.Thread(
                target=self._run, args=(ident, goal, cancelled), daemon=True
            )
            self._thread.start()
            return dict(self._results[ident])

    def result(self, ident):
        with self._lock:
            return self._result_unlocked(ident)

    def cancel(self, ident=None):
        with self._lock:
            if self._active is None:
                if ident is not None:
                    return self._result_unlocked(ident)
                raise ValueError("no active RAX mapping action")
            active, event = self._active
            if ident is not None and ident != active:
                raise ValueError("RAX mapping action is not active")
            event.set()  # Set before I/O, including while a pulse request is pending.
            self._results[active] = {"action_id": active, "state": "stopping"}
        self.backend._rpc("hold", {}, timeout=0.2)
        return self.result(active)

    def _result_unlocked(self, ident):
        if ident not in self._results:
            raise ValueError("unknown RAX mapping action")
        return dict(self._results[ident])

    def _wait_pulse(self, action_id, cancelled):
        deadline = time.monotonic() + 5.0
        stop_sent = False
        while time.monotonic() < deadline:
            if cancelled.is_set() and not stop_sent:
                self.backend._rpc("hold", {}, timeout=0.5)
                stop_sent = True
            result = self.backend._rpc("action_status", {"action_id": action_id}, timeout=0.5)
            if result.get("state") in ("succeeded", "failed", "cancelled"):
                return result
            time.sleep(0.02)
        raise TimeoutError("Evo mapping pulse stop verification timed out")

    def _run(self, ident, goal, cancelled):
        stopped, pulses = True, []
        transient_retries = 0
        try:
            after_us = 0
            with self._lock:
                if not cancelled.is_set():
                    self._results[ident] = {"action_id": ident, "state": "running"}
            while True:
                if cancelled.is_set():
                    raise RuntimeError("caller cancelled")
                try:
                    command = self.rpc("step", {"goal_id": goal, "after_us": after_us}, timeout=1.0)
                except Exception as step_error:
                    if _is_transient_refusal(step_error) and transient_retries < _MAX_TRANSIENT_PULSE_RETRIES:
                        transient_retries += 1
                        cancelled.wait(0.15)
                        continue
                    raise
                if command.get("waiting"):
                    cancelled.wait(0.02)
                    continue
                if command.get("done"):
                    with self._lock:
                        if cancelled.is_set():
                            raise RuntimeError("caller cancelled")
                        self._results[ident] = {
                            "action_id": ident,
                            "state": "succeeded",
                            "physical_stop_verified": True,
                            "map_result": command["map_result"],
                            "pulse_actions": pulses,
                        }
                        self._active = None
                        self._trim_results()
                    return
                if command.get("blocked"):
                    with self._lock:
                        if cancelled.is_set():
                            raise RuntimeError("caller cancelled")
                        self._results[ident] = {
                            "action_id": ident,
                            "state": "blocked",
                            "reason": command.get("block", {}).get("message", "obstacle blocked path"),
                            "physical_stop_verified": True,
                            "block": command.get("block"),
                            "map_result": command.get("map_result"),
                            "pulse_actions": pulses,
                        }
                        self._active = None
                        self._trim_results()
                    return
                if cancelled.is_set():
                    raise RuntimeError("caller cancelled")
                if set(command) != {"velocity", "duration_s", "valid_until_us"}:
                    raise RuntimeError("invalid mapping drive pulse")
                try:
                    accepted = self.backend._rpc("drive", command, timeout=0.5)
                except Exception as drive_error:
                    if _is_transient_refusal(drive_error) and transient_retries < _MAX_TRANSIENT_PULSE_RETRIES:
                        transient_retries += 1
                        cancelled.wait(0.15)
                        continue
                    raise
                stopped = False
                if accepted.get("state") != "accepted" or not isinstance(accepted.get("action_id"), str):
                    raise RuntimeError("invalid Evo mapping pulse acceptance")
                transient_retries = 0
                pulses.append(accepted["action_id"])
                pulse = self._wait_pulse(accepted["action_id"], cancelled)
                stopped = pulse.get("physical_stop_verified") is True
                if pulse.get("state") != "succeeded" or not stopped:
                    raise RuntimeError(
                        "Evo pulse failed: " + str(pulse.get("reason", pulse.get("state")))
                    )
                after_us = pulse.get("final_state", {}).get("source_us", 0)
                if type(after_us) is not int or after_us <= 0:
                    raise RuntimeError("pulse lacks measured stop timestamp")
        except Exception as error:
            try:
                hold = self.backend._rpc("hold", {}, timeout=0.5)
                stop = self._wait_pulse(hold["action_id"], threading.Event())
                stopped = stop.get("physical_stop_verified") is True
            except Exception:
                stopped = False
            if not stopped:
                self.backend._failure = "RAX mapping stop is unconfirmed"
                self.backend._stop.set()
            result = {
                "action_id": ident,
                "state": "cancelled" if cancelled.is_set() and stopped else "failed",
                "reason": str(error),
                "physical_stop_verified": stopped,
                "pulse_actions": pulses,
            }
        finally:
            try:
                self.rpc("abort", {"goal_id": goal}, timeout=0.5)
            except Exception:
                pass
        with self._lock:
            self._results[ident] = result
            self._active = None
            self._trim_results()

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

    def _trim_results(self):
        while len(self._results) > 256:
            self._results.pop(next(iter(self._results)))

    def close(self):
        if self.active:
            try:
                self.cancel()
            except Exception:
                self.backend._stop.set()
            if self._thread:
                self._thread.join(timeout=4)
