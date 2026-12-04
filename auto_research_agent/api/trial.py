"""Task trial journal and strict offline replay. No robot connection in replay."""
import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def normalized(value):
    return json.loads(json.dumps(value, allow_nan=False))


def artifacts(value):
    """Only documented capture and SAM result artifact fields are files."""
    yield from value.get("cameras", {}).values()
    frame = value.get("frame")
    if isinstance(frame, dict) and frame:
        yield frame["overlay"]
        for obj in frame["objects"]:
            yield obj["mask"]


class TrialContext:
    """Wrap Context.value. Each request is durable before dispatch; journal I/O errors latch closed.

    Callers retain ownership of the underlying context. Use a new directory per trial.
    This log supplements the Evo recorder; it does not replace it.
    """

    def __init__(self, context, directory, *, workspace="."):
        self.context = context
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=False)
        self.workspace = Path(workspace).resolve()
        # Link the operator's recording without copying it or adding a call to replay.
        recording = {"time_ns": time.time_ns(), "path": None}
        try:
            history = context.value("evo_history")
            path = history.get("recording") if isinstance(history, dict) else None
            if isinstance(path, str) and path:
                recording["path"] = path
        except (OSError, RuntimeError, ValueError) as error:
            recording["error"] = str(error)
        with (self.directory / "recording.json").open("x") as metadata:
            json.dump(recording, metadata, allow_nan=False)
            metadata.flush()
            os.fsync(metadata.fileno())
        self.stream = (self.directory / "events.jsonl").open("x")
        self.lock = threading.Lock()
        self.failed = False
        self.sequence = 0

    def _write(self, event, *, sync=True):
        try:
            self.stream.write(
                json.dumps({"time_ns": time.time_ns(), **event}, allow_nan=False) + "\n"
            )
            if sync:
                self.stream.flush()
                os.fsync(self.stream.fileno())
        except BaseException:
            self.failed = True
            raise

    def value(self, tool, **arguments):
        with self.lock:
            if self.failed:
                raise RuntimeError("trial is closed after an error")
            self.sequence += 1
            self._write(
                {
                    "kind": "request",
                    "id": self.sequence,
                    "tool": tool,
                    "arguments": arguments,
                }
            )
            try:
                inputs = []
                if tool in ("evo_sam_segment", "evo_sam_track"):
                    ids = (
                        [arguments["observation_id"]]
                        if tool == "evo_sam_segment"
                        else arguments["observation_ids"]
                    )
                    for index, ident in enumerate(ids):
                        capture = copy.deepcopy(
                            self.context.value("evo_history", observation_id=ident)
                        )
                        if capture.get("observation_id") != ident:
                            raise ValueError("SAM input capture identity mismatch")
                        self._copy_artifacts(capture, f"input-{self.sequence}-{index}")
                        inputs.append(capture)
                result = self.context.value(tool, **arguments)
                saved = copy.deepcopy(result)
                self._copy_artifacts(saved, f"capture-{self.sequence}")
                self._write(
                    {
                        "kind": "result",
                        "id": self.sequence,
                        "value": saved,
                        "model_inputs": inputs,
                    }
                )
                return result
            except BaseException as exc:
                if not self.failed:
                    self._write({"kind": "error", "id": self.sequence, "error": str(exc)})
                raise

    def _copy_artifacts(self, value, prefix):
        for index, artifact in enumerate(artifacts(value)):
            source = (self.workspace / artifact["path"]).resolve()
            if not source.is_relative_to(self.workspace):
                raise ValueError("capture is outside workspace")
            try:
                data = source.read_bytes()
            except OSError:
                self.failed = True
                raise
            digest = hashlib.sha256(data).hexdigest()
            if "sha256" in artifact and artifact["sha256"] != digest:
                raise ValueError("model artifact digest mismatch")
            suffix = ".png" if artifact.get("mime_type") == "image/png" else ".jpg"
            name = f"{prefix}-{index}{suffix}"
            try:
                with (self.directory / name).open("xb") as image:
                    image.write(data)
                    image.flush()
                    os.fsync(image.fileno())
            except OSError:
                self.failed = True
                raise
            artifact["path"] = name
            artifact["trial_sha256"] = digest

    def sample_clocks(self):
        """Record the two clocks used to compare head and wrist exposure ages."""
        with self.lock:
            sample = time.time_ns(), time.monotonic_ns()
            # The next request flushes this sample before it can issue a command.
            self._write(dict(kind="annotation", outcome="dispatch_clocks", id=self.sequence, clocks_ns=sample),
                        sync=False)
            return sample

    def annotate(self, outcome, note=""):
        with self.lock:
            self._write({"kind": "annotation", "outcome": outcome, "note": note})

    def stop_after_log_failure(self, action_id):
        """Stop an accepted action if the local journal can no longer record calls."""
        from .evo import Evo

        if not self.failed or not isinstance(action_id, str) or not action_id:
            raise ValueError("requires a failed trial and the accepted action ID")
        # Evo and the frontend own separate action logs and the native stop.
        return Evo(self.context)._stop_and_wait(action_id)

    def close(self):
        self.failed = True
        self.stream.close()


class ReplayContext:
    """Exact recorded call replay. Never opens a socket or falls back to live tools."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        recording = self.directory / "recording.json"
        self.recording_path = (
            json.loads(recording.read_text())["path"] if recording.exists() else None
        )
        events = [
            json.loads(line)
            for line in (self.directory / "events.jsonl").read_text().splitlines()
        ]
        self.annotations = [e for e in events if e["kind"] == "annotation"]
        events = [e for e in events if e["kind"] != "annotation"]
        if len(events) % 2:
            raise ValueError("incomplete trial")
        self.calls = []
        for request, result in zip(events[::2], events[1::2]):
            if (
                request["kind"] != "request"
                or result["kind"] not in {"result", "error"}
                or request["id"] != result["id"]
            ):
                raise ValueError("invalid trial ordering")
            self.calls.append((request, result))
        self.index = 0
        self._clocks = {e["id"]: e["clocks_ns"] for e in self.annotations if e["outcome"] == "dispatch_clocks"}

    def sample_clocks(self):
        """Use the clock sample recorded after this call, including preview delays."""
        request, _ = self.calls[self.index - 1]
        return self._clocks[request["id"]]

    def value(self, tool, **arguments):
        if self.index == len(self.calls):
            raise ValueError("replay exhausted")
        request, result = self.calls[self.index]
        if request["tool"] != tool or request["arguments"] != normalized(arguments):
            raise ValueError("replay call differs from recorded request")
        self.index += 1
        if result["kind"] == "error":
            raise RuntimeError("recorded error: " + result["error"])
        value = copy.deepcopy(result["value"])
        for item in [value, *result.get("model_inputs", [])]:
            for artifact in artifacts(item):
                path = (self.directory / artifact["path"]).resolve()
                if (
                    not path.is_relative_to(self.directory)
                    or hashlib.sha256(path.read_bytes()).hexdigest()
                    != artifact["trial_sha256"]
                ):
                    raise ValueError("recorded image is missing or changed")
                artifact.pop("trial_sha256")
                artifact["path"] = str(path)
        return value


def replay(directory):
    """Open a recorded trial for offline tool calls."""
    return ReplayContext(directory)
