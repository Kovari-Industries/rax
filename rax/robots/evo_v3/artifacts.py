"""Save Evo observations and SAM results inside a single workspace."""
import base64
import copy
import hashlib
import json
import math
import uuid

from rax.workspace_files import new_output_directory, write_bytes

from .camera_images import decode_camera_jpeg, inline_jpeg
from .contract import CAMERAS


class ObservationStore:
    def __init__(self, workspace, wrist_captures, client):
        self.workspace = workspace
        self._wrist_captures = wrist_captures
        self.client = client
        self.arm_joint_calibration = {}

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
                        history = self.client.rpc("history", {}, timeout=1.0).get("states")
                    except (OSError, ValueError):
                        history = None
                    if not isinstance(history, list):
                        history = []
                state = min((s for s in history if match(s, stamp, side)),
                            key=lambda s: abs(s["source_us"] - stamp), default=None)
                if state is None:
                    continue
            link = dev["palm_link"]
            # Evo's calibrated model already consumes encoder angles. Applying
            # the same rule twice would silently flip the physical wrist back.
            rules = {}
            for joint, rule in dev.get("fk_joint_map", {}).items():
                active = self.arm_joint_calibration.get(joint)
                if active is None:
                    rules[joint] = rule
                elif active != rule:
                    raise ValueError(f"Conflicting wrist and arm calibration for {joint}")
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
                fk = self.client.rpc(
                    "fk", {"joints": apply_fk_joint_map(positions, rules), "links": links}, timeout=1.0
                )
            except (OSError, ValueError):
                continue
            if fk.get("frame", "base_link") != "base_link":
                continue
            for name, (link, mount) in mounted.items():
                try:
                    result[name] = compose_pose(fk["poses"][link], mount)
                except (KeyError, TypeError, ValueError):
                    continue
        return result

    def save_observation(self, value, *, attach_live_wrists=False, include_images=True, inline_image_max_dim=None):
        value = copy.deepcopy(value)
        workspace = self.workspace
        root = workspace / "runtime" / "frames" / uuid.uuid4().hex
        images = []
        with new_output_directory(workspace, root):
            for camera, metadata in value.get("cameras", {}).items():
                if camera not in CAMERAS or not isinstance(metadata, dict):
                    raise ValueError("invalid camera identity")
                encoded = metadata.pop("jpeg")
                jpeg = base64.b64decode(encoded, validate=True)
                with decode_camera_jpeg(jpeg) as pixels:
                    if include_images:
                        images.append(inline_jpeg(jpeg, pixels, inline_image_max_dim))
                target = root / (camera + ".jpg")
                write_bytes(workspace, target, jpeg)
                metadata["path"] = str(
                    target.relative_to(workspace)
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
                        write_bytes(workspace, depth_target, depth_png)
                        metadata["depth_path"] = str(
                            depth_target.relative_to(workspace)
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
            write_bytes(workspace, root / "meta.json", json.dumps(value, allow_nan=False, indent=2).encode())
            return value, images

    def save_sam(self, value):
        """Persist bounded PNG data. Never use server-provided file names."""
        value = copy.deepcopy(value)
        frame = value.get("frame")
        if frame is None:
            return value, []
        if value.get("state") != "succeeded" or not isinstance(frame, dict):
            raise ValueError("invalid SAM result frame")
        workspace = self.workspace
        root = workspace / "runtime" / "sam" / uuid.uuid4().hex
        with new_output_directory(workspace, root):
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
                write_bytes(workspace, target, data)
                artifact["path"] = str(
                    target.relative_to(workspace)
                )
                if name == "overlay":
                    images.append(
                        {
                            "type": "image",
                            "mimeType": "image/png",
                            "data": base64.b64encode(data).decode(),
                        }
                    )
            write_bytes(workspace, root / "meta.json", json.dumps(value, allow_nan=False, indent=2).encode())
            return value, images
