"""Save Evo observations and SAM results inside a single workspace."""
import base64
import copy
import hashlib
import json
import math
from pathlib import Path
import uuid

from rax.workspace_files import new_output_directory, write_bytes

from .camera_images import decode_camera_jpeg, inline_jpeg
from .client import EvoRefused
from .contract import CAMERAS


def _rotate_quat(quat, vec):
    qx, qy, qz, qw = (float(c) for c in quat)
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
        raise EvoRefused("invalid camera orientation")
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    vx, vy, vz = (float(c) for c in vec)
    tx, ty, tz = 2.0 * (qy * vz - qz * vy), 2.0 * (qz * vx - qx * vz), 2.0 * (qx * vy - qy * vx)
    return [vx + qw * tx + (qy * tz - qz * ty), vy + qw * ty + (qz * tx - qx * tz), vz + qw * tz + (qx * ty - qy * tx)]


def _camera_pose(cam):
    pose = cam.get("camera_to_base")
    if not isinstance(pose, dict):
        raise EvoRefused("metric camera geometry unavailable")
    origin, quat = pose.get("position"), pose.get("quaternion_xyzw")
    if any(not isinstance(seq, list) or len(seq) != n or not all(type(v) in (int, float) and math.isfinite(v) for v in seq) for seq, n in ((origin, 3), (quat, 4))):
        raise EvoRefused("invalid camera pose")
    return [float(v) for v in origin], [float(v) for v in quat]


def _undistort_pixels(cam, pixels):
    import cv2
    import numpy as np

    w, h = cam.get("width"), cam.get("height")
    if type(w) is not int or type(h) is not int or w <= 0 or h <= 0:
        raise EvoRefused("invalid image dimensions")
    pts = []
    for px in pixels:
        if not isinstance(px, (list, tuple)) or len(px) != 2 or not all(type(c) in (int, float) and math.isfinite(c) for c in px):
            raise EvoRefused("pixel must be a finite [u, v] pair")
        u, v = float(px[0]), float(px[1])
        if not (0.0 <= u < float(w) and 0.0 <= v < float(h)):
            raise EvoRefused("pixel out of image bounds")
        pts.append([u, v])
    intr = cam.get("intrinsics") if isinstance(cam.get("intrinsics"), dict) else {}
    dist_model = cam.get("distortion_model", intr.get("distortion_model"))
    try:
        k_mat = np.asarray(cam.get("k", intr.get("k")), dtype=np.float64).reshape(3, 3)
        raw_d = cam.get("distortion", intr.get("d"))
        dist = np.asarray(raw_d if raw_d else [0.0, 0.0, 0.0, 0.0], dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise EvoRefused("invalid camera intrinsics") from exc
    if not (np.all(np.isfinite(k_mat)) and np.all(np.isfinite(dist))):
        raise EvoRefused("invalid camera intrinsics")
    pts_arr = np.asarray(pts, dtype=np.float64)[:, None, :]
    if dist_model == "equidistant":
        if dist.size != 4:
            raise EvoRefused("equidistant distortion requires 4 coefficients")
        rays = cv2.fisheye.undistortPoints(pts_arr, k_mat, dist)[:, 0, :]
    else:
        rays = cv2.undistortPoints(pts_arr, k_mat, dist)[:, 0, :]
    if not np.all(np.isfinite(rays)):
        raise EvoRefused("invalid camera ray")
    return pts, rays, w, h


class ObservationStore:
    def __init__(self, workspace, wrist_captures, client, *, include_depth=True):
        self.workspace = workspace
        self._wrist_captures = wrist_captures
        self.client = client
        self._include_depth = bool(include_depth)
        self._observations = {}

    def local_wrist_cameras(self, *, depth_only=False):
        if not self._wrist_captures:
            return []
        if depth_only and (not self._include_depth or not self._wrist_captures.get("include_depth_png", True)):
            return []
        return [f"{side}_arm" for side in sorted(self._wrist_captures.get("devices", {}))]

    def _load_local_camera(self, observation_id, camera):
        if not isinstance(observation_id, str) or not observation_id:
            raise EvoRefused("unknown or expired observation")
        meta = None
        cached = self._observations.get(observation_id)
        if cached is not None and (cached / "meta.json").is_file():
            meta = json.loads((cached / "meta.json").read_text(encoding="utf-8"))
        else:
            frames_root = (self.workspace / "runtime" / "frames").resolve()
            if frames_root.is_dir():
                for cand in sorted((p for p in frames_root.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True):
                    mp = cand / "meta.json"
                    if not mp.is_file():
                        continue
                    try:
                        item = json.loads(mp.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    for key in (item.get("observation_id"), item.get("frame_id")):
                        if isinstance(key, str) and key:
                            self._observations[key] = cand
                    if observation_id in (item.get("observation_id"), item.get("frame_id")):
                        meta = item
                        break
        if meta is None:
            raise EvoRefused("unknown or expired observation")
        cam = (meta.get("cameras") or {}).get(camera)
        if not isinstance(cam, dict):
            raise EvoRefused("camera unavailable")
        if "fk_joint_map" in cam:
            raise EvoRefused("Legacy wrist joint maps are unsupported")
        if cam.get("geometry_validated") is not True:
            raise EvoRefused("metric camera geometry unavailable")
        return meta, cam

    def camera_ray(self, observation_id, camera, pixel):
        meta, cam = self._load_local_camera(observation_id, camera)
        _, rays, _, _ = _undistort_pixels(cam, [pixel])
        x, y = float(rays[0, 0]), float(rays[0, 1])
        origin, quat = _camera_pose(cam)
        inv = 1.0 / math.sqrt(x * x + y * y + 1.0)
        direction = _rotate_quat(quat, [x * inv, y * inv, inv])
        if not all(math.isfinite(v) for v in direction):
            raise EvoRefused("invalid camera ray")
        return {
            "observation_id": str(meta.get("observation_id") or observation_id),
            "camera": camera, "frame": "base_link", "origin": origin, "direction": direction,
            "capture_us": cam.get("capture_us"),
            "depth_available": self._include_depth and cam.get("depth_available") is True,
        }

    def pixel_to_position(self, observation_id, camera, pixels, radius=3):
        import cv2
        import numpy as np

        if not self._include_depth:
            raise EvoRefused("registered depth unavailable in the rgb-only observation profile")
        if not isinstance(pixels, list) or not (1 <= len(pixels) <= 64):
            raise EvoRefused("expected 1 to 64 pixels")
        if type(radius) is not int or not (0 <= radius <= 15):
            raise EvoRefused("radius must be at most 15 pixels")
        meta, cam = self._load_local_camera(observation_id, camera)
        if cam.get("depth_available") is not True or cam.get("registered") is not True or not isinstance(cam.get("depth_path"), str):
            raise EvoRefused("registered depth unavailable for this camera")
        ws_root = Path(self.workspace).resolve()
        depth_file = (ws_root / cam["depth_path"]).resolve()
        if not depth_file.is_relative_to(ws_root) or not depth_file.is_file():
            raise EvoRefused("registered depth payload unavailable")
        pts, rays, w, h = _undistort_pixels(cam, pixels)
        depth = cv2.imread(str(depth_file), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.ndim != 2 or depth.dtype != np.uint16 or depth.shape != (h, w):
            raise EvoRefused("depth image dimensions mismatch color frame")
        scale = float(cam.get("depth_scale_m", 0.001))
        if not math.isfinite(scale) or scale <= 0.0:
            raise EvoRefused("invalid depth_scale_m")
        origin, quat = _camera_pose(cam)
        points = []
        for (u, v), (x, y) in zip(pts, rays):
            cu, cv = min(max(int(round(u)), 0), w - 1), min(max(int(round(v)), 0), h - 1)
            patch = depth[max(0, cv - radius) : min(h, cv + radius + 1), max(0, cu - radius) : min(w, cu + radius + 1)]
            valid = patch[patch > 0].astype(np.float64) * scale
            if valid.size == 0:
                points.append({"pixel": [u, v], "error": "no valid depth", "valid_fraction": 0.0})
                continue
            d_m = float(np.median(valid))
            rot = _rotate_quat(quat, [float(x) * d_m, float(y) * d_m, d_m])
            pos = [origin[i] + rot[i] for i in range(3)]
            if not all(math.isfinite(c) for c in pos):
                raise EvoRefused("invalid back-projected point")
            points.append({
                "pixel": [u, v], "position": pos, "depth_m": d_m,
                "valid_fraction": float(valid.size) / float(patch.size), "spread_m": float(valid.max() - valid.min()),
            })
        return {
            "observation_id": str(meta.get("observation_id") or observation_id),
            "camera": camera, "frame": "base_link", "capture_us": cam.get("capture_us"),
            "radius": radius, "points": points,
        }

    def _resolve_wrist_camera_to_base(self, observation, devices, wrists):
        """Use measured feedback within Evo's 20 ms capture-state matching window."""
        from .wrist_captures import compose_pose

        def match(state, stamp, side):
            if not isinstance(state, dict) or type(state.get("source_us")) is not int:
                return False
            positions = state.get("positions")
            # Evo FK fills omitted joints from its live state. Require the entire
            # palm chain before calling it with a historical configuration.
            chain = {"carriage_joint", *(f"{side}_joint{i}" for i in range(1, 8))}
            return (abs(state["source_us"] - stamp) <= 20_000 and isinstance(positions, dict)
                    and all(type(positions.get(j)) in (float, int) and math.isfinite(positions[j])
                            for j in chain))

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
            # Share FK only between cameras matched to the same measured sample.
            _, mounted = groups.setdefault(id(state), (state["positions"], {}))
            mounted[name] = (link, dev["camera_in_palm"])

        result = {}
        for positions, mounted in groups.values():
            links = sorted({link for link, _ in mounted.values()})
            joints = {k: v for k, v in positions.items() if type(v) in (int, float) and math.isfinite(v)}
            try:
                fk = self.client.rpc("fk", {"joints": joints, "links": links}, timeout=1.0)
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
                if "fk_joint_map" in metadata:
                    raise EvoRefused("Legacy wrist joint maps are unsupported")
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
                    if encoded_depth is not None and self._include_depth:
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
                if not self._include_depth:
                    metadata.pop("depth_path", None)
                    metadata.pop("depth_scale_m", None)
                    if "depth_available" in metadata:
                        metadata["depth_available"] = False
                    if "registered" in metadata:
                        metadata["registered"] = False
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
                            include_depth_png=self._include_depth and self._wrist_captures["include_depth_png"],
                            include_evr_snapshot=self._include_depth and self._wrist_captures["include_evr_snapshot"],
                            write_meta=False,
                            devices=missing,
                            camera_to_base_by_name=camera_to_base_by_name,
                        )
                    except (OSError, ValueError) as exc:
                        if self._wrist_captures["required"]:
                            raise
                        value.setdefault("errors", {})["wrist_captures"] = str(exc)
            if not self._include_depth and "depth_available" in value:
                value["depth_available"] = False
            write_bytes(workspace, root / "meta.json", json.dumps(value, allow_nan=False, indent=2).encode())
            for key in (value.get("observation_id"), value.get("frame_id")):
                if isinstance(key, str) and key:
                    self._observations[key] = root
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
