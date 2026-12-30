"""Offline Station Shadow Check: replay a ``PolicyBundle`` against a real station snapshot.

Validates a candidate ``rax.policy-bundle/1`` bundle offline against:
1. A captured read-only ``rax.station-snapshot/1`` directory (from
   ``scripts/rax health --snapshot-dir <dir> --backend-options <json>``), replaying
   its exact ``evo_capabilities``, ``evo_status``, ``evo_observe`` RGB-D frames and
   camera calibrations, ``fixed_sim_joints``, ``joint_bounds``, ``joint_limits``,
   ``workspace``, and ``29.9 s`` preparation horizon.
2. Optionally, a user-supplied native ``libevo_agent_model.so`` shared library +
   URDF (``--agent-model-lib`` + ``--urdf`` + ``--packages``) via ``ctypes`` to run
   real Pinocchio FK, IK, and full self-collision checks offline without touching
   hardware or hardcoding any external repository path.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import copy
import ctypes
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

from rax.robots.evo_v3.client import EvoRefused
from rax.robots.evo_v3.options import EvoOptions, arm_directions
from rax.robots.evo_v3.station import StationProfile
from sdk.policy_contract import load_policy, reject_joint_overrides

SHADOW_CHECK_SCHEMA = "rax.shadow-check/1"
MAX_HORIZON_S = 29.9
MAX_WAYPOINTS = 32
DEFAULT_ARM_SOFT_MARGIN_RAD = 0.015
DEFAULT_OVERSHOOT_TOL_RAD = 0.02


def _refused(message: str) -> RuntimeError:
    payload = json.dumps({"code": "refused", "message": message})
    return RuntimeError(f"EvoRefused: {payload}")


def _slerp_xyzw(q0: Sequence[float], q1: Sequence[float], t: float) -> list[float]:
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    a = a / na if na > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    b = b / nb if nb > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    cos_t = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if cos_t > 0.9995:
        out = (1.0 - t) * a + t * b
    else:
        theta = math.acos(cos_t)
        out = (math.sin((1.0 - t) * theta) * a + math.sin(t * theta) * b) / math.sin(theta)
    n = float(np.linalg.norm(out))
    out = out / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return [float(v) for v in out]


class NativeAgentModel:
    """Optional ``ctypes`` handle to a user-supplied ``libevo_agent_model.so`` library."""

    def __init__(
        self,
        library_path: str | Path,
        urdf_path: str | Path,
        *,
        packages: Sequence[str | Path] = (),
        allowed_collision_pairs: Sequence[Sequence[str]] = (),
        recorded_model: Mapping[str, Any] | None = None,
    ) -> None:
        directions = arm_directions({} if recorded_model is None else recorded_model)
        lib_path = Path(library_path).expanduser().resolve()
        urdf_file = Path(urdf_path).expanduser().resolve()
        if not lib_path.is_file():
            raise FileNotFoundError(f"Agent model library not found: {lib_path}")
        if not urdf_file.is_file():
            raise FileNotFoundError(f"URDF file not found: {urdf_file}")

        self._lib = ctypes.CDLL(str(lib_path))
        self._create = self._lib.evo_agent_model_create
        self._create.argtypes = [ctypes.c_char_p]
        self._create.restype = ctypes.c_void_p

        self._call = self._lib.evo_agent_model_call
        self._call.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self._call.restype = ctypes.c_void_p

        self._free = self._lib.evo_agent_model_free
        self._free.argtypes = [ctypes.c_void_p]
        self._free.restype = None

        self._destroy = self._lib.evo_agent_model_destroy
        self._destroy.argtypes = [ctypes.c_void_p]
        self._destroy.restype = None

        config = {
            "urdf": urdf_file.read_text(encoding="utf-8"),
            # Native model ABI uses a rule per joint. Only reproduce Evo's direction signs.
            "arm_joint_calibration": {k: {"scale": v, "offset": 0.0} for k, v in directions.items()},
            "packages": [str(Path(p).expanduser().resolve()) for p in packages],
            "allowed_collision_pairs": [list(pair) for pair in allowed_collision_pairs],
        }
        handle = self._create(json.dumps(config).encode("utf-8"))
        if not handle:
            raise RuntimeError("Native evo_agent_model_create returned null handle")
        self._handle: int | None = int(handle)
        self.description = self.call("description", {})
        try:
            if arm_directions(self.description) != directions:
                raise ValueError("Native arm directions differ from the recorded model")
        except ValueError:
            self.close()
            raise

    def call(self, method: str, params: Mapping[str, Any]) -> dict[str, Any]:
        if self._handle is None:
            raise RuntimeError("NativeAgentModel has already been closed")
        req = json.dumps({"method": method, "params": dict(params)}).encode("utf-8")
        ptr = self._call(ctypes.c_void_p(self._handle), req)
        if not ptr:
            raise RuntimeError(f"Native model returned null for {method}")
        try:
            raw = ctypes.string_at(ptr).decode("utf-8")
        finally:
            self._free(ctypes.c_void_p(ptr))
        reply = json.loads(raw)
        if isinstance(reply, dict) and "error" in reply:
            raise _refused(f"model: {reply['error']}")
        if not isinstance(reply, dict):
            raise RuntimeError(f"Native model returned non-object for {method}")
        return reply

    def close(self) -> None:
        if self._handle is not None:
            self._destroy(ctypes.c_void_p(self._handle))
            self._handle = None

    def __enter__(self) -> NativeAgentModel:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def load_station_snapshot(snapshot_dir: str | Path) -> dict[str, Any]:
    """Load a captured ``rax.station-snapshot/1`` directory."""
    root = Path(snapshot_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Station snapshot directory does not exist: {root}")

    manifest_path = root / "snapshot.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    def _read_required(name: str) -> dict[str, Any]:
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(f"Station snapshot is missing required file: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return data

    def _read_optional(name: str) -> dict[str, Any] | None:
        path = root / name
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None

    urdf_file = root / "robot.urdf"
    return {
        "root": root,
        "manifest": manifest,
        "capabilities": _read_required("capabilities.json"),
        "status": _read_required("status.json"),
        "observation": _read_required("observation.json"),
        "fk": _read_optional("fk.json"),
        "dynamics": _read_optional("dynamics.json"),
        "backend_options": _read_optional("backend_options.json") or {},
        "urdf_path": urdf_file if urdf_file.is_file() else None,
    }


def _classify_refusal(reason: str) -> str:
    low = reason.lower().replace("-", " ")
    if "fixed_sim_joints" in low or "configured as fixed/simulated" in low:
        return "fixed_sim_joints"
    if "joint_bounds" in low:
        return "joint_bounds"
    if "self collision" in low or "collision" in low:
        return "self_collision"
    if "preparation horizon" in low:
        return "horizon"
    if "workspace" in low:
        return "workspace"
    if "ik target unreachable" in low or "ik" in low:
        return "ik"
    if "acceleration limit" in low or "velocity limit" in low:
        return "rate_limit"
    if "joint limit" in low or "joint soft limit" in low:
        return "joint_limit"
    if "micro_dynamics" in low or "sag_compensation" in low or "dynamics" in low:
        return "dynamics"
    return "refusal"


class StationShadowContext:
    """Offline RAX ``Context`` backed by a captured station snapshot and optional native Pinocchio model."""

    def __init__(
        self,
        snapshot: Mapping[str, Any],
        *,
        workspace: Path,
        native_model: NativeAgentModel | None = None,
        allow_simulated_motion: bool = False,
        arm_soft_margin_rad: float = DEFAULT_ARM_SOFT_MARGIN_RAD,
        overshoot_tolerance_rad: float = DEFAULT_OVERSHOOT_TOL_RAD,
    ) -> None:
        self.snapshot = snapshot
        self.root = Path(snapshot["root"])
        self.workspace = Path(workspace)
        self.native_model = native_model
        self.allow_simulated_motion = bool(allow_simulated_motion)
        self.arm_soft_margin_rad = float(arm_soft_margin_rad)
        self.overshoot_tolerance_rad = float(overshoot_tolerance_rad)

        self.capabilities = copy.deepcopy(snapshot["capabilities"])
        arm_directions(self.capabilities.get("model", {}))
        self.status = copy.deepcopy(snapshot["status"])
        self.observation = copy.deepcopy(snapshot["observation"])
        self.fk_snapshot = copy.deepcopy(snapshot.get("fk") or {})
        self.dynamics_snapshot = copy.deepcopy(snapshot.get("dynamics") or {})
        self.backend_options = copy.deepcopy(snapshot.get("backend_options") or {})

        cameras = self.observation.get("cameras", {})
        if any(isinstance(cam, dict) and "fk_joint_map" in cam for cam in cameras.values()):
            raise ValueError("Station replay does not support legacy wrist joint maps")

        # Merge fixed_sim_joints & joint_bounds from capabilities + backend_options into StationProfile.
        fixed_joints = sorted(
            {
                *(self.capabilities.get("fixed_sim_joints") or ()),
                *(self.backend_options.get("fixed_sim_joints") or ()),
            }
        )
        if fixed_joints:
            self.capabilities["fixed_sim_joints"] = fixed_joints
        joint_bounds = dict(self.capabilities.get("joint_bounds") or {})
        joint_bounds.update(self.backend_options.get("joint_bounds") or {})
        if joint_bounds:
            self.capabilities["joint_bounds"] = joint_bounds

        opts = EvoOptions(
            {
                **self.backend_options,
                **({"fixed_sim_joints": list(fixed_joints)} if fixed_joints else {}),
                **(
                    {"joint_bounds": {k: [float(v[0]), float(v[1])] for k, v in joint_bounds.items()}}
                    if joint_bounds
                    else {}
                ),
            }
        )
        self.station_profile = StationProfile(opts)
        # Station snapshots contain the already-filtered tool descriptions.
        # Rehydrate only advertised names so optional dynamics tools survive
        # a second profile pass. A missing measurement still fails the probe.
        if "tools" in self.capabilities:
            self.capabilities["tools"] = [
                t["name"] if isinstance(t, dict) and "name" in t and "inputSchema" not in t else t
                for t in self.capabilities["tools"]
            ]
        self.station_profile.apply_capabilities(self.capabilities)

        # Mutable simulated state for optional shadow-execute progression.
        state = self.status.setdefault("state", {})
        self.positions: dict[str, float] = {
            str(k): float(v)
            for k, v in (state.get("positions") or {}).items()
            if isinstance(v, (int, float)) and math.isfinite(float(v))
        }
        self.retained_grips: dict[str, float] = dict(self.status.get("retained_grips") or {})
        self.workspace_min = self._extract_vec3(
            (self.capabilities.get("workspace") or {}).get("min"),
            default=[-2.0, -2.0, -2.0],
        )
        self.workspace_max = self._extract_vec3(
            (self.capabilities.get("workspace") or {}).get("max"),
            default=[2.0, 2.0, 2.0],
        )
        self.joint_limits: dict[str, dict[str, float]] = self._extract_joint_limits()

        # Shadow run telemetry & findings.
        self.tool_counts: Counter[str] = Counter()
        self.previews: list[dict[str, Any]] = []
        self.ik_checks: list[dict[str, Any]] = []
        self.issues: list[dict[str, Any]] = []
        self._action_seq = 0
        self._actions: dict[str, dict[str, Any]] = {}

        # Materialize snapshot frames once under workspace/runtime/shadow_obs/.
        self._frame_dir = self.workspace / "runtime" / "shadow_obs"
        self._frame_dir.mkdir(parents=True, exist_ok=True)
        self._frame_rel_paths: dict[str, dict[str, str]] = {}
        for cam_name, cam_meta in (self.observation.get("cameras") or {}).items():
            if not isinstance(cam_meta, Mapping):
                continue
            rels: dict[str, str] = {}
            raw_rgb = cam_meta.get("path") or cam_meta.get("rgb_path")
            src_rgb = (self.root / raw_rgb) if isinstance(raw_rgb, str) else (self.root / f"{cam_name}.jpg")
            if src_rgb.is_file():
                dst_rgb = self._frame_dir / src_rgb.name
                if not dst_rgb.exists():
                    shutil.copy2(src_rgb, dst_rgb)
                rels["path"] = str(dst_rgb.relative_to(self.workspace))
            raw_dep = cam_meta.get("depth_path")
            src_dep = (self.root / raw_dep) if isinstance(raw_dep, str) else (self.root / f"{cam_name}_depth.png")
            if src_dep.is_file():
                dst_dep = self._frame_dir / src_dep.name
                if not dst_dep.exists():
                    shutil.copy2(src_dep, dst_dep)
                rels["depth_path"] = str(dst_dep.relative_to(self.workspace))
            self._frame_rel_paths[cam_name] = rels

    @staticmethod
    def _extract_vec3(raw: Any, *, default: list[float]) -> list[float]:
        if isinstance(raw, Sequence) and len(raw) == 3 and all(isinstance(v, (int, float)) for v in raw):
            return [float(v) for v in raw]
        return list(default)

    def _extract_joint_limits(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        raw = self.capabilities.get("joint_limits")
        if isinstance(raw, Mapping):
            for name, spec in raw.items():
                if isinstance(spec, Mapping):
                    entry: dict[str, float] = {}
                    for k in ("min", "max", "lower", "upper", "velocity", "acceleration"):
                        val = spec.get(k)
                        if isinstance(val, (int, float)) and math.isfinite(float(val)):
                            entry[k] = float(val)
                    if entry:
                        out[str(name)] = entry
        if self.native_model is not None:
            desc_limits = (self.native_model.description.get("limits") or {})
            for name, spec in desc_limits.items():
                if isinstance(spec, Mapping):
                    dst = out.setdefault(str(name), {})
                    for k in ("lower", "upper", "min", "max", "velocity"):
                        val = spec.get(k)
                        if k not in dst and isinstance(val, (int, float)) and math.isfinite(float(val)):
                            dst[k] = float(val)
        return out

    def _record_issue(self, category: str, tool: str, message: str, **extra: Any) -> None:
        self.issues.append({"category": category, "tool": tool, "message": message, **extra})

    def _check_station_profile(self, tool: str, arguments: Mapping[str, Any]) -> None:
        try:
            self.station_profile.check(tool, dict(arguments))
        except EvoRefused as exc:
            msg = str(exc)
            self._record_issue(_classify_refusal(msg), tool, msg)
            raise _refused(msg) from exc

    def _check_pose_workspace(self, label: str, pose: Mapping[str, Any]) -> None:
        pos = pose.get("position")
        if not isinstance(pos, Sequence) or len(pos) != 3:
            raise _refused(f"invalid pose position for {label}")
        for axis_idx, axis in enumerate(("x", "y", "z")):
            val = float(pos[axis_idx])
            lo, hi = self.workspace_min[axis_idx], self.workspace_max[axis_idx]
            if val < lo - 1e-4 or val > hi + 1e-4:
                raise _refused(
                    f"workspace limit: {label} {axis}={val:.4f} outside [{lo:.4f}, {hi:.4f}]"
                )

    def _check_joint_targets_and_horizon(
        self,
        targets: Mapping[str, float],
        *,
        speed_scale: float = 1.0,
        duration_s: float | None = None,
        start: Mapping[str, float] | None = None,
    ) -> float:
        scale = float(np.clip(speed_scale, 1e-3, 1.0))
        max_dur = 0.0
        for name, raw_goal in targets.items():
            goal = float(raw_goal)
            lim = self.joint_limits.get(name) or {}
            lo = lim.get("lower", lim.get("min"))
            hi = lim.get("upper", lim.get("max"))
            if lo is not None and hi is not None:
                if goal < lo - self.overshoot_tolerance_rad or goal > hi + self.overshoot_tolerance_rad:
                    raise _refused(f"joint limit: {name}={goal:.4f} outside [{lo:.4f}, {hi:.4f}]")
            cur = (self.positions if start is None else start).get(name)
            vel = lim.get("velocity")
            if cur is not None and vel is not None and vel > 0.0:
                dq = abs(goal - cur)
                acc = lim.get("acceleration", vel * 4.0)
                v_eff = vel * scale
                a_eff = acc * scale
                t_ramp = min(v_eff / max(a_eff, 1e-6), 2.0)
                est = (dq / v_eff + t_ramp) if dq > 1e-6 else 0.1
                max_dur = max(max_dur, est)
        est_dur = float(duration_s) if duration_s is not None else max(0.1, max_dur)
        if duration_s is not None and max_dur > float(duration_s) + 0.05:
            raise _refused(
                f"path velocity limit: requested duration_s={duration_s:.2f} < min_duration_s >= {max_dur:.2f}"
            )
        if est_dur > MAX_HORIZON_S:
            raise _refused(
                f"trajectory exceeds preparation horizon (estimated {est_dur:.2f}s > {MAX_HORIZON_S:.1f}s)"
            )
        return est_dur

    def _handle_observe(self) -> dict[str, Any]:
        # A repeated read of one frozen frame cannot prove a settled scene.
        obs = copy.deepcopy(self.observation)
        for cam_name, cam in (obs.get("cameras") or {}).items():
            if not isinstance(cam, dict):
                continue
            rels = self._frame_rel_paths.get(cam_name, {})
            if "path" in rels:
                cam["path"] = rels["path"]
            if "depth_path" in rels:
                cam["depth_path"] = rels["depth_path"]
        return obs

    def _handle_fk(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        links = list(kwargs.get("links") or ("left_palm", "right_palm", "carriage_link"))
        joints = dict(self.positions)
        if isinstance(kwargs.get("joints"), Mapping):
            joints.update({str(k): float(v) for k, v in kwargs["joints"].items()})
        if self.native_model is not None:
            return self.native_model.call(
                "fk",
                {
                    "joints": joints,
                    "recovery_start": self.positions,
                    "links": links,
                    "overshoot_tolerance_rad": self.overshoot_tolerance_rad,
                },
            )
        poses = (self.fk_snapshot.get("poses") or {})
        out_poses: dict[str, Any] = {}
        for link in links:
            if link in poses:
                out_poses[link] = copy.deepcopy(poses[link])
            elif link in ("left_palm", "right_palm"):
                y_sign = 0.22 if link == "left_palm" else -0.22
                out_poses[link] = {
                    "position": [0.42, y_sign, 0.85],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                }
            elif link == "carriage_link":
                out_poses[link] = {
                    "position": [0.0, 0.0, float(joints.get("carriage_joint", 0.3))],
                    "quaternion_xyzw": [0.0, 0.0, 0.0, 1.0],
                }
            else:
                raise _refused(f"unknown frame: {link}")
        return {"frame": "base_link", "poses": out_poses}

    def _handle_ik(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        frame = str(kwargs.get("frame", "base_link"))
        left = kwargs.get("left")
        right = kwargs.get("right")
        if left is not None:
            self._check_pose_workspace("left_palm", left)
        if right is not None:
            self._check_pose_workspace("right_palm", right)
        joints = dict(self.positions)
        if isinstance(kwargs.get("joints"), Mapping):
            joints.update({str(k): float(v) for k, v in kwargs["joints"].items()})
        max_candidates = int(kwargs.get("max_candidates", 1) or 1)
        joint_margin = float(kwargs.get("joint_margin_rad", self.arm_soft_margin_rad))
        seed_joints = kwargs.get("seed_joints") if isinstance(kwargs.get("seed_joints"), Mapping) else None
        joint_bounds = kwargs.get("joint_bounds") if isinstance(kwargs.get("joint_bounds"), Mapping) else None
        try:
            if self.native_model is not None:
                payload: dict[str, Any] = {
                    "joints": joints,
                    "recovery_start": self.positions,
                    "frame": frame,
                    "left": left,
                    "right": right,
                    "precise": bool(kwargs.get("precise", False)),
                    "overshoot_tolerance_rad": self.overshoot_tolerance_rad,
                    "joint_margin_rad": joint_margin,
                }
                if max_candidates > 1:
                    payload["max_candidates"] = max_candidates
                if seed_joints:
                    payload["seed_joints"] = {str(k): float(v) for k, v in seed_joints.items()}
                if joint_bounds:
                    payload["joint_bounds"] = {
                        str(k): [float(b[0]), float(b[1])] for k, b in joint_bounds.items()
                    }
                reply = self.native_model.call("ik", payload)
            else:
                arm_q = {k: v for k, v in joints.items() if k.startswith(("left_joint", "right_joint"))}
                if seed_joints:
                    for k, v in seed_joints.items():
                        if k in arm_q:
                            arm_q[k] = float(v)
                reply = {
                    "joints": arm_q,
                    "min_limit_margin_rad": 0.15,
                    "tightest_joint": "left_joint4",
                    "distance_from_current_rad": 0.0,
                    "gravity_torque_norm_nm": 0.0,
                    "max_gravity_torque_nm": 0.0,
                    "shadow_kinematic_approximation": True,
                }
                if max_candidates > 1:
                    reply["candidates"] = [{
                        "joints": dict(arm_q),
                        "min_limit_margin_rad": 0.15,
                        "tightest_joint": "left_joint4",
                        "distance_from_current_rad": 0.0,
                        "gravity_torque_norm_nm": 0.0,
                        "max_gravity_torque_nm": 0.0,
                        "seed_label": "primary",
                    }]
            self.ik_checks.append({"ok": True, "frame": frame})
            return reply
        except RuntimeError as exc:
            msg = str(exc)
            self.ik_checks.append({"ok": False, "frame": frame, "reason": msg})
            self._record_issue(_classify_refusal(msg), "evo_ik", msg)
            raise

    def _validate_native_joint_segment(
        self,
        start_q: Mapping[str, float],
        goal_q: Mapping[str, float],
        *,
        samples: int = 12,
    ) -> None:
        if self.native_model is None:
            return
        prev = dict(start_q)
        for i in range(1, samples + 1):
            frac = float(i) / float(samples)
            q = dict(start_q)
            for name, target in goal_q.items():
                if name in start_q:
                    q[name] = float(start_q[name]) + frac * (float(target) - float(start_q[name]))
                else:
                    q[name] = float(target)
            self.native_model.call(
                "check",
                {
                    "joints": q,
                    "recovery_start": dict(start_q),
                    "previous_joints": prev,
                    "workspace_min": self.workspace_min,
                    "workspace_max": self.workspace_max,
                    "arm_soft_margin_rad": self.arm_soft_margin_rad,
                    "overshoot_tolerance_rad": self.overshoot_tolerance_rad,
                },
            )
            prev = q

    def _validate_action(
        self,
        kind: str,
        action: Mapping[str, Any],
        *,
        points_out: list[dict[str, Any]] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Validate an Evo action against snapshot constraints (and optional native Pinocchio model)."""
        tool_name = kind if kind.startswith("evo_") else f"evo_{kind}"
        self._check_station_profile(tool_name, action)
        clean_kind = kind.removeprefix("evo_")

        def _record_point(q_map: Mapping[str, float]) -> None:
            if points_out is not None:
                pos = {str(k): float(v) for k, v in q_map.items()}
                points_out.append({"positions": pos, "velocities": {k: 0.0 for k in pos}})

        _record_point(self.positions)

        if clean_kind in ("move_body", "move_joints"):
            targets = action.get("targets") or {}
            if not isinstance(targets, Mapping) or not targets:
                raise _refused(f"{clean_kind} requires non-empty targets")
            dur = self._check_joint_targets_and_horizon(
                targets,
                speed_scale=float(action.get("speed_scale", 1.0) or 1.0),
                duration_s=action.get("duration_s"),
            )
            merged = dict(self.positions)
            merged.update({str(k): float(v) for k, v in targets.items()})
            self._validate_native_joint_segment(self.positions, merged)
            _record_point(merged)
            return dur, merged

        if clean_kind == "set_grip":
            side = str(action.get("side", ""))
            pos = float(action["position_rad"])
            sides = ("left", "right") if side == "both" else (side,)
            targets = {f"{s}_finger_joint1": pos for s in sides}
            dur = self._check_joint_targets_and_horizon(targets, speed_scale=1.0)
            merged = dict(self.positions)
            merged.update(targets)
            _record_point(merged)
            return dur, merged

        if clean_kind in ("move_pair", "follow_path"):
            waypoints = list(action.get("waypoints") or ())
            if not waypoints or len(waypoints) > MAX_WAYPOINTS:
                raise _refused(f"path needs 1..={MAX_WAYPOINTS} waypoints")
            frame = str(action.get("frame", "base_link"))
            total_dur = 0.0
            cur_q = dict(self.positions)
            for wp in waypoints:
                if clean_kind == "move_pair":
                    mid = np.asarray(wp["midpoint"], dtype=np.float64).reshape(3)
                    sep = np.asarray(wp["separation"], dtype=np.float64).reshape(3)
                    if float(np.linalg.norm(sep)) <= 1e-4:
                        raise _refused("pair separation must be nonzero")
                    left_pose = {
                        "position": [float(v) for v in (mid + 0.5 * sep)],
                        "quaternion_xyzw": [float(v) for v in wp["left_quaternion_xyzw"]],
                    }
                    right_pose = {
                        "position": [float(v) for v in (mid - 0.5 * sep)],
                        "quaternion_xyzw": [float(v) for v in wp["right_quaternion_xyzw"]],
                    }
                else:
                    left_pose = wp.get("left")
                    right_pose = wp.get("right")
                if left_pose is not None:
                    self._check_pose_workspace("left_palm", left_pose)
                if right_pose is not None:
                    self._check_pose_workspace("right_palm", right_pose)

                wp_scale = float(wp.get("speed_scale", action.get("speed_scale", 1.0)) or 1.0)
                wp_dur = wp.get("duration_s")
                if self.native_model is not None:
                    ik_reply = self.native_model.call(
                        "ik",
                        {
                            "joints": cur_q,
                            "recovery_start": self.positions,
                            "frame": frame,
                            "left": left_pose,
                            "right": right_pose,
                            "precise": True,
                            "overshoot_tolerance_rad": self.overshoot_tolerance_rad,
                            "joint_margin_rad": self.arm_soft_margin_rad,
                        },
                    )
                    next_q = dict(cur_q)
                    next_q.update({str(k): float(v) for k, v in (ik_reply.get("joints") or {}).items()})
                    if wp.get("carriage_position_m") is not None:
                        next_q["carriage_joint"] = float(wp["carriage_position_m"])
                    seg_dur = self._check_joint_targets_and_horizon(
                        {k: next_q[k] for k in next_q if k in cur_q and abs(next_q[k] - cur_q[k]) > 1e-6}
                        or next_q,
                        speed_scale=wp_scale,
                        duration_s=wp_dur, start=cur_q,
                    )
                    self._validate_native_joint_segment(cur_q, next_q, samples=6)
                    cur_q = next_q
                    _record_point(cur_q)
                else:
                    seg_dur = float(wp_dur) if wp_dur is not None else max(0.4, 0.8 / max(wp_scale, 0.1))
                    _record_point(cur_q)
                total_dur += seg_dur
            if total_dur > MAX_HORIZON_S:
                raise _refused(
                    f"trajectory exceeds preparation horizon (estimated {total_dur:.2f}s > {MAX_HORIZON_S:.1f}s)"
                )
            return total_dur, cur_q

        if clean_kind == "move_eef":
            for side in ("left", "right"):
                if action.get(side) is not None:
                    self._check_pose_workspace(f"{side}_palm", action[side])
            _record_point(self.positions)
            return 1.0, dict(self.positions)

        _record_point(self.positions)
        return 0.5, dict(self.positions)

    def _handle_preview(self, kwargs: Mapping[str, Any]) -> dict[str, Any]:
        action = kwargs.get("action")
        if not isinstance(action, Mapping) or not isinstance(action.get("kind"), str):
            raise _refused("evo_preview requires action.kind")
        kind = action["kind"]
        include_trajectory = bool(kwargs.get("include_trajectory", False))
        points: list[dict[str, Any]] = []
        try:
            dur, _ = self._validate_action(kind, action, points_out=points)
            dur_r = round(dur, 3)
            rec = {"kind": kind, "valid": True, "duration_s": dur_r}
            self.previews.append(rec)
            out_points = points if include_trajectory or len(points) <= 2 else [points[0], points[-1]]
            return {
                **rec,
                "plan": {
                    "points": out_points,
                    "point_count": len(points),
                    "duration_s": dur_r,
                },
            }
        except RuntimeError as exc:
            msg = str(exc)
            self.previews.append({"kind": kind, "valid": False, "reason": msg})
            self._record_issue(_classify_refusal(msg), "evo_preview", msg, action_kind=kind)
            raise

    def value(self, tool: str, **kwargs: Any) -> dict[str, Any]:
        self.tool_counts[tool] += 1
        if tool == "evo_capabilities":
            return copy.deepcopy(self.capabilities)
        if tool == "evo_status":
            st = copy.deepcopy(self.status)
            st.setdefault("state", {})["positions"] = copy.deepcopy(self.positions)
            st["retained_grips"] = copy.deepcopy(self.retained_grips)
            return st
        if tool == "evo_observe":
            return self._handle_observe()
        if tool == "evo_fk":
            return self._handle_fk(kwargs)
        if tool == "evo_ik":
            return self._handle_ik(kwargs)
        if tool == "evo_preview":
            return self._handle_preview(kwargs)
        if tool == "evo_dynamics":
            side = str(kwargs.get("side", "left"))
            if side in self.dynamics_snapshot:
                return copy.deepcopy(self.dynamics_snapshot[side])
            return {
                "frame": "base_link",
                "side": side,
                "micro_dynamics": {"error": "unavailable_in_station_snapshot"},
            }
        if tool == "evo_set_impedance":
            self._check_station_profile(tool, kwargs)
            return {"ok": True, "shadow": True}
        if tool == "evo_action_status":
            aid = str(kwargs.get("action_id", ""))
            return copy.deepcopy(
                self._actions.get(aid, {"action_id": aid, "state": "succeeded", "physical_stop_verified": True})
            )
        if tool in ("evo_move_body", "evo_move_joints", "evo_move_pair", "evo_follow_path", "evo_set_grip", "evo_hold"):
            if not self.allow_simulated_motion:
                msg = f"Shadow check is dry-run only; policy unexpectedly attempted live {tool}"
                self._record_issue("unexpected_motion", tool, msg)
                raise _refused(msg)
            dur, next_q = self._validate_action(tool, kwargs)
            self.positions.update(next_q)
            if tool == "evo_set_grip":
                side = str(kwargs.get("side", ""))
                sides = ("left", "right") if side == "both" else (side,)
                for s in sides:
                    jname = f"{s}_finger_joint1"
                    if kwargs.get("retain"):
                        self.retained_grips[jname] = float(kwargs["position_rad"])
                    else:
                        self.retained_grips.pop(jname, None)
            self._action_seq += 1
            aid = f"shadow-{self._action_seq}"
            self._actions[aid] = {
                "action_id": aid,
                "state": "succeeded",
                "physical_stop_verified": True,
                "duration_s": round(dur, 3),
            }
            return {"action_id": aid, "state": "accepted"}
        raise _refused(f"Unsupported shadow tool: {tool}")

    def call(self, tool: str, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, "value": self.value(tool, **kwargs)}

    def close(self) -> None:
        return None

    def __enter__(self) -> StationShadowContext:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _summarize_station_constraints(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    caps = snapshot["capabilities"]
    status = snapshot["status"]
    obs = snapshot["observation"]
    backend_opts = snapshot.get("backend_options") or {}
    cams = obs.get("cameras") or {}
    calibrated = sorted(k for k, v in cams.items() if isinstance(v, Mapping) and v.get("geometry_validated"))
    with_depth = sorted(k for k, v in cams.items() if isinstance(v, Mapping) and v.get("depth_available"))
    fixed = sorted({*(caps.get("fixed_sim_joints") or ()), *(backend_opts.get("fixed_sim_joints") or ())})
    limits = caps.get("joint_limits") or {}
    arm_vels = [
        float(spec["velocity"])
        for name, spec in limits.items()
        if isinstance(spec, Mapping)
        and isinstance(spec.get("velocity"), (int, float))
        and str(name).startswith(("left_joint", "right_joint"))
    ]
    positions = (status.get("state") or {}).get("positions") or {}
    return {
        "robot": caps.get("robot"),
        "simulated": caps.get("simulated"),
        "cameras": sorted(cams),
        "calibrated_cameras": calibrated,
        "depth_cameras": with_depth,
        "fixed_sim_joints": fixed,
        "min_arm_velocity_rad_s": min(arm_vels) if arm_vels else None,
        "carriage_joint_m": positions.get("carriage_joint"),
        "workspace": caps.get("workspace"),
    }


def run_station_shadow_check(
    bundle_path: str | Path,
    snapshot_dir: str | Path,
    *,
    agent_model_lib: str | Path | None = None,
    urdf_path: str | Path | None = None,
    packages: Sequence[str | Path] = (),
    allowed_collision_pairs: Sequence[Sequence[str]] = (),
    execute: bool = False,
    parameters_override: Mapping[str, Any] | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Replay a ``PolicyBundle`` offline against a captured ``rax.station-snapshot/1`` directory."""
    t0 = time.perf_counter()
    bundle, entrypoint = load_policy(bundle_path)
    snapshot = load_station_snapshot(snapshot_dir)

    resolved_urdf = Path(urdf_path).expanduser().resolve() if urdf_path is not None else snapshot.get("urdf_path")
    native_model: NativeAgentModel | None = None
    if agent_model_lib is not None:
        if resolved_urdf is None:
            raise ValueError("--agent-model-lib requires --urdf (or robot.urdf inside the snapshot directory)")
        native_model = NativeAgentModel(
            agent_model_lib,
            resolved_urdf,
            packages=packages,
            allowed_collision_pairs=allowed_collision_pairs,
            recorded_model=snapshot["capabilities"].get("model", {}),
        )

    params = copy.deepcopy(bundle.parameters)
    if parameters_override:
        params.update(copy.deepcopy(dict(parameters_override)))

    try:
        reject_joint_overrides(params)
        with tempfile.TemporaryDirectory(prefix="rax-shadow-") as tmp:
            ws = Path(tmp) / "agent-workspace"
            ws.mkdir(parents=True, exist_ok=True)
            out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else (Path(tmp) / "out")
            out_dir.mkdir(parents=True, exist_ok=True)
            ctx = StationShadowContext(
                snapshot,
                workspace=ws,
                native_model=native_model,
                allow_simulated_motion=execute,
            )
            error_text = ""
            res_dict: dict[str, Any] | None = None
            try:
                res = entrypoint(
                    ctx,
                    params,
                    execute=execute,
                    workspace=ws,
                    output_dir=out_dir,
                    bundle=bundle,
                )
                if hasattr(res, "to_dict"):
                    res_dict = res.to_dict()
                elif isinstance(res, Mapping):
                    res_dict = dict(res)
                else:
                    res_dict = {"ok": bool(res), "step": "unknown", "why": ""}
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                ctx._record_issue(_classify_refusal(error_text), "policy_entrypoint", error_text)
                res_dict = {"ok": False, "step": "exception", "why": error_text}

            if res_dict is not None and not res_dict.get("ok"):
                why = str(res_dict.get("why") or error_text or "policy_failed")
                if not any(i.get("message") == why for i in ctx.issues):
                    ctx._record_issue("policy_failure", "policy_entrypoint", why)

            ok = bool(res_dict and res_dict.get("ok") is True and not error_text)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "schema": SHADOW_CHECK_SCHEMA,
                "ok": ok,
                "elapsed_ms": elapsed_ms,
                "bundle_dir": str(bundle.bundle_dir),
                "bundle_hash": bundle.content_hash(),
                "snapshot_dir": str(snapshot["root"]),
                "native_model_used": native_model is not None,
                "execute": bool(execute),
                "station_constraints": _summarize_station_constraints(snapshot),
                "result": res_dict,
                "issues": list(ctx.issues),
                "previews": list(ctx.previews),
                "ik_checks": list(ctx.ik_checks),
                "tool_counts": dict(ctx.tool_counts),
            }
    finally:
        if native_model is not None:
            native_model.close()


def format_shadow_report(report: Mapping[str, Any]) -> str:
    status = "PASS" if report.get("ok") else "FAIL"
    sc = report.get("station_constraints") or {}
    res = report.get("result") or {}
    lines = [
        f"RAX STATION SHADOW CHECK: {status}  "
        f"(native_model={report.get('native_model_used')} execute={report.get('execute')} "
        f"in {report.get('elapsed_ms', 0.0):.1f} ms)",
        "-" * 76,
        f"Bundle:      {report.get('bundle_dir')}",
        f"Snapshot:    {report.get('snapshot_dir')}",
        f"Cameras:     calibrated={sc.get('calibrated_cameras')} depth={sc.get('depth_cameras')}",
        f"Constraints: fixed_sim_joints={sc.get('fixed_sim_joints')} "
        f"min_arm_vel={sc.get('min_arm_velocity_rad_s')} carriage={sc.get('carriage_joint_m')}",
        f"Outcome:     step={res.get('step')} ok={res.get('ok')} why={res.get('why', '')!r}",
        f"Checks:      previews={len(report.get('previews') or ())} "
        f"ik={len(report.get('ik_checks') or ())} issues={len(report.get('issues') or ())}",
    ]
    for issue in report.get("issues") or ():
        lines.append(f"  - [{issue.get('category')}] ({issue.get('tool')}) {issue.get('message')}")
    return "\n".join(lines)


def build_cli_parser(prog: str = "python -m rax.harness.shadow_check") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Replay a PolicyBundle offline against a captured rax.station-snapshot/1 directory.",
    )
    parser.add_argument("bundle", type=Path, help="PolicyBundle directory or policy.json")
    parser.add_argument("--snapshot", type=Path, required=True, help="Station snapshot directory from scripts/rax health --snapshot-dir")
    parser.add_argument("--agent-model-lib", type=Path, help="Optional path to native libevo_agent_model.so")
    parser.add_argument("--urdf", type=Path, help="Optional URDF path (defaults to <snapshot>/robot.urdf)")
    parser.add_argument("--packages", type=Path, nargs="*", default=(), help="Optional ROS package roots for URDF mesh loading")
    parser.add_argument("--allowed-collisions", type=Path, help="Optional JSON list of [link_a, link_b] allowed collision pairs")
    parser.add_argument("--execute", action="store_true", help="Simulate state progression across actions instead of preview-only dry run")
    parser.add_argument("--output-dir", type=Path, help="Optional directory to persist trace.json and shadow diagnostics")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    return parser


def main(argv: Sequence[str] | None = None, *, prog: str = "python -m rax.harness.shadow_check") -> int:
    parser = build_cli_parser(prog=prog)
    args = parser.parse_args(list(argv) if argv is not None else None)
    allowed_pairs: list[list[str]] = []
    if args.allowed_collisions is not None:
        raw_pairs = json.loads(args.allowed_collisions.read_text(encoding="utf-8"))
        if isinstance(raw_pairs, list):
            allowed_pairs = [list(p) for p in raw_pairs if isinstance(p, (list, tuple)) and len(p) == 2]
    try:
        report = run_station_shadow_check(
            args.bundle,
            args.snapshot,
            agent_model_lib=args.agent_model_lib,
            urdf_path=args.urdf,
            packages=args.packages,
            allowed_collision_pairs=allowed_pairs,
            execute=args.execute,
            output_dir=args.output_dir,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        err = {"schema": SHADOW_CHECK_SCHEMA, "ok": False, "error": str(exc)}
        if args.json:
            print(json.dumps(err, indent=2, sort_keys=True))
        else:
            print(f"RAX STATION SHADOW CHECK: FAIL\nError: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(format_shadow_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
