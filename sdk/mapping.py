"""Live room-mapping and autonomous obstacle-avoiding exploration helpers.

All robot sensing, planning, motion, and export calls pass exclusively through
the RAX MCP tool interface (`rax_map_*`, `evo_*`) over `RAX_MCP_SOCKET`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
import json
import math
import time
from typing import Any, Callable

import numpy as np

from .evo import Evo, EvoActionFailed, _validate_timeout
from .geometry import as_vector, is_finite_number
from .runtime import Context


class MappingError(RuntimeError):
    """A room-mapping precondition or postcondition was not satisfied."""

    def __init__(self, reason: str, evidence: tuple[dict[str, Any], ...] = ()):
        super().__init__(reason)
        self.evidence = list(evidence)


@dataclass(frozen=True)
class MoveOutcome:
    """Result of one obstacle-checked mapping base move."""

    state: str
    action_id: str | None = None
    physical_stop_verified: bool = True
    pose: tuple[float, float, float] | None = None
    distance_m: float = 0.0
    angle_rad: float = 0.0
    block: dict[str, Any] | None = None
    map_result: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _finite_vec(value: Any, size: int, name: str) -> list[float]:
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise ValueError(f"{name} must have {size} numbers")
    try:
        return as_vector(value, size).tolist()
    except ValueError as exc:
        raise ValueError(f"{name} must contain {size} finite numbers") from exc


class _Limit(Exception):
    pass


@dataclass
class _MotionBudget:
    deadline: float
    distance_limit: float
    distance: float = 0.0

    def remaining(self, requested: float = 0.0) -> dict[str, float]:
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise _Limit("max_duration")
        meters = self.distance_limit - self.distance
        if meters <= 0 or requested > meters:
            raise _Limit("max_distance")
        return {"max_distance_m": meters, "max_duration_s": seconds}

    def record(self, outcome: MoveOutcome) -> None:
        if "map_result_error" in outcome.raw:
            raise MappingError(f"cannot measure travel after braking: {outcome.raw['map_result_error']}")
        self.distance += outcome.distance_m
        kind = (outcome.block or {}).get("kind")
        if kind in ("max_duration", "max_distance"):
            raise _Limit(kind)


class RoomMap:
    """Thin client over the RAX room-mapping MCP tools (`rax_map_*`)."""

    def __init__(self, context: Context | None = None, *, cancelled: Callable[[], bool] | None = None):
        self.context = context or Context()
        self._owns_context = context is None
        self.evo = Evo(self.context)
        self.cancelled = cancelled or (lambda: False)
        self.capabilities = self.context.value("evo_capabilities")
        mapping = self.capabilities.get("mapping", {})
        if not mapping.get("configured") or not isinstance(mapping.get("settings"), dict):
            raise MappingError("live room mapping is not configured on this station profile")
        allowed = self.capabilities.get("allowed_actions")
        if isinstance(allowed, list) and "drive" not in allowed:
            raise MappingError(f"room mapping requires 'drive' in allowed_actions (got {allowed})")
        self.settings: dict[str, Any] = mapping["settings"]
        self.evidence: list[dict[str, Any]] = []

    def check_ready(self, *, require_armed: bool = True, include_png: bool = False) -> dict[str, Any]:
        """Verify station status and live mapping sensor freshness before commanding motion."""
        self._check_cancel()
        status = self.context.value("evo_status")
        issues: list[str] = []
        if require_armed and status.get("armed") is not True:
            issues.append("robot is not armed")
        if status.get("feedback_fresh") is not True:
            issues.append("feedback_fresh is not true")
        if status.get("recording") is not True:
            issues.append("recording is not active")
        if status.get("motion_blocked") is True:
            issues.append("motion_blocked is latched true; restart Evo")
        state_obj = status.get("state")
        fault = state_obj.get("fault") if isinstance(state_obj, dict) else None
        if fault is not None:
            issues.append(f"robot fault active: {fault}")
        map_state = self.state(include_png=include_png)
        if map_state.get("sensors_fresh") is not True:
            issues.append("mapping sensors are not fresh")
        if issues:
            raise MappingError("; ".join(issues), tuple(self.evidence))
        return {"ok": True, "status": status, "state": map_state}

    def __enter__(self) -> RoomMap:
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._owns_context:
            self.context.close()

    def _check_cancel(self) -> None:
        if self.cancelled():
            raise MappingError("cancelled", tuple(self.evidence))

    def state(
        self,
        *,
        include_png: bool = False,
        planned_path: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
    ) -> dict[str, Any]:
        self._check_cancel()
        args: dict[str, Any] = {}
        if include_png:
            args["include_png"] = True
        if planned_path is not None:
            args["planned_path"] = [_finite_vec(p, 2, "planned_path item") for p in planned_path]
        return self.context.value("rax_map_state", **args)

    def safety_status(self) -> dict[str, Any]:
        """Summarize live sensor freshness, human/pet semantic detections, and Safe-SAGE field status."""
        st = self.state()
        raw_semantic = st.get("semantic")
        raw_safe_sage = st.get("safe_sage")
        semantic: dict[str, Any] = raw_semantic if isinstance(raw_semantic, dict) else {}
        safe_sage: dict[str, Any] = raw_safe_sage if isinstance(raw_safe_sage, dict) else {}
        return {
            "sensors_fresh": bool(st.get("sensors_fresh")),
            "detector_configured": bool(semantic.get("configured", False)),
            "detector_fresh": bool(semantic.get("detector_fresh", True)),
            "speed_cap_mps": semantic.get("speed_cap_mps"),
            "active_humans_pets": list(semantic.get("active_humans_pets") or []),
            "safe_sage_available": bool(safe_sage.get("available", False)),
            "h_robot": safe_sage.get("h_robot"),
            "min_clearance_m": safe_sage.get("min_clearance_m"),
            "solve_ms": safe_sage.get("solve_ms"),
        }

    def plan(
        self,
        *,
        goal: list[float] | tuple[float, float] | None = None,
        frontier_id: str | None = None,
    ) -> dict[str, Any]:
        self._check_cancel()
        if (goal is None) == (frontier_id is None):
            raise ValueError("specify exactly one of goal=[x, y] or frontier_id")
        if goal is not None:
            return self.context.value("rax_map_plan", goal=_finite_vec(goal, 2, "goal"))
        return self.context.value("rax_map_plan", frontier_id=str(frontier_id))

    def _goal_args(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
    ) -> dict[str, Any]:
        modes = sum(x is not None for x in (delta, waypoints, velocity))
        if modes != 1:
            raise ValueError(
                "specify exactly one of delta=[dx, dy, yaw], waypoints=[[x, y], ...], or velocity=[vx, vy, wz]"
            )
        args: dict[str, Any] = {}
        if delta is not None:
            args["delta"] = _finite_vec(delta, 3, "delta")
        elif waypoints is not None:
            if not 1 <= len(waypoints) <= 32:
                raise ValueError("waypoints must contain between 1 and 32 points")
            args["waypoints"] = [_finite_vec(p, 2, "waypoint") for p in waypoints]
        else:
            assert velocity is not None
            args["velocity"] = _finite_vec(velocity, 3, "velocity")
            if (
                duration_s is None
                or type(duration_s) not in (int, float)
                or not math.isfinite(duration_s)
                or not 0 < duration_s <= 10.0
            ):
                raise ValueError("velocity requires duration_s in (0, 10] seconds")
            args["duration_s"] = float(duration_s)
        if velocity is None and duration_s is not None:
            raise ValueError("duration_s requires velocity")
        if speed_mps is not None:
            if velocity is not None:
                raise ValueError("speed_mps cannot be combined with velocity")
            if type(speed_mps) not in (int, float) or not math.isfinite(speed_mps) or not 0.05 <= speed_mps <= 0.35:
                raise ValueError("speed_mps must be in [0.05, 0.35]")
            args["speed_mps"] = float(speed_mps)
        if final_yaw_rad is not None:
            if type(final_yaw_rad) not in (int, float) or not math.isfinite(final_yaw_rad):
                raise ValueError("final_yaw_rad must be finite")
            args["final_yaw_rad"] = float(final_yaw_rad)
        return args

    def preview(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
    ) -> dict[str, Any]:
        self._check_cancel()
        args = self._goal_args(
            delta=delta,
            waypoints=waypoints,
            velocity=velocity,
            duration_s=duration_s,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
        )
        return self.context.value("rax_map_preview", **args)

    def start_move(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
        retarget: bool = False,
        action_id: str | None = None,
        preview_first: bool = False,
        max_distance_m: float | None = None,
        max_duration_s: float | None = None,
    ) -> dict[str, Any]:
        """Dispatch or hot-retarget a continuous Evo move without blocking until completion."""
        self._check_cancel()
        args = self._goal_args(
            delta=delta,
            waypoints=waypoints,
            velocity=velocity,
            duration_s=duration_s,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
        )
        if retarget:
            if not isinstance(action_id, str) or not action_id:
                raise ValueError("retarget requires an active mapping action_id")
        elif action_id is not None:
            raise ValueError("action_id is only valid for retarget")
        for name, value, allow_zero in (
            ("max_distance_m", max_distance_m, True),
            ("max_duration_s", max_duration_s, False),
        ):
            if value is not None:
                if (
                    type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (not allow_zero and value == 0)
                ):
                    raise ValueError(f"invalid {name}")
                args[name] = float(value)
        if preview_first and not retarget:
            prev = self.context.value("rax_map_preview", **args)
            if prev.get("valid") is not True:
                return {
                    "state": "blocked",
                    "action_id": None,
                    "physical_stop_verified": True,
                    "pose": prev.get("pose"),
                    "block": prev.get("block") or {"kind": "preview_blocked", "message": prev.get("reason", "blocked")},
                    "raw": prev,
                }
        self._check_cancel()
        if retarget:
            args.update(retarget=True, action_id=action_id)
        return self.context.value("rax_map_move", **args)

    def action_status(self, action_id: str) -> dict[str, Any]:
        """Poll the live state of an active continuous move non-blockingly."""
        self._check_cancel()
        return self.context.value("evo_action_status", action_id=str(action_id))

    def wait_move(self, accepted: dict[str, Any], *, timeout_s: float = 95.0) -> MoveOutcome:
        """Wait for a started or retargeted move to finish with physical_stop_verified=True."""
        _validate_timeout(timeout_s)
        self._check_cancel()
        result = self.evo.wait(accepted, timeout_s=timeout_s, cancelled=self.cancelled)
        state = result.get("state")
        if result.get("physical_stop_verified") is not True:
            raise EvoActionFailed(result)
        map_result = result.get("map_result") if isinstance(result.get("map_result"), dict) else None
        pose = None
        distance_m = 0.0
        angle_rad = 0.0
        if map_result:
            raw_pose = map_result.get("final_pose")
            if isinstance(raw_pose, list) and len(raw_pose) == 3:
                pose = (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
            distance_m = float(map_result.get("distance_travelled_m", 0.0))
            angle_rad = float(map_result.get("angle_travelled_rad", 0.0))
        if state in ("succeeded", "blocked"):
            self.evidence.append(
                {
                    "action_id": result.get("action_id"),
                    "state": state,
                    "distance_m": distance_m,
                    "angle_rad": angle_rad,
                    "block": result.get("block"),
                }
            )
            return MoveOutcome(
                state=state,
                action_id=result.get("action_id"),
                physical_stop_verified=True,
                pose=pose,
                distance_m=distance_m,
                angle_rad=angle_rad,
                block=result.get("block"),
                map_result=map_result,
                raw=result,
            )
        raise EvoActionFailed(result)

    def steer(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
        active_action_id: str | None = None,
    ) -> dict[str, Any]:
        """Update the specified active move, or explicitly start one when no ID is supplied."""
        return self.start_move(
            delta=delta,
            waypoints=waypoints,
            velocity=velocity,
            duration_s=duration_s,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
            retarget=active_action_id is not None,
            action_id=active_action_id,
            preview_first=False,
        )

    def move(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
        timeout_s: float = 95.0,
        preview_first: bool = True,
        _budget: _MotionBudget | None = None,
    ) -> MoveOutcome:
        _validate_timeout(timeout_s)
        self._check_cancel()
        if _budget:
            _budget.remaining()
        args = self._goal_args(
            delta=delta,
            waypoints=waypoints,
            velocity=velocity,
            duration_s=duration_s,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
        )
        if preview_first:
            prev = self.context.value("rax_map_preview", **args)
            if prev.get("valid") is not True:
                raw_pose = prev.get("pose")
                pose: tuple[float, float, float] | None = (
                    (float(raw_pose[0]), float(raw_pose[1]), float(raw_pose[2]))
                    if isinstance(raw_pose, list) and len(raw_pose) == 3
                    else None
                )
                return MoveOutcome(
                    state="blocked",
                    action_id=None,
                    physical_stop_verified=True,
                    pose=pose,
                    block=prev.get("block") or {"kind": "preview_blocked", "message": prev.get("reason", "blocked")},
                    raw=prev,
                )
        self._check_cancel()
        if _budget:
            limits = _budget.remaining()
            args.update(limits)
            # Evo bounds every pulse. Allow time to receive the verified stop.
            timeout_s = min(timeout_s, limits["max_duration_s"] + 3)
        accepted = self.context.value("rax_map_move", **args)
        return self.wait_move(accepted, timeout_s=timeout_s)

    def rotate(self, angle_rad: float, *, timeout_s: float = 45.0, preview_first: bool = True) -> MoveOutcome:
        return self.move(delta=[0.0, 0.0, float(angle_rad)], timeout_s=timeout_s, preview_first=preview_first)

    def translate(
        self,
        dx_m: float,
        dy_m: float,
        *,
        timeout_s: float = 95.0,
        preview_first: bool = True,
    ) -> MoveOutcome:
        return self.move(
            delta=[float(dx_m), float(dy_m), 0.0],
            timeout_s=timeout_s,
            preview_first=preview_first,
        )

    def drive_waypoints(
        self,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...],
        *,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
        timeout_s: float = 95.0,
        preview_first: bool = True,
    ) -> MoveOutcome:
        return self.move(
            waypoints=waypoints,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
            timeout_s=timeout_s,
            preview_first=preview_first,
        )

    def drive_velocity(
        self,
        velocity: list[float] | tuple[float, float, float],
        duration_s: float = 5.0,
        *,
        timeout_s: float | None = None,
        preview_first: bool = True,
    ) -> MoveOutcome:
        return self.move(
            velocity=velocity,
            duration_s=float(duration_s),
            timeout_s=float(duration_s) + 10.0 if timeout_s is None else timeout_s,
            preview_first=preview_first,
        )

    def retarget(
        self,
        *,
        action_id: str,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        velocity: list[float] | tuple[float, float, float] | None = None,
        duration_s: float | None = None,
        speed_mps: float | None = None,
        final_yaw_rad: float | None = None,
    ) -> dict[str, Any]:
        return self.start_move(
            delta=delta,
            waypoints=waypoints,
            velocity=velocity,
            duration_s=duration_s,
            speed_mps=speed_mps,
            final_yaw_rad=final_yaw_rad,
            retarget=True,
            action_id=action_id,
        )

    def export(self, name: str = "room_map") -> dict[str, Any]:
        self._check_cancel()
        return self.context.value("rax_map_export", name=str(name))


class RoomExplorer:
    """Autonomous frontier-based room explorer with reactive obstacle avoidance."""

    def __init__(
        self,
        room_map: RoomMap,
        *,
        map_name: str = "room_map",
        initial_scan_steps: int = 6,
        max_iterations: int = 40,
        max_distance_m: float = 60.0,
        max_duration_s: float = 600.0,
        min_frontier_cells: int = 4,
        blacklist_radius_m: float = 0.45,
        blacklist_ttl_steps: int = 6,
        plateau_patience: int = 4,
        min_area_gain_m2: float = 0.15,
        return_to_start: bool = True,
        local_scan_on_block: bool = True,
        export_every: int = 5,
        observe_cameras: bool = False,
        settle_s: float = 0.25,
        bounds_xy: tuple[float, float, float, float] | list[float] | None = None,
        exclude_zones: list[tuple[float, float, float]] | list[list[float]] | None = None,
    ):
        self.map = room_map
        self.map_name = map_name
        self.initial_scan_steps = int(initial_scan_steps)
        self.max_iterations = int(max_iterations)
        self.max_distance_m = float(max_distance_m)
        self.max_duration_s = float(max_duration_s)
        self.min_frontier_cells = int(min_frontier_cells)
        self.blacklist_radius_m = float(blacklist_radius_m)
        self.blacklist_ttl_steps = int(blacklist_ttl_steps)
        self.plateau_patience = int(plateau_patience)
        self.min_area_gain_m2 = float(min_area_gain_m2)
        self.return_to_start = bool(return_to_start)
        self.local_scan_on_block = bool(local_scan_on_block)
        self.export_every = int(export_every)
        self.observe_cameras = bool(observe_cameras)
        self.settle_s = max(0.0, float(settle_s))
        self.bounds_xy: tuple[float, float, float, float] | None = None
        if bounds_xy is not None:
            b = _finite_vec(bounds_xy, 4, "bounds_xy")
            if b[0] >= b[1] or b[2] >= b[3]:
                raise ValueError("bounds_xy must satisfy min_x < max_x and min_y < max_y")
            self.bounds_xy = (b[0], b[1], b[2], b[3])
        self.exclude_zones: list[tuple[float, float, float]] = []
        for zone in exclude_zones or []:
            z = _finite_vec(zone, 3, "exclude_zone")
            if z[2] <= 0:
                raise ValueError("exclude_zone radius must be positive")
            self.exclude_zones.append((z[0], z[1], z[2]))
        self._exclude_arr = (
            np.asarray(self.exclude_zones, dtype=np.float64)
            if self.exclude_zones
            else np.empty((0, 3), dtype=np.float64)
        )
        if self.initial_scan_steps <= 0:
            raise ValueError("initial_scan_steps must be positive")
        if not all(is_finite_number(v) and v >= 0 for v in (self.max_duration_s, self.max_distance_m)):
            raise ValueError("motion budgets must be finite and nonnegative")

    def _points_in_scope(self, points: np.ndarray) -> bool:
        if self.bounds_xy is not None:
            min_x, max_x, min_y, max_y = self.bounds_xy
            if not bool(
                np.all(
                    (points[:, 0] >= min_x)
                    & (points[:, 0] <= max_x)
                    & (points[:, 1] >= min_y)
                    & (points[:, 1] <= max_y)
                )
            ):
                return False
        if len(self._exclude_arr):
            dists = np.linalg.norm(points[:, None, :] - self._exclude_arr[None, :, :2], axis=2)
            if not bool(np.all(dists > self._exclude_arr[None, :, 2])):
                return False
        return True

    def _point_in_scope(self, point: Any) -> bool:
        if not isinstance(point, (list, tuple, np.ndarray)) or len(point) < 2:
            return False
        pt = np.array([[float(point[0]), float(point[1])]], dtype=np.float64)
        return self._points_in_scope(pt)

    def _route_in_scope(self, start_xy: list[float], waypoints: list[Any]) -> bool:
        if self.bounds_xy is None and not len(self._exclude_arr):
            return True
        prev = np.array([float(start_xy[0]), float(start_xy[1])], dtype=np.float64)
        for wp in waypoints:
            nxt = np.asarray(_finite_vec(wp, 2, "waypoint"), dtype=np.float64)
            length = float(np.linalg.norm(nxt - prev))
            steps = max(1, math.ceil(length / 0.15))
            samples = np.linspace(prev, nxt, steps + 1)[1:]
            if not self._points_in_scope(samples):
                return False
            prev = nxt
        return True

    def _pause(self) -> None:
        if self.settle_s > 0.0:
            time.sleep(self.settle_s)

    def _turn(self, angle: float, budget: _MotionBudget) -> MoveOutcome:
        outcome = self.map.move(delta=[0.0, 0.0, angle], timeout_s=45, _budget=budget)
        budget.record(outcome)
        return outcome

    def _route(self, waypoints, budget: _MotionBudget, *, final_yaw=None) -> MoveOutcome:
        if not waypoints:
            raise MappingError("empty mapping route")
        segment_limit = float(self.map.capabilities["mapping"]["max_route_segment_m"])
        if not math.isfinite(segment_limit) or segment_limit <= 0:
            raise MappingError("no admissible mapping segment")
        # Re-read the measured position at each stop. The planner may return
        # many waypoints. Each admitted goal contains just one bounded segment.
        pose = _finite_vec(self.map.state().get("pose"), 3, "map pose")
        if not self._route_in_scope(pose[:2], waypoints):
            return MoveOutcome(
                state="out_of_scope",
                physical_stop_verified=True,
                pose=(pose[0], pose[1], pose[2]),
                distance_m=0.0,
                block={"kind": "out_of_scope"},
            )
        distance = 0.0
        for i, wp in enumerate(waypoints):
            target = np.asarray(_finite_vec(wp, 2, "waypoint"), dtype=np.float64)
            start = np.asarray(pose[:2], dtype=np.float64)
            length = float(np.linalg.norm(target - start))
            pieces = max(1, math.ceil(length / (0.85 * segment_limit)))
            segment_points = np.linspace(start, target, pieces + 1)[1:]
            for j in range(pieces):
                pt = segment_points[j]
                point = [float(segment_points[j, 0]), float(segment_points[j, 1])]
                if not self._route_in_scope(pose[:2], [point]):
                    return MoveOutcome(
                        state="out_of_scope",
                        physical_stop_verified=True,
                        pose=(pose[0], pose[1], pose[2]),
                        distance_m=distance,
                        block={"kind": "out_of_scope", "target": point},
                    )
                budget.remaining(float(np.linalg.norm(pt - np.asarray(pose[:2], dtype=np.float64))))
                yaw = final_yaw if (i == len(waypoints) - 1 and j + 1 == pieces) else None
                outcome = self.map.move(waypoints=[point], final_yaw_rad=yaw, _budget=budget)
                budget.record(outcome)
                distance += outcome.distance_m
                if outcome.state != "succeeded":
                    return replace(outcome, distance_m=distance)
                pose = _finite_vec(outcome.pose, 3, "measured stop pose")
        return replace(outcome, distance_m=distance)

    def _rotate_sweep(self, total_rad: float, steps: int, events: list[dict[str, Any]], label: str, budget: _MotionBudget) -> bool:
        max_turn = float(self.map.settings.get("max_turn_rad", math.pi))
        increment = total_rad / steps
        if abs(increment) > max_turn * 0.9:
            steps = max(steps, int(math.ceil(abs(total_rad) / (max_turn * 0.85))))
            increment = total_rad / steps
        for idx in range(steps):
            outcome = self._turn(increment, budget)
            events.append({"event": label, "step": idx + 1, "of": steps, "state": outcome.state})
            if outcome.state != "succeeded":
                return False
            self._pause()
        return True

    def initial_scan(self, events: list[dict[str, Any]], budget: _MotionBudget) -> bool:
        """Rotate 360 degrees in place so the front sensor observes all nearby obstacles first."""
        return self._rotate_sweep(2.0 * math.pi, self.initial_scan_steps, events, "initial_scan", budget)

    def _local_obstacle_scan(self, events: list[dict[str, Any]], budget: _MotionBudget) -> None:
        """Pan left and right in place to map the edges of a newly encountered obstacle."""
        for angle in (0.55, -1.10, 0.55):
            outcome = self._turn(angle, budget)
            events.append({"event": "local_scan", "angle_rad": angle, "state": outcome.state})
            if outcome.state != "succeeded":
                break
            self._pause()

    def explore(self) -> dict[str, Any]:
        started = time.monotonic()
        events: list[dict[str, Any]] = []
        blacklist: list[dict[str, Any]] = []
        budget = _MotionBudget(started + self.max_duration_s, self.max_distance_m)
        avoidances = 0
        iterations = 0
        stop_reason = "max_iterations"
        rescanned_since_progress = False
        best_area_m2 = 0.0
        no_gain_steps = 0
        returned_to_start = False

        # Verify station readiness (armed, fresh feedback, active recording, no fault, fresh mapping sensors).
        initial_state = self.map.check_ready(require_armed=True, include_png=True)["state"]
        best_area_m2 = float((initial_state.get("coverage") or {}).get("free_area_m2", 0.0))

        home = _finite_vec(initial_state.get("pose"), 3, "initial map pose")
        if (self.bounds_xy is not None or self.exclude_zones) and not self._point_in_scope(home[:2]):
            raise MappingError(
                f"initial map pose {home[:2]} is outside configured bounds_xy / exclude_zones"
            )
        try:
            if not self.initial_scan(events, budget):
                raise _Limit("initial_scan_blocked")

            for iteration in range(1, self.max_iterations + 1):
                self.map._check_cancel()
                budget.remaining()
                iterations = iteration

                # Expire old blacklist entries.
                blacklist = [
                    {**entry, "ttl": entry["ttl"] - 1}
                    for entry in blacklist
                    if entry["ttl"] > 1
                ]

                state = self.map.state(include_png=True)
                if state.get("sensors_fresh") is not True:
                    raise MappingError("mapping sensors became stale during exploration")
                area_m2 = float((state.get("coverage") or {}).get("free_area_m2", 0.0))
                if area_m2 - best_area_m2 >= self.min_area_gain_m2:
                    best_area_m2 = area_m2
                    no_gain_steps = 0
                elif iteration > 1:
                    no_gain_steps += 1
                    if no_gain_steps >= self.plateau_patience:
                        stop_reason = "coverage_plateau"
                        break

                current_pose = _finite_vec(state.get("pose"), 3, "map pose")
                frontiers = [
                    f
                    for f in (state.get("frontiers") or [])
                    if int(f.get("cells", 0)) >= self.min_frontier_cells
                    and self._point_in_scope(f.get("approach") or f.get("centroid"))
                    and not self._is_blacklisted(f.get("approach") or f.get("centroid"), blacklist)
                ]
                frontiers.sort(key=lambda f: float(f.get("score", 0.0)), reverse=True)

                chosen = None
                plan = None
                for candidate in frontiers[:6]:
                    candidate_plan = self.map.plan(goal=candidate["approach"])
                    if (
                        candidate_plan.get("reachable")
                        and candidate_plan.get("waypoints")
                        and self._route_in_scope(current_pose[:2], candidate_plan["waypoints"])
                    ):
                        chosen = candidate
                        plan = candidate_plan
                        break
                    reason = (
                        "out_of_scope"
                        if candidate_plan.get("reachable") and candidate_plan.get("waypoints")
                        else str(candidate_plan.get("reason", "unreachable"))
                    )
                    self._blacklist(
                        candidate.get("approach") or candidate.get("centroid"),
                        blacklist,
                        reason=reason,
                    )

                if chosen is None or plan is None:
                    if not rescanned_since_progress and self.initial_scan_steps > 0:
                        rescanned_since_progress = True
                        if not self._rotate_sweep(2.0 * math.pi, max(4, self.initial_scan_steps), events, "rescan", budget):
                            raise _Limit("rescan_blocked")
                        continue
                    stop_reason = "no_reachable_frontiers"
                    break

                # Refresh map PNG with planned overlay for operator/agent inspection.
                waypoints = plan["waypoints"]
                outcome = self._route(waypoints, budget)
                event_record: dict[str, Any] = {
                    "event": "explore_step",
                    "iteration": iteration,
                    "frontier_id": chosen["id"],
                    "goal": chosen.get("approach"),
                    "waypoints": len(waypoints),
                    "state": outcome.state,
                    "distance_m": round(outcome.distance_m, 3),
                    "free_area_m2": round(area_m2, 3),
                }
                if outcome.state == "succeeded":
                    rescanned_since_progress = False
                    if self.observe_cameras:
                        try:
                            obs = self.map.context.value("evo_observe")
                            event_record["observation_id"] = obs.get("observation_id")
                        except Exception:
                            pass
                elif outcome.state == "blocked":
                    avoidances += 1
                    event_record["block"] = outcome.block
                    self._blacklist(
                        chosen.get("approach") or chosen.get("centroid"),
                        blacklist,
                        reason=(outcome.block or {}).get("kind", "blocked"),
                    )
                    if outcome.pose is not None:
                        # Also blacklist a point directly ahead along the blocked heading so we route around it.
                        ahead = [
                            outcome.pose[0] + 0.5 * math.cos(outcome.pose[2]),
                            outcome.pose[1] + 0.5 * math.sin(outcome.pose[2]),
                        ]
                        self._blacklist(ahead, blacklist, reason="obstacle_ahead")
                    if self.local_scan_on_block:
                        self._local_obstacle_scan(events, budget)
                events.append(event_record)
                self._pause()

                if self.export_every > 0 and iteration % self.export_every == 0:
                    self.map.export(self.map_name)

            if self.return_to_start:
                budget.remaining()
                pose = _finite_vec(self.map.state().get("pose"), 3, "map pose")
                pos_tol = self.map.settings["position_tolerance_m"]
                yaw_tol = self.map.settings["angle_tolerance_rad"]
                def at_home(p):
                    return (math.dist(p[:2], home[:2]) <= pos_tol
                            and abs(math.remainder(p[2] - home[2], 2 * math.pi)) <= yaw_tol)
                if math.dist(pose[:2], home[:2]) <= pos_tol and not at_home(pose):
                    angle = math.remainder(home[2] - pose[2], 2 * math.pi)
                    self._rotate_sweep(angle, 1, events, "return_to_start", budget)
                elif not at_home(pose):
                    plan = self.map.plan(goal=home[:2])
                    if plan.get("reachable") and plan.get("waypoints"):
                        if not self._route_in_scope(pose[:2], plan["waypoints"]):
                            events.append({"event": "return_to_start", "state": "out_of_scope", "distance_m": 0.0})
                        else:
                            outcome = self._route(plan["waypoints"], budget, final_yaw=home[2])
                            events.append({"event": "return_to_start", "state": outcome.state,
                                           "distance_m": round(outcome.distance_m, 3)})
                returned_to_start = at_home(_finite_vec(self.map.state().get("pose"), 3, "map pose"))

        except _Limit as stop:
            stop_reason = str(stop)

        final_state = self.map.state(include_png=True)
        exported = self.map.export(self.map_name)
        return {
            "ok": stop_reason not in ("initial_scan_blocked", "rescan_blocked"),
            "stop_reason": stop_reason,
            "iterations": iterations,
            "avoidances": avoidances,
            "total_distance_m": round(budget.distance, 3),
            "elapsed_s": round(time.monotonic() - started, 2),
            "final_pose": final_state.get("pose"),
            "coverage": final_state.get("coverage"),
            "returned_to_start": returned_to_start,
            "export": {
                "name": exported.get("name"),
                "files": exported.get("files"),
                "width": exported.get("width"),
                "height": exported.get("height"),
                "resolution_m": exported.get("resolution_m"),
                "voxel_count": exported.get("voxel_count"),
            },
            "events": events,
        }

    def _is_blacklisted(self, point: Any, blacklist: list[dict[str, Any]]) -> bool:
        if not blacklist or not isinstance(point, (list, tuple, np.ndarray)) or len(point) < 2:
            return False
        pt = np.array([float(point[0]), float(point[1])], dtype=np.float64)
        entries = np.asarray([entry["point"] for entry in blacklist], dtype=np.float64)
        return bool(np.any(np.linalg.norm(entries - pt, axis=1) <= self.blacklist_radius_m))

    def _blacklist(self, point: Any, blacklist: list[dict[str, Any]], *, reason: str) -> None:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return
        blacklist.append(
            {
                "point": [float(point[0]), float(point[1])],
                "ttl": self.blacklist_ttl_steps,
                "reason": reason,
            }
        )


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m api.mapping")
    sub = parser.add_subparsers(dest="command", required=True)

    p_check = sub.add_parser("check", help="Verify station readiness, allowed_actions, and fresh mapping sensors.")
    p_check.add_argument("--allow-disarmed", action="store_true", help="Do not require armed=true")
    p_check.add_argument("--include-png", action="store_true")

    p_state = sub.add_parser("state", help="Read live room-map state, frontiers, and clearances.")
    p_state.add_argument("--include-png", action="store_true")

    p_plan = sub.add_parser("plan", help="Plan an obstacle-avoiding path to a goal or frontier.")
    grp = p_plan.add_mutually_exclusive_group(required=True)
    grp.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    grp.add_argument("--frontier", type=str)

    p_export = sub.add_parser("export", help="Export PGM/YAML/PLY/PNG/JSON room map artifacts.")
    p_export.add_argument("--name", default="room_map")

    p_move = sub.add_parser(
        "move",
        help="Run one smooth continuous obstacle-avoiding base move (delta, velocity+duration, or waypoints) without requiring an online map.",
    )
    mgrp = p_move.add_mutually_exclusive_group(required=True)
    mgrp.add_argument("--delta", nargs=3, type=float, metavar=("DX", "DY", "YAW_RAD"))
    mgrp.add_argument("--velocity", nargs=3, type=float, metavar=("VX", "VY", "WZ"))
    mgrp.add_argument("--waypoint", nargs=2, type=float, action="append", metavar=("X", "Y"))
    p_move.add_argument("--duration", type=float, default=None, help="Seconds (0, 10] when using --velocity (default 5.0)")
    p_move.add_argument("--speed", type=float, default=None, help="Cruise speed in [0.05, 0.35] m/s for --delta/--waypoint")
    p_move.add_argument("--final-yaw", type=float, default=None)
    p_move.add_argument("--no-preview", action="store_true")
    p_move.add_argument("--retarget", action="store_true", help="Hot-retarget an active continuous move without stopping.")
    p_move.add_argument("--action-id", help="Action ID required by --retarget.")
    p_move.add_argument("--no-wait", action="store_true", help="Return immediately after dispatching instead of waiting for stop.")

    p_explore = sub.add_parser("explore", help="Autonomously explore and map the room while avoiding obstacles.")
    p_explore.add_argument("--name", default="room_map")
    p_explore.add_argument("--initial-scan-steps", type=int, default=6)
    p_explore.add_argument("--max-steps", type=int, default=40)
    p_explore.add_argument("--max-distance", type=float, default=60.0)
    p_explore.add_argument("--max-duration", type=float, default=600.0)
    p_explore.add_argument("--no-return", action="store_true")
    p_explore.add_argument("--observe-cameras", action="store_true")
    p_explore.add_argument(
        "--bounds",
        nargs=4,
        type=float,
        metavar=("MIN_X", "MAX_X", "MIN_Y", "MAX_Y"),
        help="Optional map-frame XY box to stay inside (e.g. current room boundary).",
    )
    p_explore.add_argument(
        "--exclude-zone",
        nargs=3,
        type=float,
        action="append",
        metavar=("X", "Y", "RADIUS"),
        help="Repeatable map-frame circular keep-out zone (e.g. doorway to an adjacent room).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if args.command == "move" and args.retarget != bool(args.action_id):
        parser.error("--retarget and --action-id must be used together")
    with RoomMap() as room_map:
        if args.command == "check":
            out = room_map.check_ready(require_armed=not args.allow_disarmed, include_png=args.include_png)
        elif args.command == "state":
            out = room_map.state(include_png=args.include_png)
        elif args.command == "plan":
            out = room_map.plan(goal=args.goal, frontier_id=args.frontier)
        elif args.command == "export":
            out = room_map.export(name=args.name)
        elif args.command == "move":
            dur = 5.0 if (args.velocity is not None and args.duration is None) else args.duration
            if args.retarget or args.no_wait:
                out = room_map.start_move(
                    delta=args.delta,
                    waypoints=args.waypoint,
                    velocity=args.velocity,
                    duration_s=dur,
                    speed_mps=args.speed,
                    final_yaw_rad=args.final_yaw,
                    retarget=args.retarget,
                    action_id=args.action_id,
                    preview_first=not args.no_preview,
                )
            elif args.velocity is not None:
                outcome = room_map.drive_velocity(
                    args.velocity,
                    5.0 if args.duration is None else args.duration,
                    preview_first=not args.no_preview,
                )
                out = outcome.to_dict()
            else:
                outcome = room_map.move(
                    delta=args.delta,
                    waypoints=args.waypoint,
                    speed_mps=args.speed,
                    final_yaw_rad=args.final_yaw,
                    preview_first=not args.no_preview,
                )
                out = outcome.to_dict()
        else:
            explorer = RoomExplorer(
                room_map,
                map_name=args.name,
                initial_scan_steps=args.initial_scan_steps,
                max_iterations=args.max_steps,
                max_distance_m=args.max_distance,
                max_duration_s=args.max_duration,
                return_to_start=not args.no_return,
                observe_cameras=args.observe_cameras,
                bounds_xy=args.bounds,
                exclude_zones=args.exclude_zone,
            )
            out = explorer.explore()
    print(json.dumps(out, separators=(",", ":"), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
