"""Live room-mapping and autonomous obstacle-avoiding exploration helpers.

All robot sensing, planning, motion, and export calls pass exclusively through
the RAX MCP tool interface (`rax_map_*`, `evo_*`) over `RAX_MCP_SOCKET`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import time
from typing import Any, Callable

from .evo import Evo, EvoActionFailed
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
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise ValueError(f"{name} must have {size} numbers")
    out: list[float] = []
    for item in value:
        if type(item) not in (int, float) or not math.isfinite(item):
            raise ValueError(f"{name} must contain finite numbers")
        out.append(float(item))
    return out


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
        self.settings: dict[str, Any] = mapping["settings"]
        self.evidence: list[dict[str, Any]] = []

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
        final_yaw_rad: float | None = None,
        align_heading_first: bool | None = None,
        require_known_free: bool | None = None,
    ) -> dict[str, Any]:
        if (delta is None) == (waypoints is None):
            raise ValueError("specify exactly one of delta=[dx, dy, yaw] or waypoints=[[x, y], ...]")
        args: dict[str, Any] = {}
        if delta is not None:
            args["delta"] = _finite_vec(delta, 3, "delta")
        else:
            assert waypoints is not None
            if not 1 <= len(waypoints) <= 64:
                raise ValueError("waypoints must contain between 1 and 64 points")
            args["waypoints"] = [_finite_vec(p, 2, "waypoint") for p in waypoints]
        if final_yaw_rad is not None:
            if type(final_yaw_rad) not in (int, float) or not math.isfinite(final_yaw_rad):
                raise ValueError("final_yaw_rad must be finite")
            args["final_yaw_rad"] = float(final_yaw_rad)
        if align_heading_first is not None:
            args["align_heading_first"] = bool(align_heading_first)
        if require_known_free is not None:
            args["require_known_free"] = bool(require_known_free)
        return args

    def preview(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        final_yaw_rad: float | None = None,
        align_heading_first: bool | None = None,
        require_known_free: bool | None = None,
    ) -> dict[str, Any]:
        self._check_cancel()
        args = self._goal_args(
            delta=delta,
            waypoints=waypoints,
            final_yaw_rad=final_yaw_rad,
            align_heading_first=align_heading_first,
            require_known_free=require_known_free,
        )
        return self.context.value("rax_map_preview", **args)

    def move(
        self,
        *,
        delta: list[float] | tuple[float, float, float] | None = None,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...] | None = None,
        final_yaw_rad: float | None = None,
        align_heading_first: bool | None = None,
        require_known_free: bool | None = None,
        timeout_s: float = 95.0,
        preview_first: bool = True,
    ) -> MoveOutcome:
        self._check_cancel()
        args = self._goal_args(
            delta=delta,
            waypoints=waypoints,
            final_yaw_rad=final_yaw_rad,
            align_heading_first=align_heading_first,
            require_known_free=require_known_free,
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
        accepted = self.context.value("rax_map_move", **args)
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

    def rotate(self, angle_rad: float, *, timeout_s: float = 45.0, preview_first: bool = True) -> MoveOutcome:
        return self.move(delta=[0.0, 0.0, float(angle_rad)], timeout_s=timeout_s, preview_first=preview_first)

    def translate(
        self,
        dx_m: float,
        dy_m: float,
        *,
        align_heading_first: bool | None = None,
        require_known_free: bool | None = None,
        timeout_s: float = 95.0,
        preview_first: bool = True,
    ) -> MoveOutcome:
        return self.move(
            delta=[float(dx_m), float(dy_m), 0.0],
            align_heading_first=align_heading_first,
            require_known_free=require_known_free,
            timeout_s=timeout_s,
            preview_first=preview_first,
        )

    def drive_waypoints(
        self,
        waypoints: list[list[float]] | tuple[tuple[float, float], ...],
        *,
        final_yaw_rad: float | None = None,
        align_heading_first: bool | None = None,
        require_known_free: bool | None = None,
        timeout_s: float = 95.0,
        preview_first: bool = True,
    ) -> MoveOutcome:
        return self.move(
            waypoints=waypoints,
            final_yaw_rad=final_yaw_rad,
            align_heading_first=align_heading_first,
            require_known_free=require_known_free,
            timeout_s=timeout_s,
            preview_first=preview_first,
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

    def _pause(self) -> None:
        if self.settle_s > 0.0:
            time.sleep(self.settle_s)

    def _rotate_sweep(self, total_rad: float, steps: int, events: list[dict[str, Any]], label: str) -> None:
        if steps <= 0:
            return
        max_turn = float(self.map.settings.get("max_turn_rad", math.pi))
        increment = total_rad / steps
        if abs(increment) > max_turn * 0.9:
            steps = max(steps, int(math.ceil(abs(total_rad) / (max_turn * 0.85))))
            increment = total_rad / steps
        for idx in range(steps):
            outcome = self.map.rotate(increment, preview_first=True)
            events.append({"event": label, "step": idx + 1, "of": steps, "state": outcome.state})
            if outcome.state != "succeeded":
                break
            self._pause()

    def initial_scan(self, events: list[dict[str, Any]]) -> None:
        """Rotate 360 degrees in place so the front sensor observes all nearby obstacles first."""
        self._rotate_sweep(2.0 * math.pi, self.initial_scan_steps, events, "initial_scan")

    def _local_obstacle_scan(self, events: list[dict[str, Any]]) -> None:
        """Pan left and right in place to map the edges of a newly encountered obstacle."""
        for angle in (0.55, -1.10, 0.55):
            outcome = self.map.rotate(angle, preview_first=True)
            events.append({"event": "local_scan", "angle_rad": angle, "state": outcome.state})
            if outcome.state != "succeeded":
                break
            self._pause()

    def explore(self) -> dict[str, Any]:
        started = time.monotonic()
        events: list[dict[str, Any]] = []
        blacklist: list[dict[str, Any]] = []
        total_distance_m = 0.0
        avoidances = 0
        iterations = 0
        stop_reason = "max_iterations"
        rescanned_since_progress = False
        best_area_m2 = 0.0
        no_gain_steps = 0
        returned_to_start = False

        # Ensure live mapping sensors are fresh before commanding motion.
        initial_state = self.map.state(include_png=True)
        if initial_state.get("sensors_fresh") is not True:
            raise MappingError("mapping sensors are not fresh; cannot start exploration")
        best_area_m2 = float((initial_state.get("coverage") or {}).get("free_area_m2", 0.0))

        if self.initial_scan_steps > 0:
            self.initial_scan(events)

        for iteration in range(1, self.max_iterations + 1):
            self.map._check_cancel()
            elapsed = time.monotonic() - started
            if elapsed >= self.max_duration_s:
                stop_reason = "max_duration"
                break
            if total_distance_m >= self.max_distance_m:
                stop_reason = "max_distance"
                break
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

            frontiers = [
                f
                for f in (state.get("frontiers") or [])
                if int(f.get("cells", 0)) >= self.min_frontier_cells
                and not self._is_blacklisted(f.get("approach") or f.get("centroid"), blacklist)
            ]
            frontiers.sort(key=lambda f: float(f.get("score", 0.0)), reverse=True)

            chosen = None
            plan = None
            for candidate in frontiers[:6]:
                candidate_plan = self.map.plan(frontier_id=candidate["id"])
                if candidate_plan.get("reachable") and candidate_plan.get("waypoints"):
                    chosen = candidate
                    plan = candidate_plan
                    break
                self._blacklist(
                    candidate.get("approach") or candidate.get("centroid"),
                    blacklist,
                    reason=str(candidate_plan.get("reason", "unreachable")),
                )

            if chosen is None or plan is None:
                if not rescanned_since_progress and self.initial_scan_steps > 0:
                    rescanned_since_progress = True
                    self._rotate_sweep(2.0 * math.pi, max(4, self.initial_scan_steps), events, "rescan")
                    continue
                stop_reason = "no_reachable_frontiers"
                break

            # Refresh map PNG with planned overlay for operator/agent inspection.
            waypoints = plan["waypoints"]
            outcome = self.map.drive_waypoints(waypoints, preview_first=True)
            total_distance_m += outcome.distance_m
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
                    self._local_obstacle_scan(events)
            events.append(event_record)
            self._pause()

            if self.export_every > 0 and iteration % self.export_every == 0:
                self.map.export(self.map_name)

        # Optional loop-closure return toward the starting pose [0, 0].
        final_state = self.map.state(include_png=False)
        final_pose = final_state.get("pose") or [0.0, 0.0, 0.0]
        if self.return_to_start and math.hypot(final_pose[0], final_pose[1]) > 0.40:
            home_plan = self.map.plan(goal=[0.0, 0.0])
            if home_plan.get("reachable") and home_plan.get("waypoints"):
                home_outcome = self.map.drive_waypoints(
                    home_plan["waypoints"], final_yaw_rad=0.0, preview_first=True
                )
                total_distance_m += home_outcome.distance_m
                returned_to_start = home_outcome.state == "succeeded"
                events.append(
                    {
                        "event": "return_to_start",
                        "state": home_outcome.state,
                        "distance_m": round(home_outcome.distance_m, 3),
                    }
                )
                self._pause()
        elif self.return_to_start:
            returned_to_start = True

        final_state = self.map.state(include_png=True)
        exported = self.map.export(self.map_name)
        return {
            "ok": True,
            "stop_reason": stop_reason,
            "iterations": iterations,
            "avoidances": avoidances,
            "total_distance_m": round(total_distance_m, 3),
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
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return False
        px, py = float(point[0]), float(point[1])
        return any(
            math.hypot(px - entry["point"][0], py - entry["point"][1]) <= self.blacklist_radius_m
            for entry in blacklist
        )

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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m api.mapping")
    sub = parser.add_subparsers(dest="command", required=True)

    p_state = sub.add_parser("state", help="Read live room-map state, frontiers, and clearances.")
    p_state.add_argument("--include-png", action="store_true")

    p_plan = sub.add_parser("plan", help="Plan an obstacle-avoiding path to a goal or frontier.")
    grp = p_plan.add_mutually_exclusive_group(required=True)
    grp.add_argument("--goal", nargs=2, type=float, metavar=("X", "Y"))
    grp.add_argument("--frontier", type=str)

    p_export = sub.add_parser("export", help="Export PGM/YAML/PLY/PNG/JSON room map artifacts.")
    p_export.add_argument("--name", default="room_map")

    p_explore = sub.add_parser("explore", help="Autonomously explore and map the room while avoiding obstacles.")
    p_explore.add_argument("--name", default="room_map")
    p_explore.add_argument("--initial-scan-steps", type=int, default=6)
    p_explore.add_argument("--max-steps", type=int, default=40)
    p_explore.add_argument("--max-distance", type=float, default=60.0)
    p_explore.add_argument("--max-duration", type=float, default=600.0)
    p_explore.add_argument("--no-return", action="store_true")
    p_explore.add_argument("--observe-cameras", action="store_true")

    args = parser.parse_args(argv)
    with RoomMap() as room_map:
        if args.command == "state":
            out = room_map.state(include_png=args.include_png)
        elif args.command == "plan":
            out = room_map.plan(goal=args.goal, frontier_id=args.frontier)
        elif args.command == "export":
            out = room_map.export(name=args.name)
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
            )
            out = explorer.explore()
    print(json.dumps(out, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
