"""Offline end-to-end tests for sdk.mapping (RoomMap, RoomExplorer, CLI) and tasks/map_room/policy."""
from __future__ import annotations

import json
import math
from pathlib import Path
import pytest

from sdk.mapping import MappingError, RoomExplorer, RoomMap, main as mapping_main
from sdk.policy_contract import check_policy_bundle, replay_policy

ROOT = Path(__file__).resolve().parents[2]


class SyntheticRoomContext:
    """In-memory mock MCP Context simulating a room with obstacles, frontiers, and a dynamic block."""

    def __init__(self, *, block_once_on_frontier: str | None = "f0", sensors_fresh: bool = True):
        self.pose = [0.0, 0.0, 0.0]
        self.sensors_fresh = sensors_fresh
        self.block_once_on_frontier = block_once_on_frontier
        self._blocked_already = False
        self.visited: set[str] = set()
        self.calls: list[tuple[str, dict]] = []
        self._actions: dict[str, dict] = {}
        self._seq = 0
        self.free_area_m2 = 2.5
        self.frontiers = [
            {"id": "f0", "centroid": [1.4, 0.0], "approach": [1.1, 0.0], "cells": 14, "distance_m": 1.1, "bearing_rad": 0.0, "score": 12.0},
            {"id": "f1", "centroid": [0.0, 1.6], "approach": [0.0, 1.3], "cells": 12, "distance_m": 1.3, "bearing_rad": 1.57, "score": 9.0},
            {"id": "f2", "centroid": [-1.2, 1.0], "approach": [-1.0, 0.9], "cells": 10, "distance_m": 1.35, "bearing_rad": 2.4, "score": 7.5},
        ]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def close(self):
        return None

    def _active_frontiers(self):
        return [f for f in self.frontiers if f["id"] not in self.visited]

    def value(self, tool: str, **kwargs):
        self.calls.append((tool, dict(kwargs)))
        if tool == "evo_capabilities":
            return {
                "mapping": {
                    "configured": True,
                    "max_route_segment_m": 1.5,
                    "settings": {
                        "position_tolerance_m": 0.05, "angle_tolerance_rad": 0.08,
                        "max_turn_rad": math.pi,
                        "align_heading_first": True,
                        "require_known_free": True,
                    },
                },
                "allowed_actions": ["drive", "move_neck"],
            }
        if tool == "rax_map_state":
            return {
                "frame": "map",
                "pose": list(self.pose),
                "sensors_fresh": self.sensors_fresh,
                "scan_count": 20,
                "coverage": {
                    "free_cells": int(self.free_area_m2 / 0.0025),
                    "occupied_cells": 240,
                    "frontier_cells": sum(f["cells"] for f in self._active_frontiers()),
                    "free_area_m2": self.free_area_m2,
                },
                "frontiers": self._active_frontiers(),
            }
        if tool == "rax_map_plan":
            if "frontier_id" in kwargs:
                fid = kwargs["frontier_id"]
                match = next((f for f in self._active_frontiers() if f["id"] == fid), None)
                if not match:
                    return {"reachable": False, "reason": "unknown frontier", "waypoints": []}
                target = match["approach"]
                # Detour slightly around a central obstacle at (0.6, 0.0).
                mid = [0.5 * (self.pose[0] + target[0]), 0.5 * (self.pose[1] + target[1]) + 0.35]
                return {"reachable": True, "waypoints": [mid, target], "path_length_m": 1.6, "min_clearance_m": 0.45}
            goal = kwargs["goal"]
            return {"reachable": True, "waypoints": [list(goal)], "path_length_m": math.hypot(goal[0] - self.pose[0], goal[1] - self.pose[1]), "min_clearance_m": 0.5}
        if tool == "rax_map_preview":
            return {"valid": True, "blocked": False, "estimated_duration_s": 2.0, "pose": list(self.pose)}
        if tool == "rax_map_move":
            self._seq += 1
            aid = f"rax-map-{self._seq}"
            if "delta" in kwargs:
                dx, dy, dyaw = kwargs["delta"]
                c, s = math.cos(self.pose[2]), math.sin(self.pose[2])
                self.pose = [self.pose[0] + c * dx - s * dy, self.pose[1] + s * dx + c * dy, self.pose[2] + dyaw]
                self.free_area_m2 += 0.25 if abs(dyaw) > 0.2 else 0.0
                self._actions[aid] = {
                    "action_id": aid,
                    "state": "succeeded",
                    "physical_stop_verified": True,
                    "map_result": {
                        "final_pose": list(self.pose),
                        "distance_travelled_m": math.hypot(dx, dy),
                        "angle_travelled_rad": abs(dyaw),
                    },
                }
            else:
                wps = kwargs["waypoints"]
                final = wps[-1]
                # Trigger a realistic mid-drive obstacle block once when heading to block_once_on_frontier.
                target_f = next(
                    (f for f in self._active_frontiers() if math.hypot(f["approach"][0] - final[0], f["approach"][1] - final[1]) < 0.05),
                    None,
                )
                if (
                    target_f is not None
                    and target_f["id"] == self.block_once_on_frontier
                    and not self._blocked_already
                ):
                    self._blocked_already = True
                    # Advance partially before stopping cleanly in front of the obstacle.
                    self.pose = [0.5 * (self.pose[0] + final[0]), 0.5 * (self.pose[1] + final[1]), self.pose[2]]
                    self._actions[aid] = {
                        "action_id": aid,
                        "state": "blocked",
                        "physical_stop_verified": True,
                        "block": {"kind": "obstacle", "message": "chair leg ahead", "nearest_obstacle_m": 0.42},
                        "map_result": {
                            "final_pose": list(self.pose),
                            "distance_travelled_m": 0.4,
                            "angle_travelled_rad": 0.1,
                        },
                    }
                else:
                    dist = math.hypot(final[0] - self.pose[0], final[1] - self.pose[1])
                    self.pose = [final[0], final[1], kwargs.get("final_yaw_rad", self.pose[2])]
                    if target_f is not None:
                        self.visited.add(target_f["id"])
                        self.free_area_m2 += 2.2
                    self._actions[aid] = {
                        "action_id": aid,
                        "state": "succeeded",
                        "physical_stop_verified": True,
                        "map_result": {
                            "final_pose": list(self.pose),
                            "distance_travelled_m": dist,
                            "angle_travelled_rad": 0.3,
                        },
                    }
            return {"action_id": aid, "state": "accepted"}
        if tool == "evo_action_status":
            return self._actions[kwargs["action_id"]]
        if tool == "rax_map_export":
            name = kwargs.get("name", "room_map")
            return {
                "name": name,
                "width": 120,
                "height": 100,
                "resolution_m": 0.05,
                "origin": [-3.0, -2.5, 0.0],
                "voxel_count": 4820,
                "files": {
                    "pgm": f"maps/{name}/{name}.pgm",
                    "yaml": f"maps/{name}/{name}.yaml",
                    "ply": f"maps/{name}/{name}.ply",
                    "preview_png": f"maps/{name}/{name}_preview.png",
                    "metadata_json": f"maps/{name}/{name}_metadata.json",
                },
            }
        raise AssertionError(f"unexpected tool call: {tool} {kwargs}")


def test_room_explorer_scans_avoids_dynamic_obstacle_replans_returns_and_exports():
    ctx = SyntheticRoomContext(block_once_on_frontier="f0")
    room_map = RoomMap(ctx)
    explorer = RoomExplorer(
        room_map,
        map_name="lab_42",
        initial_scan_steps=4,
        max_iterations=15,
        blacklist_ttl_steps=2,
        return_to_start=True,
        local_scan_on_block=True,
        export_every=0,
        settle_s=0.0,
    )
    summary = explorer.explore()
    assert summary["ok"] is True
    assert summary["avoidances"] == 1
    assert summary["stop_reason"] == "no_reachable_frontiers"
    assert summary["returned_to_start"] is True
    assert summary["export"]["name"] == "lab_42"
    assert summary["export"]["files"]["ply"] == "maps/lab_42/lab_42.ply"
    assert math.hypot(summary["final_pose"][0], summary["final_pose"][1]) < 0.05

    # Verify all 3 frontiers were eventually explored after f0 was initially blocked and blacklisted.
    assert ctx.visited == {"f0", "f1", "f2"}
    event_kinds = [e["event"] for e in summary["events"]]
    assert "initial_scan" in event_kinds
    assert "local_scan" in event_kinds
    assert "return_to_start" in event_kinds


def test_room_map_refuses_when_mapping_not_configured_or_sensors_stale():
    class UnconfiguredCtx:
        def value(self, tool, **kwargs):
            del kwargs
            assert tool == "evo_capabilities"
            return {"mapping": {"configured": False}}

    with pytest.raises(MappingError, match="not configured"):
        RoomMap(UnconfiguredCtx())

    stale_ctx = SyntheticRoomContext(sensors_fresh=False)
    explorer = RoomExplorer(RoomMap(stale_ctx), settle_s=0.0)
    with pytest.raises(MappingError, match="not fresh"):
        explorer.explore()


def test_mapping_cli_dispatches_state_plan_export_and_explore(monkeypatch, capsys):
    ctx = SyntheticRoomContext(block_once_on_frontier=None)
    monkeypatch.setattr("sdk.mapping.Context", lambda: ctx)

    assert mapping_main(["state", "--include-png"]) == 0
    out_state = json.loads(capsys.readouterr().out)
    assert out_state["sensors_fresh"] is True

    assert mapping_main(["plan", "--frontier", "f0"]) == 0
    out_plan = json.loads(capsys.readouterr().out)
    assert out_plan["reachable"] is True

    assert mapping_main(["export", "--name", "cli_map"]) == 0
    out_exp = json.loads(capsys.readouterr().out)
    assert out_exp["name"] == "cli_map"


def test_map_room_policy_bundle_passes_contract_check_and_offline_replay():
    bundle_dir = ROOT / "tasks" / "map_room" / "policy"
    report = check_policy_bundle(bundle_dir, verify_hashes=True)
    assert report["ok"] is True, report

    # Override settle_s=0 via synthetic replay episode.
    ctx1 = SyntheticRoomContext(block_once_on_frontier="f0")
    ctx2 = SyntheticRoomContext(block_once_on_frontier=None)
    # Patch time.sleep inside sdk.mapping so replay runs instantaneously.
    orig_sleep = __import__("sdk.mapping", fromlist=["time"]).time.sleep
    __import__("sdk.mapping", fromlist=["time"]).time.sleep = lambda _: None
    try:
        replay = replay_policy(bundle_dir, [("blocked_then_clear", ctx1), ("open_room", ctx2)])
    finally:
        __import__("sdk.mapping", fromlist=["time"]).time.sleep = orig_sleep

    assert replay["episodes"] == 2
    assert replay["passed"] == 2
    assert replay["pass_rate"] == 1.0
    assert replay["results"][0]["result"]["avoidances"] == 1
    assert replay["results"][1]["result"]["returned_to_start"] is True


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_wait_never_previews_or_moves(timeout):
    ctx = SyntheticRoomContext()
    room = RoomMap(ctx)
    with pytest.raises(ValueError):
        room.move(delta=[0, 0, 1], timeout_s=timeout)
    assert all(tool not in ("rax_map_preview", "rax_map_move") for tool, _ in ctx.calls)


def test_blocked_initial_scan_exports_without_translation_or_return():
    ctx = SyntheticRoomContext()
    value = ctx.value
    def blocked(tool, **kwargs):
        if tool == "rax_map_preview":
            return {"valid": False, "pose": list(ctx.pose)}
        return value(tool, **kwargs)
    ctx.value = blocked
    result = RoomExplorer(RoomMap(ctx), settle_s=0).explore()
    assert result["stop_reason"] == "initial_scan_blocked" and not result["ok"]
    assert result["export"]["files"]["pgm"]
    assert not any(t in ("rax_map_move", "rax_map_plan") for t, _ in ctx.calls)


def test_explorer_respects_distance_and_deadline_on_each_leg(monkeypatch):
    ctx = SyntheticRoomContext()
    result = RoomExplorer(RoomMap(ctx), settle_s=0, max_distance_m=0.1).explore()
    assert result["stop_reason"] == "max_distance" and result["total_distance_m"] <= 0.1
    assert all("waypoints" not in args and args["max_distance_m"] <= 0.1
               for tool, args in ctx.calls if tool == "rax_map_move")
    clock = [0.]
    ctx = SyntheticRoomContext()
    value = ctx.value
    def expire(tool, **kwargs):
        if tool == "rax_map_preview":
            clock[0] += 2
        return value(tool, **kwargs)
    ctx.value = expire
    monkeypatch.setattr("sdk.mapping.time.monotonic", lambda: clock[0])
    summary = RoomExplorer(RoomMap(ctx), max_duration_s=1, settle_s=0).explore()
    assert summary["stop_reason"] == "max_duration"
    assert not any(t == "rax_map_move" for t, _ in ctx.calls)


def test_return_uses_measured_home_and_chunks_long_routes():
    ctx = SyntheticRoomContext(block_once_on_frontier=None)
    ctx.pose = [4., 1., 0.7]
    home = list(ctx.pose)
    summary = RoomExplorer(RoomMap(ctx), max_iterations=1, settle_s=0).explore()
    assert summary["returned_to_start"]
    assert summary["final_pose"] == pytest.approx(home)
    goals = [args for tool, args in ctx.calls if tool == "rax_map_move" and "waypoints" in args]
    assert len(goals) > 2 and all(len(g["waypoints"]) == 1 for g in goals)
    prev = home[:2]
    for goal in goals:
        point = goal["waypoints"][0]
        assert math.dist(prev, point) <= 1.5
        prev = point
    with pytest.raises(ValueError, match="32"):
        RoomMap(ctx).preview(waypoints=[[0, 0]] * 33)
