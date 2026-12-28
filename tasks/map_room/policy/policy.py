"""Compiled Pixel-Code-Policy for autonomous obstacle-avoiding room mapping.

Executes exclusively through the RAX MCP tool interface (`rax_map_*`, `evo_*`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _import_mapping():
    try:
        from api.mapping import RoomExplorer, RoomMap
    except ImportError:
        from sdk.mapping import RoomExplorer, RoomMap
    return RoomMap, RoomExplorer


def run(
    ctx: Any,
    parameters: dict[str, Any],
    *,
    workspace: Path | None = None,
    execute: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run (or dry-run) autonomous room mapping with live obstacle avoidance."""
    del workspace, output_dir
    RoomMap, RoomExplorer = _import_mapping()
    room_map = RoomMap(ctx)
    state = room_map.state(include_png=True)
    if state.get("sensors_fresh") is not True:
        return {
            "ok": False,
            "why": "mapping sensors are not fresh",
            "measured": {"pose": state.get("pose"), "scan_count": state.get("scan_count", 0)},
        }

    if not execute:
        frontiers = state.get("frontiers") or []
        plan = None
        if frontiers:
            plan = room_map.plan(frontier_id=frontiers[0]["id"])
        return {
            "ok": True,
            "dry_run": True,
            "measured": {
                "pose": state.get("pose"),
                "coverage": state.get("coverage"),
                "frontier_count": len(frontiers),
                "first_plan": plan,
            },
        }

    explorer = RoomExplorer(
        room_map,
        map_name=str(parameters.get("map_name", "room_map")),
        initial_scan_steps=int(parameters.get("initial_scan_steps", 6)),
        max_iterations=int(parameters.get("max_iterations", 40)),
        max_distance_m=float(parameters.get("max_distance_m", 60.0)),
        max_duration_s=float(parameters.get("max_duration_s", 600.0)),
        min_frontier_cells=int(parameters.get("min_frontier_cells", 4)),
        blacklist_radius_m=float(parameters.get("blacklist_radius_m", 0.45)),
        blacklist_ttl_steps=int(parameters.get("blacklist_ttl_steps", 6)),
        plateau_patience=int(parameters.get("plateau_patience", 4)),
        min_area_gain_m2=float(parameters.get("min_area_gain_m2", 0.15)),
        return_to_start=bool(parameters.get("return_to_start", True)),
        local_scan_on_block=bool(parameters.get("local_scan_on_block", True)),
        export_every=int(parameters.get("export_every", 5)),
        observe_cameras=bool(parameters.get("observe_cameras", False)),
        settle_s=float(parameters.get("settle_s", 0.25)),
        bounds_xy=parameters.get("bounds_xy"),
        exclude_zones=parameters.get("exclude_zones"),
    )
    return explorer.explore()
