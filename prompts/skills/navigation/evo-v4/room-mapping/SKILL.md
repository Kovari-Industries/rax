---
name: room-mapping
description: Autonomously map a room with Evo v4 while avoiding obstacles using live occupancy mapping (`rax_map_*`) and `api.mapping`.
uses: [robot-interface, base-navigation]
---
# Room mapping

Use the live room-mapping subsystem (`rax_map_state`, `rax_map_plan`, `rax_map_preview`, `rax_map_move`, `rax_map_export`) when `evo_capabilities.mapping.configured` is `true`. See the live MCP schemas for exact arguments.

## Code-enforced safety and readiness

- **Capability and status checks:** Run `python -m api.mapping check` (or `RoomMap.check_ready()`) before moving; `RoomExplorer.explore()` runs this automatically (`mapping.configured`, `"drive"` in `allowed_actions`, `armed`, `feedback_fresh`, `recording`, `state.fault == null`, `sensors_fresh`). RAX enforces `allowed_actions` (in a drive-only mapping profile, turn the base to scan with the front depth sensor) and locks the station profile's `align_heading_first` and `require_known_free` settings.
- **Bounded segments & budgets:** Evo verifies the measured body envelope, usable point cloud, and synchronized odometry before each pulse. Keep direct `rax_map_move` goals within `evo_capabilities.mapping.max_route_segment_m` and 32 waypoints, or use `RoomExplorer` (which chunks longer routes and enforces remaining distance/time limits, including return to the measured start pose).

## Exploration workflow

The front depth sensor points down at 60° and mainly sees surfaces at or below about 0.20 m in the base frame. Use head images when you need to resolve obstacles above that band. Optional camera logging records observations after successful exploration moves. It does not interpret the images.

### Optional mission boundaries

Apply room limits only if the mission requests them. In that case, use measured map coordinates. `--bounds` and `--exclude-zone` (Python `bounds_xy` and `exclude_zones`, also supported as optional parameters in the bundled mapping policy) are enforced in code on the initial pose, every candidate exploration route, every dispatched segment, and the automatic return route. If the planned return route leaves the configured scope, `RoomExplorer` refuses it without moving (`state: "out_of_scope"`) and exports the map cleanly.

### Exploration steps

1. **Initial 360° in-place scan:** Save the measured start pose, then rotate 360° in bounded in-place steps before any translation so the front RGB-D sensor observes surrounding obstacles. If the initial sweep is blocked, stop and export the partial map.
2. **Frontier exploration & reactive obstacle avoidance:** Pick a reachable frontier in the mission area from `rax_map_state(include_png=true)`, plan with `rax_map_plan`, and drive with `rax_map_move`. When a move ends with `state == "blocked"` (`physical_stop_verified == true`), make bounded base turns in place (if clearance permits) to map the obstruction, blacklist that approach, and replan.
3. **Loop-closure return and export:** When no reachable frontiers remain (or coverage plateaus), plan back to the measured starting position and heading for closed-loop MCAP overlap, then call `rax_map_export(name="room_map")`.

## Python helper and CLI (`api.mapping`)

```python
from api.mapping import RoomExplorer, RoomMap

with RoomMap() as room_map:
    summary = RoomExplorer(room_map, map_name="room_map").explore()
```

```bash
python -m api.mapping check --include-png
python -m api.mapping explore --name room_map --max-steps 40
python -m api.mapping export --name room_map
```

See [base-navigation](../base-navigation/SKILL.md) and [robot-interface](../robot-interface/SKILL.md).
