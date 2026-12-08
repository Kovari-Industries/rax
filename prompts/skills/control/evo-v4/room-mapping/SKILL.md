---
name: room-mapping
description: Autonomously map a room with Evo v4 while avoiding obstacles using live occupancy mapping (`rax_map_*`) and `api.mapping`.
---
# Room mapping

Use the live room-mapping subsystem when `evo_capabilities.mapping.configured` is `true` to drive Evo around a room, avoid obstacles continuously, explore unknown frontiers, and export 2D/3D maps.

## Prerequisites

1. Inspect `evo_capabilities`:
   - Confirm `mapping.configured == true`, `mapping.sources`, `mapping.resolution_m`, and `mapping.align_heading_first`.
   - Respect `allowed_actions` (room-mapping profiles typically permit `drive` and `move_neck` only; do not command arms or grippers).
2. Inspect `evo_status`:
   - Confirm `armed == true`, `feedback_fresh == true`, `recording == true`, and `state.fault == null`.
3. Call `rax_map_state(include_png=true)` and confirm `sensors_fresh == true` before moving.

## Mapping MCP tools

| Tool | Purpose |
|---|---|
| `rax_map_state` | Read robot `pose` in `map` frame, `sensors_fresh`, `coverage`, 36-sector `polar_clearance`, and ranked `frontiers`. Pass `include_png=true` (and optional `planned_path`) to inspect a top-down PNG. |
| `rax_map_plan` | Plan an obstacle-avoiding waypoint path across known-free cells to `frontier_id` or map-frame `goal: [x, y]`. Never moves the robot. |
| `rax_map_preview` | Dry-run `delta: [dx, dy, yaw_rad]` or `waypoints: [[x, y], ...]` against live obstacle scans and the occupancy grid without moving. |
| `rax_map_move` | Execute obstacle-checked closed-loop base pulses along `delta` or `waypoints`. Poll with `rax_wait_action` or `evo_action_status`. Returns `succeeded`, `blocked` (clean verified stop with obstacle telemetry for replanning), `cancelled`, or `failed`. |
| `rax_map_export` | Save `maps/<name>/<name>.{pgm,yaml,ply}`, `<name>_preview.png`, and `<name>_metadata.json` inside the workspace. |

## Safe room-mapping workflow

1. **360° initial scan in place:** Because a front-mounted RGB-D camera sees forward only, rotate 360° in place in bounded steps (for example six `~1.05 rad` turns) before any translation. Pure in-place rotations remain permitted while `require_known_free` blocks translating into unknown cells.
2. **Plan and drive frontiers:** Pick the top-scoring reachable frontier from `rax_map_state`, plan via `rax_map_plan(frontier_id=...)`, and execute via `rax_map_move(waypoints=...)`. Keep `align_heading_first: true` so the front sensor faces the direction of travel before moving.
3. **React cleanly to `state == "blocked"`:** If an unmapped or moving obstacle enters the swept footprint + margin, Evo stops cleanly (`physical_stop_verified: true`) and reports `block` details. Rotate slightly left/right in place to observe the object's boundaries, blacklist that approach, and replan around it.
4. **Close the loop and export:** When no reachable frontiers remain (or coverage plateaus), plan back to the measured starting position and heading for strong loop-closure overlap in the recorded Evo MCAP, then run `rax_map_export(name="room_map")`.

Save the measured pose before the first turn. If the initial sweep is blocked, stop and export the partial map. Motion requires a usable cloud and synchronized odometry. Evo checks the measured body envelope before each drive pulse. Keep each direct goal within the advertised segment limit and 32 waypoints. Use `RoomExplorer` to split longer routes and enforce the remaining time and travel limits, including the return.

## Python helper (`api.mapping`)

`api.mapping` wraps the full workflow over `RAX_MCP_SOCKET`:

```python
from api.mapping import RoomExplorer, RoomMap

with RoomMap() as room_map:
    summary = RoomExplorer(room_map, map_name="room_map").explore()
```

Or invoke directly from the workspace shell:

```bash
python -m api.mapping state --include-png
python -m api.mapping explore --name room_map --max-steps 40
python -m api.mapping export --name room_map
```

See [base-navigation](../base-navigation/SKILL.md) and [robot-interface](../robot-interface/SKILL.md).
