# Map Room (`map_room`)

Autonomously drive Evo around the room while continuously avoiding obstacles,
building a 2D occupancy map and 3D point cloud, and exporting the resulting room
map artifacts inside `maps/<name>/`.

## Operating Requirements

1. **Check capabilities and station readiness first:**
   - Call `evo_capabilities` and confirm `mapping.configured == true`.
   - Call `evo_status` and confirm `armed == true`, `feedback_fresh == true`, `recording == true`, and `state.fault == null`.
   - Respect `allowed_actions` (on `jetson-112` room mapping, only `drive` and `move_neck` are permitted; do not attempt arm or gripper actions).
2. **Initial 360° safety scan:**
   - Before translating away from the start pose, call `rax_map_state(include_png=true)` to verify `sensors_fresh == true` and rotate 360° in bounded in-place steps so the front RGB-D sensor observes all surrounding obstacles.
3. **Obstacle-avoiding frontier exploration:**
   - Use `rax_map_state(include_png=true)` to inspect explored floor coverage, 36-sector polar clearances, and ranked exploration frontiers.
   - Use `rax_map_plan(frontier_id=...)` to compute a collision-checked path across known-free cells with footprint + safety-margin clearance.
   - Drive planned paths with `rax_map_move(waypoints=...)` (or run the autonomous `api.mapping.RoomExplorer` loop / `python -m api.mapping explore`).
   - Whenever `rax_map_move` terminates with `state == "blocked"` (`physical_stop_verified == true`), treat it as a normal obstacle encounter: pan in place to map the obstruction, blacklist that blocked approach, and replan around the object. Never disable `require_known_free` or force motion into unmapped space.
4. **Loop-closure return and export:**
   - When no reachable frontiers remain (or coverage plateaus), plan back to the measured starting position and heading so the recorded MCAP captures a closed loop for offline `evo_slam` refinement.
   - Export the final room map via `rax_map_export(name="room_map")`.

Save the measured pose before the first turn. If the initial sweep is blocked, stop and export the partial map. Motion requires a usable cloud and synchronized odometry. Evo checks the measured body envelope before each drive pulse. Keep each direct goal within the advertised segment limit and 32 waypoints. Use `RoomExplorer` to split longer routes and enforce the remaining time and travel limits, including the return.

## Deliverables

- `maps/room_map/room_map.pgm` and `maps/room_map/room_map.yaml` (ROS `map_server` 2D occupancy grid)
- `maps/room_map/room_map.ply` (binary little-endian 3D point cloud)
- `maps/room_map/room_map_preview.png` (top-down occupancy map + trajectory preview)
- `maps/room_map/room_map_metadata.json` (coverage area, trajectory, sensor sources, and Evo MCAP reference for offline `evo_slam`)
