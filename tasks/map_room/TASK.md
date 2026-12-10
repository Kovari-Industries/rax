# Map Room (`map_room`)

Autonomously drive Evo through the requested area while continuously avoiding obstacles,
building a 2D occupancy map and 3D point cloud, and exporting the room map
artifacts under `maps/room_map/`.

## Goal and constraints

- Apply room boundaries only when the mission requests them. In that case, check the full route, including the return, against the requested area. See the room-mapping skill for the limits of automatic exploration.
- Follow the `room-mapping` skill (or run `python -m api.mapping explore --name room_map` / `api.mapping.RoomExplorer`).
- Avoid people and overhanging obstacles. Use camera views when map clearance is uncertain.
- Verify readiness first (`python -m api.mapping check --include-png`), complete an initial 360° in-place scan before translating, explore reachable frontiers in the mission area while replanning around any `state == "blocked"` obstacles, return to the measured starting pose for loop closure, and export `room_map` (or export the partial map if the initial sweep is blocked).

## Deliverables

- `maps/room_map/room_map.pgm` and `maps/room_map/room_map.yaml` (ROS `map_server` 2D occupancy grid)
- `maps/room_map/room_map.ply` (binary little-endian 3D point cloud)
- `maps/room_map/room_map_preview.png` (top-down occupancy map + trajectory preview)
- `maps/room_map/room_map_metadata.json` (coverage, trajectory, sensor sources, and Evo MCAP reference)
