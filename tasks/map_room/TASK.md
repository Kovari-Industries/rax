# Map Room (`map_room`)

Autonomously drive Evo around the room while continuously avoiding obstacles,
building a 2D occupancy map and 3D point cloud, and exporting the room map
artifacts under `maps/room_map/`.

## Goal and constraints

- **Current room only:** Map only the room Evo starts in. Do **not** exit through doorways, partition openings, or floor transitions into adjacent spaces (such as the manufacturing and assembly room). Inspect camera views (`evo_observe`) before driving toward openings, and pass `--bounds` / `--exclude-zone` to `api.mapping explore` (or `RoomExplorer(bounds_xy=..., exclude_zones=...)`) so frontiers and planned routes stay inside the current room.
- Follow the `room-mapping` skill (or run `python -m api.mapping explore --name room_map` / `api.mapping.RoomExplorer`).
- Before each translation, inspect `base.jpg` from `evo_observe`. Never drive toward a person or an overhanging chair or table visible in the image, even if the map shows free space.
- Verify readiness first (`python -m api.mapping check --include-png`), complete an initial 360° in-place scan before translating, explore reachable frontiers inside the current room while replanning around any `state == "blocked"` obstacles, return to the measured starting pose for loop closure, and export `room_map` (or export the partial map if the initial sweep is blocked).

## Deliverables

- `maps/room_map/room_map.pgm` and `maps/room_map/room_map.yaml` (ROS `map_server` 2D occupancy grid)
- `maps/room_map/room_map.ply` (binary little-endian 3D point cloud)
- `maps/room_map/room_map_preview.png` (top-down occupancy map + trajectory preview)
- `maps/room_map/room_map_metadata.json` (coverage, trajectory, sensor sources, and Evo MCAP reference)
