# Navigate (`navigate`)

Autonomously navigate Evo inside the environment to complete the requested mission goal (for example, searching a room to find an object, approaching a target, or patrolling an area) without requiring online map building.

## How to move

- **Check readiness first:** Verify `evo_status` (`armed: true`, `feedback_fresh: true`) and `rax_map_state` (`sensors_fresh: true`; check `semantic.detector_fresh`, `semantic.active_humans_pets`, and `safe_sage.available`).
- **Mapless continuous navigation:** Follow the `base-navigation` skill's receding-horizon `rax_map_move` workflow (or `python -m api.mapping move`) to keep Evo moving smoothly (`retarget=true` before each segment ends, rather than stop-think-go) while Evo handles real-time obstacle and human/pet avoidance. Use `base.jpg` via `evo_observe` to locate targets, spot doorways, and steer high-level waypoints. Do **not** build or export a room map unless the goal explicitly asks for one.
- **Stay in the current room unless told otherwise:** Do not exit through doorways or partition openings into adjacent rooms unless the mission goal asks you to leave the room.
- **Recover cleanly from blocks:** If a move returns `state == "blocked"` (`physical_stop_verified == true`), inspect `base.jpg` and `rax_map_state`, turn in place or pick a clear alternate path, and continue.

## Completion

- Once the mission goal is achieved (for example, the requested object is clearly visible in `base.jpg`), stop cleanly, capture a final `evo_observe` confirmation frame, and report the outcome with the target's approximate relative direction and distance.
