# Navigate (`navigate`)

Autonomously navigate Evo inside the environment to complete the requested mission goal (for example, searching a room to find an object, approaching a target, or patrolling an area) without requiring online map building.

## How to move

- **Check readiness first:** Verify `evo_status` (`armed: true`, `feedback_fresh: true`) and `rax_map_state` (`sensors_fresh: true`; check `semantic.detector_fresh`, `semantic.active_humans_pets`, and `safe_sage.available`).
- **Mapless continuous navigation:** Follow the `base-navigation` skill and drive with `rax_map_move` (or `python -m api.mapping move`). Do **not** build or export a room map unless the goal explicitly asks for one.
- **Keep motion smooth and fast (`0.25–0.30 m/s`):** Because VLM turns take several seconds, issue longer-horizon continuous commands—`1.5–4.0 m` `delta` moves, multi-waypoint paths, or `3–5 s` timed `velocity` sweeps—rather than choppy short steps. Pass `retarget=true` while moving to blend seamlessly into a new heading or waypoint without stopping.
- **Let Evo handle real-time avoidance while you choose high-level direction:** During any `rax_map_move`, Evo continuously runs dual-camera human/pet detection, Safe-SAGE Laplace-modulated Poisson safety fields, Field A\*, 12-step MPC, 50 Hz CBF-QP deflection, and geometric braking checks. Before selecting each high-level move, inspect `base.jpg` via `evo_observe` to locate targets, spot doorways, and steer away from people or overhanging furniture.
- **Stay in the current room unless told otherwise:** Do not exit through doorways or partition openings into adjacent rooms unless the mission goal asks you to leave the room.
- **Recover cleanly from blocks:** If a move returns `state == "blocked"` (`physical_stop_verified == true`), inspect `base.jpg` and `rax_map_state`, turn in place or pick a clear alternate path, and continue.

## Completion

- Once the mission goal is achieved (for example, the requested object is clearly visible in `base.jpg`), stop cleanly, capture a final `evo_observe` confirmation frame, and report the outcome with the target's approximate relative direction and distance.
