# Navigate (`navigate`)

Autonomously navigate Evo inside the environment to complete the requested mission goal (for example, searching a room to find an object, approaching a target, or patrolling an area) without requiring online map building.

## How to move

- **Check readiness first:** Verify `evo_status` (`armed: true`, `feedback_fresh: true`) and `rax_map_state` (`sensors_fresh: true`; check `semantic.detector_fresh`, `semantic.active_humans_pets`, and `safe_sage.available`).
- **Mapless continuous navigation:** Follow the `base-navigation` skill and drive with `rax_map_move` (or `python -m api.mapping move`). Do **not** build or export a room map unless the goal explicitly asks for one.
- **Use a receding-horizon loop (`0.25–0.30 m/s`) instead of stop-think-go:** Start a longer-horizon `rax_map_move` (`1.5–4.0 m` `delta`, multi-waypoint path, or `4–5 s` timed `velocity` sweep) without waiting for it to finish. While moving, poll `evo_observe` (`base`) and `rax_map_state` (check `navigation.remaining_distance_m` / `navigation.spline_horizon_remaining_s`) every ~`1.5–2.5 s` and send updated waypoints with `rax_map_move(..., retarget=true, action_id=<active ID>)` **before** the current segment finishes so Evo smoothly re-stitches its SE(2) spline without stopping. If you pause to think, Evo decelerates smoothly to rest at the end of its scheduled spline.
- **Let Evo own real-time avoidance while you choose high-level direction:** During any `rax_map_move`, Evo continuously runs dual-camera human/pet detection, Safe-SAGE Laplace-modulated Poisson safety fields, an adaptive SE(2) twist-spline scheduler (~7 Hz nominal, ~18 Hz when humans/pets are detected), 50 Hz spline tracking, velocity/TTC-coupled Poisson CBF-QP, and physical braking checks. Use `base.jpg` via `evo_observe` to locate targets, spot doorways, and steer high-level waypoints away from people or overhanging furniture.
- **Stay in the current room unless told otherwise:** Do not exit through doorways or partition openings into adjacent rooms unless the mission goal asks you to leave the room.
- **Recover cleanly from blocks:** If a move returns `state == "blocked"` (`physical_stop_verified == true`), inspect `base.jpg` and `rax_map_state`, turn in place or pick a clear alternate path, and continue.

## Completion

- Once the mission goal is achieved (for example, the requested object is clearly visible in `base.jpg`), stop cleanly, capture a final `evo_observe` confirmation frame, and report the outcome with the target's approximate relative direction and distance.
