---
name: base-navigation
description: Drive the Evo v4 holonomic swerve base with open-loop velocity (`evo_drive`) or optional calibrated lidar moves (`rax_move_base`).
---
# Base navigation

Evo v4 has a three-wheel holonomic swerve base (`base_link`: **+X forward, +Y left, +yaw left**).

## Before moving

1. Check `evo_capabilities.base_velocity_limits`, `allowed_actions`, and `evo_status` (`armed`, `feedback_fresh`).
2. Keep arms tucked clear of obstacles (for `rax_move_base`, stow arms and carriage to `evo_capabilities.scene.settings.travel_joints`). Account for measured `hip_pitch_joint` in the travel envelope; stop the base before changing hip pitch.
3. Inspect the head view (`base`) and an empty wrist view along the path (see [whole-body-control](../whole-body-control/SKILL.md) for neck ranges); reverse cautiously through space already verified.

## Control methods

- **`evo_drive`:** Open-loop `velocity: [vx, vy, yaw_rate]` (`0 < duration_s <= 10`, optional `valid_until_us` <= 200 ms ahead for closed-loop callers). Start with conservative speeds and short durations; judge travel from fresh images.
- **`rax_move_base` (when `evo_capabilities.scene.configured` is true):** Closed-loop lidar `delta: [dx_m, dy_m, yaw_rad]` (pure rotation OR pure translation, optional `doorway_id`). Dry-run with `rax_base_preview`, or use `api.base.Base(ctx)` (`observe_scene`, `rotate_base`, `translate_base`, `align_base_angle`, `align_base_distance`, `align_base_lateral`).
- **`rax_map_move` (when `evo_capabilities.mapping.configured` is true):** Continuous 50 Hz obstacle-avoiding navigation that works **without building an online map** — pass base-frame `delta: [dx_m, dy_m, yaw_rad]`, `waypoints: [[x, y], ...]`, or a timed `velocity: [vx, vy, wz]` + `duration_s` (e.g. `5.0 s` exploratory/search moves at `0.25–0.30 m/s`, optional `speed_mps`, and `retarget: true` to blend consecutive moves without stopping). For custom room-search tasks (e.g. finding an object), combine `evo_observe` (`base` 180° view) with `rax_map_move` (or `python -m api.mapping move`); for full room mapping see [room-mapping](../room-mapping/SKILL.md).

## After motion

Wait for `physical_stop_verified: true`. Because `base_link` moves with the robot, **discard prior `base_link` coordinates and rays** and re-observe.

See [whole-body-control](../whole-body-control/SKILL.md), [room-mapping](../room-mapping/SKILL.md), [object-localization](../object-localization/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).
