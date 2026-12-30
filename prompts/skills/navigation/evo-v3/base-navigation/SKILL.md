---
name: base-navigation
description: Drive the Evo v3 holonomic swerve base with open-loop velocity (`evo_drive`) or optional calibrated lidar moves (`rax_move_base`).
requires: [navigation]
uses: [robot-interface, whole-body-control]
---
# Base navigation

Evo v3 has a three-wheel holonomic swerve base (`base_link`: **+X forward, +Y left, +yaw left**).

## Before moving the base

1. Check `evo_capabilities.base_velocity_limits` and `evo_status` (`armed`, `feedback_fresh`).
2. Keep arms clear and tucked for longer drives, tight spaces, or carried loads (only `rax_move_base` strictly enforces `travel_joints`).
3. Look along the path with `evo_move_neck` (`+yaw` left, `+pitch` down; see `evo_capabilities.model.limits`) and inspect fresh `evo_observe` views. The head cannot look directly behind the base, so reverse cautiously through checked space.

## Control methods

| Tool | Command | Notes |
|---|---|---|
| `evo_drive` | `velocity: [vx, vy, yaw_rate]`, `0 < duration_s <= 10` | Open-loop holonomic velocity (duration starts at first velocity tick; no obstacle avoidance). Start slow and verify travel visually. Omit `valid_until_us` for normal pulses. |
| `rax_move_base` | `delta: [dx_m, dy_m, yaw_rad]`, optional `doorway_id` | Closed-loop lidar move; requires `evo_capabilities.scene.configured`, `travel_joints` stowed, and **pure rotation OR pure translation**. Monitors obstacles and floor support. |

When `evo_capabilities.scene.configured` is true, Python callers can use `api.base.Base(ctx)` (`observe_scene`, `rotate_base`, `translate_base`, `align_base_angle`, `align_base_distance`, `align_base_lateral`), or dry-run direct calls with `rax_base_preview`.

## After motion

Wait for a terminal result with `physical_stop_verified: true`. Because `base_link` moves with the robot, discard prior `base_link` coordinates/rays and re-observe.

See [whole-body-control](../whole-body-control/SKILL.md), [object-localization](../object-localization/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).
