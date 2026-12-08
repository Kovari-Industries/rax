---
name: base-navigation
description: Drive the Evo v4 holonomic swerve base with open-loop velocity (`evo_drive`) or optional calibrated lidar moves (`rax_move_base`).
---
# Base navigation

Evo v4 has a three-wheel holonomic swerve base. In `base_link`, **+X is forward, +Y is left, and +yaw turns left**.

## Before moving the base

1. Check `evo_capabilities.base_velocity_limits` and `evo_status` (`armed`, `feedback_fresh`).
2. Keep arms clear of obstacles and tucked closer to the body for longer drives, tight spaces, or carried loads. (Only `rax_move_base` strictly enforces `travel_joints`.)
3. Inspect the head RGB view and use an empty wrist for a second view along the intended path. The head cannot look directly behind the base, so reverse cautiously through space you already checked.

| Head joint | URDF range (rad) | Sign |
|---|---|---|
| `neck_yaw_joint` | `-1.5708` to `+1.5708` | `+` turns left (`0` = forward) |
| `neck_pitch_joint` | `-0.31` to `+0.456` | `+` looks down (`0` = level) |

On `jetson-112` the three ME450 LiDARs await backend integration. Use the
measured hip pitch when checking the travel envelope. To change the lean,
stop the base and check stationary odometry before `evo_move_hip`.

Keep calibrated transforms, camera extrinsics, depth offsets and scale parameters
fixed when a single image suggests a different distance. Change calibration only
after an objective multi-view reprojection residual or a measured physical contact
check confirms the error. Use `python -m api.perception overlay` to compare
the planned path with landmarks in calibrated frames before dispatch.

## Control methods

| Tool | Command | Behavior and constraints |
|---|---|---|
| `evo_drive` | `velocity: [vx, vy, yaw_rate]` in `base_link`, `0 < duration_s <= 10` | Open-loop holonomic velocity (can combine translation and yaw). Duration starts when Evo sends the first velocity tick. Requires fresh odometry; no automatic obstacle avoidance or closed-loop displacement. |
| `rax_move_base` | `delta: [dx_m, dy_m, yaw_rad]` in starting `base_link`, optional `doorway_id` | Closed-loop lidar move. Requires `evo_capabilities.scene.configured`, configured `travel_joints` (arms + carriage), and **pure rotation OR pure translation** (cannot mix `[dx, dy]` with nonzero `yaw`). Monitors obstacles and floor support. |

### Using `evo_drive`
- Start with conservative speeds and short durations; judge actual travel from fresh images (elapsed time does not equal exact displacement).
- Optional `valid_until_us` is an absolute Unix microsecond deadline at most 200 ms ahead (mainly used by closed-loop callers; omit for normal open-loop pulses).

### Using `rax_move_base` (when `evo_capabilities.scene.configured` is true)
- Stow arms and carriage to `evo_capabilities.scene.settings.travel_joints` first (e.g., with `evo_move_body` or `evo_move_joints` + `evo_move_carriage`).
- In Python, `api.base.Base(ctx)` provides `observe_scene()`, `rotate_base(angle_rad)`, `translate_base(dx_m, dy_m)`, and surface alignment (`align_base_angle`, `align_base_distance`, `align_base_lateral`).
- For direct tool calls, you can dry-run with `rax_base_preview` first, then send the delta to `rax_move_base`.

## After motion

Wait for `evo_action_status` to reach a terminal state with `physical_stop_verified: true`. Because `base_link` moves with the robot, **discard prior `base_link` target coordinates and rays** after any base move and re-observe.

See [whole-body-control](../whole-body-control/SKILL.md), [room-mapping](../room-mapping/SKILL.md), [object-localization](../object-localization/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).
