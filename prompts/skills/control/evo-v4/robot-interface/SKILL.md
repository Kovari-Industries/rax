---
name: robot-interface
description: Use Evo v4 sensing, model queries, motion tools, and measured stop results. Read before robot control.
---
# Evo v4 robot interface

Kovari Evo v4.3 on `jetson-112` has a swerve base, hip pitch, single-stage carriage, v4.5 hybrid arms, OpenArm grippers and an AX-12A neck.
The exclusive `evo_agent_backend` owns its actuators. Use the registered MCP tools (or in Python,
`api.runtime.Context` and `api.evo.Evo`). Never bypass MCP with a controller SDK or ROS publisher.

## Frames and units

| Frame or quantity | Convention |
|---|---|
| `base_link` | +X forward, +Y left, +Z up. Moves with the base; re-observe targets after base motion. |
| `carriage_link` | Use capture-time FK at the measured carriage and hip positions to express palm targets in this frame. |
| `left_palm`, `right_palm` | Cartesian targets refer to the palms. Account for the palm-to-pad offset when approaching contact. |
| Cameras (`base`, `left_arm`, `right_arm`) | Three Waveshare RGB cameras. The head camera follows neck yaw and pitch and each wrist camera follows arm link 7. `evo_observe` delivers RGB JPEGs and, for depth-configured cameras (`evo_capabilities.depth_cameras`), registered 16-bit millimetre `<camera>_depth.png`. Use `evo_pixel_to_position` for RGB-D back-projection and `evo_camera_ray` for calibrated rays. See [object-localization](../object-localization/SKILL.md). |
| Units and rotations | SI units: joint and finger angles in radians (`position_rad`), carriage in metres (`position_m`), unit quaternions in `[x, y, z, w]` order. |

## Tools by level

| Level | Tools | Needs arming |
|---|---|---|
| Sense | `evo_capabilities`, `evo_status`, `evo_action_status`, `rax_wait_action`, `evo_observe`, `evo_history`, `evo_camera_ray`, `evo_pixel_to_position`, `evo_camera_geometry` | No |
| Plan / dry run | `evo_fk`, `evo_ik`, `evo_preview` | No |
| Task space | `evo_follow_path`, `evo_move_eef`, `evo_move_pair`, fixture-specific `evo_normal_slide` | Yes |
| Joint space | `evo_move_body`, `evo_move_joints`, `evo_move_hip`, `evo_move_carriage`, `evo_move_neck` | Yes |
| Gripper | `evo_set_grip`, `evo_gripper` | Yes |
| Base | `evo_drive`, or scene-configured `rax_move_base` | Yes |
| Optional scene / elevator | `rax_scene`, `rax_base_preview`, `rax_detect_buttons`, `rax_camera_ray` | No |
| Optional SAM | `evo_sam_segment`, `evo_sam_track`, `evo_sam_result`, `evo_sam_cancel` | No |
| Always allowed | `evo_cancel` for an action ID, `evo_hold` for measured hold and zero base velocity | No |

Harness tools (`status`, `request_operator`, `skill_library_merge`, and optional `gemini_generate`) are also listed in `MCP_SESSION.md`.

## Which tool for which motion

| Intent | Tool | Notes |
|---|---|---|
| Straight approach or withdrawal | `evo_follow_path` | Linear palm translation and shortest quaternion rotation. Interior waypoints can blend. |
| Reach an endpoint in open space | `evo_move_eef` | Endpoint IK and a joint-space trajectory. The palm path can curve. |
| Move two hands around a common midpoint | `evo_move_pair` | `separation` is left minus right (nonzero). Interior waypoints can blend. Opposite directions need an intermediate waypoint. |
| Coordinate arms, hip, carriage, and neck | `evo_move_body` | Include `hip_pitch_joint` in the joint `targets` map for coordinated hip motion. Omit `duration_s` for automatic timing. Use optional `speed_scale` to reduce speed. |
| Move arm joints | `evo_move_joints` | Arm joints only (`left_joint1..7`, `right_joint1..7`). |
| Change work height | `evo_move_carriage` | Moves both shoulders and the head camera together. |
| Lean the upper body | `evo_move_hip` | Positive `pitch_rad` leans forward. Both hip commands require stationary joint feedback and base odometry through preview, acceptance and first dispatch. |
| Set neck angles | `evo_move_neck` | `+yaw` left, `+pitch` down (`0` = level). |
| Drive the swerve base | `evo_drive` | Bounded open-loop `[vx, vy, yaw_rate]` velocity in `base_link`. |
| Measured lidar base move | `rax_move_base` | Closed-loop lidar `[dx, dy, yaw]` move; requires `evo_capabilities.scene.configured` and `travel_joints`. |
| Grasp or set finger angle | `evo_set_grip` or `evo_gripper` | Use `evo_set_grip(retain=True)` to grasp objects (allows a blocked jaw to finish cleanly and holds across moves). |
| Stop | `evo_cancel` or `evo_hold` | Poll `evo_action_status` until `physical_stop_verified: true`. |

## Capabilities and runtime guards

Read live `evo_capabilities` for the active profile:
- `evo_capabilities.model.limits`: URDF physical bounds (`lower`, `upper`, `velocity`, `effort`).
- `evo_capabilities.joint_limits`: backend motion limits (`velocity`, `acceleration`, `tolerance`).
- `evo_capabilities.workspace` and `base_velocity_limits`: palm workspace box and base velocity bounds.

Every motion tool validates joint bounds, velocity/acceleration limits, self-collision, and the palm workspace box from fresh state before moving. Use `evo_preview` for a dry run. Check scene clearance visually. Verify touchdown in fresh views. Use the bounded `evo_normal_slide` only with an independently calibrated arm and fixture.

`evo_preview` returns timing and limit margins. For trajectories with more than two samples, it returns the endpoints and a count. Set `include_trajectory` to `true` for checks that use intermediate samples.

| Runtime contract | Backend behavior |
|---|---|
| Heartbeat lease | 500 ms. Lease loss triggers a measured stop. |
| State freshness | 200 ms. `feedback_fresh` must be true before motion. |
| Drive expiry | Optional `valid_until_us` is an absolute Unix microsecond deadline at most 200 ms ahead. |
| Path budget | Up to 32 waypoints and 1500 generated samples at 50 Hz (~30 s total across all waypoints). |
| Stationary start & stop | Path/body moves start from stationary measured joints; terminal results report `physical_stop_verified`. |

## Execution, priority lanes, and recovery

1. **Check status at start:** Call `evo_status` to check `armed`, `feedback_fresh`, `active_action`, and measured joints. A supervised Evo start authorizes motion for the run; otherwise the operator arms through the dashboard or host CLI. The agent cannot arm itself.
2. **Execute and wait (avoid tight MCP polling loops):** Every motion tool returns `action_id` and `state: "accepted"`.
   - In Python scripts or multi-step routines, prefer `Evo(ctx).execute(tool, ...)` (waits in Python with zero extra LLM turns until `succeeded` and `physical_stop_verified: true`; pass `preview=True` if you also want a dry run first).
   - For direct MCP motion calls, wait with `rax_wait_action(action_id=..., wait_s=5.0)` (up to `10.0 s`) instead of polling `evo_action_status` turn-by-turn. If `timed_out: true` is returned while still `running`, call `rax_wait_action` again, observe, or `evo_cancel` (it never cancels on timeout). Reserve `evo_action_status` for instant non-blocking status checks.
3. **Concurrency lanes:**
   - `evo_cancel` and `evo_hold` bypass dispatch locks and frontend audit I/O.
   - `evo_sam_cancel` uses separate perception-cancel slots.
   - `evo_status` and `evo_action_status` use the priority lane.
   - `rax_wait_action` uses its own bounded wait lane and sleeps outside dispatch locks, so it never blocks `evo_observe`, `evo_status`, or `evo_cancel`.
   - Ordinary calls (`evo_observe`, motion tools, `gemini_generate`, harness `status`) share a single slot — competing calls return `"Frontend workers busy"` rather than queuing. Keep a separate `Context` in Python if you need to issue `evo_cancel` / `evo_hold` while another call is pending.
4. **Handle refusals vs stops:**
   - If Evo refuses a target (IK, joint limit, self-collision, workspace, start drift, or timeout), read the error, inspect a fresh observation/state, adjust the target or duration, and retry.
   - If an action finishes with `physical_stop_verified: false`, reports a hardware fault, or loses the adapter lease after an ambiguous motion RPC, stop and notify the operator (Evo blocks further motion after an unconfirmed stop until restart).

## Retained grips

`evo_set_grip(side=..., position_rad=..., retain=True)` keeps the finger command across subsequent arm/body actions while armed and leased. `evo_cancel`, `evo_hold`, disarm, faults, stale feedback, or lease loss clear retention and hold measured joints (without commanding the jaws open). See [grasping](../grasping/SKILL.md) and [cloth-handling](../cloth-handling/SKILL.md).

## Elevator primitives

Optional local lidar navigation and button detection are reported under `evo_capabilities.scene`. For swerve and lidar base moves, button pressing, and doorways (both direct visual control and optional lidar pipelines), see [base-navigation](../base-navigation/SKILL.md), [elevator-button-pressing](../elevator-button-pressing/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).

## SAM perception

Check `evo_capabilities.sam`. Use `evo_sam_segment` for one saved image or `evo_sam_track` for ordered captures from one camera (up to 64 frames, <= 10 s). Poll `evo_sam_result` and fetch each `frame_index`, or use `api.sam.Sam(ctx)`. Overlays and masks are saved under `runtime/sam/`. Track IDs apply to one clip only. For `space="rectified"`, map pixels back to captured coordinates with the returned transform before calling `evo_pixel_to_position` or `evo_camera_ray`. `evo_sam_cancel` discards pending results (the GPU may finish its current call before freeing).

## Related skills

| Need | Read |
|---|---|
| Plan reaches and coordinated motion | [whole-body-control](../whole-body-control/SKILL.md) |
| Pick, carry, and place objects | [grasping](../grasping/SKILL.md) |
| Locate targets (RGB-D back-projection, calibrated rays, or visual servoing) | [object-localization](../object-localization/SKILL.md), [visual-servoing](../visual-servoing/SKILL.md) |
| Read recent state and image history | [live-stream](../live-stream/SKILL.md) |
| Drive the base or cross a doorway | [base-navigation](../base-navigation/SKILL.md), [doorway-traversal](../doorway-traversal/SKILL.md) |
| Press an elevator button or handle cloth | [elevator-button-pressing](../elevator-button-pressing/SKILL.md), [cloth-handling](../cloth-handling/SKILL.md) |
