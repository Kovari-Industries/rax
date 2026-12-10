---
name: robot-interface
description: Use Evo v4 sensing, model queries, motion tools, and measured stop results. Read before robot control.
---
# Evo v4 robot interface

The reference Evo v4 embodiment has a swerve base, hip pitch, single-stage carriage, v4.5 hybrid arms, OpenArm grippers, and an AX-12A neck. Core tools (`evo_capabilities`, `evo_status`, `evo_observe`, `evo_history`, `evo_hold`, `evo_cancel`, `rax_wait_action`) are in eager MCP `tools/list`; discover and invoke other session tools on demand via `python -m api.tool list`, `python -m api.tool schema <name>`, `python -m api.tool call <name> ...`, or `api.runtime.Context` / `api.evo.Evo`. `evo_capabilities` reports live `model.limits`, `joint_limits`, `workspace`, `base_velocity_limits`, `allowed_actions`, `fixed_sim_joints`, and `joint_bounds` (all enforced in code).

## Frames and units

| Frame / quantity | Convention |
|---|---|
| `base_link` | +X forward, +Y left, +Z up; moves with the base (re-observe targets after base motion). |
| `carriage_link` | Use capture-time FK at measured carriage/hip positions for palm targets in this frame. |
| `left_palm`, `right_palm` | Cartesian targets refer to the palms; account for palm-to-pad offset near contact. |
| Cameras (`base`, `left_arm`, `right_arm`) | Three Waveshare RGB cameras (`evo_observe`); depth-configured cameras (`evo_capabilities.depth_cameras`) also supply `<camera>_depth.png` (`evo_pixel_to_position`, `evo_camera_ray`). See [object-localization](../object-localization/SKILL.md). |
| Units | SI: joint/finger angles in radians (`position_rad`), carriage in metres (`position_m`), unit quaternions `[x, y, z, w]`. |

## Tool groups and motion selection

- **Read / dry-run (no arming):** `evo_capabilities`, `evo_status`, `evo_action_status`, `rax_wait_action`, `evo_observe`, `evo_history`, `evo_fk`, `evo_ik`, `evo_preview`, `evo_camera_ray`, `evo_pixel_to_position`, `evo_camera_geometry`.
- **Task space (armed):** `evo_follow_path` (linear palm path, blendable interior waypoints), `evo_move_eef` (joint-space reach to IK endpoint), `evo_move_pair` (bimanual midpoint + nonzero `separation`; add an intermediate waypoint for 180° flips), `evo_normal_slide` (only with a validated fixture load model).
- **Joint / body / base / gripper (armed):** `evo_move_body` (coordinated arms, `hip_pitch_joint`, carriage, neck; omit `duration_s` for automatic timing, optional `speed_scale`), `evo_move_joints` (arms only), `evo_move_hip` (`+pitch_rad` leans forward; requires stationary joints + odometry), `evo_move_carriage`, `evo_move_neck`, `evo_drive` (bounded `[vx, vy, yaw_rate]`), `evo_set_grip` / `evo_gripper` (use `evo_set_grip(retain=True)` to hold grasps across moves).
- **Always allowed:** `evo_cancel` (by `action_id`), `evo_hold` (measured hold + zero base velocity).

## Execution, concurrency lanes, and recovery

- **Wait without tight polling:** Motion tools return `action_id` and `state: "accepted"`. In Python use `Evo(ctx).execute(tool, ...)` (waits for `succeeded` + `physical_stop_verified: true`; pass `preview=True` for a dry run). In direct MCP calls use `rax_wait_action(action_id=..., wait_s=5.0)` (up to `10.0 s`, never cancels on timeout); reserve `evo_action_status` for instant checks.
- **Compact previews:** `evo_preview` returns timing and limit margins, summarizing trajectories with more than two samples as endpoints plus a count; pass `include_trajectory: true` when checking intermediate samples.
- **Runtime bounds:** 500 ms heartbeat lease, 200 ms state freshness (`feedback_fresh`), paths up to 32 waypoints / 1500 samples at 50 Hz (~30 s) from a stationary start.
- **Concurrency lanes:** `evo_cancel`/`evo_hold` bypass dispatch locks and audit I/O; `evo_sam_cancel` uses dedicated perception-cancel slots; `evo_status`/`evo_action_status` use the priority lane; `rax_wait_action` sleeps outside dispatch locks; ordinary calls share one slot (competing calls return `"Frontend workers busy"`). Use a separate `Context` in Python to cancel while another call is pending.
- **Refusals vs faults:** On model/limit/workspace refusal, read the error, re-observe, adjust, and retry. On `physical_stop_verified: false`, hardware fault, or lost lease after an ambiguous motion RPC, stop and notify the operator (Evo latches `motion_blocked` until restart).
- **Retained grips:** `evo_set_grip(..., retain=True)` persists across normal moves; `evo_cancel`, `evo_hold`, disarm, faults, stale feedback, or lease loss clear retention without opening jaws.

## Elevator primitives

Optional lidar navigation and button detection appear under `evo_capabilities.scene` (`rax_scene`, `rax_base_preview`, `rax_move_base`, `rax_detect_buttons`, `rax_camera_ray`). See [base-navigation](../base-navigation/SKILL.md), [elevator-button-pressing](../elevator-button-pressing/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md). For live occupancy mapping (`evo_capabilities.mapping.configured`), see [room-mapping](../room-mapping/SKILL.md).

## SAM perception

When `evo_capabilities.sam.configured` is true, use `evo_sam_segment` (single frame) or `evo_sam_track` (up to 64 frames, <= 10 s), fetch frames with `evo_sam_result` (or `api.vision.Sam(ctx)`), and cancel with `evo_sam_cancel`. Overlays/masks save under `runtime/sam/`. For `space="rectified"`, map pixels back to captured coordinates with the returned transform before calling ray/depth tools.

## Related skills

[whole-body-control](../whole-body-control/SKILL.md) · [grasping](../grasping/SKILL.md) · [object-localization](../object-localization/SKILL.md) · [visual-servoing](../visual-servoing/SKILL.md) · [live-stream](../live-stream/SKILL.md) · [base-navigation](../base-navigation/SKILL.md) · [room-mapping](../room-mapping/SKILL.md) · [cloth-handling](../cloth-handling/SKILL.md)
