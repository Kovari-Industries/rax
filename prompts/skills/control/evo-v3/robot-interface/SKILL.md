---
name: robot-interface
description: Use Evo v3 sensing, model queries, motion tools, and measured stop results. Read before robot control.
---
# Evo v3 robot interface

Evo v3 is a real mobile robot (vertical carriage, two 7-DOF arms, two hands, 2-DOF neck)
owned by `evo_agent_backend`. Use MCP tools (or `api.runtime.Context` / `api.evo.Evo`).

## Frames and units

| Frame or quantity | Convention |
|---|---|
| `base_link` | +X forward, +Y left, +Z up. Moves with the base; re-observe after base motion. |
| `carriage_link` | Rotated `rpy="π 0 π/2"` from `base_link`: **+X left, +Y forward, +Z down**. |
| `left_palm`, `right_palm` | Cartesian target frames; account for palm-to-pad offset near contact. |
| Cameras (`base`, `left_arm`, `right_arm`) | Head (`base`) and wrists (`left_arm`, `right_arm`). `evo_observe` saves RGB JPEGs and, where configured, registered `<camera>_depth.png`. Use `evo_pixel_to_position` / `evo_camera_ray` ([object-localization](../object-localization/SKILL.md)). |
| Units | SI: angles in radians (`position_rad`), carriage in metres (`position_m`), unit quaternions `[x, y, z, w]`. |

## Tools (inspect live schemas & `evo_capabilities` for exact bounds)

| Purpose | Tool(s) | Arming | Notes |
|---|---|---|---|
| Sense & history | `evo_capabilities`, `evo_status`, `evo_action_status`, `rax_wait_action`, `evo_observe`, `evo_history`, `evo_camera_ray`, `evo_pixel_to_position`, `evo_camera_geometry` | No | Read live limits (`model.limits`, `joint_limits`, `workspace`, `base_velocity_limits`, `fixed_sim_joints`, `joint_bounds`). |
| Kinematics & dry run | `evo_fk`, `evo_ik`, `evo_preview` | No | `evo_preview` runs the same robot-model checks as dispatch (does not check scene obstacles). Dense trajectories return endpoints and a count. Set `include_trajectory: true` for per-sample checks. |
| Straight palm path | `evo_follow_path` | Yes | Linear translation + shortest quaternion; interior waypoints blend. Optional ridge-calibrated `contact_stop`. |
| Open-space endpoint | `evo_move_eef` | Yes | Endpoint IK + joint-space trajectory (palm path can curve). |
| Coordinated two-hand path | `evo_move_pair` | Yes | Interpolates `midpoint` and nonzero `separation` (`left - right`); add an intermediate waypoint for 180° flips. |
| Joint-space moves | `evo_move_body`, `evo_move_joints`, `evo_move_carriage`, `evo_move_neck` | Yes | `evo_move_body` coordinates arms/carriage/neck (omit `duration_s` for auto timing; optional `speed_scale`). `evo_move_joints` is arm joints only. |
| Gripper | `evo_set_grip`, `evo_gripper` | Yes | Use `evo_set_grip(retain=True)` to grasp (holds across moves and succeeds when blocked by an object). |
| Base | `evo_drive`, `rax_move_base` | Yes | Open-loop velocity (`evo_drive`) or lidar-monitored `[dx, dy, yaw]` (`rax_move_base`). |
| Fixture slide | `evo_normal_slide` | Yes | Bounded surface slide after verified `contact_stop` touchdown on calibrated setups. |
| Always-allowed stops | `evo_cancel`, `evo_hold` | No | Bypass dispatch locks and audit I/O. Poll until `physical_stop_verified: true`. |

## Execution, concurrency lanes, and recovery

1. **Check status first:** Call `evo_status` (`armed`, `feedback_fresh`, `active_action`, measured joints). The agent cannot arm itself.
2. **Wait cleanly (avoid tight polling):**
   - In Python, use `Evo(ctx).execute(tool, ...)` (waits until `succeeded` and `physical_stop_verified: true`; pass `preview=True` for an explicit dry run).
   - For direct MCP motion calls, wait with `rax_wait_action(action_id=..., wait_s=5.0)` (up to `10.0 s`; never cancels on timeout). Use `evo_action_status` only for instant non-blocking checks.
3. **Concurrency lanes:** `evo_cancel` / `evo_hold` use dedicated stop slots; `evo_sam_cancel` uses perception-cancel slots; `evo_status` / `evo_action_status` use the priority lane; `rax_wait_action` sleeps outside locks; ordinary calls (`evo_observe`, motions, `gemini_generate`, `status`) share a single slot and return `"Frontend workers busy"` rather than queuing. Open a second `Context` in Python to cancel while another call is pending.
4. **Refusals vs stops:** On model/limit/workspace refusals, read the error, re-observe, and adjust. If `physical_stop_verified: false`, a hardware fault occurs, or the lease drops after an ambiguous motion RPC, stop and notify the operator.
5. **Retained grips:** `evo_cancel`, `evo_hold`, disarm, faults, stale feedback, or lease loss clear retention and hold measured joints without opening the jaws ([grasping](../grasping/SKILL.md)).

## Elevator primitives

Optional local lidar navigation and button detection (`rax_scene`, `rax_base_preview`, `rax_detect_buttons`, `rax_camera_ray`, `rax_move_base`) are reported under `evo_capabilities.scene`. See [base-navigation](../base-navigation/SKILL.md), [elevator-button-pressing](../elevator-button-pressing/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).

## SAM perception

Check `evo_capabilities.sam`. Use `evo_sam_segment` (single image) or `evo_sam_track` (up to 64 ordered frames, ≤ 10 s), polling via `evo_sam_result` or `api.sam.Sam(ctx)` (`evo_sam_cancel` discards pending jobs). Overlays/masks save under `runtime/sam/`. Map `space="rectified"` pixels back with the returned transform before calling `evo_pixel_to_position` or `evo_camera_ray`.

## Related skills

- [whole-body-control](../whole-body-control/SKILL.md) · [grasping](../grasping/SKILL.md) · [cloth-handling](../cloth-handling/SKILL.md)
- [object-localization](../object-localization/SKILL.md) · [visual-servoing](../visual-servoing/SKILL.md) · [live-stream](../live-stream/SKILL.md)
- [base-navigation](../base-navigation/SKILL.md) · [doorway-traversal](../doorway-traversal/SKILL.md) · [elevator-button-pressing](../elevator-button-pressing/SKILL.md)
