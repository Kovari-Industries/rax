---
name: robot-interface
description: Use Evo v3 sensing, model queries, motion tools, and measured stop results. Read before robot control.
---
# Evo v3 robot interface

Evo v3 is a real mobile robot (vertical carriage, two 7-DOF arms, two hands, 2-DOF neck)
under exclusive Evo control. Inspect tools outside the core MCP list with `python -m api.tool schema <name>`. Call them through `api.runtime.Context` or `api.evo.Evo`.

## Frames and units

| Frame or quantity | Convention |
|---|---|
| `base_link` | +X forward, +Y left, +Z up. Moves with the base; re-observe after base motion. |
| `carriage_link` | Rotated `rpy="π 0 π/2"` from `base_link`: **+X left, +Y forward, +Z down**. |
| `left_palm`, `right_palm` | Cartesian target frames; pad FK links are `left_left_finger_pad`, `left_right_finger_pad`, `right_left_finger_pad`, `right_right_finger_pad` ([grasping](../grasping/SKILL.md)). |
| Cameras (`base`, `left_arm`, `right_arm`) | Head (`base`) and wrists (`left_arm`, `right_arm`). `evo_observe` saves RGB JPEGs and, where configured, registered `<camera>_depth.png`. Use `evo_pixel_to_position` / `evo_camera_ray` ([object-localization](../object-localization/SKILL.md)). |
| Units | SI: angles in radians (`position_rad`), carriage in metres (`position_m`), unit quaternions `[x, y, z, w]`. |

## Tools (inspect live schemas & `evo_capabilities` for exact bounds)

| Purpose | Tool(s) | Arming | Notes |
|---|---|---|---|
| Sense & history | `evo_capabilities`, `evo_status`, `evo_action_status`, `rax_wait_action`, `evo_observe`, `evo_history`, `evo_camera_ray`, `evo_pixel_to_position`, `evo_camera_geometry` | No | Read live limits (`model.limits`, `joint_limits`, `workspace`, `base_velocity_limits`, `fixed_sim_joints`, `joint_bounds`, `base_imu`) and chassis/per-arm gravity (`gravity_base`, `gravity_by_side`, `gravity_source`, `base_tilt_deg`, `imu_fresh` on `evo_status`). |
| Kinematics & dry run | `evo_fk`, `evo_ik`, `evo_dynamics`, `evo_preview` | No | `evo_fk` accepts either single `joints` or batched `states` (up to 128 joint maps per call; use `Evo(ctx).fk_batch(links, states)` instead of looping single-pose RPCs). `evo_ik` accepts optional `seed_joints`, `carriage_position_m`, `max_candidates`, `preference` (`balanced` / `closest` / `margin` / `low_torque` / `manipulability`; omitted preserves closest-first order), `joint_bounds`, and per-axis `orientation_tolerance_rad: [rx, ry, rz]`, returning collision-free candidates with `min_limit_margin_rad`, `gravity_torque_norm_nm`, `min_singular_value`, and `manipulability`. `evo_dynamics` also reports analytical `min_singular_value` and `manipulability`. IK refusals report per-side position/orientation error and limiting joint diagnostics — read them before retrying. `evo_preview` runs the same robot-model checks as dispatch (does not check scene obstacles); omit `include_trajectory` unless inspecting per-sample checks, and do not re-call `evo_preview` right before dispatch. |
| Straight palm path | `evo_follow_path` | Yes | Linear translation + shortest quaternion; interior waypoints blend. Optional 50 Hz calibrated `contact_stop` (backed by `dynamics_overlay` or `micro_dynamics`). |
| Surface probe | `evo_probe_surface` | Yes | Slow single-phase straight descent along `normal_base` at **default Evo position gains** (fails closed if the arm has non-nominal impedance) with 50 Hz `contact_stop`, trigger-time FK, and `min_travel_m` filtering (`contact_qualified`, `min_travel_met`, `contact_z_m`, `contact_point_base`). |
| Open-space endpoint | `evo_move_eef` | Yes | Server-side endpoint IK (`speed_scale`, `joint_margin_rad`, `joint_bounds`, `max_candidates`, `preference`; omitted preserves closest-first order) + joint-space trajectory (palm path can curve); prefer over single-segment `evo_follow_path` for large transits from rest. |
| Coordinated two-hand path | `evo_move_pair` | Yes | Interpolates `midpoint` and nonzero `separation` (`left - right`); add an intermediate waypoint for 180° flips. |
| Joint-space moves | `evo_move_body`, `evo_move_joints`, `evo_move_carriage`, `evo_move_neck` | Yes | `evo_move_body` coordinates arms/carriage/neck (omit `duration_s` for auto timing; optional `speed_scale`). `evo_move_joints` is arm joints only. |
| Gripper | `evo_set_grip`, `evo_gripper` | Yes | Use `evo_set_grip(retain=True)` to grasp (holds across moves and succeeds when blocked by an object). |
{% if navigation %}| Base | `evo_drive`, `rax_move_base` | Yes | Open-loop velocity (`evo_drive`) or lidar-monitored `[dx, dy, yaw]` (`rax_move_base`). |
{% endif %}| Fixture slide | `evo_normal_slide` | Yes | Bounded surface slide after verified `contact_stop` touchdown on calibrated setups. |
| Always-allowed stops | `evo_cancel`, `evo_hold` | No | Bypass dispatch locks and audit I/O. Poll until `physical_stop_verified: true`. |

## Execution, concurrency lanes, and recovery

1. **Check status first:** Call `evo_status` (`armed`, `feedback_fresh`, `active_action`, measured joints). The agent cannot arm itself.
2. **Batch steps & wait cleanly (avoid single-action wrappers and tight polling):**
   - In Python or shell, use `Evo(ctx).run_sequence(steps)` or `python -m api.evo run <spec.json>` (accepts one action or a list of `follow_path`/`move_body`/`set_grip`/`observe`/`sleep` steps; `--dry-run` runs lightweight previews) to execute multi-step maneuvers in one call without redundant pre-dispatch previews.
   - For single Python calls, use `Evo(ctx).execute(tool, ...)` (uses `rax_wait_action` and requires `physical_stop_verified: true`; pass `preview=True` only when you need an explicit dry run).
   - For direct MCP motion calls, wait with `rax_wait_action(action_id=..., wait_s=5.0)` (up to `10.0 s`; never cancels on timeout). Use `evo_action_status` only for instant non-blocking checks.
3. **Concurrency lanes:** `evo_cancel` / `evo_hold` use dedicated stop slots; `evo_sam_cancel` uses perception-cancel slots; `evo_status` / `evo_action_status` use the priority lane; `rax_wait_action` sleeps outside locks; ordinary calls (`evo_observe`, motions, `status`) share a single slot and return `"Frontend workers busy"` rather than queuing. Open a second `Context` in Python to cancel while another call is pending.
4. **Refusals vs stops:** On model/limit/workspace refusals, read the error, re-observe, and adjust. If `physical_stop_verified: false`, `motion_blocked` is latched, a hardware fault occurs, or the lease drops after an ambiguous motion RPC, stop and notify the operator.
5. For retention and release behavior, see [grasping](../grasping/SKILL.md).

{% if navigation %}## Elevator primitives

Optional local lidar navigation and button detection (`rax_scene`, `rax_base_preview`, `rax_detect_buttons`, `rax_camera_ray`, `rax_move_base`) are reported under `evo_capabilities.scene`. See [base-navigation](../base-navigation/SKILL.md), [elevator-button-pressing](../elevator-button-pressing/SKILL.md), and [doorway-traversal](../doorway-traversal/SKILL.md).

{% endif %}## SAM perception

Check `evo_capabilities.sam`. Use `evo_sam_segment` (single image) or `evo_sam_track` (up to 64 ordered frames, ≤ 10 s), polling via `evo_sam_result` or `api.vision.Sam(ctx)` (`evo_sam_cancel` discards pending jobs). Overlays/masks save under `runtime/sam/`. Map `space="rectified"` pixels back with the returned transform before calling `evo_pixel_to_position` or `evo_camera_ray`.

## Related skills

- [whole-body-control](../whole-body-control/SKILL.md) · [grasping](../grasping/SKILL.md) · [tabletop-contact](../tabletop-contact/SKILL.md)
- [cloth-handling](../cloth-handling/SKILL.md) · [cloth-folding](../cloth-folding/SKILL.md)
- [object-localization](../object-localization/SKILL.md) · [visual-servoing](../visual-servoing/SKILL.md) · [live-stream](../live-stream/SKILL.md)
{% if navigation %}- [base-navigation](../base-navigation/SKILL.md) · [doorway-traversal](../doorway-traversal/SKILL.md) · [elevator-button-pressing](../elevator-button-pressing/SKILL.md)
{% endif %}
