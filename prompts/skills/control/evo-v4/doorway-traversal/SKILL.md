---
name: doorway-traversal
description: Align with an open doorway and cross cleanly using Evo swerve base control or optional lidar-monitored traversal (`evo_capabilities.scene.configured`).
---
# Cross a doorway

Choose the method that matches your session capabilities (`evo_capabilities.scene.configured`):

## Option 1 — Direct visual crossing (any Evo v4)

On `jetson-112` the three Waveshare cameras supply RGB. The installed LiDARs await backend integration. Include forward torso lean in the travel envelope. If the travel posture requires a hip change, stop the base, verify stationary odometry, and use `evo_move_hip` before crossing.

1. **Tuck arms compactly** inside the base footprint so hands and elbows clear the jambs.
2. **Inspect the doorway and floor** with fresh torso and wrist `evo_observe` images — confirm the door is fully open, the sill/floor is clear, and there is space on the far side.
3. **Align and cross:** Use bounded `evo_drive` pulses ([base-navigation](../base-navigation/SKILL.md)) to face and center on the opening, then drive straight through in clear increments. Confirm the full robot body has cleared the threshold before turning or extending arms, and re-observe the new space.

## Option 2 — Optional lidar-monitored traversal (`evo_capabilities.scene.configured`)

When calibrated lidar scene geometry is active (`rax_scene` reports `heading_source == "lidar_fixed_reference"`), `rax_move_base` monitors the doorway state, obstacles, and floor support across the configured `footprint` (half length, half width, top height) plus `margin_m`.

```mermaid
flowchart LR
    S[Stow to travel_joints] --> O[Confirm open doorway]
    O --> A[Align before sill]
    A --> C[Cross with live lidar]
    C --> V[Confirm crossing_state == after]
```

### Python helpers

- **Without button detector (`api.base.Base`):** Works whenever `scene.configured` is true (does not require `button_detection`). Stow arms and carriage to `scene.settings.travel_joints` first (e.g. `evo_move_body` or `evo_move_joints` + `evo_move_carriage`), then use:
  - `base.observe_scene()["doorway"]` and `base.wait_for_door_open(doorway_id)` (waits for `state == "open"` and `stable_samples >= 3`)
  - `base.align_to_doorway(doorway_id, staging_gap_m=...)` with `staging_gap_m > footprint[0] + margin_m`
  - `base.translate_base(dx, dy, doorway_id=door["id"])` to cross with `goal_depth_m > footprint[0] + margin_m` past the sill
- **With `api.elevator.Elevator`:** `align_to_doorway`, `navigate_into_elevator(doorway_id, goal_depth_m=...)`, and `navigate_out_of_elevator(doorway_id, goal_depth_m=...)` handle stowing, waiting, aligning, and crossing in one call (note: `Elevator` also requires `evo_follow_path`, though doorway methods do not require `button_detection`).
- **Direct tools:** Stow to `travel_joints`, optionally check `rax_base_preview`, then send `[dx, dy, 0]` (pure translation) or `[0, 0, yaw]` (pure rotation) with `doorway_id` to `rax_move_base`. A closing/closed door, obstacle, or lost lidar stops the move cleanly.

### Checking clearance

Inspect `base_result.crossing_state` and `physical_stop_verified` in the terminal `evo_action_status`:

| `crossing_state` | Meaning |
|---|---|
| `before` | Complete travel envelope is still on the starting side. |
| `straddling` | Part of the envelope is at the threshold. |
| `after` | Complete envelope has cleared the threshold. |

Confirm `succeeded`, `after`, and `physical_stop_verified: true`, then re-observe the new room. These primitives handle local doorway crossing only (not floor identification or building-scale navigation).
