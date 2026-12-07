---
name: elevator-button-pressing
description: Locate an elevator button and press it cleanly using direct Evo visual control or the optional lidar and button-detector pipeline (`api.elevator.Elevator`).
---
# Press an elevator button

Choose the path that matches what the active Evo profile exposes (`evo_capabilities.scene`):

## Option 1 — Direct visual control (any Evo v4)

On `jetson-112`, use the torso and wrist RGB views. Check the panel normal in two views. The installed LiDARs await backend integration. Set any hip lean while base odometry is stationary. Re-observe the button after the lean and hold the hip fixed through contact and retraction.

1. **Position and observe:** Face the panel with `evo_drive` ([base-navigation](../base-navigation/SKILL.md)) and adjust `carriage_joint` so an arm can reach the button comfortably. Inspect head (`base`) and wrist (`left_arm` / `right_arm`) RGB images from `evo_observe`.
2. **Select pressing posture:** Pick the arm on the button's side and orient the closed hand/fingertip toward the panel at a safe standoff (~5–10 cm). Use `evo_follow_path` for straight moves near the panel.
3. **Visually align and press:** Localize the button via calibrated rays or close-loop visual servoing ([object-localization](../object-localization/SKILL.md)). Confirm fingertip alignment in both wrist and head views, then make a bounded straight press (typically 1–2 cm into the button travel) and immediately retract along the panel normal.
4. **Verify and retry if needed:** Inspect a fresh image to see if the button lit up or the tip missed. If you missed or it did not activate, adjust alignment from fresh views and try again rather than repeating blindly.

## Option 2 — Optional lidar + button-detector pipeline (`api.elevator.Elevator`)

Use this when `evo_capabilities.scene.configured` and `scene.button_detection` are true and you have measured `ElevatorSettings` and `ArmProfile` configuration:

- `api.elevator.Elevator(ctx, settings)` runs local detector recognition (`rax_detect_buttons`, offline only) and projects the offset pixel (`press_offsets` in box widths/heights from label center) onto locally supported lidar panel depth (`rax_camera_ray`).
- `press_elevator_button(label, arm="auto")` chains the full sequence:

| Stage | Method |
|---|---|
| Face and stand off from panel | `orient_base_to_panel`, `base.align_base_distance(panel_standoff_m)` |
| Find exact label | `prepare_button_view`, `search_button`, `observe_button` (requires one readable match and local depth support) |
| Choose feasible arm | `select_press_arm` (previews approach, press, and retract; reports `reposition_required` if neither passes) |
| Align and approach | `prepare_press_arm`, `align_carriage_height`, `align_arm_to_button`, `approach_button` |
| Press and withdraw | `press_button` (software ceilings: `0.03 m` stroke, `2 s` dwell), `retract_arm`, `verify_button_activation` |

### Interpreting `Elevator` results and recovery

- `stroke_complete_unconfirmed` / `verify_button_activation -> "unknown"` means the stroke finished, because the label-only detector does not read indicator lights. Inspect a fresh RGB image yourself to check activation; if you visually confirm a miss, realign and press again (`press_button(..., allow_repeat=True)` or re-approach).
- After an interrupted approach or press, call `retract_arm(side)` on the same `Elevator` instance to withdraw along the last verified panel normal before moving the carriage, base, or stowing.
