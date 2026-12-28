---
name: elevator-button-pressing
description: Locate an elevator button and press it cleanly using direct Evo visual control or the optional lidar and button-detector MCP tools.
uses: [base-navigation, object-localization]
---
# Press an elevator button

Choose the path that matches what the active Evo profile exposes (`evo_capabilities.scene`):

## Option 1 — Direct visual control (any Evo v4)

Use the head and wrist RGB views if the optional scene detector is unavailable. Check the panel normal in two views. Set any hip lean while base odometry is stationary. Re-observe the button after the lean and hold the hip fixed through contact and retraction.

1. **Position and observe:** Face the panel with `evo_drive` ([base-navigation](../base-navigation/SKILL.md)) and adjust `carriage_joint` so an arm can reach the button comfortably. Inspect head (`base`) and wrist (`left_arm` / `right_arm`) RGB images from `evo_observe`.
2. **Select pressing posture:** Pick the arm on the button's side and orient the closed hand/fingertip toward the panel at a safe standoff (~5–10 cm). Use `evo_follow_path` for straight moves near the panel.
3. **Visually align and press:** Localize the button via calibrated rays or close-loop visual servoing ([object-localization](../object-localization/SKILL.md)). Confirm fingertip alignment in both wrist and head views, then make a bounded straight press (typically 1–2 cm into the button travel) and immediately retract along the panel normal.
4. **Verify and retry if needed:** Inspect a fresh image to see if the button lit up or the tip missed. If you missed or it did not activate, adjust alignment from fresh views and try again rather than repeating blindly.

## Option 2 — Lidar and button detection

Check scene and detector availability in the live capabilities. Use `rax_scene` for panel geometry, `rax_detect_buttons` for labels, and `rax_camera_ray` for the selected pixel. Check the live schemas and reject ambiguous labels or unsupported depth. See [base-navigation](../base-navigation/SKILL.md) for alignment.

A label detection cannot confirm activation. Inspect a fresh image. If contact or withdrawal is uncertain, stop and request operator assistance before another attempt.
