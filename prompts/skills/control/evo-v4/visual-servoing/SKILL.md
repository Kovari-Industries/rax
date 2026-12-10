---
name: visual-servoing
description: Close tight-clearance approaches and verify contact, grasp, and release outcomes on Evo v4 using opposite-wrist RGB images, calibrated reprojection and proof lifts.
uses: [camera-inspection, object-localization]
---
# Visual servoing and contact verification

When hand-eye calibration is approximate or force estimation is uncalibrated, close the last several centimetres visually rather than burning budget on re-calibration or blind force guards. Never infer contact or grasp retention from raw joint torque alone (gravity, acceleration, and tracking lag shift torque in free space).

## 1. Opposite-wrist side-observer workflow

Position an idle arm ([camera-inspection](../camera-inspection/SKILL.md)) so its wrist camera sees the support surface, target edge, and working gripper from the side; keep the observer stationary while the working arm moves.

1. **Verify support and clearance:** Run [the camera overlay check](../camera-inspection/SKILL.md#check-the-overlay) to project FK palms, jaw tips, and planned waypoints onto brightened captures and cross-check in a second view. With registered depth, run `python -m api.perception plane-fit --obs <id> --camera left_arm` and check `broad_support` / `warnings` (`narrow_support`, `grazing_angle`) alongside the overlay grid and `dz mm` drop-lines before trusting a plane or overwriting calibrated transforms.{% if local_vision %} Use [local-vision](../local-vision/SKILL.md) (`vision_segment` / `vision_dino_match`) instead of hardcoded pixel crops.{% endif %}
2. **Two-stage approach:** Move through verified free space to a hover standoff (`evo_move_body` / `evo_follow_path`), then converge the last 2–5 cm in small visually checked steps. For flat-cloth pickup under partial jaw occlusion and proof-lift closure, see [cloth-handling](../cloth-handling/SKILL.md).

## 2. Verify outcomes

Compare before/after views (and `python -m api.perception diff --before <id1> --after <id2> --camera left_arm --target-uv 320,240` when registered depth is available, checking `ecc_ok`, `change_detected`, and `delta_p99_mm`):

- **Proof lift (20–60 mm):** Confirm the grasped target rises with the gripper before carrying.
- **Release & withdrawal:** Confirm the object stays supported and settled across two post-withdrawal observations.

## 3. Thermal pacing and safe parking

Avoid long high-torque hovers while reading logs or editing code: release grippers (`evo_set_grip(..., retain=False)`) and park touched arms via `evo_move_body(targets=rest_targets)` (or `Evo(ctx).safe_park(...)`). End path moves and verify the stop before visual decisions.

See [object-localization](../object-localization/SKILL.md), [grasping](../grasping/SKILL.md), and [cloth-handling](../cloth-handling/SKILL.md).
