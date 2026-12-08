---
name: visual-servoing
description: Close tight-clearance approaches and verify contact, grasp, and release outcomes on Evo v4 using opposite-wrist RGB images, calibrated reprojection and proof lifts.
---
# Visual servoing and contact verification

When global hand-eye mount calibration is approximate, the head camera lacks calibrated rays, or force estimation is uncalibrated, close the last several centimetres visually rather than burning session time on global re-calibration or blind force guards.

## 1. Check live capabilities before planning contact

Read the actuator and camera modes in `evo_capabilities`. Use active physical
components. Reserve `evo_normal_slide` for the arm and fixture with a validated
load model. Otherwise use bounded, visually checked approaches.
Before running a compiled policy on hardware, run `python -m api.policy_contract check <bundle_dir> --capabilities caps.json`.

- **Do not infer contact or grasp from raw effort alone:** Gravity, acceleration, and tracking lag shift raw joint torque even in free space. Always confirm contact, grasp retention, and release visually.

## 2. Opposite-wrist side-observer workflow

On a bimanual Evo v4, an idle arm is your highest-precision close-up sensor ([camera-inspection](../camera-inspection/SKILL.md)):

1. **Position the idle observer arm** so its wrist RGB view sees the support surface, the target edge/feature, and both opposing tips of the working gripper from the side. Keep the observer stationary while the working arm moves so its pixel frame stays fixed.
2. **Check support and clearance.** With RGB-only wrists, reproject a measured support plane, FK palms and jaw tips, and planned 3D waypoints onto brightened captures with `python -m api.perception overlay`. Compare residuals in the torso and opposite wrist views before dispatch. With registered depth, fit the plane in the observer's optical frame:
   ```bash
   python -m api.perception plane-fit --obs <observation_id> --camera left_arm
   python -m api.perception overlay --obs <observation_id> --camera left_arm \
     --output output/table_check.png --pixels jaw_tip:u1,v1 target_edge:u2,v2
   ```
   Inspect `output/table_check.png` alongside `mad_m`: the rendered tabletop grid, surface normal arrow, and vertical `dz mm` drop-lines immediately reveal grazing-angle normal tilt or 15–20 mm jaw hover gaps before you dispatch motion. Never overwrite a verified tabletop normal or hand-eye transform from a narrow low-angle single-view strip (even with 1–2 mm MAD) unless broad multi-region support, a plausible overlay, or a `< 5 mm` multi-view residual confirms the error. Use the verified plane height directly in the observer's frame—avoid relying on noisy global base-frame transforms when millimetre clearance matters.
{% if local_vision %}
   When provisioned, use pre-staged `vision_segment` (~36 ms cached) or `vision_dino_match` (~15 ms GPU / ~3 ms cached) from [local-vision](../local-vision/SKILL.md) to track black jaw pads and cloth hems dynamically rather than hardcoding pixel crops.
{% endif %}
3. **Approach in two stages:**
   - Move the working arm through verified free space to a safe hover standoff above the target using one `evo_move_body` endpoint or a Cartesian `evo_follow_path`.
   - Converge the last 2–5 cm in small relative steps, inspecting a fresh observer view before closing or contacting the surface. Verify the jaw housing and visible pad clear the support surface; for thin deformable objects like cloth, the bulky jaw body often occludes the far pad at close range—once tabletop clearance is confirmed and cloth bunches or displaces against the visible pad, close gently and test capture with a short proof lift rather than aborting solely for dual-pad line-of-sight.

A single view cannot justify changing a calibrated transform, camera extrinsic,
depth offset or scale parameter. Require a measured multi-view reprojection residual
or an independent contact or proof-lift check that confirms a geometry error.

## 3. Verify the outcome

Compare before and after RGB views for cloth displacement, retention and support. If registered depth is available, also run the ECC change check:

```bash
python -m api.perception diff \
  --before <before_obs_id> \
  --after <after_obs_id> \
  --camera left_arm \
  --target-uv <u,v>
```

For registered depth, check `ecc_ok`, `change_detected`, and `delta_p99_mm` alongside the saved RGB frames:
- **Ridge gather / edge draw:** Confirm measurable cloth motion (`change_detected: true`) or a visible ridge/overhang against the pad, then close gently (`retain=True`) and run a 20–50 mm proof lift to verify capture even if the far pad is occluded in the observer view.
- **Proof lift (20–60 mm):** Confirm the target corner/object moves with the gripper rather than remaining flat on the table.
- **Release & withdrawal:** Confirm the object stays supported on the table and does not rise with the withdrawing open hand, followed by two consecutive settled observations.

## 4. Thermal pacing and safe parking

- **Minimize static hover soak:** Extended high-torque hovers while debugging code or reading logs heat shoulder and elbow actuators quickly. Whenever you pause to analyze frames or edit code, park touched arms to a low-torque rest pose.
- Use `evo_follow_path` or `evo_move_pair` for cleared Cartesian segments. Both tools can blend through interior waypoints. End the action and check the stop before a visual decision.
- **Safe park format:** Release grippers with `evo_set_grip(side=..., position_rad=open_rad, retain=False)` and park via one `evo_move_body(targets=rest_targets)` request to the configured low-torque rest pose (required for guarded cooldown safe-park compatibility).

See [object-localization](../object-localization/SKILL.md), [grasping](../grasping/SKILL.md), and [cloth-handling](../cloth-handling/SKILL.md).
