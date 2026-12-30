---
name: visual-servoing
description: Close tight-clearance approaches and verify contact, grasp, and release outcomes on Evo v3 using opposite-wrist RGB-D observation, local plane fits, and ECC visual diffing.
uses: [camera-inspection, object-localization]
---
# Visual servoing and contact verification

Assume robot kinematics and cameras reporting `geometry_validated: true` are pre-calibrated — do not burn session time on mount re-calibration. When any view is uncalibrated or force estimation is unavailable, close the last several centimetres visually rather than relying on blind force guards.

## 1. Check contact capabilities first (contact-only impedance)

Inspect `evo_capabilities` and `python -m api.perception dynamics --side left`:
- **Contact-only impedance (per `AGENTS.md`):** Keep all free-space motion and surface
  probes at default Evo position gains; reserve `evo_set_impedance` strictly for
  confirmed contact segments (such as seated cloth gathers or on-table slides).
- Use `evo_probe_surface` (`Evo(ctx).probe_surface`) or `contact_stop` /
  `evo_normal_slide` only when `evo_capabilities.calibrated_force` is true and effort
  feedback is fresh. If force monitoring is unavailable upfront, pass
  `use_contact_stop=False` explicitly and use slow vision-gated position moves at
  default Evo gains; if an active monitor fails or loses motor-effort freshness
  mid-descent, stop and re-observe before deciding how to proceed.
- Never infer contact or grasp retention from raw joint torque alone (gravity,
  acceleration, and tracking lag shift effort in free space).

## 2. Opposite-wrist side-observer workflow

An idle arm is your highest-precision close-up sensor ([camera-inspection](../camera-inspection/SKILL.md)):

1. **Position the idle observer arm** to view the support surface, target feature, and
   working gripper from the side; keep the observer stationary while the working arm moves.
2. **Fit and visually verify the local plane once** in the observer's frame:
   ```bash
   python -m api.perception plane-fit --obs <obs_id> --camera left_arm
   python -m api.perception overlay --obs <obs_id> --camera left_arm \
     --output output/table_check.png --pixels jaw_tip:u1,v1 target_edge:u2,v2
   ```
   Check `output/table_check.png`, `mad_m`, and `warnings` (`narrow_support` /
   `grazing_angle` are flagged automatically in JSON and on the overlay HUD — do not
   overwrite a verified plane/transform when warnings fire). Use the verified plane height
   directly in the observer frame when millimetre clearance matters.
{% if local_vision %}
   Pair [local-vision](../local-vision/SKILL.md) (`vision_segment`, `vision_dino_match`) with depth to track pads and edges dynamically.
{% endif %}
3. **Two-stage approach:** Move through verified free space to a hover standoff in one
   `evo_move_body` or `evo_follow_path`, then converge the final 2–5 cm in small visually
   checked steps. For deformable cloth pickup under jaw occlusion, see
   [cloth-handling](../cloth-handling/SKILL.md).

## 3. Deterministic change verification (`api.perception diff`)

Run `python -m api.perception diff --before <obs1> --after <obs2> --camera left_arm --target-uv 320,240`
and inspect `ecc_ok`, `change_detected`, and `delta_p99_mm` alongside RGB frames to
confirm gather/edge motion, proof-lift capture (20–60 mm), and clean release without
snagging (followed by two consecutive settled observations).

## 4. Thermal pacing and safe parking

Avoid extended high-torque hovers while analyzing frames or editing code: park touched
arms to low-torque rest poses via `Evo(ctx).safe_park(rest_targets, release_grippers=...)`
(which opens grippers with `retain=False` and moves via one `evo_move_body` request,
compatible with guarded cooldown safe-park).

See [object-localization](../object-localization/SKILL.md), [grasping](../grasping/SKILL.md), and [cloth-handling](../cloth-handling/SKILL.md).
