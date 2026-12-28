---
name: whole-body-control
description: Plan Evo v4 reaches and coordinated motions across the base, hip, carriage, two arms, and neck. Check frames, sign conventions, and live limits.
uses: [robot-interface]
---
# Whole-body control

- Read live URDF bounds in `evo_capabilities.model.limits`, motion limits in `evo_capabilities.joint_limits`, and active guards in `MCP_SESSION.md`. The v4.5 hybrid arms use MyActuator J1–J4 and Damiao J5–J7 with mirrored CAD (same joint-angle signs left and right).
- **Reference model signs and ranges (check the loaded model):** `hip_pitch_joint` `0.0..+1.5708 rad` (`+` leans forward about `+Y`; requires stationary joints + odometry, re-observe after leaning); `carriage_joint` `0.0..0.3634 m` (moves shoulders + head camera); `neck_yaw_joint` `-1.5708..+1.5708 rad` (`+` left); `neck_pitch_joint` `-0.31..+0.456 rad` (`+` down); `finger_joint1` `-0.9016..0.0 rad`.
- **Kinematic checks:** Use free `evo_fk` and `evo_ik` (with `joint_margin_rad` for extra limit clearance) before moving. See [robot-interface](../robot-interface/SKILL.md) for motion tool selection, path blending, timing (`duration_s`, `speed_scale`), and stop verification.
- **Height vs horizontal reach:** If `evo_ik` fails horizontally, move the base ([base-navigation](../base-navigation/SKILL.md)); if vertically, adjust `carriage_joint` (or `hip_pitch_joint`) and re-observe. Use an empty wrist camera for close-up views ([object-localization](../object-localization/SKILL.md)).
- **Retained grips and thermal hygiene:** `Evo(ctx).initialize_hold()` refuses while `retained_grips` are active (unless `allow_clear_retained_grips=True`). Carry loads close to the body, monitor drive temperatures during sustained holds, and save proven working postures in `memory/TIPS.md` (or use `evo_capabilities.scene.settings.travel_joints` when configured).
