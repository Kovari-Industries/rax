---
name: whole-body-control
description: Plan Evo v3 reaches and coordinated motions across the base, carriage, two arms, and neck. Check frames, sign conventions, and live limits.
uses: [robot-interface]
---
# Whole-body control

Evo v3 chains a holonomic swerve base → vertical prismatic carriage → mirrored 7-DOF DaMiao arms (`left_arm` / `right_arm` wrist cameras) and a 2-DOF neck (`base` head camera). There is no torso pitch, squat, or chest yaw: use `carriage_joint` for work height and the base for horizontal reach.

## Sign conventions and live limits

- `carriage_joint` increases upward in `base_link` (along `(0, 0, -1)` of `carriage_link`, which is rotated `rpy="π 0 π/2"`).
- Neck: `neck_yaw_joint` `+` turns left (`0` = forward); `neck_pitch_joint` `+` looks **down** (`0` = level).
- Left and right arms are mirrored on joints 2 and 4 — never copy raw joint angles across sides.
- Read live URDF/backend bounds from `evo_capabilities` (`model.limits`, `joint_limits`, `fixed_sim_joints`, `joint_bounds`) rather than hardcoding limits; `python -m api.check` validates target dicts against arm/wrist margins and configured guards offline.

## Planning reaches and coordinated motion

See [robot-interface](../robot-interface/SKILL.md) for the motion tool table.

1. **Kinematics & dry runs:** Check reachability with `evo_fk` / `evo_ik` (pass `joint_margin_rad` for extra clearance) and compare paths with `evo_preview`. Whenever full 6-DOF palm attitude is not required (transits, hover, fold arcs, or lay-downs near reach/wrist bounds), pass `orientation_tolerance_rad: [rx, ry, rz]` (in target palm frame) on `evo_ik` / `evo_follow_path` / `evo_move_eef` / `evo_move_pair` instead of stalling on rigid orientation limits. In Python scripts, prefer `Evo(ctx).solve_ik(...)` (defaults to orientation-relaxed multi-branch IK with structured failure diagnostics) and `Evo(ctx).aim_wrist_camera(...)` (maps camera-cone + roll freedom into palm frame) over rigid single-pose `evo_ik` loops.
2. **Blending, pacing, and batching:** Bundle consecutive free-space moves into multi-waypoint `evo_follow_path` or `evo_move_pair` paths (up to 32 waypoints, 1500 samples at 50 Hz, stationary start) and batch multi-step maneuvers (surveys, open + approach + insert, close + proof lift, paired transfers) with `Evo(ctx).run_sequence(...)` / `python -m api.evo run <spec.json>` instead of writing single-action-per-turn wrapper scripts. Within the validated station velocity cap, use `speed_scale` **0.45–0.60** in verified clear space (positioning, lifts, fold arcs, withdrawals) and slow to **0.15–0.25** near table/object contact — do not crawl at `0.15–0.20` through free space. Verify the stop before a grip change or stationary view.
3. **Height vs horizontal reach:** Adjust the base for horizontal reach ([base-navigation](../base-navigation/SKILL.md)) and `carriage_joint` for height (re-observe afterward since the head camera moves with the carriage).
4. **Wrist margins, passive sag, and thermal pacing:** Carry loads close to the body, monitor drive temperatures during sustained holds, keep wrist joints (`left_joint5` / `right_joint5`) well inside `±1.5708 rad` (checked by `api.check` at `0.25 rad` margin), and include active wrist joints in `targets` near limits so passive sag does not accumulate across partial-arm moves.
5. **Reuse postures:** Save working postures (stow, tabletop viewing) in `memory/TIPS.md`; when `evo_capabilities.scene.configured` is true, `scene.settings.travel_joints` holds the travel posture.
