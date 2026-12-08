---
name: whole-body-control
description: Plan Evo v3 reaches and coordinated motions across the base, carriage, two arms, and neck. Check frames, sign conventions, and live limits.
---
# Whole-body control

```mermaid
flowchart TD
    B[Holonomic swerve base] --> C[Vertical prismatic carriage]
    C --> L[Left 7-DOF DaMiao arm, palm, wrist camera]
    C --> R[Right 7-DOF DaMiao arm, palm, wrist camera]
    C --> N[2-DOF yaw/pitch neck and head camera]
```

## Frames, signs, and joint ranges

- **`base_link`**: +X forward, +Y left, +Z up. Prefer `base_link` for general targets.
- **`carriage_link`**: rotated by `rpy="π 0 π/2"` relative to `base_link` — **+X left, +Y forward, +Z down**. Its prismatic axis is `(0, 0, -1)` in `carriage_link`, so increasing `carriage_joint` raises both shoulders and the head camera in `base_link`.
- **Neck signs**: `neck_yaw_joint` `+` turns left (`0` = straight ahead); `neck_pitch_joint` `0` = level, **`+` looks down**, `-` looks up.
- There is no torso pitch, squat, or chest yaw: use `carriage_joint` for work height and the swerve base for horizontal reach.

Check live physical bounds in `evo_capabilities.model.limits` and backend velocity/acceleration/tolerance limits in `evo_capabilities.joint_limits`. Left and right arms are mirrored on joints 2 and 4 — do not copy raw joint angles across sides:

| Joint | URDF limits |
|---|---|
| `carriage_joint` | `0.0` to `0.70 m`, max velocity `0.15 m/s` |
| `neck_yaw_joint` | `-1.5708` to `+1.5708 rad` (+ left) |
| `neck_pitch_joint` | `-0.31` (up) to `+0.456 rad` (down) |
| `left_joint2`, `right_joint2` | left `-0.20` to `+1.3963 rad`; right `-1.3963` to `+0.20 rad` |
| `left_joint4`, `right_joint4` | left `-0.0873` to `+1.8326 rad`; right `-1.8326` to `+0.0873 rad` |

An empty arm can also position its wrist camera (`left_arm`, `right_arm`) for a close-up or alternate viewpoint; see [object-localization](../object-localization/SKILL.md).

## Choosing a motion tool

Use `evo_fk` and `evo_ik` (free, no arming needed) to check reachability and link poses. Use `evo_preview` when comparing candidate arms/paths or testing before arming; motion tools run the same robot-model checks on execution.

| Intent | Tool | Key behavior |
|---|---|---|
| Straight Cartesian approach or withdrawal | `evo_follow_path` | Linear palm translation and shortest quaternion rotation. Interior waypoints can blend. Waypoints must name the same components (arms, optional carriage/neck). |
| Coordinated two-hand move | `evo_move_pair` | Interpolates `midpoint` and `separation` (left minus right, nonzero) with spherical direction arc. Insert an intermediate waypoint for 180° flips. |
| Coordinated joint endpoint | `evo_move_body` | Send one `targets` map with named arm, carriage, or neck joints. Omit `duration_s` for automatic timing. |
| Endpoint reach in open space | `evo_move_eef` | Solves endpoint IK then runs a joint-space trajectory (palm path can curve). |
| Single group move | `evo_move_joints`, `evo_move_carriage`, `evo_move_neck` | `evo_move_joints` accepts **arm joints only** (`left_joint1..7`, `right_joint1..7`). |

Path actions (`evo_follow_path`, `evo_move_pair`) allow up to **32 waypoints** and **1500 samples at 50 Hz (~30 s total across all waypoints)**, and require a stationary start.

Use `speed_scale` in (0, 1] to reduce the motion limits for body and path
actions. Both path tools can blend through interior waypoints. End the
action and verify the stop before a grip change or a stationary observation.
Use `evo_ik` with `joint_margin_rad` to request extra joint-limit clearance.

## Practical reaching tips

1. **Height vs horizontal reach:** If `evo_ik` fails horizontally, reposition the base ([base-navigation](../base-navigation/SKILL.md)). If it fails vertically, adjust `carriage_joint` (keep arms clear of nearby obstacles, and re-observe targets after moving the carriage since the head camera moves with it).
2. **Measured end poses, wrist limits, and temperature.** The October 2026 J4 hold-sag trials predate the shared arm gain and friction system identification and calibration updates on Evo `v3` (PRs #1301 and #1437). Carry loads close to the body. Check drive temperature during sustained holds. Compare the target with FK from measured joints and inspect a fresh image. Keep wrist roll/pitch joints at least `0.25 rad` inside URDF limits (`|joint5| <= 1.30 rad`) and explicitly include wrist joints in `targets` when near limits so passive sag does not accumulate past the joint limit across sequential partial-arm moves.
3. **Avoid calling `Evo(ctx).initialize_hold()` while holding an object:** It invokes `evo_hold`, which clears retained grips.
4. **Reuse what works:** When you find reliable working postures (e.g., compact travel, tabletop viewing, stow), save the joint dicts in `memory/TIPS.md` for reuse. If `evo_capabilities.scene.configured` is true, `scene.settings.travel_joints` gives the operator's travel posture.
