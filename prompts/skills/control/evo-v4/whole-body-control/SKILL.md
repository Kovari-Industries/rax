---
name: whole-body-control
description: Plan Evo v4 reaches and coordinated motions across the base, hip, carriage, two arms, and neck. Check frames, sign conventions, and live limits.
---
# Whole-body control

```mermaid
flowchart TD
    B[Holonomic swerve base] --> U[Hip pitch and carriage set upper-body pose]
    U --> L[Left hybrid arm and wrist camera]
    U --> R[Right hybrid arm and wrist camera]
    U --> T[Torso camera and two-axis neck]
```

## Frames, signs, and joint ranges

- **`base_link`**: +X forward, +Y left, +Z up. Prefer `base_link` for general targets.
- Use capture-time FK for poses in `carriage_link`. Positive hip pitch leans the upper body forward about the base-aligned +Y axis. A change of pitch moves the palms and torso camera. Use a fresh observation to check their poses.
- Read physical bounds in `evo_capabilities.model.limits` and command limits in `evo_capabilities.joint_limits`. The v4.5 hybrid arms use MyActuator J1–J4 and Damiao J5–J7. Mirrored CAD uses the same joint-angle signs on both sides. Check each target against the live model.

| Component | Physical range on `jetson-112` |
|---|---|
| `hip_pitch_joint` | 0.0 to +1.5708 rad |
| Single-stage `carriage_joint` | 0.0 to 0.3634 m (rounded), up to 0.15 m/s |
| AX-12A `neck_yaw_joint` | −1.5708 to +1.5708 rad |
| AX-12A `neck_pitch_joint` | −0.31 to +0.456 rad |
| OpenArm `finger_joint1` on each side | −0.9016 to 0.0 rad |

An empty arm can also position its wrist camera (`left_arm`, `right_arm`) for a close-up or alternate viewpoint; see [object-localization](../object-localization/SKILL.md).

## Choosing a motion tool

Use `evo_fk` and `evo_ik` (free, no arming needed) to check reachability and link poses. Use `evo_preview` when comparing candidate arms/paths or testing before arming; motion tools run the same robot-model checks on execution.

| Intent | Tool | Key behavior |
|---|---|---|
| Straight Cartesian approach or withdrawal | `evo_follow_path` | Linear palm translation and shortest quaternion rotation. Interior waypoints can blend. Waypoints must name the same components (arms, optional carriage/neck). |
| Coordinated two-hand move | `evo_move_pair` | Interpolates `midpoint` and `separation` (left minus right, nonzero) with spherical direction arc. Insert an intermediate waypoint for 180° flips. |
| Coordinated joint endpoint | `evo_move_body` | Send one `targets` map with named arm, `hip_pitch_joint`, carriage, or neck joints. Omit `duration_s` for automatic timing. |
| Set hip pitch | `evo_move_hip` | Send `pitch_rad`. Other joints hold position and retained grips persist. |
| Endpoint reach in open space | `evo_move_eef` | Solves endpoint IK then runs a joint-space trajectory (palm path can curve). |
| Single group move | `evo_move_joints`, `evo_move_carriage`, `evo_move_neck` | `evo_move_joints` accepts **arm joints only** (`left_joint1..7`, `right_joint1..7`). |

For either hip tool, require a running hip driver and fresh stationary joint feedback and base odometry at preview, acceptance and first dispatch. Re-observe after the lean.

Path actions (`evo_follow_path`, `evo_move_pair`) allow up to **32 waypoints** and **1500 samples at 50 Hz (~30 s total across all waypoints)**, and require a stationary start.

Use `duration_s` and `speed_scale` for joint, palm endpoint, carriage, hip, neck and body moves. For paths and pairs, duration belongs to each waypoint. A waypoint can override action-level `speed_scale`. Both path tools can blend through interior waypoints. End the
action and verify the stop before a grip change or a stationary observation.
Use `evo_ik` with `joint_margin_rad` to request extra joint-limit clearance.

## Practical reaching tips

1. **Height vs horizontal reach:** If `evo_ik` fails horizontally, reposition the base ([base-navigation](../base-navigation/SKILL.md)). If it fails vertically, adjust `carriage_joint` (keep arms clear of nearby obstacles, and re-observe targets after moving the carriage since the head camera moves with it).
2. **Measured end poses and temperature.** Carry loads close to the body. Check drive temperature during sustained holds. Compare the target with FK from measured joints and inspect a fresh image.
3. **Avoid calling `Evo(ctx).initialize_hold()` while holding an object:** It invokes `evo_hold`, which clears retained grips.
4. **Reuse what works:** When you find reliable working postures (e.g., compact travel, tabletop viewing, stow), save the joint dicts in `memory/TIPS.md` for reuse. If `evo_capabilities.scene.configured` is true, `scene.settings.travel_joints` gives the operator's travel posture.
