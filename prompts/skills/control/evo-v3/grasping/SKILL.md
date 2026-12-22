---
name: grasping
description: Pick, carry, and place objects with Evo v3 palm targets and position-controlled fingers.
uses: [robot-interface, object-localization, visual-servoing]
---
# Grasping, carrying, and placing

## Hand mechanism, FK links, and grip tools

Each gripper is driven by one actuated revolute joint (`left_finger_joint1` or `right_finger_joint1`, URDF range `-0.9016` to `0.0 rad`). Neither `evo_gripper` nor `evo_set_grip` controls grip force, and Evo has no wrist force-torque sensor.

| Hardware mode | Behavior |
|---|---|
| `openarm` (default) | Host-side MIT impedance (backdrivable); does not home on activation. On OpenArm hands, **`-0.90 rad` ≈ fully open (`~95 mm` aperture) and `0.0 rad` = closed** (verify visually if an unfamiliar gripper is mounted). |
| `yubi` | Motor POS_VEL servo; homes into the hard stop on activation (one moving finger + one fixed opposing jaw). |

**Exact URDF FK link names (`evo_fk`):** `left_palm`, `right_palm`, `left_left_finger_pad`, `left_right_finger_pad`, `right_left_finger_pad`, `right_right_finger_pad` (do not guess `finger_link1`/`finger1`). Note that the URDF models symmetric sliding pads (`~46 mm` forward along palm `+Z` and `-18 mm` in palm `X` when closed on fine-tip hands; `~39 mm` along `+Z` on stock hands), whereas physical jaw bulk, fixed-toe asymmetry, or extended tapered fingertips can extend further forward/downward than the modeled pad center — verify real toe clearance visually in a wrist view before hovering close to the table.

**Use `evo_set_grip(..., retain=True)` to grasp objects:**
- **`evo_set_grip(side=..., position_rad=..., retain=True)`**: keeps the finger command across subsequent arm/body moves while armed and leased, and **allows a stationary finger blocked by an object to succeed** (reporting `grip_result.position_reached: false` with `state: "succeeded"`).
- **`evo_gripper` (or `evo_set_grip(..., retain=False)`)**: requires the finger to reach `position_rad` within joint tolerance — if an object physically blocks the jaw, it will time out and fail. Use `retain=False` for opening/releasing.

`evo_cancel`, `evo_hold`, disarm, faults, stale feedback, or lease loss clear retention and hold measured joints without commanding the jaws open (motor power loss can still drop a load).

## Palm-to-pad offset

Cartesian tools (`evo_follow_path`, `evo_move_eef`, `evo_move_pair`) target `left_palm` or `right_palm`, not the finger tips. Use a measured palm-to-pad offset at the working jaw angle when available, or start from nominal geometry and close the final few centimetres visually using opposite-wrist RGB-D + head views ([visual-servoing](../visual-servoing/SKILL.md)). For clean release on thin/flexible items, rotate the open fixed finger downward toward the support surface before withdrawing opposite the toe so material does not snag on the fixed finger.

## Pick, carry, and place workflow

1. **Locate the grasp target:** Use calibrated rays, visual servoing, or wrist RGB-D ([object-localization](../object-localization/SKILL.md)).
2. **Approach:** Open the hand to its verified open angle. Use `evo_move_eef` in open space to reach a standoff pose, then `evo_follow_path` for a straight final approach onto the object so the wrist does not curve into nearby surfaces. Adjust the last step visually from a fresh wrist view when clearance is tight.
3. **Close and verify:** Close with `evo_set_grip(side=side, position_rad=close_angle, retain=True)`. Make a small lift and check fresh wrist/head images to confirm the object lifted cleanly between the pads (a closed command alone does not prove a hold). If the view is unclear, move the neck or opposite wrist camera for a better look before retrying.
4. **Carry and place:** Tuck heavier or bulky loads closer to the body before carriage or base moves. Lower onto the target support, confirm support visually, open with `evo_set_grip(side=side, position_rad=open_angle, retain=False)`, withdraw, and verify placement. Put down held loads before ending the session.

## Specialized helpers

- **Sensor-terminated relative joint move:** `api.evo_table.move_until(trial, side, deltas_rad, observe)` runs a relative arm joint move and cancels on `reached` or `unseen` (requires an `api.trial.TrialContext`, not a bare `Context`).
- **Calibrated table slide:** `evo_normal_slide` applies a bounded table-normal correction when an operator-calibrated fixture and arm setup are configured.
- **Cloth:** See [cloth-handling](../cloth-handling/SKILL.md) for bimanual unfolding, folding, and stacking routines.
