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

**Exact URDF FK link names (`evo_fk`):** `left_palm`, `right_palm`, `left_left_finger_pad`, `left_right_finger_pad`, `right_left_finger_pad`, `right_right_finger_pad` (do not guess `finger_link1`/`finger1`).

KOVARI fine-tip hands use mirrored sliding fingers. Both the printed and McMaster fingertips share this geometry in the Evo palm frame. Use measured pad FK at the working opening. Confirm fitted tooling and clearance visually, especially when rolled. Use the appropriate profile for stock or fixed-jaw hands.

| Fine-tip feature | Palm-frame geometry |
|---|---|
| Closed contact midpoint | X −18.195 mm, Y 0, Z +45.64 mm (`api.perception.OPENARM_FINE_TIP_NIP_IN_PALM_M`) |
| Distal edge | Z +50.64 mm, 5 mm beyond the contact center |
| Jaw travel | Each pad moves up to 47.4 mm along opposite Y directions |
| Mount on the negative Y finger | May reach X −31.3 mm near the housing |

Rotate these offsets with the palm. The lowest point depends on wrist angle, jaw opening and the entire hand shape. Check the swept hand against the table and lip before approach.

**Use `evo_set_grip(..., retain=True)` to grasp objects:**
- **`evo_set_grip(side=..., position_rad=..., retain=True)`**: keeps the finger command across subsequent arm/body moves while armed and leased, and **allows a stationary finger blocked by an object to succeed** (reporting `grip_result.position_reached: false` with `state: "succeeded"`).
- **`evo_gripper` (or `evo_set_grip(..., retain=False)`)**: requires the finger to reach `position_rad` within joint tolerance — if an object physically blocks the jaw, it will time out and fail. Use `retain=False` for opening/releasing.

`evo_cancel`, `evo_hold`, disarm, faults, stale feedback, or lease loss clear retention and hold measured joints without commanding the jaws open (motor power loss can still drop a load).

## Palm-to-pad offset

Cartesian tools (`evo_follow_path`, `evo_move_eef`, `evo_move_pair`) target `left_palm` or `right_palm`, not the finger tips. Use a measured palm-to-pad offset at the working jaw angle when available, or start from nominal geometry and close the final few centimetres visually using opposite-wrist RGB-D + head views ([visual-servoing](../visual-servoing/SKILL.md)). For clean release, support the material and check both fingers through opening and withdrawal. On fixed-jaw hardware, watch the fixed toe for snags.

## Pick, carry, and place workflow

1. **Locate the grasp target:** Use calibrated rays, visual servoing, or wrist RGB-D ([object-localization](../object-localization/SKILL.md)).
2. **Approach:** Open the hand to its verified open angle. Use `evo_move_eef` in open space to reach a standoff pose, then `evo_follow_path` for a straight final approach onto the object so the wrist does not curve into nearby surfaces. Adjust the last step visually from a fresh wrist view when clearance is tight.
3. **Close and verify:** Close with `evo_set_grip(side=side, position_rad=close_angle, retain=True)`. Make a small lift and check fresh wrist/head images to confirm the object lifted cleanly between the pads (a closed command alone does not prove a hold). If the view is unclear, move the neck or opposite wrist camera for a better look before retrying.
4. **Carry and place:** Tuck heavier or bulky loads closer to the body before carriage or base moves. Lower onto the target support, confirm support visually, open with `evo_set_grip(side=side, position_rad=open_angle, retain=False)`, withdraw, and verify placement. Put down held loads before ending the session.

## Specialized helpers

- **Gripper geometry & tabletop seating:** Use `api.gripper.load_gripper_profile()` (CAD pad/finger/housing clearance) and `api.tabletop` (`TablePlane`, `seating_target`, `seating_endpoint`, `guarded_touchdown`) — see [tabletop-contact](../tabletop-contact/SKILL.md) for per-arm tilted planes, nominal-gain surface probing, and contact-only impedance.
- **Calibrated table slide:** `evo_normal_slide` applies a bounded table-normal correction when an operator-calibrated fixture and arm setup are configured.
- **Cloth:** See [cloth-handling](../cloth-handling/SKILL.md) for flattening, thin-cloth pickup, and recovery, and [cloth-folding](../cloth-folding/SKILL.md) for multi-stage folding choreography.
