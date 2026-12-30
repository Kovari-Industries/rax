---
name: tabletop-contact
description: Ground per-arm tilted tabletop planes with nominal-gain surface probes, verify whole-hand CAD clearance, and apply Evo v3 contact-only impedance rules.
uses: [robot-interface, grasping, visual-servoing, object-localization, camera-inspection]
---
# Tabletop contact, surface probing, and seating

Ground tabletop heights physically before tight-clearance picks or slides, and check [the camera overlay](../camera-inspection/SKILL.md#check-the-overlay) before contact ([object-localization](../object-localization/SKILL.md)).

## Contact-only impedance rule

- **Use default Evo position control in all free-space motion** (transit, hover, approach, guarded descent/probing, lift, carry, and withdrawal). **Never call `evo_set_impedance` before free-space moves or surface probes.**
- **Confirmed contact only:** Call `evo_set_impedance` **only** immediately before a confirmed tabletop/object contact move (such as a seated inward gather or on-table slide) when compliance is explicitly needed, and only after fresh contact confirmation on that hand. Evo resets impedance back to default automatically when the action finishes.

## Tilted per-arm tabletop planes

- **Persist through chassis tilt and cross-camera Z disagreement (20–50 mm is normal across left wrist, right wrist, and head):** construct `api.tabletop.TablePlane.from_dict(fit)` per side — never use one scalar `table_z` across the table — and keep separate per-arm local planes whenever `left_plane.normal_divergence_deg(right_plane) > 1.5`.
- Tilt level wrist attitudes with `plane.align_quaternion(q_level)` (or `build_grasp_palm_quat(..., plane.normal)`) so the jaw-opening axis (`palm +Y`) stays parallel to the local tabletop (un-leveled wrist roll dips the swept open jaw and leaves closed pads too high above flush objects at a 4 mm CAD floor), and query local heights with `plane.z_at(x, y)`.
- Refine final XY alignment in the working wrist view rather than relying solely on oblique head projections, and reacquire the table after any carriage or neck move.

## Surface probing at nominal gains

- Use native `evo_probe_surface` (`Evo(ctx).probe_surface(**api.tabletop.probe_surface_spec(side, plane, profile))`) or `api.tabletop.guarded_touchdown` / `evo_follow_path(..., contact_stop=...)` at default position gains to anchor each arm's `TablePlane` to physical contact (`evo_probe_surface` is single-phase, fails closed if the arm is not at nominal gains, and stops at contact without automatic backoff).
- Always descend along `plane.inward_normal()` (never hardcoded `[0, 0, -1]`) from ~35–40 mm above the estimated plane with enough travel budget (`max_descent_m=0.06`, `min_travel_m=0.006`) so contact qualifies cleanly. Once travel clears `min_travel_m`, Evo locks an in-motion free-space baseline (`detection_mode="differential"`) so steady friction bias cancels without masking gentle tabletop touch.
- Check `contact_qualified` (`min_travel_met`): if a free-space stop triggers before `min_travel_m` (`reason: "insufficient_travel_before_contact"`), treat it as a protective stop rather than a tabletop measurement, re-observe, and retry or step down visually. When a probe finishes without qualifying, inspect `peak_z_score`, `uncertainty_at_peak_n`, `peak_normal_force_n`, and `detection_mode` before adjusting.
- Keep the default `min_z_score` (`3.5`) rather than lowering it at extended reach where force uncertainty rises; if a qualified probe's contact height disagrees with a low-pose wrist depth plane by > 10 mm, re-observe and re-probe (or reposition closer) instead of anchoring high.
- When `evo_capabilities.calibrated_force` is false or force monitoring is unavailable upfront, use slow vision-gated positioning per [visual-servoing](../visual-servoing/SKILL.md); on a mid-descent monitor loss, stop and re-observe. A normal path completion or tracking lag alone does not establish contact.

## Whole-hand CAD clearance and seating

- Cartesian targets command the palms; use `api.gripper.load_gripper_profile()` (verified against Evo's URDF via `Evo.ensure_gripper_urdf`) and `api.tabletop.seating_target` / `seating_endpoint` to check pads, finger metal, and housing clearance across the opening sweep against the table, and verify opposite-hand clearance separately.
- After a qualified probe, anchor the local plane with `api.tabletop.anchor_plane_from_probe(plane, result)`, read live `evo_fk`, and compute `profile.hand_min_table_clearance(...)` before passing a measured seat into `api.tabletop.gather_pose` or an on-table slide (or retract slightly via `evo_follow_path` if clearance is tight).
- Never route wrists or elbows underneath the tabletop (`z < table_z`) or sweep objects off the table lip unintentionally.
