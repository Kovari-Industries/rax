---
name: cloth-handling
description: Clear, flatten, pick up, release, and autonomously recover deformable cloth on Evo v3 using OpenArm jaws, tabletop contact grounding, and visual proof lifts.
uses: [tabletop-contact, grasping, visual-servoing, object-localization, camera-inspection]
---
# Handling towels and other cloth

Keep contact approaches conservative, ground per-arm tabletop planes and CAD clearance with [tabletop-contact](../tabletop-contact/SKILL.md), and check [the camera overlay](../camera-inspection/SKILL.md#check-the-overlay) before tight contact ([object-localization](../object-localization/SKILL.md)). For multi-stage folding choreography, see [cloth-folding](../cloth-folding/SKILL.md).

## Start-state clearing and flattening

- **Clearing parked arms:** Before localizing cloth, inspect `evo_status` (`retained_grips`) and fresh head/wrist views. If arms are parked over the cloth with no retained grips, confirm the jaws are open and clear of fabric, lift vertically away from the table first, then retract clear using `evo_move_eef(..., preference="balanced")` or `evo_move_body` so the head view is unobstructed.
- **Flattening and centering first:** Skip re-centering when cloth is already flat and its moving-hem grasp points are reachable. When cloth starts bunched, wrinkled, folded, or too close to a table edge to grasp safely, slide it flat along the tabletop with two separated hands at equal width (or anchor one edge and sweep wrinkles outward; lift two separated edges clear and drape-flatten only when crumpled). Record the unfolded baseline footprint once flat (`towel-tabletop-footprint` in `skill-library/`).

## Flat-cloth pickup with OpenArm jaws

Localize hems from `evo_observe` using calibrated RGB (`api.perception` `ray-plane` / `triangulate`) or registered depth (`plane-fit`, `diff`) against each arm's anchored `TablePlane` ([tabletop-contact](../tabletop-contact/SKILL.md)). Keep the head fixed through pickup and proof lift; when the working jaw hides a hem edge, position the idle wrist camera as a side observer ([visual-servoing](../visual-servoing/SKILL.md)).

1. **Stage open hand(s) on the supported hem.** Choose separated grasp points along a wide hem for two-hand pickups, or center one hand on a narrow edge. Check whole-hand CAD clearance ([grasping](../grasping/SKILL.md), [tabletop-contact](../tabletop-contact/SKILL.md)) and use wrist views to confirm toe clearance and alignment.
2. **Descend independently at default position gains.** Touch down one hand at a time with `evo_probe_surface` or `api.tabletop.guarded_touchdown` (`contact_stop` when `evo_capabilities.calibrated_force` is true; see [tabletop-contact](../tabletop-contact/SKILL.md) and [visual-servoing](../visual-servoing/SKILL.md)).
3. **Gather while seated and verify cloth in jaws.** Preserve each hand's measured clearance for a short **seated inward gather sweep** along the tabletop toward the hem (`api.tabletop.gather_pose`) so thin fabric bunches between the open jaws before closing (optionally enabling confirmed-contact `evo_set_impedance` only for that seated gather segment). If open-jaw gathering still misses a flush hem, a short inward brush with nearly closed toes ~2–3 mm above the table can raise a 20–30 mm cloth crest to straddle cleanly with open jaws. Visually confirm cloth sits between the open jaw pair(s) and both hands are clear of the table lip before closing.
4. **Commit to close and verify with a visual proof lift.** Preview the proof-lift path (`evo_preview`) from the seated pose(s) before closing. Once open jaws are verified clear of the table/lip and aligned over the hem or flap, cap pre-close positioning adjustments at **2–3 attempts** and commit to `evo_set_grip(..., retain=True)` plus a 30–50 mm proof lift. **Verify grasp retention visually via the proof lift**, never from Evo's gripper obstruction flag alone (thin fabric routinely misses obstruction detection): treat closed-jaw angle/effort relative to an empty close as an immediate sanity cue, and confirm cloth co-motion adjacent to the fingertips while excluding the moving gripper (`api.perception.measure_contact_adjacent_motion` or `cloth-proof-lift-check` in `skill-library/`) in distinct before/after views before carrying.
5. **Recover on the table.** Retry only a visibly empty hand while keeping a proven grip intact. Reassess and re-stage after two empty pinches per hand. Never drag a hem over the table lip or route wrists/elbows below `table_z`. Pivot a holding wrist around its measured cloth contact with `api.geometry.pivot_pose_about_point`.

## Release, multi-layer edges, and slip recovery

- **Clean release:** Support the cloth on the table, partially open without pressing the lower jaw into the table, withdraw clear, then open fully.
- **Multi-layer edges:** Establish a flat, straight, accessible multi-layer edge and verify all layers lift cleanly together on proof lift before transferring.
- **Slip recovery:** Evo clears retained grips after force/sensor stops or timeouts; inspect with `evo_status` + `evo_observe`, call `evo_hold` to reset retained-grip tracking cleanly if needed, support slipped fabric, and verify each edge before re-grasping.

## Bounded autonomous recovery

Do not call `request_operator` for routine resets or hints; recover autonomously on the table or finish cleanly and report:

| Observed state | Strategy |
|---|---|
| Corner overhang | Anchor aligned half; adjust only the misaligned corner. |
| Partial fold / curled hem | Lift the raised flap clear, re-lay onto the uncovered quadrant, support and withdraw clear. |
| Ripples / bunched hem | Pin the stable side and sweep outward, or pinch two corners and draw taut together. |
| Crumpled heap | Grasp two separated edges, lift clear, spread, lower far hem, and drape-flatten. |

Measure footprint, rectangularity, and alignment after each correction. After **two consecutive corrections without measurable improvement**, switch strategy (re-flatten for a fresh attempt rather than repeatedly nudging curls, or finish and report if recovery options are exhausted).

See [cloth-folding](../cloth-folding/SKILL.md), [tabletop-contact](../tabletop-contact/SKILL.md), [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), and [object-localization](../object-localization/SKILL.md).
