---
name: cloth-handling
description: Pick up, fold, release, and autonomously recover or flatten towels and other cloth on Evo v3 using live head and wrist images and bimanual control.
uses: [grasping, visual-servoing, object-localization, camera-inspection]
---
# Towels and other cloth

Prioritize **fold quality** (flat layers, square edges, aligned hems) over speed. Keep contact approaches conservative, preserve full acceptance criteria, and check [the camera overlay](../camera-inspection/SKILL.md#check-the-overlay) before tight contact ([object-localization](../object-localization/SKILL.md)).

## Observation, clearance, and retention

- Localize edges from `evo_observe` using registered depth (`plane-fit`, `diff`) when available or calibrated RGB (`api.perception` `ray-plane` / `triangulate`) when RGB-only. If left and right base-frame table planes disagree, localize each wrist in its own frame and verify finger clearance visually before contact.
- Reacquire the table and cloth after any carriage or neck move, and use the free wrist as a side observer when the working jaw hides an edge.
- Cartesian targets command the palms; check the fixed toe and moving pad at the working aperture against the table and opposite hand.
- **Verify grasp retention visually via a proof lift**, never from Evo's gripper obstruction flag alone (thin fabric routinely misses obstruction detection). Check cloth co-motion adjacent to the fingertips while excluding the moving gripper (`api.perception.measure_contact_adjacent_motion` or the `cloth-proof-lift-check` skill).

## Flat-cloth pickup

Match pickup to cloth location ([grasping](../grasping/SKILL.md)):

1. **Edge-overhang pinch (near a clear table lip):** Draw just enough hem past the lip with a closed toe for a hanging flap, stage the open jaw clear of the lip below it, and close (`retain=True`).
2. **Simultaneous bimanual pickup with calibrated `base` camera:** When `base` reports `geometry_validated: true`, localize both near corners and the far receiving hem directly from `base`, move both hands together to draw and pinch both near corners simultaneously, and verify retention with **two staggered ~35–45 mm proof lifts** (left lift + `evo_observe`, then right lift + `evo_observe` — isolating left vs. right cloth co-motion cleanly and satisfying distinct-provenance grasp checks). Fall back to opposite-wrist `cloth-proof-lift-check` and single-hand regrasp whenever either side is uncertain or empty.
3. **Shallow ridge gather (away from a lip):** Aim the opposite wrist at the contact zone ([visual-servoing](../visual-servoing/SKILL.md)) and run a bounded inward sweep to raise a ridge against the pad.
4. **Close under partial occlusion + proof lift:** Once clearance and cloth seating against the visible pad are verified, **do not abort closure merely because the jaw housing occludes the far pad**. Close gently (`retain=True`), run a small **proof lift**, and confirm adjacent fabric rises; if empty, retry only the empty hand.
5. **Pivot around the held contact point:** When rotating a holding wrist (e.g. to observe the other hand), pivot around the held contact point (`api.geometry.pivot_pose_about_point`) rather than the palm origin so the cloth is not pulled out of square, then re-measure both edges before transferring.

## Bimanual folding and release

- **Independent landing targets:** Locate both receiving corners from fresh views and compute independent left/right landing positions rather than applying one rigid shift that preserves skew. Maintain controlled hand separation during carry and check alignment before release.
- **Clean release:** Support the folded cloth on the table, partially open to unload without pressing the lower jaw into the tabletop, withdraw clear away from the cloth, then open fully. Confirm the cloth stays flat and stationary across two consecutive views.
- **Multi-layer folds:** Establish a flat, straight, accessible double-layer edge with both grasp locations verified before either pickup. Strongly prefer bimanual control over single-handed transfers (which rotate free corners): explore alternative wrist orientations (`orientation_tolerance_rad`), grasp points, and intermediate poses, and record the exact IK/reach constraint if bimanual transfer is infeasible.
- **Slip recovery:** Evo clears retained grips after force/sensor stops or timeouts; support slipped fabric and verify each edge in fresh views before re-grasping.

## Bounded autonomous recovery

Do not call `request_operator` for routine resets or hints; recover autonomously on the table or finish cleanly and report:

| Observed state | Strategy |
|---|---|
| Corner overhang | Anchor aligned half; adjust only the misaligned corner. |
| Partial fold / curled hem | Lift the raised flap clear, re-lay onto the uncovered quadrant, support and withdraw clear. |
| Ripples / bunched hem | Pin the stable side and sweep outward, or pinch two corners and draw taut together. |
| Crumpled heap | Grasp two separated edges, lift clear, spread, lower far hem, and drape-flatten. |

Measure footprint, rectangularity, and alignment after each correction. After **two consecutive corrections without measurable improvement**, switch strategy (re-flatten for a fresh attempt rather than repeatedly nudging curls, or finish and report if recovery options are exhausted).

See [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), [whole-body-control](../whole-body-control/SKILL.md), and [object-localization](../object-localization/SKILL.md).
