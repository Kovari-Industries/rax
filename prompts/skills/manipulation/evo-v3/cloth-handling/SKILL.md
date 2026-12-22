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

Prefer **direct tabletop pinch** over dragging cloth to a table lip ([grasping](../grasping/SKILL.md)):

1. **Direct tabletop pinch (default):** Localize both grasp points and the receiving hem from calibrated views (directly from `base` when `geometry_validated: true`, or from wrist views). Seat both hands lightly onto the cloth with compliant touchdown (`compliant_surface` / `contact_stop`) rather than blind open-loop Z, close (`retain=True`) while seated, and verify each side independently with staggered proof lifts (`cloth-proof-lift-check` via calibrated `base` or the opposite wrist).
2. **Ridge gather (retry on an empty pinch):** If one hand lifts empty on a flat spot, retry only that hand with a short inward sweep to raise a small ridge against the pad, then re-pinch and proof-lift.
3. **Close under partial occlusion + proof lift:** Once clearance and cloth seating are verified, **do not abort closure merely because the jaw housing occludes the far pad**. Close gently (`retain=True`), run a proof lift, and retry only an empty hand.
4. **Optional fallback — lip-overhang pinch & contact pivot:** Use edge-overhang pinch (`towel-lip-overhang-pinch`) only if direct pinch and ridge gather repeatedly miss near a clear table lip. Whenever rotating a holding wrist (e.g. to observe the other hand), pivot around the held contact point (`api.geometry.pivot_pose_about_point`) rather than the palm origin so the cloth stays square.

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
