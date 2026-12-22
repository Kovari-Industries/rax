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
- Cartesian targets command the palms; check both toes, pads and mounts over the opening sweep against the table and opposite hand.
- **Verify grasp retention visually via a proof lift**, never from Evo's gripper obstruction flag alone (thin fabric routinely misses obstruction detection). Check cloth co-motion adjacent to the fingertips while excluding the moving gripper (`api.perception.measure_contact_adjacent_motion` or the `cloth-proof-lift-check` skill).

## Flat-cloth pickup with bulky OpenArm jaws

On hands fitted with bulky asymmetric jaws, [extended fingertips](../grasping/SKILL.md) can graze or bunch flat cloth during a pinch from above. Choose the pickup based on the cloth position.

1. **Edge-overhang draw + front/under-lip pinch (default near a clear table lip):** Draw **both** near corners into clean ~2–4 cm overhangs with a closed toe while >80% of the towel stays supported flat on the table (or if picking sequentially, draw the second corner with the free hand's closed toe — **never pull the towel backward off the lip with a holding hand**). Stage the rolled open jaw clear of the lip below the hanging flap, keep the observing wrist at **table-lip height looking horizontally along the front lip** so both jaws straddling the flap are visible in profile (never looking steeply down at the floor), close (`retain=True`), and verify each hand with a staggered proof lift (`cloth-proof-lift-check` via calibrated `base` or opposite wrist). Cap consecutive empty pinches on one hand at **2** before re-staging the overhang or observer view.
2. **Direct tabletop pinch / shallow ridge gather (away from a lip or on a raised fold):** Aim the opposite wrist at the contact zone ([visual-servoing](../visual-servoing/SKILL.md)), verify physical fingertip clearance visually (the distal edge sits 5 mm beyond the modeled `*_finger_pad` center and rotated mounts/jaws can hang lower), seat lightly with compliant touchdown (`compliant_surface` / `contact_stop`) or make a short inward sweep to raise a ridge against the pad, close (`retain=True`), and proof-lift.
3. **Partial occlusion.** If the housing occludes the far pad, confirm cloth seating and lip clearance in another current view before closing. Retry only a confirmed empty hand.
4. **Contact-preserving observer turn (`towel-lip-overhang-pinch`):** Whenever rotating a holding wrist (e.g. to observe the other hand), pivot around the held contact point (`api.geometry.pivot_pose_about_point`) rather than the palm origin so the cloth stays square and supported.

### Pickup checks before motion

When using `towel-lip-overhang-pinch`, share one `PickupGuard` and its visual review callback across both hands and retries on a staged edge. Apply the same checks in custom policies. Keep the head view fixed and record the flat footprint and far hem before each fold. Before each draw, insertion, closure, lift or turn, inspect fresh images for stable support, the actual toe and both jaws. Pause on missing or stale evidence, sliding, an obscured contact, or visible area at or below 80% of that reference. The bare-table filter alone cannot establish support.

Require an empty hand before drawing. Verify seating before closure and cloth rising with each hand before carry. A changed shadow or a retained command cannot prove a grasp. After an uncertain result inspect the profile before moving again. Count failed attempts across calls and scripts. If a stop clears retention or the towel leaves the tabletop, suspend the sequence and inspect both jaws, cloth and clearance before replanning.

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
