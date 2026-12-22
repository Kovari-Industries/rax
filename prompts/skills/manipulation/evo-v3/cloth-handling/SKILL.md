---
name: cloth-handling
description: Pick up, fold, release, and autonomously recover or flatten towels and other cloth on Evo v3 using live head and wrist images and bimanual control.
uses: [grasping, visual-servoing, object-localization, camera-inspection]
---
# Towels and other cloth

Prioritize **fold quality** (flat layers, square edges, aligned hems) over speed. Keep contact approaches conservative, preserve full acceptance criteria, and check [the camera overlay](../camera-inspection/SKILL.md#check-the-overlay) before tight contact ([object-localization](../object-localization/SKILL.md)).

## Observation, clearance, and retention

- Localize hems from `evo_observe` using calibrated RGB (`api.perception` `ray-plane` / `triangulate`) or registered depth (`plane-fit`, `diff`) when available. **Persist through cross-camera / depth Z disagreement (20–50 mm is normal across left wrist, right wrist, and head):** use vision for XY edge placement and a conservative safe hover ceiling (`max(z_estimates) + 50–80 mm`), then resolve each arm's own tabletop Z via compliant contact below.
- Reacquire the table and cloth after any carriage or neck move, and use the free wrist as a side observer when the working jaw hides an edge.
- Cartesian targets command the palms; check both toes, pads and mounts over the opening sweep against the table and opposite hand.
- **Verify grasp retention visually via a proof lift**, never from Evo's gripper obstruction flag alone (thin fabric routinely misses obstruction detection). Check cloth co-motion adjacent to the fingertips while excluding the moving gripper (`api.perception.measure_contact_adjacent_motion` or the `cloth-proof-lift-check` skill).

## Flat-cloth pickup with bulky OpenArm jaws

1. **Default to a compliant tabletop pinch, resolving Z per hand.** Leave the towel supported on the table and pick two reachable points on the same hem with the opposite wrist watching in profile ([visual-servoing](../visual-servoing/SKILL.md)). Check the full [fingertips](../grasping/SKILL.md), including the distal edge beyond the pad center, through the opening sweep. When camera depth/Z disagrees across views, use `Evo(ctx).probe_surface(...)` (50 Hz calibrated `contact_stop` under `compliant_surface` impedance) — or bounded compliant descent over the tabletop (never onto the hard lip) — to measure and cache each arm's own tabletop Z independently in live FK, then confirm seating visually. Gather inward lightly to form a ridge or seat cloth between open jaws, preview the proof lift, close with retention, and proof-lift each side.
2. **Lip-overhang fallback when tabletop IK/pinch fails.** If tabletop poses hit IK/soft-limit walls or two tabletop pinches miss, draw the moving edge gently to a clean, visually verified hanging flap at the front lip (empty hand only, opposite wrist watching in profile, rest of towel supported on the table) rather than stalling on unreachable mid-table poses. Never drag a corner backward with a holding hand. Stop after two empty pinches per hand and re-establish the view and contact geometry.
3. **Partial occlusion.** If the housing occludes the far pad, confirm cloth seating and lip clearance in another current view before closing. Retry only a confirmed empty hand.
4. **Contact-preserving observer turn (`towel-lip-overhang-pinch`):** Whenever rotating a holding wrist (e.g. to observe the other hand), pivot around the held contact point (`api.geometry.pivot_pose_about_point`) rather than the palm origin so the cloth stays square and supported.

### Stage-by-stage pickup checks

Preview the guarded pickup or proof-lift path (`evo_preview`) before calling `evo_set_grip(..., retain=True)`; you do **not** need a monolithic full-fold preview through Fold 2 before touching the towel. When using `towel-lip-overhang-pinch`, share one `PickupGuard` and live visual review callback across both hands and retries on a staged edge (`fold_preview` from `plan_from_rgb(..., pickup_only=True)` or full preview is optional—omit it when doing stage-by-stage compliant touchdown or lip-overhang fallback). Keep the head view fixed and record the flat footprint and far hem before each fold. Before approach, gather, closure, lift, or turn, inspect fresh images for stable support (`> 80%` flat-stage area), actual toe clearance, and both jaws.

Require an empty hand before drawing or gathering. Verify seating before closure and cloth rising with each hand before carry. A changed shadow or a retained command cannot prove a grasp. After an uncertain result inspect the profile before moving again. If a stop clears retention or the towel leaves the tabletop, suspend the sequence and inspect both jaws, cloth and clearance before replanning.

## Plan carry and second fold from live state

Plan and preview stage-by-stage rather than blocking first contact on an upfront end-to-end preview:
- **Optional upfront helper:** `bimanual-towel-fold-transfer.plan_from_rgb` (with `pickup_only=True` for fast pickup qualification, or default for full Fold 1 preview) shares the policy's fine-tip geometry and supported hem search when a registered head frame is available. If it refuses a single-view contour or hits IK limits, do not stall—proceed with stage-by-stage compliant pickup and preview the carry once both hands hold the edge.
- **Second fold:** After release and withdrawal, verify a flat, aligned, settled half in independent views and plan Fold 2 from the freshly measured corners. If Fold 2 reach is limited, verify a clear tabletop strip toward the robot, preview a supported bimanual crease slide, regrasp at two separated points with proof lifts, translate both hands equally with the stack supported, release, verify all four corners moved together, and replan from fresh observations. After any head move, re-establish the camera pose, table registration, and area reference before relying on the head view.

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
