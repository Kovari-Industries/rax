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

1. **Start with two open hands on the same supported hem.** Check the [fingertips](../grasping/SKILL.md), distal edges and mounts throughout the opening sweep. Keep the head fixed. Use the wrist views to check toe clearance and seating.
2. **Descend independently.** Renew `compliant_surface` for each descent and gather. Use the moving hand's `contact_stop` when available. Preserve its measured clearance for its inward gather. A motion shortfall or a normal path completion alone cannot verify contact. Stop on an unexpected contact or loss of a monitor in use.
3. **Close and proof-lift together.** Inspect both seats after gathering and preview the lift from the actual poses. Close with retention only if both seats pass. Use the stationary registered head view to prove each grip from distinct before and after captures. Stop on ambiguity, missing retention or loss of support.
4. **Recover on the table.** Retry only a visibly empty hand, preserving the other grip. Reassess and re-stage after two empty pinches per hand. Do not automatically draw the hem over the lip. Pivot a holding wrist around its measured cloth contact with `api.geometry.pivot_pose_about_point`.

### Stage-by-stage pickup checks

For RGB folding, use `bimanual-towel-fold-transfer.plan_from_rgb(..., pickup_only=True)` and give its accepted result to `towel-lip-overhang-pinch.PickupGuard` as `fold_preview`. Share the guard and live review callback across both hands and retries. Call `main(ctx, guard=guard, execute=True)` without a side for the default `paired_tabletop` pickup. Inspect fresh images for stable support (> 80% of flat-stage area), a stationary far hem and clear jaws throughout. If the housing occludes the far pad, confirm fabric between the jaws and toe clearance in another current view before closing.

## Plan carry and second fold from live state

Preview pickup and proof before closure. After both grips pass, use the current contact geometry to preview carry, laydown and withdrawal.

- **First fold** can proceed with an accepted pickup preview even when a full-fold prediction fails. Reobserve and try alternate supported points or wrist angles if pickup fails.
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
