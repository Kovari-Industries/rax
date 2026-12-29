---
name: cloth-handling
description: Pick up, flatten, fold, release, and autonomously recover cloth on Evo v3 using live head and wrist images, nominal-gain free-space control, and bimanual coordination.
uses: [grasping, visual-servoing, object-localization, camera-inspection]
---
# Towels and other cloth

Prioritize **fold quality** (flat layers, square edges, aligned hems) over speed. Keep contact approaches conservative, preserve full acceptance criteria, and check [the camera overlay](../camera-inspection/SKILL.md#check-the-overlay) before tight contact ([object-localization](../object-localization/SKILL.md)).

## Contact-only impedance rule

- **Use default Evo position control in all free-space motion** (transit, hover, approach, guarded descent/probing, lift, carry, and withdrawal). **Never call `evo_set_impedance` before free-space moves or surface probes.**
- **Surface probing at nominal gains:** Use native `evo_probe_surface` (`Evo(ctx).probe_surface(**api.tabletop.probe_surface_spec(side, plane, profile))`) or `evo_follow_path(..., contact_stop=...)` at default position gains to anchor each arm's `TablePlane` to physical contact (`evo_probe_surface` is single-phase, fails closed if the arm is not at nominal gains, and stops at contact without automatic backoff). Always descend along `plane.inward_normal()` (never hardcoded `[0, 0, -1]`) from ~35–40 mm above the estimated plane with enough travel budget (`max_descent_m=0.06`, `min_travel_m=0.006`) so contact qualifies cleanly. Check `contact_qualified` (`min_travel_met`): if a free-space stop triggers before `min_travel_m` (`reason: "insufficient_travel_before_contact"`), treat it as a protective stop rather than a tabletop measurement, re-observe, and retry or step down visually. After a qualified probe, anchor the local plane with `api.tabletop.anchor_plane_from_probe(plane, result)`, read live `evo_fk`, and compute `profile.hand_min_table_clearance(...)` before passing a measured seat into `api.tabletop.gather_pose` (or retract slightly via `evo_follow_path` if clearance is tight).
- **Confirmed contact only:** Call `evo_set_impedance` **only** immediately before a confirmed cloth/tabletop contact move (such as a seated inward gather or on-table slide) when compliance is explicitly needed, and only after fresh contact confirmation on that hand. Evo resets impedance back to default automatically when the action finishes.

## Start-state clearing and flattening

- **Clearing parked arms:** Before localizing cloth, inspect `evo_status` (`retained_grips`) and fresh head/wrist views. If arms are parked over the cloth with no retained grips, confirm the jaws are open and clear of fabric, lift vertically away from the table first, then retract clear using `evo_move_eef(..., preference="balanced")` or `evo_move_body` so the head view is unobstructed.
- **Flattening and centering first:** Never lift and shorten an already-flat towel when its moving-hem corners are reachable; start Fold 1 directly. When cloth starts bunched, wrinkled, folded, or too close to a table edge to grasp safely, slide it flat along the tabletop with two separated hands at equal width (or anchor one edge and sweep wrinkles outward; lift two separated edges clear and drape-flatten only when crumpled). Record the unfolded baseline footprint once flat (`towel-tabletop-footprint` in `skill-library/`).

## Observation, clearance, and retention

- Localize hems from `evo_observe` using calibrated RGB (`api.perception` `ray-plane` / `triangulate`) or registered depth (`plane-fit`, `diff`) when available. **Persist through chassis tilt and cross-camera Z disagreement (20–50 mm is normal across left wrist, right wrist, and head):** construct `api.tabletop.TablePlane.from_dict(fit)` per side — never use one scalar `table_z` across the table — keep separate per-arm local planes whenever `left_plane.normal_divergence_deg(right_plane) > 1.5`, tilt level wrist attitudes with `plane.align_quaternion(q_level)` (or `build_grasp_palm_quat(..., plane.normal)`), query local heights with `plane.z_at(x, y)`, and anchor each arm's plane to physical touch with `probe_surface_spec` + `anchor_plane_from_probe`. Refine final XY alignment in the working wrist view rather than relying solely on oblique head projections.
- Reacquire the table and cloth after any carriage or neck move, and use an empty wrist camera as a side observer when the working jaw hides an edge.
- Cartesian targets command the palms; use `api.gripper.load_gripper_profile()` (verified against Evo's URDF via `Evo.ensure_gripper_urdf`) and `api.tabletop.seating_target` / `seating_endpoint` to check pads, finger metal, and housing clearance across the opening sweep against the table, and verify opposite-hand clearance separately.
- **Verify grasp retention visually via a proof lift**, never from Evo's gripper obstruction flag alone (thin fabric routinely misses obstruction detection). Check cloth co-motion adjacent to the fingertips while excluding the moving gripper (`api.perception.measure_contact_adjacent_motion` or `cloth-proof-lift-check` in `skill-library/`).

## Flat-cloth pickup with OpenArm jaws

1. **Stage two open hands on the same supported hem.** Choose two separated grasp points along the moving hem, check whole-hand CAD clearance ([grasping](../grasping/SKILL.md)), and keep the head fixed through pickup and proof lift. Use wrist views to confirm toe clearance and alignment.
2. **Descend independently at default position gains.** Use `evo_probe_surface` or `api.tabletop.guarded_touchdown` (default position control with `contact_stop` when `evo_capabilities.calibrated_force` is true) one hand at a time — see [visual-servoing](../visual-servoing/SKILL.md) for explicit vision-gated positioning when force monitoring is unavailable upfront vs. stopping to recover on a mid-descent monitor loss. A normal path completion or tracking lag alone does not establish contact.
3. **Gather while seated and verify cloth in jaws.** Preserve each hand's measured clearance for a short **seated inward gather sweep** along the tabletop toward the hem (`api.tabletop.gather_pose`) so thin fabric bunches between the open jaws before closing (optionally enabling confirmed-contact compliance only for that seated gather segment). Visually confirm cloth sits between both open jaw pairs and both hands are clear of the table lip before closing.
4. **Commit to close and proof-lift together.** Preview the proof-lift path (`evo_preview`) from the seated poses before closing. Once open jaws are verified clear of the table/lip and aligned over the hem or flap, cap pre-close positioning adjustments at **2–3 attempts** and commit to `evo_set_grip(..., retain=True)` plus a 30–50 mm proof lift—use closed-jaw angle/effort relative to an empty close as an immediate sanity cue, and confirm cloth co-motion for both hands in distinct before/after views as ground truth before starting the carry.
5. **Recover on the table.** Retry only a visibly empty hand while keeping a proven grip intact. Reassess and re-stage after two empty pinches per hand. Never drag the hem over the table lip or route wrists/elbows below `table_z`. Pivot a holding wrist around its measured cloth contact with `api.geometry.pivot_pose_about_point`.

## Bimanual folding, repositioning, and release

- **Stage-by-stage planning:** Preview pickup + proof lift before closing. After both grips pass visual verification, preview carry, laydown, and withdrawal from live measured poses (a full-fold preview refusal need not block pickup; adapt grasp points, wrist `orientation_tolerance_rad`, or carriage height).
- **Keep main folds truly bimanual:** Require **both separated corners on the moving hem** held and proof-lifted simultaneously before carrying Fold 1 or Fold 2 together via `evo_move_pair` (or synchronized dual-arm `evo_follow_path`). Do **not** fall back to single-corner carries for main folds (which shear cloth into an hourglass and leave curled lobes); if one hand misses, re-seat and re-pinch only the empty hand while keeping the verified grip intact.
- **Independent landing targets:** Locate both receiving corners from fresh views (e.g., `wrist-hem-alignment` in `skill-library/` or calibrated head rays) and compute independent left/right landing positions rather than applying one rigid shift that preserves skew. Maintain controlled hand separation during carry and check alignment before release.
- **Supported repositioning between folds:** After release and withdrawal, verify the flat settled state in fresh views before planning the next fold. If reach for a subsequent fold is limited, verify a clear tabletop strip toward the robot, regrasp two separated points on the crease with proof lifts, translate both hands equally with the stack supported on the table, release, confirm all layers moved together, and replan from fresh views.
- **Clean release and lobe touch-up:** Support the folded cloth on the table, partially open to unload without pressing the lower jaw into the tabletop, withdraw clear away from the cloth, then open fully. If a top corner lobe curls up after laydown, perform one bounded bimanual edge-tuck or light top-surface smooth (keeping jaws clear of the table) before confirming the cloth stays flat and stationary across two consecutive views.
- **Multi-layer folds:** Establish a flat, straight, accessible multi-layer edge with both grasp locations verified before pickup, and keep the transfer bimanual.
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

See [visual-servoing](../visual-servoing/SKILL.md), [grasping](../grasping/SKILL.md), [whole-body-control](../whole-body-control/SKILL.md), and [object-localization](../object-localization/SKILL.md).
