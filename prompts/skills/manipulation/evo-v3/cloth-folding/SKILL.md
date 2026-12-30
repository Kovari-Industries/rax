---
name: cloth-folding
description: Plan and execute multi-stage cloth folds on Evo v3, including bimanual fold carries, independent corner alignment, anchor-and-fold hinges, supported between-fold repositioning, and bounded touch-ups.
uses: [cloth-handling, tabletop-contact, whole-body-control]
---
# Folding cloth on Evo v3

Prioritize **fold quality** (flat layers, square edges, aligned hems) over speed. Ground tabletop contact with [tabletop-contact](../tabletop-contact/SKILL.md), execute pickups, proof lifts, releases, and cloth recovery with [cloth-handling](../cloth-handling/SKILL.md), and pace free-space arcs with [whole-body-control](../whole-body-control/SKILL.md).

## Stage-by-stage fold planning

- Preview pickup and proof lift (`evo_preview`) before closing with `retain=True`.
- After the active grip(s) pass visual proof-lift verification, preview carry, laydown, and withdrawal from live measured poses. A full-fold preview refusal need not block pickup; adapt grasp points, wrist `orientation_tolerance_rad`, carriage height (when unlocked), or supported on-table repositioning.

## Bimanual wide-hem folds vs. narrow-edge folds

- **Wide-hem primary folds (e.g., Fold 1):** Keep strictly bimanual — require both separated corners on the moving hem held and proof-lifted simultaneously before carrying via `evo_move_pair` (or synchronized `evo_follow_path`), retrying only an empty hand rather than attempting a single-corner carry.
- **Independent landing targets & pre-release check:** Locate the receiving edge/corners from fresh views (e.g., `wrist-hem-alignment` in `skill-library/` or calibrated head rays) and compute independent left/right landing positions for bimanual carries rather than applying one rigid shift that preserves skew. Maintain controlled hand separation during bimanual carries, avoid pitching the wrists down into the cloth at laydown (which tucks the held lip underneath), and check the live head/wrist image for the actual gap to the receiving hem **before opening** rather than trusting an oblique overlay projected from an un-anchored plane — if short and reachable, advance while both corners remain gripped.
- **Narrow-edge / multi-layer subsequent folds (e.g., Fold 2 across a half-folded edge):** Choose whichever strategy gives the cleanest live preview and joint margins:
  - Direct bimanual carry,
  - **Supported ~90° tabletop repositioning/rotation** into a second bimanual near-to-far fold, or
  - **Narrow-edge single-hand center pinch / mid-table handoff** (verifying all layers lift intact and settle flat without shearing). On a single-hand fold, the idle gripper can lightly anchor the receiving half or crease line — offset clear of the carry arc and out from under the landing flap — so the base stays stationary and folds along a square hinge.

## Supported repositioning and under-covered fold recovery

- Inspect the settled state after release before planning the next fold. **Verify interior hem coverage in an oblique wrist view:** outer area ratio `r > 0.5` has **2× leverage** on hem shortfall (exposed single-ply strip is `(2r - 1)/r` of the visible stack, so e.g. ~59% area leaves ~31% single-ply uncovered even at high silhouette IoU) — never accept an intermediate fold from overhead silhouette alone.
- **Reach before Fold 1:** When the far hem of a flat towel exceeds comfortable reach and clear tabletop remains before the near lip, slide the flat towel closer first rather than treating a reach-capped near-to-far laydown as a workaround.
- **Under-covered fold recovery:** When an intermediate fold settles noticeably short or with a tucked top lip, prefer **peeling the top hem back to flat** (pulling toward the robot improves reach margin and unrolls tucked edges) whenever the unfolded near edge will still clear the front table lip. Only if unfolding would risk the front lip, pull the folded stack closer into high-margin reach first and attempt a bounded single-ply lift-and-roll forward from the side-edge notches (verifying top-ply separation on proof lift); never unfold toward the robot without front-lip clearance.
- **Repositioning between folds:** Folding far-to-near lands the folded stack in near reach directly when far corners are reachable; if an aligned fold instead lands far or cross-body IK is cramped, verify a clear strip before the near lip, pinch all layers cleanly at two separated points on the nearer edge with proof lifts, move both hands equally toward the robot (verifying both near and far hems travel together rather than unfolding against table friction, optionally rotating ~90° in-plane), release, confirm flat, and replan from fresh views.

## Clean release and bounded touch-up

- Release cleanly without pressing the lower jaw into the table ([cloth-handling](../cloth-handling/SKILL.md)).
- Cap post-laydown corner/flap touch-ups at **one bounded pass** (jaws clear of the table); if an intermediate fold is already a stable, **aligned** ~half-area stack in reach (confirmed in an oblique wrist view), advance to the next fold rather than looping on minor blemishes.
- Verify final fold stability across two consecutive post-withdrawal observations and a withdrawn wrist view (confirming layers lie flat, not just a compact overhead silhouette).
