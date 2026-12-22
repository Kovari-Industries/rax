# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold it into a
neat **quarter-fold** (folded once along the long axis and once perpendicularly
into four aligned layers) and leave both hands open and clear. Use
`references/goal_ideal.jpg` as a visual reference for compact rectangular shape
and edge alignment, and judge the final footprint relative to this towel's
initial unfolded area (~1/4 of the starting area, flat within tabletop bounds).

Default to **two-gripper tabletop pickup**. Leave the towel supported and
choose two separated points on the moving hem. Use vision to place both open
hands above it. Descend one hand at a time under `compliant_surface`, with
`contact_stop` on the moving side when available. Preserve each hand's own
measured clearance for its inward gather. Tracking lag alone cannot establish
contact. Check the cloth between both pairs of jaws before closing together.
Keep the hem on the table through retries. Never automatically draw it over the lip.

## Stage-by-stage planning

Preview and qualify each stage before executing it:
1. **Pickup + proof lift:** Preview the guarded approach/touchdown and proof-lift
   path (`evo_preview`) before `evo_set_grip(..., retain=True)`, verify seating
   visually, close with retention, and confirm retention with a proof lift.
2. **Carry + laydown + withdrawal:** Once both hands hold visually verified
   ends of the moving edge, compute independent receiving targets from fresh
   observations and preview the carry, laydown, and clear withdrawal.
3. **Second fold:** Verify the settled half in fresh observations, then plan
   Fold 2 from measured corners (sliding the folded stack closer on clear
   tabletop if Fold 2 reach is limited).

In RGB sessions use `bimanual-towel-fold-transfer.plan_from_rgb` with
`pickup_only=True`, a fresh registered head view and the measured table plane.
Supply `table_corners_px` for pitch registration when needed. Give that plan
to `towel-lip-overhang-pinch.PickupGuard` with a live scene reviewer, then
call the pickup skill's `main(ctx, guard=guard, execute=True)` without a side.
This selects `paired_tabletop`. Keep the head fixed through the paired proof
lift. Require fresh, hand-specific cloth motion evidence for both grips.
Keep a proven grip and retry only a visibly empty hand. Pause on uncertainty.

A refusal of a full-fold preview need not block a valid pickup preview.
If the pickup itself fails, inspect the view and try other supported grasps
or wrist orientations. Never bypass a refused path or a lost contact monitor.
Recheck registration and the flat reference after moving the head or carriage.

## Terminal criteria

1. **Footprint & aspect:** Compact rectangle near ~1/4 of initial unfolded area
   matching `references/goal_ideal.jpg`, with roughly parallel edges and no large
   unfolded tail or crumpled heap.
2. **Layer alignment & flatness:** Stacked edges approximately coincide; towel
   lies flat inside tabletop bounds.
3. **Clear release & stability:** Both grippers open and retracted clear; two
   consecutive post-withdrawal observations confirm the towel stays settled.

## Skills and workflow

- Read `robot-interface`, `whole-body-control`, `object-localization`,
  `visual-servoing`, and `cloth-handling` for pickup strategies, compliant
  touchdown, visual verification, and autonomous self-recovery.
- Record the first failed check and matching observations for offline replay
  before switching pickup strategy, and never call `request_operator` for
  routine planner refusals or cross-camera Z disagreement.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
final vs. initial footprint metrics and `references/goal_ideal.jpg` comparison,
and the first point of divergence if unsuccessful.
