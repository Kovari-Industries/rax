# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold it into a
neat **quarter-fold** (folded once along the long axis and once perpendicularly
into four aligned layers) and leave both hands open and clear. Use
`references/goal_ideal.jpg` as a visual reference for compact rectangular shape
and edge alignment, and judge the final footprint relative to this towel's
initial unfolded area (~1/4 of the starting area, flat within tabletop bounds).

Default to an on-table grasp with a short inward gather and proof lift on each
side. Do **not** stall trying to force tight global Z agreement across head and
wrist cameras: cross-camera or depth Z disagreement (20–50 mm) is expected on
this station. Use vision for XY hem placement and a conservative safe hover
height above the highest estimate, then resolve each arm's actual tabletop Z
independently via `compliant_surface` impedance and small bounded downward steps
(detecting touchdown from commanded-vs-measured Z lag plus visual confirmation)
and cache each hand's touched Z separately. If tabletop IK/soft limits fail or
two tabletop attempts miss, you may gently draw the moving edge to a clean,
visually verified lip overhang with the opposite wrist watching in profile.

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

In an RGB session, `api.task_planner.qualification.preview_rgb` (or
`bimanual-towel-fold-transfer.plan_from_rgb`, including `pickup_only=True`) is
available as a read-only planning helper when a registered head view and table
plane are ready—supply `table_corners_px` only if the station does not already
report `neck_pitch_registration`. Do **not** block touching the towel or call
`request_operator` if a monolithic full-fold preview fails or cross-camera Z
estimates disagree; switch to stage-by-stage compliant pickup and recover
autonomously. Keep approach, seating, closure, proof lift, carry, and release
separate. A preview cannot verify a grasp or authorize motion.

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
