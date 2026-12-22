# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold it into a
neat **quarter-fold** (folded once along the long axis and once perpendicularly
into four aligned layers) and leave both hands open and clear. Use
`references/goal_ideal.jpg` as a visual reference for compact rectangular shape
and edge alignment, and judge the final footprint relative to this towel's
initial unfolded area (~1/4 of the starting area, flat within tabletop bounds).

Default to an on-table grasp with a short inward gather and proof lift on each
side. Keep the flat towel supported. Do not draw it over the lip for access.
Preview the perpendicular fold on the expected half. If reach is limited, consider
sliding the folded stack closer after the first release. Verify the settled half,
try the direct path first and require clear tabletop under the entire proposed
slide. Move both sides of the crease together. After any slide, remeasure and
verify the intact stack before planning fresh pickups for the second fold.

## Shared planner

In an RGB session, start with `api.task_planner.qualification.preview_rgb`
or the equivalent `bimanual-towel-fold-transfer.plan_from_rgb`. Pass the
current head observation and the independently registered table origin and
upward normal in `base_link`. Supply the four current tabletop corners in
cyclic order as `table_corners_px` for an uncorrected neck-mounted view.
Re-register after a head move. Verify the projected outline and both contacts.
Require a successful paired preview through carry, laydown and withdrawal
before pickup. Pass that result as `fold_preview` to one shared `PickupGuard`.
Form the ridge with an open shallow sweep. Lift clear, inspect the cloth and
replan with `ridge=True` for a steep pinch across a visible ridge. Stop if
either retained target disappears or changes. Recheck both hands and the cloth.
Keep approach, seating, closure, proof lift, carry and release separate.
A preview cannot verify a grasp or authorize motion. After release, pass
the first plan's `measured` record and fresh settled evidence to replan.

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
  `visual-servoing`, and `cloth-handling` for pickup strategies, visual
  verification, and autonomous self-recovery.
- Use the shared planner for both folds. Record the first failed check and the
  matching observations for offline replay before changing the strategy.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
final vs. initial footprint metrics and `references/goal_ideal.jpg` comparison,
and the first point of divergence if unsuccessful.
