# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold it into a
neat **quarter-fold** (folded once along the long axis and once perpendicularly
into four aligned layers) and leave both hands open and clear. Use
`references/goal_ideal.jpg` as a visual reference for compact rectangular shape
and edge alignment, and judge the final footprint relative to this towel's
initial unfolded area (~1/4 of the starting area, flat within tabletop bounds).

The end state is specified, not a prescribed motion script — choose the grasp,
folding sequence, and primitives that work reliably from live observations.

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
- Solve one complete physical quarter-fold manually first; once reliable, package
  it into a dedicated policy bundle (`code/fold_towel_policy/`), verify with
  `python -m api.check code/fold_towel_policy`, and regression-test offline with `api.policy_contract.replay_policy`.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
final vs. initial footprint metrics and `references/goal_ideal.jpg` comparison,
and the first point of divergence if unsuccessful.
