# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold the towel
into a neat **quarter-fold** — folded once along the long dimension and once
along the perpendicular dimension into four neatly stacked layers — and leave
both hands open and clear of the cloth.

Compare your achieved end state against `references/goal_ideal.jpg` (approx.
`40 cm × 22 cm`, ~740 cm² ≈ 1/4 of the flat ~3,090 cm² towel footprint,
rectangular, flat, and cleanly aligned inside tabletop bounds).

## Freedom of strategy

Only the end state is specified. Choose whichever folding sequence, grasp
strategy, single-arm or bimanual primitives, sliding, or staged moves work most
reliably from live observations.

## Terminal verification criteria

1. **Footprint & aspect:** Compact folded rectangle near ~1/4 of the initial
   unfolded area (matching `references/goal_ideal.jpg`), with clean, roughly
   parallel edges and no large unfolded tail or crumpled heap.
2. **Layer alignment & flatness:** Edges approximately coincide across the
   stacked layers; towel lies flat within tabletop bounds.
3. **Clear release & stability:** Both grippers open and retracted clear of the
   towel, confirmed settled across two consecutive post-withdrawal observations.

## Guidance

- Read `robot-interface`, `whole-body-control`, `object-localization`,
  `visual-servoing`, `cloth-handling`, and (when provisioned) `local-vision`.
- Check `MCP_SESSION.md` and `evo_capabilities` for station-enforced fixed/simulated
  subsystems and joint bounds before planning.
- Localize from fresh RGB-D observations (`python -m api.perception --help`,
  plus `vision_segment` / `vision_dino_match` when provisioned) and verify
  intermediate folds and grasps visually or with `api.perception diff`.
- Recover autonomously from partial/crooked folds or bunched cloth per
  `cloth-handling`; solve one complete physical quarter-fold by hand before
  packaging a `code/fold_towel_policy/` bundle (`python -m api.check <bundle>`,
  `api.policy_contract.replay_policy`).

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
measured final footprint metrics vs. initial unfolded footprint and
`references/goal_ideal.jpg`, and the first point of divergence if unsuccessful.
