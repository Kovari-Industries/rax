# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Starting from a flat rectangular towel on the table within reach, fold the towel
into a neat **quarter-fold** — folded once along the long dimension and once
along the perpendicular dimension into four neatly stacked layers — and leave
both hands open and clear of the cloth.

Compare your achieved end state against the reference image in
`references/goal_ideal.jpg` (captured on the calibrated station tabletop:
approx. `40 cm × 22 cm`, ~740 cm² ≈ 1/4 of the flat ~3,090 cm² towel footprint,
rectangular, flat, and cleanly aligned inside the tabletop bounds).

## Freedom of strategy

The end state is specified, not a prescribed motion script. You may choose the
folding sequence, grasp locations, single-arm or bimanual primitives, sliding,
or staged moves that work most reliably on this robot from live observations.

## Terminal verification criteria

1. **Footprint & aspect:** Compact folded rectangle near ~1/4 of the initial
   unfolded area (matching the target proportions in `references/goal_ideal.jpg`),
   with clean, roughly parallel edges and no large unfolded tail or crumpled heap.
2. **Layer alignment & flatness:** Edges approximately coincide across the
   stacked layers; towel lies flat on the tabletop within table bounds.
3. **Clear release & stability:** Both grippers are open, retracted clear of the
   towel, and two consecutive post-withdrawal observations confirm the folded
   towel remains settled on the table.

## Guidance

- Read the `robot-interface`, `whole-body-control`, `object-localization`,
  `visual-servoing`, `cloth-handling`, and (when provisioned) `local-vision` skills.
- Localize from fresh RGB-D observations (pairing pre-staged `vision_segment` /
  `vision_dino_match` with registered depth when available), inspect a
  `python -m api.perception overlay` check before tight grasps, and verify every
  intermediate fold and grasp outcome visually and/or with `api.perception diff`
  before continuing.
- **Keep iterating across pickup and folding strategies while within budget:**
  If an approach misses or fails a proof lift, do not stop the session or call
  `request_operator` for station calibration or grasp angles while the towel is
  still reachable on the table and session budget remains. Switch strategy (for
  example: draw a near hem 2–4 cm past the table lip for a clear front/under-lip
  pinch, try a different corner/edge or wrist roll, or close gently on a gathered
  ridge and test retention with a 20–50 mm proof lift even when the far jaw pad
  is occluded).
- **Recover autonomously from partial or crooked folds:** If a grasp slips, an
  edge misses, or the towel ends up partially folded, dog-eared, or bunched on
  the table, recover in place (straighten/complete the fold) or autonomously
  flatten/unfold the cloth using the recovery strategies in `cloth-handling`.
  Ask the operator for help only if the towel leaves the table, moves out of
  reach, or remains tangled after bounded recovery attempts. Stop and ask for
  help if a hardware fault persists or you cannot verify that recovery is safe.
- Compile repeatable routines into a zero-magic-number manipulation policy bundle
  inside a dedicated subdirectory (e.g., `code/fold_towel_policy/` containing
  `policy.json`, `policy.py`, `fit.py`, `structure.json`) derived from live
  calibration and measurements so trials pass `python -m api.check <bundle>`,
  regression-test offline with `api.policy_contract.replay_policy`, and run cleanly.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
measured final footprint metrics vs. initial unfolded footprint and
`references/goal_ideal.jpg`, and the first point of divergence if unsuccessful.
