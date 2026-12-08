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
  `vision_dino_match` with registered depth when available). When `camera_to_base`
  and `geometry_validated: true` are published on `left_arm` / `right_arm` in
  `meta.json`, use `python -m api.perception project`, `plane-fit`, and `overlay`
  directly in `base_link` instead of writing bespoke calibration scripts. Verify
  every intermediate fold and grasp outcome visually and/or with
  `api.perception diff` before continuing.
- **Physical station constraints (simulated torso/base & wrist-limit margin):**
  On the physical towel station, `carriage_joint`, `neck_*`, and the drivetrain
  run in simulation (`mode: sim`); only the two arms and grippers are physical.
  **Never command `carriage_joint`, `neck_*`, or base drive targets** — moving a
  simulated carriage shifts the kinematic model without moving the physical arms.
  Keep wrist joints (especially `left_joint5` / `right_joint5`) at least
  `0.25 rad` inside URDF limits (`|joint5| <= 1.30 rad`), and always include
  active wrist joints in `targets` when operating near limits so passive sag
  cannot drift across `±1.5708 rad`.
- **Keep iterating across pickup and folding strategies while within budget:**
  If an approach misses or fails a proof lift, do not stop the session or call
  `request_operator` for station calibration or grasp angles while the towel is
  still reachable on the table and session budget remains. Switch strategy (for
  example: draw a near hem 2–4 cm past the table lip for a clear front/under-lip
  pinch and insert 3–5 cm deep onto the hanging flap before closing with
  `retain=True` so cloth does not slip during lift, try a different corner/edge
  or wrist roll, or close gently on a gathered ridge and test retention with a
  20–50 mm proof lift even when the far jaw pad is occluded). Prefer
  `evo_follow_path` / `evo_move_pair` for multi-waypoint free-space motions and
  bimanual folds instead of tiny single-step `evo_move_body` loops.
- **Recover autonomously from partial or crooked folds:** If a grasp slips, an
  edge misses, or the towel ends up partially folded, dog-eared, or bunched on
  the table, recover in place (straighten/complete the fold) or autonomously
  flatten/unfold the cloth using the recovery strategies in `cloth-handling`.
  Ask the operator for help only if the towel leaves the table, moves out of
  reach, or remains tangled after bounded recovery attempts. Stop and ask for
  help if a hardware fault persists or you cannot verify that recovery is safe.
- **Solve one complete physical quarter-fold manually first** before compiling a
  policy bundle (`code/fold_towel_policy/` containing `policy.json`, `policy.py`,
  `fit.py`, `structure.json`), running offline `replay_policy`, or calling
  `skill_library_merge`. Once a full fold works reliably on hardware, package
  the repeatable routine into a zero-magic-number policy bundle so trials pass
  `python -m api.check <bundle>`, regression-test offline with
  `api.policy_contract.replay_policy`, and run cleanly.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
measured final footprint metrics vs. initial unfolded footprint and
`references/goal_ideal.jpg`, and the first point of divergence if unsuccessful.
