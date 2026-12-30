# Fold a towel into a neat quarter-fold

## Goal (state-defined)

Fold the towel on the tabletop into a neat **quarter-fold** (two perpendicular
folds into four flat, aligned layers) and leave both hands open and retracted
clear. Use `references/goal_ideal.jpg` as a visual reference for compact
rectangular shape and edge alignment, and judge the final footprint relative to
the towel's unfolded area (~1/4 of unfolded area, flat within tabletop bounds).

## Start-state preparation

Inspect the initial scene before planning Fold 1:

1. **Clear parked arms over the towel:** If either arm starts parked over the
   towel with no retained grips, confirm its jaws are open and clear of fabric,
   then lift and retract both arms clear so the head view is unobstructed before
   measuring the towel.
2. **Flatten and center first:** If the towel starts bunched, wrinkled,
   partially folded, skewed, or too close to a tabletop edge to grasp cleanly,
   bring it flat and reachable inside tabletop bounds before attempting Fold 1
   (skip centering if it is already flat with both grasp points safely
   reachable).

## Task-specific bounds

- Keep the towel supported on the tabletop through retries; never automatically
  drag a hem off the table lip, and never route wrists or elbows underneath the
  front table fascia or legs (`z < table_z`).
- After Fold 1, if the half-folded towel rests on the far half of the tabletop
  or Fold 2 reach is tight, bring the folded stack closer on the tabletop into
  comfortable reach (flat, aligned, and clear of the near lip) before Fold 2.
- Preview pickup and proof-lift paths (`evo_preview`) before closing with
  `retain=True`, and verify every grasp visually with a 30–50 mm proof lift.
- Never call `request_operator` for routine planner refusals, missed grasps, or
  cross-camera Z disagreement; recover autonomously on the tabletop and finish
  cleanly with a report only if safe recovery options are exhausted.

## Terminal criteria

1. **Footprint & aspect:** Compact rectangle near ~1/4 of the unfolded area
   matching `references/goal_ideal.jpg`, with roughly parallel edges and no
   large unfolded tail or crumpled heap.
2. **Layer alignment & flatness:** Stacked edges approximately coincide; the
   folded towel lies flat inside tabletop bounds.
3. **Clear release & stability:** Both grippers open and retracted clear; two
   consecutive post-withdrawal observations confirm the towel stays settled.

## Skills

Read `robot-interface`, `whole-body-control`, `object-localization`,
`visual-servoing`, `tabletop-contact`, `cloth-handling`, and `cloth-folding`
for kinematic planning, surface probing, contact-only impedance rules, visual
verification, cloth pickup/recovery, and multi-stage folding craft.

## Result

Report `success`, `failure`, `indeterminate`, or `blocked-before-motion`, with
before/intermediate/final image paths, Evo recording reference (`evo_history`),
final vs. unfolded footprint metrics and `references/goal_ideal.jpg` comparison,
and the first point of divergence if unsuccessful.
