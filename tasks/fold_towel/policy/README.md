# OpenArm Evo v3 Towel-Fold Policy Bundle

Unified `rax.policy-bundle/1` transfer of `evo-sim`'s validated towel-fold
trajectories and `neon-v4-apex` visual PBVS policy onto the Evo v3 embodiment
with **OpenArm parallel-jaw grippers** and **zero-SAM CPU perception** for
Jetson Orin.

## Modes (`parameters.mode`)

- **`full_quarter_fold`** (default) fits the table and towel from RGB-D.
  RAX tries alternative hem locations and per-arm wrist angles, including
  rotation through the carry. The X bounds rank candidates. Evo must
  accept each complete motion path, including withdrawal. The fixed-scene
  policy keeps pre-pull and laydown clamping disabled.
  RAX prefers two feasible perpendicular folds. When
  `reach.allow_first_fold_without_prediction` is enabled and the predicted
  second fold has no feasible geometry, RAX can still make a separately
  revalidated first fold. It verifies the release, measures the half again,
  and requires a new supported path before the second pickup. A partial fold
  never counts as a completed quarter fold.
- **`observe_only`** allows only the configured arm viewing motion. It checks
  both independent views and reports first-fold and predicted second-fold
  feasibility separately. Neither fold is executed.
- **`fold1_only`**: runs tabletop calibration, localization, optional pre-pull,
  Fold 1, and ~50% half-fold verification (plus optional park) without running
  Fold 2.
- **`fold2_only`**: Stage-1 `neon-v4-apex` parity starting directly from an
  already-grasped Fold-2 hem (RGB-D handoff check -> S0 carry ->
  rigid-wrist PBVS far-hem alignment -> S1 laydown -> synchronized dual partial
  release -> slide-out -> lift -> 2-frame settled verification).

## OpenArm Gripper Profiles (`parameters.gripper_profile`)

This station uses `openarm_fine_tip`, the Anchorpoint fine-tip flange with
2 mm rubber pads. The nominal palm-frame contact center is
`[-0.01819465, 0, 0.04564]` m and the full aperture is 94.8 mm.
`openarm_stock` remains available for matching stock models. Select the
mounted profile explicitly in [policy.json](policy.json).

Before motion, the policy queries both contact frames at closed and open
angles with read-only `evo_fk` (using `verification.gripper_urdf_tol_m`,
default 5 mm) and probes `evo_dynamics` for sag/contact estimates. The shipped policy requires gripper model, proof-lift,
laydown, intermediate and terminal checks. A station pickup requires calibrated
force estimates on both arms and confirmed impedance commands. A dry preview
can still evaluate geometry with missing force data. Inspect the
`pickup_readiness` trace event separately.

[Guarded pickup](pickup.py) moves one wrist at a time on the approach,
descent and gather so Evo monitors the moving arm. Only a measured descent
contact within the endpoint limits can adjust the gather. Each hand keeps
its own measured clearance. A second independent proof checks retention.
Two confirmed misses allow a fresh plan. For a single miss, only the empty
hand retries and the other stays closed. Ambiguous or lost grips stop the
fold. The aperture and requested height tighten within the attempt budget,
with the same minimum full-hand clearance on every attempt.

Real hardware safety checks are always enforced regardless of bring-up flags:
`evo_preview` (joint limits, self-collision, workspace), live station readiness
(`armed`, `feedback_fresh`, `!motion_blocked`, no fault), `fixed_sim_joints`
finger-joint refusal, and the OpenArm CAD pad clearance floor across the full
jaw sweep.

On wrist-only stations (where `base` is uncalibrated or absent),
`full_quarter_fold` moves the arms through the configured overhead
`parameters.observe.waypoints` before initial tabletop calibration/localization,
between pickup retries, and before Fold-1 / Fold-2 post-release verification,
pooling calibrated `left_arm` + `right_arm` RGB-D views for tabletop plane
fitting and shared tabletop segmentation (and combining per-hand wrist proof
lift evidence). In dry-run (`execute=False`) when the table is not yet visible,
those observe waypoints are checked with `evo_preview` without moving.

## Verification & Operator Commands

Offline pre-flight validation (no robot required):

```bash
scripts/rax check tasks/fold_towel/policy
```

Dry-run preview on Evo v3 (observes live cameras, fits tabletop plane, previews
the first fold or the selected handoff via `evo_preview` without moving):

```bash
scripts/rax run fold_towel --policy tasks/fold_towel/policy
```

Live execution on an armed Evo v3 station:

```bash
scripts/rax run fold_towel --policy tasks/fold_towel/policy --policy-execute
```

Iterative real-robot tuning loop (`revise-between`):

```bash
scripts/rax learn fold_towel --mode revise-between --trials 5 --policy tasks/fold_towel/policy --policy-execute
```
