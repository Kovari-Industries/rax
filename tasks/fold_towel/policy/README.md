# OpenArm Evo v3 Towel-Fold Policy Bundle

Unified `rax.policy-bundle/1` transfer of `evo-sim`'s validated towel-fold
trajectories and `neon-v4-apex` visual PBVS policy onto the Evo v3 embodiment
with **OpenArm parallel-jaw grippers** and **zero-SAM CPU perception** for
Jetson Orin.

## Modes (`parameters.mode`)

- **`full_quarter_fold`** (default): fits the live tabletop plane from RGB-D,
  segments the flat towel without SAM 3.1, performs Fold 1 (edge pickup, proof
  lift, cloth-height hinge carry with C1 inward relief, compliant laydown,
  synchronized dual release, outward withdrawal, ~50% half-fold verification),
  then performs Fold 2 perpendicularly with rigid-wrist PBVS far-hem alignment,
  tensioned chord laydown, synchronized dual partial release, slide-out, lift,
  and 2-frame settled quarter-fold verification (~25% area).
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

Before motion, the policy checks both contact frames at closed and open
angles with read-only `evo_fk`. Missing frames and mismatches stop the run.
The CAD clearance calculation includes the full jaw sweep. The model check
cannot establish hardware calibration.

Sag compensation requires a live `evo_dynamics` estimate for each arm.
Contact stopping also requires a force estimate for the guarded arm. A
contact stop interrupts the fold for operator recovery. Only a completed
descent with both grips retained and both contact centers within the
configured tolerance permits the planned release.

Proof lifts require visible RGB-D cloth outside the projected gripper masks
at both grasp points. A `fold2_only` handoff additionally requires two
retained grips, elevated cloth near both pads, and a localized towel with
a receiving hem and baseline area.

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
