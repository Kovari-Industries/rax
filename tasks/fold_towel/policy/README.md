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
  already-grasped Fold-2 hem (online wrist cloth appearance lock -> S0 carry ->
  rigid-wrist PBVS far-hem alignment -> S1 laydown -> synchronized dual partial
  release -> slide-out -> lift -> 2-frame settled verification).

## OpenArm Gripper Profiles (`parameters.gripper_profile`)

Select the physically mounted OpenArm jaw geometry in [`policy.json`](policy.json):

- **`openarm_stock`** (default): stock OpenArm parallel-jaw finger CAD
  (`slide_travel_m = 0.044`, `full_aperture_m = 0.088`, `nip_in_palm_m = [0, 0, 0.039]`).
- **`openarm_fine_tip`**: fine-tip OpenArm flange with 2 mm rubber pad
  (`slide_travel_m = 0.0474`, `full_aperture_m = 0.0948`, `nip_in_palm_m = [0, 0, 0.04564]`).

Both profiles map `opening_fraction in [0, 1]` onto Evo v3 `finger_joint1`
`[-0.90163709, 0.0]` rad with the `0.02` rad open margin used by
`OpenarmGripperInterface`, and enforce a table-referenced CAD pad clearance
floor on every waypoint.

## Verification & Operator Commands

Offline pre-flight validation (no robot required):

```bash
scripts/rax check tasks/fold_towel/policy
```

Dry-run preview on Evo v3 (observes live cameras, fits tabletop plane, plans
all motions, and previews every action via `evo_preview` without moving):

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
