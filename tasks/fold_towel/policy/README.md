# OpenArm Evo v3 Towel-Fold Policy Bundle

Unified `rax.policy-bundle/1` transfer of `evo-sim`'s validated towel-fold
trajectories and `neon-v4-apex` visual PBVS policy onto the Evo v3 embodiment
with **OpenArm parallel-jaw grippers** and **zero-SAM CPU perception** for
Jetson Orin.

## Modes (`parameters.mode`)

- **`full_quarter_fold`** (default): fits the live tabletop plane from RGB-D,
  segments the flat towel without SAM 3.1 (guarding against dual-wrist
  extrinsic bloat), optionally executes a near-hem pre-pull if the far edge
  exceeds `reach.max_reachable_nip_x_m`, performs Fold 1 (edge pickup, proof
  lift, scaled cloth-height hinge carry with C1 inward relief, compliant
  laydown, synchronized dual release, outward withdrawal, ~50% half-fold
  verification), then performs Fold 2 (symmetric `near_to_far` when
  `fold2.avoid_cross_body_side_fold` is `true`, or perpendicular otherwise)
  with rigid-wrist PBVS far-hem alignment, tensioned chord laydown,
  synchronized dual partial release, slide-out, lift, and 2-frame settled
  quarter-fold verification (~25% area).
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
default 5 mm) and probes `evo_dynamics` for sag/contact estimates. In default
bring-up mode (`verification.verify_gripper_urdf`, `enforce_proof_lift`,
`enforce_laydown_gate`, `enforce_mid_fold_gate`, `enforce_fold2_handoff_gate`,
and `dynamics.strict_dynamics_check` all `false`), every qualification check
still runs and logs full diagnostics to `trace.json`, while missing sag/force
estimates degrade cleanly and bypassed qualification gates allow end-to-end
bring-up (without leaving the robot holding the towel on a sagged laydown). Set
those flags to `true` for strict qualification gating.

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
