# OpenArm Evo v3 Towel-Fold Policy Bundle

Unified `rax.policy-bundle/1` transfer of `evo-sim`'s validated towel-fold
trajectories and `neon-v4-apex` visual PBVS policy onto the Evo v3 embodiment
with **OpenArm parallel-jaw grippers** and **zero-SAM CPU perception** for
Jetson Orin.

## Shared RGB and RGB-D planning

The workspace builder mounts the hash-checked planning modules declared in
`policy.json` in the task workspace’s `api/task_planner/` directory. The RGB adapter
`qualification.preview_rgb` projects the head image with its capture-time
camera pose and a separately registered table plane. For a neck-mounted head,
supply current rectangular table corners in cyclic order unless the station
already reports an optical pitch correction. RAX uses the measured normal and
capture-time head FK to correct the lens position and attitude together.
Reacquire corners after any manual head move. It uses the same CAD
profile, hem support, pickup geometry, preview through withdrawal, predicted
half and supported reposition search as the bundled policy. RGB plans are
read-only. The bundle keeps its depth, station and proof-lift checks.

Evo controls the local fingertip midpoints and selects joint branches for
preview and execution. RAX compares nominal and table-relative hovers, allows
wrist freedom only at hover, and checks the returned palm FK against the CAD
clearance floor. The selected hover and rigid pinch attitude are used in the
full preview and pickup. Execution replans each guarded action from measured
state. Recheck measured endpoints and proof lifts after motion.

## Modes (`parameters.mode`)

- **`full_quarter_fold`** (default) fits the table and towel from RGB-D.
  RAX tries alternative hem locations and per-arm wrist angles, including
  rotation through the carry. The X bounds rank candidates. Evo must
  accept each complete motion path, including withdrawal. The fixed-scene
  policy keeps pre-pull and laydown clamping disabled.
  Both open hands descend independently and gather inward on the tabletop.
  RAX previews the paired proof lift from the seated poses before closing
  both grippers together. RAX previews
  perpendicular paths on the predicted half by default. It prefers a direct
  pair. If the second fold fails inverse kinematics after a near-to-far first
  fold, it also searches `reach.reposition_half_distances_m` shortest first.
  An empty list disables repositioning. A prediction never authorizes motion.

  After a verified first release, the measured half gets a new direct preview.
  An unreachable second fold can trigger one crease pickup and supported
  slide toward the robot. Both the slide and translated fold must preview.
  The new strip must fit inside the vacated near boundary with RGB-D support
  across its width. Both hands must pass the usual proof lift. After release
  the policy checks all four corner displacements, flatness and stability,
  then plans from measured geometry again. This route has offline coverage
  and still needs physical validation.

  When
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
laydown, intermediate and terminal checks. Station pickups require confirmed
impedance commands. By default, `dynamics.auto_contact_seating` guards descent
and gather when both arms have live force estimates from the configured
dynamics overlay or the ridge-calibrated micro-dynamics model. If unavailable
at startup, use the measured clearance checks. Losing a monitor once enabled
stops pickup. Enabling `dynamics.use_contact_stop` makes calibration mandatory
and also guards hover and laydown. A dry preview
can still evaluate geometry with missing force data. Inspect the
`pickup_readiness` trace event separately.

[Guarded pickup](pickup.py) moves one wrist at a time on the approach,
descent and gather so Evo monitors the moving arm. Only a measured descent
contact within the endpoint limits can adjust the gather. Each hand keeps
its own measured clearance. A second independent proof checks retention.
Repeated evidence of an empty hand permits steep re-entry across the gathered
edge with a short finishing sweep. Preview the changed path through withdrawal.
For a single miss, inspect from the previous hover and turn only the empty
wrist at clearance height. Keep the other grip fixed. Ambiguous or lost grips
stop the fold. The aperture and requested height tighten within the attempt budget,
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
