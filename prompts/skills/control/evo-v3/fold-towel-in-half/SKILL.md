---
name: fold-towel-in-half
description: Develop and execute a two-arm half-fold on a flat towel at the physical Evo v3 table. Use for towel practice, recorded fault diagnosis, rehearsal and independent evaluation.
---

# Fold a flat towel in half

The station has a fixed head camera. Its neck, carriage, and drivetrain run in sim (`mode: sim`; arms and grippers are real). Never command `evo_move_neck`, `evo_move_carriage`, `evo_drive`, or neck/carriage targets in `evo_move_body`, `evo_move_joints`, or `evo_follow_path`. Use the fixed head camera and both registered wrist cameras. Identify left and right from the robot. Read the robot-interface and whole-body-control skills for the lease, previews and measured stops. Use object-localization for geometry, grasping for jaw feedback, and cloth-handling for material retention and support.

```text
locate → seat each pad → close → test lift and pull → transfer → lay down
  ↑                        ↓                                      ↓
  └── fresh view ← support and release after slip           release → withdraw → inspect
```

Record the cycle before observing the placement. Use measured corners, hands and support to decide if pickup is applicable. The guarded reset has its own clock. It stages the next towel from fresh observations. An ambiguous fold or failed grasp can lead to reset. An exhausted reset ends the attempt. The operator stages held-out starts.

Record each phase and the physical effect of each issued action. Allow one ambiguity view and one physical retry per phase per cycle. Preserve the counters on re-entry. Record fold and reset outcomes separately. The host samples saved evidence for asynchronous development review after the attempt.

Package reusable towel controllers as compiled `api.policy_contract` bundles (`policy.json` + `fit.py` + `policy.py` with explicit parameters and offline `replay_policy`), using `api.perception` (`python -m api.perception observe|project|plane-fit|diff|sam|dynamics`) for metric surface geometry and ECC visual change verification. For unattended zero-LLM-latency runs, launch the compiled bundle through the host runner (`--run-policy <bundle>`).

Each autonomous cycle records the fold before reset. The next attempt starts from the confirmed placement. The execution loop makes zero model calls. Rehearsal and evaluation use the geometric verifier.

Run observation, pickup, transfer, release, scoring and reset in one Python
process. Reuse the session context. Chain cleared approach, pull, carry or
park segments in `evo_move_body` with `waypoints: [{targets, duration_s}, ...]`.
Use 1–32 segments. C² blending carries motion through interior waypoints in
the same direction. Use at least 0.5 s for small segments and increase the
time if rate checks require it. Stop at decisions that need a new view.
On a ridge-calibrated setup, use one approach with `contact_stop`. Check the
contact and measured stop before one bounded `evo_normal_slide`.

## Review a practice block

Read the head and wrist recordings in time order with the measured state and issued actions. Find the first decision where the observed cloth motion differs from the intended effect. Cite the capture IDs, view, and timestamps. Compare with a successful example at a different placement. Keep missing observations marked unknown.

Check the signed gap across the hem at laydown and the sampled rise during jaw opening and withdrawal. Compare the current policy with a frozen-first-image replay at visual decisions. Revise or reuse the skill that limits complete fold-and-reset cycles. Rehearse the frozen candidate on a fresh placement.

If a preview fails, check a smaller step against the measured pose. Hand control back to reset when the target stays outside fixed-base reach.

After a tracking timeout or a known force/sensor stop, check the stop receipt,
joint travel and fresh wrist images. Evo clears retained grips. Support slipped
fabric. Check each held edge before you re-assert a grip. The fourth consecutive
verified force/sensor stop starts a pause. Four zero-progress timeouts also
start a pause. A successful action clears both counts.

During a thermal or verified non-fault pause, the active trial or reset can
release the jaw at its measured open angle or park each touched arm at its
configured seven-joint `rest_targets`. Wait for stop verification first.
Omit `contact_stop` for the return to REST. A hardware fault, unverified stop,
or loss of CAN, feedback or recording blocks parking. After the pause ends,
acquire fresh head and wrist views before resuming the fold.

Finish with the measured outcome, recording and the first divergence. Preserve the revision and trial notes in the skill library. Use the host frozen runner for rehearsal and held-out placements. Independent success requires a released fold and clear hands. Read the campaign ledger for the pass result.
