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

The generated workspace contains the controller at `.agents/skills/fold-towel-in-half/scripts/evo_pixel_fold.py`. For a controller-led practice placement with a fitted bundle, run this from the workspace.

```sh
python .agents/skills/fold-towel-in-half/scripts/evo_pixel_fold.py run \
  "$bundle" "$PWD" "$left_wrist" "$right_wrist" "$new_trial" \
  --sensors "$joint_log" --execute --trial-kind practice --cycles 2
```

Each autonomous cycle records the fold before reset. The next attempt starts from the confirmed placement. The execution loop makes zero model calls. Rehearsal and evaluation use the geometric verifier.

## Review a practice block

Read the head and wrist recordings in time order with the measured state and issued actions. Find the first decision where the observed cloth motion differs from the intended effect. Cite the capture IDs, view, and timestamps. Compare with a successful example at a different placement. Keep missing observations marked unknown.

Check the signed gap across the hem at laydown and the sampled rise during jaw opening and withdrawal. Compare the current policy with a frozen-first-image replay at visual decisions. Revise or reuse the skill that limits complete fold-and-reset cycles. Rehearse the frozen candidate on a fresh placement.

If a preview fails, check a smaller step against the measured pose. Hand control back to reset when the target stays outside fixed-base reach.

After a tracking timeout, check the stop receipt, joint travel and fresh wrist images. Evo clears retained grips on timeout. For a verified stop with partial progress on healthy hardware, check each held edge and re-assert each confirmed grip with `evo_set_grip` and `retain=True`. Resume from the measured pose. If fabric slipped, support it and measure it again before pickup. The host pauses for a thermal or hardware fault, an unverified stop, or four consecutive zero-progress stalls. Leave the robot stopped during cooldown. Acquire fresh head and wrist views after the host releases the pause.

Finish with the measured outcome, recording and the first divergence. Preserve the revision and trial notes in the skill library. Use the host frozen runner for rehearsal and held-out placements. Independent success requires a released fold and clear hands. Read the campaign ledger for the pass result.
