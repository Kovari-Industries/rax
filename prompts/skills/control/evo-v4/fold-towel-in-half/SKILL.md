---
name: fold-towel-in-half
description: Develop and execute a two-arm half-fold on a flat towel at the physical Evo v4 table. Use for towel practice, recorded fault diagnosis, rehearsal and independent evaluation.
---
# Fold a flat towel in half

Observe the towel with head and wrist cameras (`evo_observe`) and check live `evo_capabilities` / `MCP_SESSION.md` guards (the v4.3 profile enables arms, grippers, hip, carriage, drivetrain, and neck; if using `evo_move_hip`, verify stationary odometry and recheck clearances). Use [robot-interface](../robot-interface/SKILL.md), [object-localization](../object-localization/SKILL.md), [grasping](../grasping/SKILL.md), and [cloth-handling](../cloth-handling/SKILL.md) for primitives and retention checks.

```text
locate → seat each pad → close → test lift & pull → transfer → lay down → release → withdraw → inspect
```

## Campaign execution rules

- Record each cycle (`towel_cycle_start` / `towel_cycle_finish`), phase outcome, and physical effect in one Python process reusing a single `Context` (zero model calls inside the execution loop). Record fold and guarded reset (`towel_reset_start` / `towel_reset_finish`) outcomes separately; allow at most one ambiguity view and one physical retry per phase per cycle.
- Package reusable controllers as compiled `api.policy_contract` bundles (`policy.json` + `fit.py` + `policy.py`), validate with `python -m api.check code/fold_towel_policy` (substitute your bundle path), and give the operator the revision for rehearsal and held-out evaluation.
- Use `evo_follow_path` / `evo_move_pair` for cleared Cartesian moves, one `evo_move_body(targets=rest_targets)` for joint-space rest return, and `evo_normal_slide` only with a validated fixture load model.

## Fault handling, pauses, and review

- **Pauses (enforced by campaign guard):** Four consecutive verified non-fault force/sensor stops or four zero-progress timeouts start a pause (cleared by any successful action). During a thermal or verified non-fault pause, only non-retained jaw release or parking touched arms to configured seven-joint `rest_targets` is permitted after stop verification; hardware faults, unverified stops, or CAN/feedback/recording loss block parking. Re-observe before resuming.
- **Slip recovery:** Evo clears retained grips after force/sensor stops or timeouts; support slipped fabric and check each held edge in fresh wrist views before re-grasping.
- **Practice review:** Read recordings in time order with state/actions, find the first decision where observed cloth motion diverges from intent (citing capture IDs and timestamps), compare against frozen-first-image replay, and check hem gap at laydown and rise during withdrawal. Preserve notes and revisions in `skill-library/` and check the campaign ledger for pass results.
