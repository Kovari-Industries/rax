---
name: fold-towel-in-half
description: Develop and execute a two-arm half-fold on a flat towel at the physical Evo v3 table. Use for towel practice, recorded fault diagnosis, rehearsal and independent evaluation.
---

# Fold a flat towel in half

Fixed-station simulated subsystems are enforced automatically by the guard and listed in
`MCP_SESSION.md` / `evo_capabilities`. Use the fixed head camera and both registered
wrist cameras, identifying left and right from the robot. Follow
[robot-interface](../robot-interface/SKILL.md), [object-localization](../object-localization/SKILL.md),
[grasping](../grasping/SKILL.md), [cloth-handling](../cloth-handling/SKILL.md), and
[autonomous-control](../autonomous-control/SKILL.md).

```text
locate → seat each pad → close → test lift and pull → transfer → lay down
  ↑                        ↓                                      ↓
  └── fresh view ← support and release after slip           release → withdraw → inspect
```

## Campaign execution rules

- Record the cycle (`towel_cycle_start`) before observing the placement. The guarded reset
  has its own clock (`towel_reset_start` / `towel_reset_finish`); an exhausted reset ends
  the attempt. The operator stages held-out evaluation starts.
- Record each phase (`towel_checkpoint`) and physical effect. Allow one ambiguity view and
  one physical retry per phase per cycle (preserving counters on re-entry). Record fold
  and reset outcomes separately; the execution loop makes zero model calls.
- Run observation, pickup, transfer, release, scoring, and reset in one Python process
  reusing `ctx`. Package reusable controllers as `api.policy_contract` bundles validated
  with `python -m api.check` and `replay_policy`.

## Review a practice block

- Read head and wrist recordings in time order with measured state and issued actions.
  Find the first divergence (cite capture IDs, view, timestamps) and compare with a
  successful placement and a frozen-first-image replay. Mark missing observations unknown.
- Check signed hem gap at laydown and sampled rise during jaw opening/withdrawal.
- If a preview fails, test a smaller step from measured pose; hand back to reset if the
  target stays outside fixed-base reach.

## Guarded stops, pauses, and safe park

- After a tracking timeout or soft force/sensor stop, Evo clears retained grips: check the
  stop receipt, joint travel, and fresh wrist images, support slipped fabric, and verify
  each held edge before re-grasping. Four consecutive verified force/sensor stops or four
  zero-progress timeouts start a pause (cleared by a successful action).
- During a thermal or verified non-fault pause (after stop verification), the guard admits
  only a non-retained jaw release (`evo_set_grip(..., retain=False)`) or one
  `evo_move_body` return to the configured 7-joint `rest_targets` (via `Evo(ctx).safe_park`
  without `contact_stop`). Hardware faults, unverified stops, or CAN/feedback/recording
  loss block parking. Re-observe head and wrists after any pause ends.
- Finish with measured outcome, recording reference, and first divergence; merge revisions
  into the skill library and use the host frozen runner for rehearsal and evaluation.
