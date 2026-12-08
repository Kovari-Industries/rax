---
name: autonomous-control
description: Run and debug Python robot control, then turn what worked by hand into a modular, closed-loop controller with causal state, reliable perception checks, and stable execution, and test it on the real scene with operator resets. Use for closed-loop scripts, switching between your script and direct control, and test runs.
---

# Autonomous control

Turn your working manual strategy (from `memory/`) into a modular, observation-driven
controller under `code/<project>/` that adapts to new layouts and verifies decisive task
outcomes.

## Grounded perception and causal state

- **Verify task outcomes at decisive transitions** (before tight contact, after grasp/lift,
  before release, or on failure) rather than assuming command completion implies physical
  success. Chain steps autonomously once checks prove reliable.
- **Avoid brittle gates:** Missing or occluded single-frame evidence is *unknown*
  (re-observe or switch viewpoint), not automatic failure or success. Keep safety strict,
  but preserve reliable geometry across brief arm/wrist occlusion and invalidate it after
  base moves, contact shifts, or contradictory evidence.
- **Validate perception offline before adding control hacks:** Test detectors, masks, and
  plane fits across saved frames under `{{ vocab.frames }}` (varying pose, occlusion,
  lighting). Prefer a few discriminative features over ad-hoc offsets.
- **Separate semantic judgement from geometry:** Use {% if camera_geometry %}registered depth (`{{ robot.pixel }}`), calibrated rays,{% else %}calibrated rays,{% endif %} and measured joints for 3-D geometry; keep semantic checks (target identity, grasp retention, failure cause) grounded in image inspection{% if gemini %} or [gemini](../gemini/SKILL.md){% endif %}.
{% if subagent_cap %}
{% if agent_cli == 'agy' %}
  Use Antigravity's `invoke_subagent` (`research`) with saved frame paths and a precise
  question, then cross-check against geometry. Keep one agent commanding the robot.
{% elif agent_cli == 'codex' %}
  Use Codex subagents with saved frame paths and a precise question, then cross-check
  against geometry. Keep one agent commanding the robot.
{% else %}
  Hand saved frames and one precise question to a Claude subagent (`Agent` tool): use
  `haiku` for structured yes/no/pixel checks and `sonnet` or `opus` for open-ended
  diagnosis. Tell perception subagents not to call motion tools; you make decisions.
{% endif %}
  Return a `"checkpoint": {"subagent": "fast" | "strong", "frames": [...], "question": ..., "answer": ..., "pass_if": ..., "on_fail": ...}`
  entry alongside `{ok, measured, why}` and list checkpoints in `code/<project>/README.md`.
{% else %}
{% if towel_campaign %}
  Record observation IDs and measured cloth travel for asynchronous development review,
  and have each step return `frames` alongside `{ok, measured, why}`.
{% else %}
  This session has no subagents: inspect decisive checkpoint frames yourself{% if gemini %} or with Gemini{% endif %} and have each step return `frames` alongside `{ok, measured, why}`.
{% endif %}
{% endif %}

## Architecture: invariant motion, perceived scene

Write controllers so a new layout needs new **perception and parameters**, not new motion code:

- **Three clean layers:** perception (`scene -> description`), motion primitives
  (`description + parameters -> {ok, measured, why}`), and `controller.py:main(ctx)`
  chaining resumable steps with preconditions, fallbacks, and safe exit on failure.
- **Express motions in the object/target frame** (standoffs, approach normals, grasp
  offsets, clearances), never base-frame coordinates from one layout. Keep tunable values
  and tested ranges in data/config rather than scattered constants.
{% if robot.move %}
- Build primitives on the live MCP tools (`{{ robot.move }}`, `{{ robot.move_joints }}`{% if robot.gripper %}, `{{ robot.gripper }}`{% endif %}; see {% if robot.cameras %}[robot-interface](../robot-interface/SKILL.md){% else %}`MCP_CONTRACT.json`{% endif %}).
{% else %}
- This backend has no motion tool yet; compile and test observation/analysis steps only.
{% endif %}
{% if robot.cameras %}
- **Choose at run time with explainable heuristics, not brute-force search:** Pick arm,
  approach side, and base/carriage adjustments from measured joints and scene geometry;
  check candidates with kinematics/preview tools instead of grid-searching poses.
{% endif %}
- **Stable execution and continuation:** Plan cleanly at step boundaries and track
  progress from measured state (never confuse an issued command with attainment). If a
  step stops slightly short, continue from measured state when valid; guard loops with
  lack-of-progress checks and explicit attempt budgets.

## Compiled policy bundles (`api.policy_contract`)

Promote reliable scripts to a zero-magic-number policy bundle in its own subdirectory
(e.g. `code/<project>_policy/`, never workspace root — enforced by `api.check` and the
policy sandbox):

- Fit thresholds/offsets/gains from trial data in `fit.py` via
  `api.policy_contract.fit_bundle(...)` into `policy.json` (with `provenance`, `structure`,
  and SHA-256 `source_hashes`).
- Entrypoint `policy.py:run(ctx, parameters, *, workspace=None, execute=False, output_dir=None)`
  observes and previews in both modes, commands motion only when `execute=True`, and
  returns `PolicyStepResult` (with `frames`, `observation_ids`, `measured`, `ok`, `why`).
- Validate every edit offline before hardware:
  1. `python -m api.check code/<project>_policy` (syntax, confinement, `ruff`/`ty`,
     bundle layout & hashes, geometry invariants, joint/wrist/simulated-joint bounds).
  2. `api.policy_contract.replay_policy(...)` against saved observations/episodes.
- Reuse `api.perception` (`python -m api.perception --help`) for plane fitting, overlays,
  projection, and ECC change verification. After unattended failures, inspect
  `failure.json` (and `digest.json` in learning trials), refit/fix, replay, and re-test.

## Ordinary Python execution

```python
# code/stack/controller.py
def main(ctx):
    reply = ctx.value("{{ robot.observe }}"{% if robot.observe == 'evo_observe' %}, include_images=False{% endif %})
    # {{ robot.motion_example }}
{% if robot.grasp_example %}
    # {{ robot.grasp_example }}
{% endif %}
    return {"ok": True}

if __name__ == "__main__":
    import json
    from api.runtime import Context
    with Context() as session:
        print(json.dumps(main(session), indent=1))
```

Pass `ctx` down (no nested `Context()`), log stdout/stderr under `output/runs/<timestamp>/`,
and run only one robot-commanding script at a time. `ctx.call` / `ctx.value` raise
`RuntimeError` on MCP errors (`stage`, `reason`, `robot_state`) — handle refusals instead
of retrying blindly. Interrupting Python does not cancel an in-flight motion: check
`{{ robot.status }}` and re-observe before continuing.

## Pressure-test across layouts

1. Bring the robot to a neutral state ({{ robot.neutral }}) and request a reset via
   `request_operator` (kind `reset`), varying position, orientation, distance, side,
   distractors, and lighting.
2. Commit `code/<project>/` and run unattended (do not hand-finish a failing run and count
   it as passing). Log code version, scene, outcome, duration, and first divergence in
   `memory/RUNS.md`.
3. Aim for consecutive clean successes across varied layouts; do not claim untested
   generalization.
