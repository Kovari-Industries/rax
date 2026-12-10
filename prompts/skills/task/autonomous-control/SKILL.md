---
name: autonomous-control
description: Run and debug Python robot control, then turn what worked by hand into a modular, closed-loop controller with causal state, reliable perception checks, and stable execution, and test it on the real scene with operator resets. Use for closed-loop scripts, switching between your script and direct control, and test runs.
---
# Autonomous control

Turn a working manual run into a modular, closed-loop controller under `code/<project>/` that re-localizes targets from fresh observations, verifies decisive task outcomes, and runs reliably across varied layouts.

## Architecture: invariant motion, perceived scene, explicit parameters

- **Separate three layers:** (1) perception (`scene -> compact description` of poses, support, obstacles), (2) reusable motion primitives written in the target/object frame (never hardcoded one-run `base_link` coordinates), and (3) a thin `controller.py:main(ctx)` script chaining steps. Reuse primitives from `skill-library/` ([continual-learning](../continual-learning/SKILL.md)) via `api.runtime.load_skill`.
- **Keep steps resumable and self-checking:** Each step `fn(ctx, ...) -> {"ok": bool, "measured": {...}, "why": str, "frames": [...]}` checks preconditions from fresh observations, executes, verifies outcomes at decisive transitions (grasp held, object seated, release clear), and leaves the robot safe on failure.
- **Maintain causal, confidence-aware state:** Preserve reliable estimates across brief arm occlusion instead of hair-trigger aborts, invalidate after base moves or contact shifts, and test perception offline across multiple saved frames (`{{ vocab.frames }}`) before tuning control offsets.
- **Choose at runtime with simple heuristics:** Pick arm, side, and approach from live reach/clearance checks{% if robot.cameras %} (`evo_fk`, `evo_ik`, `evo_preview`; see [robot-interface](../robot-interface/SKILL.md)){% endif %} rather than grid-searching stances or IK seeds.
{% if robot.move %}
- Build reusable motion helpers on the MCP tools (`{{ robot.move }}`, `{{ robot.move_joints }}`{% if robot.gripper %}, `{{ robot.gripper }}`{% endif %}).{% if robot.cameras %} See [robot-interface](../robot-interface/SKILL.md) for limits.{% else %} See `MCP_CONTRACT.json`.{% endif %}
{% else %}
- This backend has no motion tool yet; automate observation and analysis steps only.
{% endif %}
{% if gemini %}
- For visual detection/pointing in code, see [gemini](../gemini/SKILL.md) (`scripts/vlm.py`) and use {% if camera_geometry %}`{{ robot.pixel }}`, calibrated rays,{% else %}calibrated rays{% endif %} and measured joints for 3-D geometry.
{% endif %}

## Perception checkpoints
{% if subagent_cap %}

{% if agent_cli == 'agy' %}
Use Antigravity's `invoke_subagent` with `research` for read-only analysis of saved frames.
{% elif agent_cli == 'claude' %}
Delegate visual checks to read-only subagents (`Agent` tool): `haiku` for structured checks (yes/no, pixel, clearance) and `sonnet`/`opus` for open-ended diagnosis.
{% else %}
Use Codex subagents for read-only analysis of saved frames.
{% endif %}
Keep one agent commanding the robot at a time and verify subagent claims against measured geometry. Return a `checkpoint` dict (`{"viewer": "fast", "frames": [...], "question": ..., "pass_if": ..., "on_fail": ...}`) from decisive steps and list checkpoints in `code/<project>/README.md`.
{% else %}
{% if towel_campaign %}
Record observation IDs and measured cloth travel for asynchronous development review; have decisive steps return `frames` alongside `{ok, measured, why}`.
{% else %}
This session has no subagents: inspect decisive step `frames` directly{% if gemini %} or with Gemini{% endif %} and note checks in `code/<project>/README.md`.
{% endif %}
{% endif %}

## Compiled policy bundles

When promoting a verified controller for unattended zero-LLM-latency runs or `revise-between` learning:

1. **Dedicated directory:** Put `policy.json`, `policy.py`, `fit.py`, and `structure.json` inside `code/<project>_policy/` (never workspace root — enforced by `python -m api.check`).
2. **Zero magic numbers:** Fit thresholds/offsets via `api.policy_contract.fit_bundle(...)` in `fit.py` (recording `provenance`, `structure`, and SHA-256 `source_hashes`).
3. **Entrypoint:** Implement `policy.py:run(ctx, parameters, *, workspace=None, execute=False, output_dir=None)` returning `PolicyStepResult`; observe and preview in both modes, command motion only when `execute=True`.
4. **Pre-flight & replay:** Run `python -m api.check <bundle_dir>` (or `python -m api.policy_contract check <bundle_dir> --live`), {% if robot.cameras %}[the camera overlay check](../camera-inspection/SKILL.md#check-the-overlay){% else %}the applicable model checks{% endif %} before dispatch, and `api.policy_contract.replay_policy(...)` offline before touching hardware. After a failure, inspect `failure.json` / `digest.json`, refit, replay, and re-test.

## Ordinary Python and end-to-end testing

```python
def main(ctx):
    reply = ctx.value("{{ robot.observe }}"{% if robot.observe == 'evo_observe' %}, include_images=False{% endif %})
    # {{ robot.motion_example }}
{% if robot.grasp_example %}
    # {{ robot.grasp_example }}
{% endif %}
    return {"ok": True, "measured": {}, "why": ""}

if __name__ == "__main__":
    import json
    from api.runtime import Context
    with Context() as session:
        print(json.dumps(main(session), indent=1))
```

- Pass `ctx` down; run one controller at a time and redirect logs under `output/runs/<timestamp>/`. Interrupting Python does not cancel an in-flight motion — check `{{ robot.status }}` and re-observe.
- **Pressure-test across layouts:** Move to neutral ({{ robot.neutral }}), request a scene reset (`request_operator` kind `reset`), commit `code/<project>/`, run unattended across varied layouts, and log every run in `memory/RUNS.md` (code version, layout, outcome, failure cause). Do not hand-finish a run and count it as autonomous success. Reserve `request_operator` kind `help` for genuine external blocks.
