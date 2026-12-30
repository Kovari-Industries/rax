---
name: manual-robot-control
description: Solve the task on the real {{ robot.name }} directly from observations and compact closed-loop Python helpers. Use for interactive control, recovery, and scripting reusable task steps.
uses: [experience-memory, continual-learning]
---
# Direct robot control and helper scripts

{% if not robot.cameras %}
Read `TASK.md` and call `status`. Use `mock_observe` to read the simulated position and `mock_move` to set targets in metres, then re-observe to verify.
{% else %}
Solve `TASK.md` end to end from fresh observations using the robot MCP tools and compact closed-loop Python helpers under `code/`.

## Workflow

1. Read `TASK.md`, `MCP_SESSION.md`, `status`, `{{ robot.status }}`, and `{{ robot.observe }}`. If motion is disarmed, wait for the operator to arm it.
2. Load skills on demand: [robot-interface](../robot-interface/SKILL.md) (tools/limits), [object-localization](../object-localization/SKILL.md) ({% if camera_geometry %}depth and calibrated geometry{% elif robot.calibrated_rays %}calibrated RGB rays and visual servoing{% else %}image-based localization{% endif %}), and [experience-memory](../experience-memory/SKILL.md).
3. Ground targets from fresh observations, batch consecutive verified-clear steps (e.g., open + approach, or close + proof lift) with `Evo(ctx).run_sequence(...)` or `python -m api.evo run <spec.json>` rather than running one micro-action per turn, wait for each action's verified stop (`physical_stop_verified: true`), and inspect fresh images at key perception checkpoints (pre-contact alignment, proof lift, post-release settlement).
4. On refusal (workspace/joint limit), treat it as a wall, inspect the full error (`reason`, `robot_state`), re-observe, and adapt — never repeat blindly.
5. Confirm every terminal condition in `TASK.md` from fresh multi-camera views (a clean tool return is not completion), record working parameters/evidence in `memory/`, and optionally promote verified reusable utilities to `skill-library/` ([continual-learning](../continual-learning/SKILL.md)).

## Writing workspace helper scripts (`code/`)

- Separate perception (`scene -> compact target description`), reusable object-frame motion helpers (never hardcoded one-run `base_link` poses or pixel crops), and orchestration.
- Keep steps self-checking (`fn(ctx, ...) -> {"ok": bool, "measured": {...}, "why": str}`), run `python -m api.check <path>` before hardware execution, and run only one motion script at a time (interrupting Python does not cancel an in-flight motion — check `{{ robot.status }}` and re-observe).
{% if subagent_cap %}

{{ block("agents.subagents") }}
{% endif %}

{{ block("images.forwarding") }}
{% if robot.look_around %}

## Active perception

{{ robot.look_around }} Before turning or reversing, check the swept area in fresh views; keep arms compact, call `{{ robot.observe }}` at each viewpoint, and re-localize targets after moving back.
{% endif %}
{% endif %}
