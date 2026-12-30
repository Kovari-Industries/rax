---
name: manual-robot-control
description: Solve the task on the real {{ robot.name }} by choosing robot actions directly from observations. Use for solving the task by hand, recovery, and preparing the scene for script tests.
uses: [experience-memory, autonomous-control]
---
# Manual robot control

{% if not robot.cameras %}
Read `TASK.md` and call `status`. Use `mock_observe` to read the simulated position and `mock_move` to set targets in metres, then re-observe to verify.
{% else %}
Solve `TASK.md` end to end through direct robot tools first, then automate what worked.

## Workflow

1. Read `TASK.md`, `MCP_SESSION.md`, `status`, `{{ robot.status }}`, and `{{ robot.observe }}`. If motion is disarmed, wait for the operator to arm it.
2. Load skills on demand: [robot-interface](../robot-interface/SKILL.md) (tools/limits), [object-localization](../object-localization/SKILL.md) ({% if camera_geometry %}depth and calibrated geometry{% elif robot.calibrated_rays %}calibrated RGB rays and visual servoing{% else %}image-based localization{% endif %}), and [experience-memory](../experience-memory/SKILL.md).
3. Ground targets from fresh observations, batch consecutive verified-clear steps (e.g., open + approach + insert, or close + proof lift) rather than running one micro-action per turn, wait for each action's verified stop (`physical_stop_verified: true`), and inspect fresh images at key perception checkpoints (pre-contact alignment, proof lift, post-release settlement).
4. On refusal (workspace/joint limit), treat it as a wall, inspect the full error (`reason`, `robot_state`), re-observe, and adapt — never repeat blindly. If calibration is unavailable or disagrees, take a second view or use small visually guided steps.
5. Confirm every terminal condition in `TASK.md` from fresh multi-camera views (a clean tool return is not completion), record successful parameters/evidence in `memory/`, then automate ([autonomous-control](../autonomous-control/SKILL.md)).

{{ block("images.forwarding") }}
{% if robot.look_around %}

## Active perception

{{ robot.look_around }} Before turning or reversing, check the swept area in fresh views; keep arms compact, call `{{ robot.observe }}` at each viewpoint, and re-localize targets after moving back.
{% endif %}
{% endif %}
