---
name: manual-robot-control
description: Solve the task on the real {{ robot.name }} by choosing robot actions directly from observations. Use for solving the task by hand, recovery, and preparing the scene for script tests.
---

# Manual robot control

{% if not robot.cameras %}
Read `TASK.md` and call `status`. Use `mock_observe` to read the simulated
position and `mock_move` to set a target in metres, then re-observe to verify.
{% else %}
First solve the task end to end yourself through the robot tools, then automate what
worked.

## Step-by-step loop

1. Read `TASK.md` and write a short terminal completion checklist in `memory/PROGRESS.md`.
2. Call `status`, `{{ robot.status }}`, and `{{ robot.observe }}`. If motion is not armed,
   wait for the operator (never work around arming).
3. Inspect the current camera images and plan a short sequence of manipulation stages.
   Load [robot-interface](../robot-interface/SKILL.md) before composing actions,
   [object-localization](../object-localization/SKILL.md) for 3-D targets,
   [camera-inspection](../camera-inspection/SKILL.md) when you need a close-up or wider
   viewpoint, and [experience-memory](../experience-memory/SKILL.md) to save/reuse what
   works.
4. Execute one planned action, follow its `action_id` to a terminal result with
   `physical_stop_verified: true`, inspect measured joints and fresh images, and adapt.
5. Repeat until every terminal condition in `TASK.md` is verified in fresh images from more
   than one camera — a clean tool return or partial progress is not completion.

{{ block("images.forwarding") }}
{% if robot.look_around %}

## Active perception

{{ robot.look_around }} Before turning or reversing, inspect the swept path in fresh views;
keep arms tucked while looking, note the pose of each view, and re-localize after returning
to the working view ([camera-inspection](../camera-inspection/SKILL.md)).
{% endif %}

## Handling refusals and failures

Read the full error (`reason`, `robot_state`) and re-observe before moving again — never
retry blindly. Treat workspace/joint-limit refusals as walls, not faults. When calibrated
geometry disagrees or is unavailable, change viewpoint or close in small visually guided
steps ([visual-servoing](../visual-servoing/SKILL.md)).
{% endif %}
