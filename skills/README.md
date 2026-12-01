# Universal agent skills

This directory contains reusable workflows for robot agents. The Evo v3 harness
installs the session skills from [agent_skills/](../agent_skills/README.md). The
[Evo robot-interface skill](../agent_skills/control/evo-v3/robot-interface/SKILL.md)
specifies the Evo tools, limits, and action results.

| Skill | What it gives the agent |
| --- | --- |
| [manual-robot-control](manual-robot-control/SKILL.md) | Solve the task by hand: a completion checklist, small grounded steps, measured versus commanded state, refusals as walls, success confirmed in fresh views. |
| [autonomous-control](autonomous-control/SKILL.md) | Compile what worked into `controller.py:main(ctx)`: invariant motion in the object's frame, step functions returning `{ok, measured, why}` that throw exceptions you handle with your own perception, end-to-end tests from fresh scenes, [perception checkpoints](autonomous-control/references/checkpoints.md) for new scenes. |
| [experience-memory](experience-memory/SKILL.md) | Task memory in `memory/`: tips recorded the moment something works, learned skills with evidence ([format](experience-memory/references/format.md)). |
| [in-context-action-learning](in-context-action-learning/SKILL.md) | Use image demonstrations, and videos and object descriptions from the internet, for intent and strategy, never as motion data. |
| [transfer-handoff](transfer-handoff/SKILL.md) | A motion-planning handoff for a later session on unseen scenes. |
| [continual-learning](continual-learning/SKILL.md) | A persistent, merged library of verified executable sub-task skills across sessions ([format](continual-learning/references/library-format.md)). |
| [multi-env-exploration](multi-env-exploration/SKILL.md) | Operate parallel environments with one shared episode budget. |
| [multi-agent-exploration](multi-agent-exploration/SKILL.md) | Split exploration among subagents with clear robot ownership ([coordination files](multi-agent-exploration/references/coordination.md)). |
| [vlm-perception](vlm-perception/SKILL.md) | Ask a vision-language model 2-D questions; keep 3-D geometry in code. |
| [camera-inspection](camera-inspection/SKILL.md) | Move a carried camera for a close-up, or look around before sweeping motions. |
| [object-localization](object-localization/SKILL.md) | Pixels to robot-frame points with depth, with RGB and camera geometry, or with RGB and measured motion only ([geometry code](object-localization/references/geometry.md)). |
| [live-stream](live-stream/SKILL.md) | Read the continuous recording before acting after a pause and to review motions. |

## Evo skills

| Need | Session skill |
|---|---|
| Observe, preview, move, and verify a stop | [Robot interface](../agent_skills/control/evo-v3/robot-interface/SKILL.md) |
| Plan a reach with the base, carriage, and arms | [Whole-body control](../agent_skills/control/evo-v3/whole-body-control/SKILL.md) |
| Pick, carry, and place an object | [Grasping](../agent_skills/control/evo-v3/grasping/SKILL.md) |
| Drive the swerve base or make a measured lidar move | [Base navigation](../agent_skills/control/evo-v3/base-navigation/SKILL.md) |
| Locate an elevator button and make one measured stroke | [Elevator button pressing](../agent_skills/control/evo-v3/elevator-button-pressing/SKILL.md) |
| Align with an open doorway and verify full clearance | [Doorway traversal](../agent_skills/control/evo-v3/doorway-traversal/SKILL.md) |
| Recover recent observations | [Live stream](../agent_skills/perception/common/live-stream/SKILL.md) |
| Estimate 3-D positions with RGB-D back-projection, calibrated rays, or visual servoing | [Object localization (RGB-D)](../agent_skills/perception/depth-evo-v3/object-localization/SKILL.md), [Object localization (RGB-only)](../agent_skills/perception/rgb-only-evo-v3/object-localization/SKILL.md) |
| Fold or stack a towel | [Cloth handling](../agent_skills/control/evo-v3/cloth-handling/SKILL.md) |
| Ask a model about saved images when enabled | [Gemini](../agent_skills/auto-research/gemini/SKILL.md) |

Python and interactive calls use the same tools. In Python, import
`Context` from `api.runtime` and call `ctx.value(tool, **arguments)` for the
decoded reply.
