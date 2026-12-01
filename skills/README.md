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
| Recover recent observations | [Live stream](../agent_skills/perception/rgb-only-evo-v3/live-stream/SKILL.md) |
| Use calibrated RGB rays to estimate a position | [Object localization](../agent_skills/perception/rgb-only-evo-v3/object-localization/SKILL.md) |
| Fold or stack a towel with measured checks | [Cloth handling](../agent_skills/control/evo-v3/cloth-handling/SKILL.md) |
| Ask a model about saved images | [Gemini](../agent_skills/auto-research/gemini/SKILL.md) |

Python and interactive calls use the same tools. In Python, import
`Context` from `api.runtime` and call `ctx.value(tool, **arguments)` for the
decoded reply.
