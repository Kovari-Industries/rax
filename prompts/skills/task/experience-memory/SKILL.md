---
name: experience-memory
description: Save successful {{ robot.name }} action tips and retrieve them for future similar actions with matching observable conditions within this task.
uses: [continual-learning]
---

# Experience memory

Memory under `{{ vocab.memory }}/` stays in this workspace when you resume it. A fresh session has its own memory. Share reusable procedures across sessions through the persistent skill library.
Retrieve matching tips when controlling the robot or building automation. At start or
after compaction, read `{{ vocab.memory }}/INDEX.md` if present and retrieve only
matching learned skills. Open linked evidence when applicability or outcome is
uncertain; do not load the entire history. Keep learned procedures under
`{{ vocab.memory }}/skills/`, separate from the provided skills.

## Record successful tips immediately

- As soon as an action produces a visibly successful, useful result, add or update a
  concise row in `{{ vocab.memory }}/TIPS.md`.
- Record the observable preconditions, task phase, tool and arguments or reusable pose
  relation, visible effect, and the saved frame paths. State what made it work so
  later attempts avoid repeating exploration or a superseded failure.
- Update the matching tip when the same maneuver is refined.
- The real scene drifts between attempts (objects are moved back by hand, lighting
  changes): record the conditions under which a tip held, not only its numbers.

## Distill

Promote a tip to `{{ vocab.memory }}/skills/<slug>/SKILL.md` plus `evidence.json` when
it shows a reusable motion, contact strategy, recovery, or completed procedure. Keep
procedures short; keep attempt-specific values and evidence links in `evidence.json`.
Update `{{ vocab.memory }}/INDEX.md` with the skill path, tags, confirmation level and
date. Current perception and the live tool schemas take precedence over a learned
skill; revise the skill when later evidence contradicts it.

Read [references/format.md](references/format.md) only when creating or updating a
learned skill.

`{{ vocab.memory }}/skills/` is this task's working copy of what you learn. Once a
procedure is automated and has worked on the robot, put it into the persistent skill
library (`skill-library/`, shared with every later session on this robot) in that
library's format, and merge it: [continual-learning](../continual-learning/SKILL.md).
