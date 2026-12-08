---
name: continual-learning
description: Read, run and grow the persistent skill library in skill-library/ that carries verified, executable task skills across sessions and tasks on this {{ robot.name }}. Read it at the start of every session; contribute and merge with skill_library_merge before the session ends.
---

# Continual learning: the skill library

`skill-library/` is a git clone of this robot's persistent **skill library** on your
session branch `session/<this session>`. Calling `skill_library_merge` validates your
committed changes against the rules in `skill-library/README.md` and merges them into
`main` for future sessions.

- `.agents/skills/` (harness-owned, read-only) and live tool schemas always take precedence.
- `memory/` holds task-local notes (`PROGRESS.md`, `TIPS.md`, `RUNS.md`).
- `skill-library/` holds reusable, executable procedures shared across tasks and sessions.

## 1. Read and reuse at session start

1. Read `skill-library/INDEX.md` (and `git -C skill-library merge origin/main` after resume).
2. Load only skills relevant to `TASK.md` and their `uses:` dependencies; prefer `verified`
   over `draft`, and treat `deprecated` only as negative lessons.
3. Verify each skill's **Preconditions** and tested parameter ranges against a fresh
   observation before running it, and upgrade skills whose tools are superseded (bumping
   `version` and re-verifying).
4. Load and run library skills via `api.runtime.load_skill` (no copying):

```python
import json
from api.runtime import Context, load_skill

skill = load_skill("<slug>")                      # skill-library/skills/<slug>/code/run.py
# helper = load_skill("localize-box", "perception")
with Context() as ctx:
    print(json.dumps(skill.main(ctx, param="value"), indent=1))
```

## 2. Design composable skills

Contribute a skill once a procedure **worked on the robot** and generalizes beyond one
layout (or improve/deprecate an existing one — never delete another session's skill or
evidence). Follow [autonomous-control](../autonomous-control/SKILL.md) for object-frame
invariants, fresh re-localization, and perception checkpoints:

- **One sub-task per skill** with a lowercase hyphenated slug (`pick-box-floor-two-hands`),
  split at stable robot states rather than mid-contact.
- **Explicit contract:** stateless `def primitive(ctx, ..., log=print) -> dict` returning
  `{"ok": bool, "measured": {...}, "why": str}` (plus `frames` / optional `checkpoint`),
  named constants with tested ranges, safe stop on failure, and `ctx`-only robot access.
- **Compose instead of copying:** import peer skills via `load_skill(...)` and declare
  them in frontmatter `uses: [...]`. Bump `version` whenever behavior changes; verified
  skills drop back to `draft` until new unattended runs pass.

## 3. Format, evidence, and merge

`skill_library_merge` deterministically validates every rule in `skill-library/README.md`
(directory layout, frontmatter, required sections including `### Perception checkpoints`
under `## Checks`, compiling `main(ctx, ...)`, `evidence/runs.jsonl` keys, image size
limits, `INDEX.md` row, `uses:` targets, and `verified` ≥ 2 unattended runs) and returns
the exact `problems` list to fix.

Record failures as well as successes in `evidence/runs.jsonl` (append only; set
`unattended: true` only when the code ran start-to-end without intervention). Only
committed changes under `INDEX.md` and `skills/` merge:

```bash
cd skill-library
git add -A && git commit -m "<slug>: what changed"
git merge origin/main
```

Then call `skill_library_merge(message="...")`. If `conflicts` are returned, run
`git merge origin/main` in `skill-library/`, keep both sessions' evidence, commit, and
call `skill_library_merge` again. Always merge before ending the session or writing your
final report.
