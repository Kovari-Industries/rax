---
name: continual-learning
description: Read, run and grow the persistent skill library in skill-library/ that carries verified, executable task skills across sessions and tasks on this {{ robot.name }}. Read it at the start of every session; optionally contribute and merge reusable verified skills with skill_library_merge before ending.
---
# Continual learning: the skill library

`skill-library/` is a git clone of this robot's persistent skill library on branch `session/<this session>`. Keep knowledge separated: `.agents/skills/` (read-only harness skills), `memory/` (this task's notes/runs), and `skill-library/` (executable sub-task skills shared across sessions via `skill_library_merge`). Harness skills and live MCP schemas always take precedence over library skills.

## 1. Read and reuse

1. Read `skill-library/INDEX.md` (after resume, run `git -C skill-library merge origin/main`). Open only skills whose **When to use** matches your task (plus their `uses:`). Reuse `verified` skills directly, treat `draft` skills as reference only rather than replaying unverified drafts before solving the live task, and ignore `deprecated` except as failure history.
2. Check **Preconditions**, tested ranges, and tool compatibility against fresh observations. Load and run with `api.runtime.load_skill` (reuse instead of copying):
   ```python
   import json
   from api.runtime import Context, load_skill

   skill = load_skill("<slug>")  # loads skill-library/skills/<slug>/code/run.py
   with Context() as ctx:
       print(json.dumps(skill.main(ctx, param="value"), indent=1))
   ```

## 2. Design composable skills

Contribute reusable sub-tasks (new skills, widened ranges/fixes, or `deprecated` notices; never delete prior evidence). Split at stable robot states into object-frame primitives `fn(ctx, ...) -> {"ok": bool, "measured": {...}, "why": str}` that re-observe fresh state, take scene inputs as parameters (no one-run coordinates or globals), check preconditions, and stop safely on failure. Declare dependencies in frontmatter `uses: [...]` and import via `load_skill`. Bump `version` on behavioral changes (reverting `verified` to `draft` until re-verified).

## 3. Required format (enforced by `skill_library_merge`)

```text
skill-library/
  INDEX.md                          | [<slug>](skills/<slug>/SKILL.md) | <status> | what | when |
  skills/<slug>/
    SKILL.md                        frontmatter + 7 sections below
    code/run.py                     main(ctx, ...) -> {ok, measured, why}
    evidence/runs.jsonl             append-only run records (never rewrite prior lines)
    evidence/images/*.jpg           ≤ 400 kB visual references (e.g. 640 px JPEG)
```

- **Frontmatter:** `name` (= folder), `description`, `status` (`draft` | `verified` | `deprecated`), `robot: {{ robot.name }}`, `entry: code/run.py`, `version`, optional `uses: [...]`.
- **Required sections:** `## When to use`, `## Preconditions`, `## Procedure`, `## Code`, `## Checks` (must include `### Perception checkpoints` table or `None`), `## Failure modes`, `## Evidence` (summarizing `runs.jsonl` + `![start](evidence/images/...)`).
- **`evidence/runs.jsonl` entry:** `{"session", "date", "commit", "outcome", "unattended", "conditions", "checks", "images", "notes"}` (`unattended: true` only when run end-to-end without manual intervention).
- **Status bar:** `draft` (7 sections, compiling `main(ctx, ...)`, ≥1 image); `verified` (+ ≥2 unattended successful runs with images in `runs.jsonl`, ideally across varied layouts); `deprecated` (why + replacement).

## 4. Commit and merge

```bash
cd skill-library && git add -A && git commit -m "<slug>: what changed" && git merge origin/main
```

Call `skill_library_merge(message=...)` whenever you add, update, or verify a reusable skill (optional if no reusable skills were authored this session). Fix any returned `problems` or resolve `conflicts` (preserving both sessions' evidence), commit, and call again. Merges may modify only `INDEX.md` and `skills/`.
