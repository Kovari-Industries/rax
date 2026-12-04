# Agent prompts, blocks, and skills

Single source of truth for everything rendered into a session's `agent-workspace/`.

- `AGENTS.md` / `START_PROMPT.md` — Jinja-rendered session agent instructions and opening prompt.
- `blocks/` — Reusable Jinja blocks (`blocks.toml` registry + partials).
- `skills/` — Layered session skills installed into `agent-workspace/.agents/skills/` by axis (`task/`, `perception/`, `control/`, `auto-research/`).
- `reference_skills/` — Additional non-deployed human/workflow reference skills (never duplicated in `skills/`).

See [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for the workspace build pipeline and module boundaries.
