## Summary
-

## Verification
- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/ty check sdk`
- [ ] `.venv/bin/python -m pytest -p xdist -n auto tests/unit -q -ra`
- [ ] `.venv/bin/python scripts/check_markdown_links.py`

## Skill & Prompt Review Checklist
*(Complete — and inspect with an LLM code reviewer — whenever this PR touches `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`.)*

- [ ] **Code-vs-skill sync:** Any behavioral, tool-schema, guard, or CLI change in `sdk/`, `rax/robots/`, or `tasks/` is reflected in the corresponding `prompts/skills/**/SKILL.md` and `prompts/AGENTS.md`.
- [ ] **No cross-skill contradictions:** Guidance across `prompts/AGENTS.md`, `cloth-handling`, `visual-servoing`, `autonomous-control`, `object-localization`, and `fold-towel-in-half` agrees (motion tools, contact/force gating, safe-park format, thermal pacing).
- [ ] **Triggerability & conciseness:** New/edited skill frontmatter `description` clearly states *when* the agent should load it, without duplicating or bloating `prompts/AGENTS.md`.
- [ ] **Sandbox & paradigm confinement:** No instructions nudge the sandboxed agent toward host-only paths, direct `agent.sock`/CAN/ROS access, or `/home/benson/evo_ws/src/evo`.
