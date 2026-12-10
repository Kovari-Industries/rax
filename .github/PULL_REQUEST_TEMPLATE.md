## Summary
-

## Verification
- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/ty check sdk`
- [ ] `python3 -m pytest tests/unit -q -ra`
- [ ] `python3 scripts/check_markdown_links.py`

## Review Checklist
*(Complete whenever this PR touches `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`.)*

- [ ] **Code before prose:** Guardrails, limits, and diagnostics live in code/tests rather than extra documentation.
- [ ] **Code-vs-skill sync & consistency:** Changes to tools/CLIs/guards match `prompts/skills/**/SKILL.md` and `prompts/AGENTS.md` without cross-skill contradictions or context bloat.
- [ ] **Sandbox confinement:** No agent-facing doc nudges toward host paths, direct `agent.sock`/CAN/ROS, or `/home/benson/evo_ws/src/evo`.
