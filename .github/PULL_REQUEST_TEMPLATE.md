## Summary
-

## Verification
- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/ty check sdk`
- [ ] `.venv/bin/python -m pytest tests/unit -q -ra`
- [ ] `.venv/bin/python scripts/ci/check_markdown_links.py`
- [ ] `.venv/bin/python scripts/ci/semantic_check.py --fail-on medium`
- [ ] `.venv/bin/python scripts/ci/run_evals.py`

## Review Checklist
*(Complete whenever this PR touches `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`.)*

- [ ] **Task coverage:** Confirm the documentation check lists each new task and includes its references. Review task intent, physical assumptions and optional capabilities that static checks cannot establish.
- [ ] **Code before prose:** Guardrails, limits, and diagnostics live in code/tests rather than extra documentation.
- [ ] **Code-vs-skill sync & consistency:** Changes to tools/CLIs/guards match `prompts/skills/**/SKILL.md` and `prompts/AGENTS.md` without cross-skill contradictions or context bloat.
- [ ] **Sandbox confinement:** No agent-facing doc nudges toward host paths, direct `agent.sock`/CAN/ROS, or `/home/benson/evo_ws/src/evo`.
