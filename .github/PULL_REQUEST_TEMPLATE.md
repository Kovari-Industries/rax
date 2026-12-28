## Summary
-

## Verification
- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/ty check sdk`
- [ ] `.venv/bin/python -m pytest tests/unit -q -ra`
- [ ] `.venv/bin/python scripts/ci/sync_evo_contract.py --check`
- [ ] `.venv/bin/python scripts/ci/check_presets.py`
- [ ] `.venv/bin/python scripts/ci/context_budget.py --max-mcp-bytes 3200`
- [ ] `./scripts/rax task check`
- [ ] `.venv/bin/python scripts/ci/check_markdown_links.py`
- [ ] `.venv/bin/python scripts/ci/semantic_check.py --fail-on medium`
- [ ] `.venv/bin/python scripts/ci/run_evals.py`

## Review Checklist
*(Complete whenever this PR touches `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`.)*

- [ ] **Task coverage:** Confirm the documentation check lists each new task and includes its references. Review task intent, physical assumptions and optional capabilities that static checks cannot establish.
- [ ] **Code before prose:** Guardrails, limits, and diagnostics live in code/tests rather than extra documentation.
- [ ] **No magic numbers / brittle policies:** Policies and skills keep tuned parameters explicit in `policy.json` with `provenance`, re-localize from fresh observations, and pass `python -m api.check` / `skill_library_merge`.
- [ ] **Evo decoupling & backwards compatibility:** Evo stays agent-agnostic, contracts cross only as static JSON schemas/fixtures, and no unrequested backwards-compatibility shims were added.
- [ ] **Code-vs-skill sync & consistency:** Changes to tools/CLIs/guards match `prompts/skills/**/SKILL.md` and `prompts/AGENTS.md` without cross-skill contradictions or context bloat.
- [ ] **Sandbox confinement:** No agent-facing doc nudges toward host paths, direct `agent.sock`/CAN/ROS, or `/home/benson/evo_ws/src/evo`.
