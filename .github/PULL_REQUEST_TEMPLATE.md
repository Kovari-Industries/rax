## Summary
-

## Verification
- [ ] `.venv/bin/ruff check .`
- [ ] `.venv/bin/ty check sdk`
- [ ] `.venv/bin/python -m pytest -p xdist -n auto tests/unit -q -ra`
- [ ] `.venv/bin/python scripts/check_markdown_links.py`

## Semantic Review Checklist
*(Deterministic checks—layout DAG, skill mounting/frontmatter/uniqueness, tool/CLI sync, preset sync, sandbox leaks, and links—run in CI. Review these semantic items whenever touching `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`.)*

- [ ] **Code before prose:** Anything enforceable in code (guards, schema validation, defaults, pre-flight checks) lives in code rather than duplicated documentation.
- [ ] **No cross-skill contradictions:** Behavioral guidance across `prompts/AGENTS.md` and skills stays aligned without copy-pasting the same procedure across files.
