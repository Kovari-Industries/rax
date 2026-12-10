# Repo maintenance prompts

Maintain this repository with short, copy-pastable prompts to a coding agent on the checkout (never inside a robot-facing RAX session, and never probing live hardware; see [AGENTS.md](../AGENTS.md)).

## Working rules

- Ask for tradeoffs first on cross-repo moves, deletions, or structural refactors before editing files.
- Keep `rax` decoupled from local `evo` checkouts (contracts cross only as static schemas and fixtures) and keep `evo` agent-agnostic.
- Ask explicitly before adding backwards-compatibility shims.
- Finish every change with the [offline checks](../tests/README.md#offline-unit-suite-ci).

## Core prompts

### 1. Promote concepts from RAX to Evo

*Tradeoff:* Moving logic into Evo buys controller-rate latency, fault/lease-loss survival, zero-copy/GPU sharing, and cross-stack reuse, at the cost of slower builds, hardware re-qualification, and lockstep rollout risk. Prefer composable primitives over task-specific heuristics.

**Identify options (read-only):**

```text
Audit the RAX and Evo repos read-only and rank concepts prototyped in RAX that should move to Evo for latency, safety, GPU/memory locality, or deduplication. Give pros, cons, scope tradeoffs (inner kernel vs. full behavior), rollout tradeoffs (clean cutover vs. capability-gated), and what should stay in RAX.
```

**Execute a chosen promotion:**

```text
Promote <concept> from RAX into Evo on clean feature branches. Freeze the contract in Evo first, implement and verify there, then delete the superseded runtime code in RAX, sync contracts, skills, docs, and layout tests, run offline CI, and open cross-linked PRs (Evo first, then RAX). Ask before adding backwards compatibility.
```

### 2. Promote session memories to repo memories

*Tradeoff:* Checked-in lessons help every future session, but add permanent startup tokens and risk overfitting one station to all setups. Keep station-specific numbers in session or persistent skill-library memory; prefer code guards over prose where enforceable.

```text
Inspect this session's memory, persistent skill library, and run digest. Recommend which verified lessons belong in repo-wide skills, task packs, or SDK guards vs. staying session-specific—with token-cost and generalization tradeoffs—then fold approved items in without contradicting existing skills and run offline checks.
```

### 3. Refactor for concise structure and token efficiency

*Tradeoff:* Consolidating files, helpers, prompts, and schemas lowers both coding and runtime token burn, while over-consolidation can blur module boundaries or hide useful diagnostics. Keep the import DAG in [ARCHITECTURE.md](ARCHITECTURE.md#module-dependency-rules-enforced-by-ci) intact.

```text
Audit <area> for structural sprawl, duplicate helpers, and context-token waste across code, prompts, and tool schemas. Propose consolidation options with modularity vs. token-savings tradeoffs, then execute the approved refactor and keep offline checks green.
```

## Additional prompts

### 4. Code-over-prose guardrail audit

*Tradeoff:* Converting repeated prompt rules into code validators saves startup tokens and fails deterministically, while overly rigid client checks can reject valid station setups.

```text
Scan the repo's agent prompts, skills, and task descriptions for prose guardrails (limits, preconditions, freshness checks, forbidden states) that would be cheaper and more reliable as code validators. Rank candidates by token savings vs. flexibility tradeoffs, then implement approved guards with negative tests and trim the replaced prose.
```

### 5. Startup-context and MCP tool-surface budget audit

*Tradeoff:* Trimming rendered startup files and eager MCP tools preserves context window for long robot runs; moving a tool from eager MCP to CLI-only adds a discovery step.

```text
Measure the rendered workspace startup footprint across all tasks (startup instructions, contract summaries, eager MCP tool schemas, and mounted skills). Rank the largest token consumers and propose trims or MCP-to-CLI moves with ergonomics tradeoffs before editing.
```

### 6. Turn a failure digest into an offline regression test

*Tradeoff:* Capturing real-robot failures as minimal synthetic unit tests prevents regressions without hardware, provided fixtures stay small and test behavior rather than internals.

```text
Inspect the failure bundle or digest at <path>, identify the first divergence, and add a minimal offline regression test (plus any SDK or policy fix) that reproduces the failure with zero hardware or network dependencies.
```

### 7. Prune stale skills, docs, and legacy paths

*Tradeoff:* Removing obsolete docs, dead flags, and overlapping skills cuts noise and contradictions, as long as active operator workflows stay intact.

```text
Audit the repo's skills, docs, scripts, and CLI flags for overlapping guidance, unused helpers, dead options, or outdated hardware assumptions. Propose removals and merges with risk tradeoffs, then apply approved deletions, update layout checks, and run offline verification.
```

## Deterministic maintenance scripts & CLIs

Run these directly from the host repo checkout instead of spending agent turns on mechanical checks. All of them are host-only and fail closed if invoked inside a robot-facing RAX session (`RAX_MCP_SOCKET` set).

```bash
# Measure rendered workspace startup-context and eager MCP tool-surface budgets offline:
.venv/bin/python scripts/ci/context_budget.py --max-mcp-bytes 3200

# Verify static Evo schemas, fixtures, dispatch classifications, and optional --from <dir> parity:
.venv/bin/python scripts/ci/sync_evo_contract.py --check

# Verify harness presets, OpenCode SHA-512 pins, Gemini pricing caps, and docs parity:
.venv/bin/python scripts/ci/check_presets.py

# Verify prompt/skill dependency DAG, semantic hygiene, impact scope, and optional LLM review:
.venv/bin/python scripts/ci/semantic_check.py --fail-on medium
.venv/bin/python scripts/ci/semantic_check.py --base-ref origin/real/evo-v3 --llm --skip-if-no-key

# Run offline behavioral, composition, metamorphic, and regression evals (or --mode llm):
.venv/bin/python scripts/ci/run_evals.py

# Scaffold or validate reusable task packs offline:
scripts/rax task init <task> --with-references
scripts/rax task check
```
