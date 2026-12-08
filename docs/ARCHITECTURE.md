# RAX Architecture & Module Boundaries

Structural boundaries and dependency rules below are enforced in CI by `tests/unit/test_repo_layout.py` and `tests/unit/test_workspace.py`. For mandatory agent/host role boundaries see [AGENTS.md](../AGENTS.md).

## Core architectural principles

1. **Iterate on RAX without modifying Evo:**
   - Evo (`evo_agent_backend` on `agent.sock`) is treated as a stable, capability-negotiated hardware boundary discovered via `evo_capabilities` and verified against `rax/robots/evo_v3/protocol_fixtures.json`.
   - Perception (`sdk/perception.py`), pre-flight validation (`sdk/check.py`), host wrist RGB-D attachment (`rax/robots/evo_v3/wrist_captures.py`), compiled policy bundles (`sdk/policy_contract.py`), and safe-park (`rax/service/safe_park.py`) iterate purely in RAX Python with zero Evo recompiles.
   - RAX never couples code, tests, or workspaces to `/home/benson/evo_ws/src/evo` paths, binaries, or Bazel targets.

2. **Task-agnostic core + compiled policy bundles:**
   - `rax/` (core host platform) and `sdk/` (deployed into each session as `workspace/api/`) are strictly task-agnostic (AMP1-style). Task specs, references, plugins, guards, and campaigns live in self-contained packs under `tasks/<task>/`.
   - **Explore / Revise mode:** A frontier coding agent (`scripts/configure_session.py --help` for presets) explores via MCP and synthesizes/revises pure-code policies from structured digests.
   - **Execute mode (`--run-policy`):** Runs a compiled, zero-magic-number `PolicyBundle` inside Bubblewrap over `RAX_MCP_SOCKET` at CPU speed with no per-step LLM latency.

3. **Configurable operational budgets:**
   - No artificial paper-era host RAM caps; network access (`--allow-network`) and time/call/thermal/trial budgets (`agent_limits`) are operator-configurable per session while keeping private host sockets, Evo internals, and credentials isolated.

4. **Strict two-CLI separation:**
   - **Sandboxed agent CLIs** (`python -m api.perception --help`, `python -m api.check --help`, `python -m api.vision --help`): run inside `<session>/agent-workspace` strictly over `RAX_MCP_SOCKET` and workspace-local `runtime/frames/`.
   - **Host operator CLI** (`scripts/rax --help`, backed by `rax/service/operator_cli.py`): human-only on the host, composing session launch, learning series, reference capture, multimodal digest, health checks, pre-flight checks, arming, and dashboard.

## Task-pack contract (`tasks/<task>/`)

Task packs support both:
- **State-defined tasks** (e.g. `tasks/fold_towel/`): declarative terminal criteria in `TASK.md` plus terminal reference image(s) in `references/`, leaving strategy to the agent.
- **Process-defined tasks** (e.g. spray-and-wipe): ordered milestone keyframes in `references/` plus process-milestone predicates verified across intermediate observations and telemetry.

`rax/workspace/build.py` copies `tasks/<task>/references/` into `agent-workspace/references/` automatically.

## Module dependency rules (enforced by CI)

```mermaid
flowchart TD
    Scripts["scripts/"] --> Rax["rax/ (Core Host Platform)"]
    Tasks["tasks/ (Task Packs & Plugins)"] --> Rax
    Tasks --> Sdk["sdk/ (Thin Agent SDK -> workspace/api/)"]
    Rax --> Prompts["prompts/ (Single-Source Prompts & Skills)"]
    Rax --> Sdk
    Sdk -. "RAX_MCP_SOCKET only" .-> Rax
    Rax -. "agent.sock + evo_capabilities" .-> Evo["Evo v3 (External)"]
```

- `rax/` must not import from `tasks/` or `experiments/`.
- `sdk/` must not import from `rax/`, `tasks/`, `experiments/`, or `api`.
- `prompts/` is the single source tree for workspace prompts, Jinja blocks (`prompts/blocks/blocks.toml`), and skills (`prompts/skills/`).
