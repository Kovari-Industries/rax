# RAX Architecture & Intended Repository Layout

Codifies RAX's architecture, module boundaries, and Evo-decoupling contract. Structural and import-DAG rules are enforced in CI by `tests/unit/test_repo_layout.py` and `tests/unit/test_workspace.py`.

## Core principles

1. **Mandatory tool-interface boundary:** Robot-facing agents run only inside launcher-managed workspaces and talk to Evo exclusively via `robot` MCP tools or `api.runtime.Context` over `RAX_MCP_SOCKET` ([AGENTS.md](../AGENTS.md)).
2. **Evo decoupling:** Evo (`evo_agent_backend` on `agent.sock`) is a capability-negotiated boundary discovered via `evo_capabilities` and tested offline against `rax/robots/evo_v4/protocol_fixtures.json`. Never couple RAX code, tests, or workspaces to `/home/benson/evo_ws/src/evo`.
3. **Task-agnostic core + self-contained task packs:** Core platform (`rax/`) and agent SDK (`sdk/`) are task-agnostic (AMP1-style interactive explore/revise + Pixel-Code-Policy compiled `--run-policy` bundles). Task packs live under `tasks/<task>/` (supporting both state-defined tasks with terminal references like `fold_towel` and process/exploration tasks like `map_room`); `tasks/<task>/references/` is copied into `agent-workspace/references/`.
4. **Configurable limits & presets:** Network access (`allow_network`), session/trial/thermal budgets (`agent_limits`), and harness presets (`rax/service/config.py`, `sol` default; [Agent harnesses](AGENT_HARNESSES.md#coding-agent-harness-models)) are operator-configured rather than hardcoded.

## Repository layout

```text
rax/
├── AGENTS.md / README.md           # Role boundaries, quickstart, guide index
├── pyproject.toml / uv.lock        # Python dependencies and test group
├── rax/                            # Core task-agnostic host platform
│   ├── harness/                    # launcher, session_launcher, bwrap, policy_sandbox, qwen*, mcp_bridge, environment, claude_*
│   ├── service/                    # frontend, config, arming, billing, operator, operator_cli, plugins, policy_runner, safe_park, vision*
│   ├── robots/                     # registry, mock, evo_v4/ (backend, elevator, mapping, wrist_captures, schemas, fixtures)
│   ├── workspace/                  # build, setup, recipes, templates, contract_files, skill_library
│   └── dashboard/                  # Operator loopback web UI (server, sessions, telemetry, static/)
├── sdk/                            # Thin workspace SDK (deployed as workspace/api/)
│   └── runtime, evo, geometry, evo_kinematics, evo_wrist_capture, perception, mapping, base, sam, vision, policy_contract, check, trial
├── prompts/                        # Single source of truth for workspace AGENTS.md, blocks/, skills/
├── tasks/                          # Self-contained task packs (fold_towel/, map_room/, elevator/)
├── scripts/                        # Operator CLI entrypoints (rax, start_session.sh, configure_session.py, rax-operator, evo_health_check.py, ...)
├── docs/                           # Hardware, harness, SLAM/mapping, adaptation, and elevator guides
└── tests/                          # unit/ and integration/
```

## Strict two-CLI separation (agent vs. host operator)

- **Sandboxed agent CLIs (inside `<session>/agent-workspace` over `RAX_MCP_SOCKET`):** `python -m api.perception --help`, `python -m api.mapping --help`, `python -m api.vision --help`, `python -m api.check --help`, `python -m api.policy_contract --help`.
- **Host operator CLI (human-only on host):** `scripts/rax --help` (`rax/service/operator_cli.py`) composes `configure_session.py`, `start_session.sh`, `evo_health_check.py`, `rax-operator`, `sdk.check`, and `run_dashboard.sh`.

## Module dependency rules (enforced by CI)

```mermaid
flowchart TD
    Scripts["scripts/"] --> Rax["rax/ (Core Host Platform)"]
    Tasks["tasks/ (Task Plugins & Bundles)"] --> Rax
    Tasks --> Sdk["sdk/ (Thin Agent SDK)"]
    Rax --> Prompts["prompts/ (Single-Source Skills)"]
    Rax --> Sdk
    Sdk -. "RAX_MCP_SOCKET only" .-> Rax
    Rax -. "agent.sock + evo_capabilities" .-> Evo["Evo v4 (External)"]
```

- `rax/` must not statically import `tasks/` or `experiments/`.
- `sdk/` must not statically import `rax/`, `tasks/`, or `experiments/`.
- `prompts/` is the only source tree for workspace prompts, blocks, and skills.
