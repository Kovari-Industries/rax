# RAX architecture and workspace reference

Use this guide as the reference for repository structure, workspace generation, and CLI ownership. Structural and import-DAG rules are enforced in CI by `tests/unit/test_repo_layout.py` and `tests/unit/test_workspace.py`.

## Core principles

1. **Mandatory tool-interface boundary:** Robot-facing agents run only inside launcher-managed workspaces and talk to Evo exclusively via `robot` MCP tools or `api.runtime.Context` over `RAX_MCP_SOCKET` ([AGENTS.md](../AGENTS.md)).
2. **Evo decoupling:** Evo (`evo_agent_backend` on `agent.sock`) is a capability-negotiated boundary discovered via `evo_capabilities` and tested offline against `rax/robots/evo_v3/protocol_fixtures.json`. Never couple RAX code, tests, or workspaces to `/home/benson/evo_ws/src/evo`.
3. **Task-agnostic core + self-contained task packs:** Core platform (`rax/`) and agent SDK (`sdk/`) are task-agnostic (AMP1-style interactive explore/revise + Pixel-Code-Policy compiled policy bundles). Task packs live under `tasks/<task>/`; `tasks/<task>/references/` is copied into `agent-workspace/references/`.
4. **Configurable limits & presets:** Network access (`allow_network`), session/trial/thermal budgets (`agent_limits`), and harness presets ([harnesses.toml](../rax/service/harnesses.toml), `sol` default; [Agent harnesses](AGENT_HARNESSES.md#coding-agent-harness-models)) are operator-configured rather than hardcoded.

## Repository layout

```text
rax/
├── AGENTS.md / README.md           # Role boundaries, quickstart, guide index
├── pyproject.toml / uv.lock        # Python dependencies and test group
├── rax/                            # Core task-agnostic host platform
│   ├── harness/                    # session launch, local model relay, MCP bridge, policy sandbox and its runner
│   ├── service/                    # session ownership, harnesses & configuration, requests, MCP transport and dispatch, plugins, Gemini
│   ├── robots/                     # backend registry, mock adapter, Evo v3 adapter and checked-in contracts
│   ├── operator/                   # host CLI, configure, run/learn workflows, captures, digests, health, controls, arming, shipping
│   ├── vision/                     # static tool schemas, model discovery, worker client, TensorRT inference
│   ├── workspace_files.py          # confined file reads and writes shared by vision and robot adapters
│   ├── workspace/                  # build, setup, recipes, templates, contract_files, skill_library
│   └── dashboard/                  # Operator loopback web UI (server, sessions, telemetry, static/)
├── sdk/                            # Thin workspace SDK (deployed as workspace/api/)
│   └── runtime, tool, evo, geometry, evo_table, evo_wrist_capture, perception/, dynamics_impedance, base, vision, policy_contract, check, trial
├── prompts/                        # Single source of truth for workspace AGENTS.md, blocks/, skills/
├── tasks/                          # Task packs (fold_towel/) and helpers (elevator/)
├── evals/                          # Behavioral, composition, metamorphic, and regression evaluations
├── scripts/                        # User entrypoints (rax, setup.sh) plus models/, tools/, and ci/ subdirectories
├── docs/                           # Hardware and harness guides, qualification procedures
└── tests/                          # unit/ and integration/
```

The [frontend](../rax/service/frontend.py) constructs one session and backend. Both MCP transports use the [dispatcher](../rax/service/dispatch.py) for tool permissions, plugin hooks, and admission to stop, cancel, and wait operations. Agent requests for human help stay in `rax.service.requests`. Human-facing commands live in `rax.operator`.

The [Evo adapter](../rax/robots/evo_v3/backend.py) routes actions and enforces exclusion between native and elevator motion. Its lease owns the session identity, heartbeat, and recovery checks. Elevator helpers can send RPCs or withdraw the lease when a stop is unverified. Robot adapters do not import host service or operator workflows.

The workspace builder reads the [static Evo contract](../rax/robots/evo_v3/contract.py), vision tool schemas, and staged model metadata. It can describe tools without importing the motion backend or starting a GPU worker. The live backend filters that contract against station capabilities.

## Workspace lifecycle

The launcher prepares `<session>/agent-workspace/` before the agent reads its startup prompt. Resolve paths in rendered instructions from that workspace. The repository and operator files stay outside the agent sandbox.

```mermaid
flowchart LR
    Templates[Prompts and SDK] --> Builder[Workspace builder]
    Config[Saved configuration] --> Builder
    Config --> Launcher[Session launcher]
    Pack[Task text and references] --> Launcher
    Builder --> Workspace[Agent workspace]
    Launcher --> Workspace
    Library[Persistent library] -->|Session clone| Workspace
    Workspace -->|Reviewed skill merge| Library
```

| Workspace path | Source and availability | Resume behavior |
|---|---|---|
| `AGENTS.md`, `START_PROMPT.md` | Rendered prompt templates | Refreshed |
| `CLAUDE.md` | Claude entry point | Refreshed for Claude |
| `.agents/skills/` | Selected [skill layers](../prompts/skills/README.md) flattened by name | Refreshed |
| `api/` | Copy of the SDK plus any hash-checked planning helpers declared by the task policy in `structure.planning_sources` under `api/task_planner/` | Refreshed |
| `MCP_SESSION.md`, `MCP_CONTRACT.json` | [Generated summaries](../rax/workspace/contract_files.py) of configured tools, observation profile and joint restrictions | Regenerated |
| `TASK.md` | Launcher writes the saved task description, including any mission goal | Retained |
| `references/` | Copied from the task pack when available | Retained |
| `skill-library/INDEX.md` | Session clone of the robot library | Session branch retained, upstream reference refreshed |
| `memory/`, `code/`, `output/`, `runtime/frames/` | Launcher creates directories. Notes, programs and captures appear during work. | Retained |

The live MCP schemas define arguments. Check current capabilities, status, and permissions before relying on a tool. Registration alone cannot establish availability.

A new session starts with its own memory. Publish reusable skills through the library for other sessions. The operator can inspect build provenance in the session's `workspace-manifest.json`.

## CLI ownership

- **Sandboxed agent CLIs (inside `<session>/agent-workspace` over `RAX_MCP_SOCKET`):** `python -m api.tool --help`, `python -m api.perception --help`, `python -m api.vision --help`, `python -m api.check --help`, `python -m api.policy_contract --help`.
- **Host operator CLI (human-only on host):** `scripts/rax --help` (`rax/operator/cli.py`) provides `run`, `learn`, `configure`, `start`, `capture`, `digest`, `health`, `check`, `task`, `arm`/`disarm`/`status`/`requests`/`reply`/`ship`, and `dashboard`.

Use **run** for a single mission and **learn** for bounded trials. Both are subcommands of `scripts/rax` and load the task pack by default. Use **configure** (`scripts/rax configure`) to save advanced settings, then **start** (`scripts/rax start`) with the printed path. When configuring directly, supply the task file or text explicitly. See the [quickstart](../README.md#operator-cli--launch-options) and [provider examples](AGENT_HARNESSES.md).

Each cell shows whether the option takes a value, acts as a flag, or is unavailable (—). The checker compares these columns with the public parsers. Use each command's help for accepted values.

| Option | Run | Learn | Configure | Start | When to use it |
|---|---|---|---|---|---|
| `--preset` | value | value | value | — | Select a harness preset (default sol). |
| `--policy` | value | value | — | — | Supply a bundle directory or policy.json for a run or revision series. |
| `--seed-policy` | value | — | — | value | Copy a starting PolicyBundle into `agent-workspace/code/<task>_policy/` for live in-episode agent handoff. |
| `--policy-execute` | flag | flag | — | flag | Permit policy motion after normal authorization. Default is preview. |
| `--observe-only` | flag | flag | — | flag | Permit only the installed wrist viewing path for one fold_towel episode, then capture RGB-D and preview reach. |
| `--policy-episodes` | value | — | — | value | Set the episode count (default 1). |
| `--allow-network` | flag | flag | flag | — | Allow network access for harnesses that support it. |
| `--resume` | value | — | — | flag | Run takes the saved configuration path. Start takes this switch alongside --config. |
| `--task-file` | value | value | value | — | Read Markdown from a file instead of the built-in description. |
| `--task-text` | value | value | value | — | Supply one-off task text instead of a file. |
| `--goal` | value | value | value | — | Prepend the mission to the description. |
| `--robot` | value | value | value | — | Select the backend (default evo-v3). |
| `--control-socket` | value | value | value | — | Specify the absolute host socket path for a custom station. |
| `--backend-options` | value | value | value | — | Read backend settings from a JSON file. |
| `--task-plugin` | value | value | value | — | Load a host plugin by module and class. |
| `--observation-profile` | value | value | value | — | Select rgbd (Evo v3 default) or rgb-only. |
| `--session-hours` | value | value | value | — | Set the session budget in hours (default 4). |
| `--non-interactive` | flag | flag | — | flag | Start without a terminal UI. |
| `--prepare-only` | flag | — | — | flag | Build a workspace for inspection. |
| `--exec-prompt` | value | — | — | value | Supply a custom non-interactive launch prompt. |
| `--dry-run` | flag | flag | — | — | Print commands for review. |
| `--codex-auto-compact-tokens` | value | value | value | — | Override the token threshold. Zero uses the CLI default. |
| `--trials` | — | value | — | — | Required number of learning trials. |
| `--mode` | — | value | — | — | Choose explore (default) or revise-between with a policy. |
| `--reset-mode` | — | value | — | — | Choose operator (default) or auto resets. |
| `--max-trial-min` | — | value | — | — | Limit active minutes per trial. |
| `--thermal-trip-c` | — | value | — | — | Set a temperature threshold in Celsius for a custom monitored task plugin. |
| `--rest-targets` | — | value | — | — | Supply a JSON joint pose for parking between trials. |
| `--stop-on-success` | — | flag | — | — | End the series on success. |
| `--always-revise` | — | flag | — | — | Run between-trial revision after every trial (< `--trials`), even when `ok=True`. |
| `--task` | — | — | value | — | Required task ID. Run and learn take it positionally. |
| `--cli` | — | — | value | value | Select the agent executable when configuring or launching. |
| `--agent-python` | — | — | value | — | Choose the base interpreter for the workspace environment. |
| `--agent-effort` | value | value | value | — | Save a reasoning effort override. |
| `--agent-model` | value | value | value | — | Save a model override. |
| `--local-model-port` | value | value | value | — | Select the local OpenCode inference server port. |
| `--agent-limits` | — | — | value | — | Supply budget settings as JSON or a file. |
| `--max-model-calls` | — | — | value | — | Set the request cap for the OpenCode local model relay (default 4000). |
| `--subagents` | — | — | value | — | Set the analysis agent limit (default 2). |
| `--config` | — | — | — | value | Required path to the saved operator configuration. |
| `--gemini-key-file` | — | — | — | value | Supply a host API key for the dollar-metered Gemini tool. Neon requires explicit opt-in. |
| `--gemini-provider` | — | — | — | value | Choose openrouter or google for the Gemini tool. |
| `--no-gemini` | — | — | — | flag | Omit the optional Gemini tool. |
| `--model` | — | — | — | value | Override the saved model at launch. |
| `--effort` | — | — | — | value | Override the saved reasoning effort at launch. |
| `--revision` | — | — | — | flag | Start a fresh read-only revision. |
| `--run-policy` | — | — | — | value | Launch a compiled bundle from a path with the saved configuration. |

### Offline revision checks

After an Evo policy revision, the host pairs the trial's observe frame with capture-time joints and measured FK. It checks the bundle and runs the revised code in a read-only Bubblewrap sandbox with no robot socket. A failed or inconclusive check ends the series. The learn summary reports the stop reason separately from trial completion and verified task success.

For physical revisions, set RAX_SHADOW_MODEL_CONFIG to an operator-owned JSON file. Supply absolute paths for agent_model_lib (the native Evo model library) and urdf. The optional packages and library_dirs arrays name robot package roots and shared-library directories. The optional allowed_collisions path points to the station's JSON list of link pairs. Use resources from the same robot configuration as the recording.

Replay a closed series without moving hardware by running the following command from the checkout.

```bash
.venv/bin/python scripts/tools/replay_learn_series.py /path/to/session tasks/fold_towel/policy
```

The command returns a nonzero exit status if any trial lacks aligned evidence, needs physical observation, or fails qualification. The replay assesses nominal feasibility. Actual pickup, hand clearance, and settled cloth require fresh observations during execution.

### Resume examples

Use the saved configuration path in both cases. The wrapper takes the task ID and a path after `--resume`. The lower-level launcher reads the path from `--config`. Choose one command.

```bash
scripts/rax run fold_towel --resume /path/to/operator-input.json
scripts/rax start --config /path/to/operator-input.json --resume
```

For a compiled bundle, use `scripts/rax run fold_towel --policy /path/to/bundle`. Use the [harness guide](AGENT_HARNESSES.md) for harness defaults and service tiers.

## Operator controls & environment

Run operator commands in a second terminal with the same `RAX_ARTIFACT_ROOT` (ordinary Evo startup allows observation; `scripts/rax arm` enables the bound Evo backend run, `scripts/rax disarm` revokes across all sessions, `scripts/rax reply` answers `request_operator`, and `scripts/rax dashboard` opens the loopback web UI). See [Evo v3 backend](EVO_V3.md).

| Environment variable | Use |
|---|---|
| `EVO_AGENT_SOCKET` | Dashboard telemetry socket (default `~/.local/evo/agent/agent.sock`) |
| `RAX_PYTHON` / `RAX_AGENT_PYTHON` | Host service Python / optional base interpreter for session `.venv` |
| `RAX_ARTIFACT_ROOT` | Session and artifact root (default `~/.local/share/rax`) |
| `RAX_PROTECTED_PATHS` | Colon-separated extra host paths hidden from the Claude sandbox |
| `RAX_SKILL_LIBRARY` | Override the library parent (default `$RAX_ARTIFACT_ROOT/skill-library/`). RAX appends the robot ID. |
| `RAX_SHIP_DEST` | Optional `host:/dir` archive destination (`scripts/rax ship --dry-run`) |

## Module dependency rules (enforced by CI)

```mermaid
flowchart TD
    Scripts["scripts/"] --> Rax["rax/ (Core Host Platform)"]
    Tasks["tasks/ (Task Plugins & Bundles)"] --> Rax
    Tasks --> Sdk["sdk/ (Thin Agent SDK)"]
    Rax --> Prompts["prompts/ (Single-Source Skills)"]
    Rax --> Sdk
    Sdk -. "RAX_MCP_SOCKET only" .-> Rax
    Rax -. "agent.sock + evo_capabilities" .-> Evo["Evo v3 (External)"]
```

- `rax/` must not statically import `tasks/`, `evals/`, or `experiments/`.
- `sdk/` must not statically import `rax/`, `tasks/`, `evals/`, or `experiments/`.
- `prompts/` is the only source tree for workspace prompts, blocks, and skills.
