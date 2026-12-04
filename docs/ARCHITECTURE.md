# RAX Architecture & Intended Repository Layout

This document codifies the architecture, module boundaries, Evo-decoupling contract, and repository layout of **RAX**. Structural boundaries are enforced in CI by `tests/unit/test_repo_layout.py`.

## Core architectural principles

1. **Mandatory RAX paradigm (strict tool-interface boundary):**
   - Robot-facing agents run **only** inside a launcher-managed session workspace (`scripts/start_session.sh`) and act on the robot **exclusively** through the RAX tool interface (`robot` MCP tools or workspace Python calling `api.runtime.Context` over `RAX_MCP_SOCKET`).
   - Host repo development sessions edit platform code, prompts, tasks, docs, and offline tests; they never drive hardware directly or bypass the launcher.
   - Human operators own physical bring-up, `scripts/rax-operator arm|disarm|status|reply`, and session launch.

2. **Iterate on RAX without modifying Evo:**
   - Evo (`evo_agent_backend` on `agent.sock`) is slow to compile and is treated as a **stable, capability-negotiated hardware boundary** discovered via `evo_capabilities` and tested against `protocol_fixtures.json`.
   - New perception (RGB-D plane fitting, ECC visual change verification), task logic, host-side wrist RGB-D unification, Pixel-Code-Policy bundles, and host-side safe-park/watchdog hooks iterate purely in RAX Python with **zero Evo recompiles**.
   - Optional Evo RPC extensions are discovered dynamically at runtime with clean RAX-side fallbacks.

3. **AMP1 thin harness + Pixel Code Policy compiled bundles:**
   - **Core platform (`rax/`) and workspace SDK (`sdk/`) are strictly task-agnostic** (inspired by AMP1, `arXiv:2611.09892`). Task campaigns, evaluators, guards, and task-specific helpers live inside self-contained task packs under `tasks/<task>/`.
   - **Dual execution modes:**
     - **Explore / Revise mode (AMP1-style):** A frontier coding agent (`sol` default, `astra`, `neon`, `opus`) interacts over MCP to diagnose scenes, test primitives, and synthesize/revise pure-code policies from structured failure bundles.
     - **Execute mode (Pixel-Code-Policy-style, `--run-policy`):** Runs a compiled, zero-magic-number policy bundle (`policy.py` + `fit.py` + `parameters.{json,npz}` + `structure.json` + offline `replay`) over `RAX_MCP_SOCKET` at CPU speed with no per-step LLM latency or motor thermal soak.

4. **Modern operational flexibility (no artificial paper-era caps):**
   - **Host memory:** No artificial 16 GB RAM ceiling; policies and tools may use available host memory.
   - **Configurable network access:** Sandbox network access is configurable per session (`allow_network`), allowing online documentation/research lookup when permitted by the operator while keeping private host sockets, Evo internals, and credentials strictly isolated.
   - **Configurable agent-in-the-loop limits:** Time, model-call, pause, thermal, and trial/cycle budgets are operator/campaign-configurable rather than hardcoded in core launcher logic.
   - **Latest frontier models supported across tasks & campaigns:**
     - **`sol` (default):** `codex` · `gpt-6.2-sol` · `xhigh` · `ultrafast`
     - **`astra`:** `codex` · `gpt-6.2-astra` · `xhigh` · `fast`
     - **`neon`:** `agy` · `gemini-4-neon-high` · `high`
     - **`opus`:** `claude` · `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) · `xhigh`

## Intended repository layout

```text
rax/
├── AGENTS.md                       # Mandatory RAX paradigm, role boundaries, harness presets
├── README.md                       # Quickstart and overview
├── pyproject.toml / uv.lock        # Python dependencies and test group
├── pytest.ini                      # Unit test configuration (tests/unit)
│
├── rax/                            # Core task-agnostic host platform
│   ├── harness/                    # Unified launcher (launcher, session_launcher, mcp_bridge, environment, claude_relay, claude_login)
│   ├── service/                    # Trusted MCP frontend, config, arming, billing, operator, plugins, policy_runner, safe_park
│   ├── robots/                     # Robot backend adapters (registry, mock, evo_v3/ with host-side wrist_captures RGB-D)
│   ├── workspace/                  # Workspace builder, Jinja prompt renderer, recipes, skill_library
│   └── dashboard/                  # Operator web UI and telemetry
│
├── sdk/                            # Thin, task-agnostic agent workspace SDK (deployed as workspace/api/)
│   ├── runtime.py                  # Context / RAX_MCP_SOCKET client
│   ├── evo.py                      # Motion, preview, safe_park, FK/IK, dynamics, impedance client
│   ├── geometry.py                 # Frames and SE(3) transforms
│   ├── evo_kinematics.py           # Client-side FK/IK helpers (including tool orientation constraints)
│   ├── evo_wrist_capture.py        # EVR1 wrist snapshot decoding and trial journaling
│   ├── dynamics_impedance.py       # Gravity, stiffness, and offline dynamics audit helpers
│   ├── perception.py               # General RGB-D back-projection, RANSAC plane fit, ECC visual change verification
│   ├── policy_contract.py          # Pixel-Code-Policy bundle contract (PolicyBundle, load_policy, fit_bundle, replay_policy, failure bundles)
│   └── trial.py / base.py / sam.py / evo_table.py
│
├── prompts/                        # Single source of truth for agent prompts, blocks, and skills
│   ├── AGENTS.md                   # Workspace agent instructions Jinja template
│   ├── START_PROMPT.md
│   ├── blocks/                     # Reusable Jinja blocks (blocks.toml + partials)
│   ├── skills/                     # Layered by axis: task/, perception/, control/, auto-research/
│   └── reference_skills/           # Reference skills kept outside default workspace layering
│
├── tasks/                          # Self-contained task packs (specs, references, campaign plugins, helpers, policies)
│   ├── fold_towel/                 # TASK.md, references/goal_ideal.jpg, plugin.py, campaign/guard/views, helpers/, towel-pixel/
│   └── elevator/                   # Elevator button pressing helpers
│
├── scripts/                        # Thin operator CLI entrypoints
├── docs/                           # Architecture, hardware adaptation, harness, and primitive guides
├── experiments/                    # Quarantined R&D prototypes and offline experiment scripts
└── tests/                          # unit/, integration/, research/, goldens/
```

## Task-pack contract (`tasks/<task>/`)

Every task pack under `tasks/<task>/` is self-contained (task spec, reference visuals, optional campaign/guard plugin, task helpers, and compiled policy bundles) and explicitly supports **both** task classes:

1. **State-defined tasks** (e.g., `tasks/fold_towel/`):
   - Success is determined by the achieved end state rather than a hardcoded motion script.
   - Provides declarative terminal-state criteria in `TASK.md` plus terminal reference image(s) in `references/` (e.g., `references/goal_ideal.jpg` for the quarter-folded towel target, and optional `references/goal_min_pass.jpg`).
   - Leaves strategy selection (fold order, grasp sites, single-arm vs. bimanual sequence) to the RAX agent.

2. **Process-defined tasks** (e.g., spraying a countertop with a spray bottle and wiping it clean):
   - A final photo alone cannot distinguish completion from doing nothing, so completion requires verifying ordered intermediate physical events.
   - Provides milestone keyframe sequences in `references/` (e.g., `step1_spray.jpg`, `step2_wipe.jpg`, `goal.jpg`) together with ordered process-milestone predicates verified against intermediate observations, telemetry, and recordings (e.g., spray actuation & surface coverage -> wipe contact & sweep trajectory -> tool return), alongside optional terminal-state predicates.

When a session is configured from a task pack that includes `references/`, the workspace builder copies `references/` into `agent-workspace/references/` so the sandboxed agent can inspect reference targets directly without reading outside its workspace.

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

- `rax/` **must not** import from `tasks/` or `experiments/`.
- `sdk/` **must not** import from `rax/` (host internals), `tasks/`, or `experiments/`.
- `prompts/` is the **only** source tree for workspace prompts, blocks, and skills (no duplicate `skills/` vs `agent_skills/` trees).
- Robot-specific hardware drivers live under `rax/robots/<robot>/` and expose capabilities dynamically without requiring coordinated Evo rebuilds.
