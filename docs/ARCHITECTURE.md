# RAX Architecture & Intended Repository Layout

This document codifies the architecture, module boundaries, Evo-decoupling contract, and repository layout of **RAX**. Structural boundaries are enforced in CI by `tests/unit/test_repo_layout.py`.

The `evo-v4` adapter serves Kovari Evo v4.3 on `jetson-112` (Jetson Thor).
Its three Waveshare cameras supply the default `rgb-only` workspace. The
`rgbd` workspace uses registered depth when available. The adapter checks
the robot identity at session open and routes hip motion through the same
lease as arm and carriage motion. See the [hardware and contract](EVO_V4.md).

## Core architectural principles

1. **Mandatory RAX paradigm (strict tool-interface boundary):**
   - Robot-facing agents run **only** inside a launcher-managed session workspace (`scripts/start_session.sh`) and act on the robot **exclusively** through the RAX tool interface (`robot` MCP tools or workspace Python calling `api.runtime.Context` over `RAX_MCP_SOCKET`).
   - Host repo development sessions edit platform code, prompts, tasks, docs, and offline tests; they never drive hardware directly or bypass the launcher.
   - Human operators own physical bring-up, `scripts/rax-operator arm|disarm|status|reply`, and session launch.

2. **Iterate on RAX without modifying Evo:**
   - Evo (`evo_agent_backend` on `agent.sock`) is slow to compile and is treated as a **stable, capability-negotiated hardware boundary** discovered via `evo_capabilities` and tested against `protocol_fixtures.json`.
   - New perception (RGB-D plane fitting, ECC visual change verification), task logic, host-side wrist RGB-D unification, Pixel-Code-Policy bundles, and host-side safe-park/watchdog hooks iterate purely in RAX Python with **zero Evo recompiles**.
   - The adapter validates requests against its packaged schemas. Live capabilities report which station sensors and optional services are available.
   - **Never couple RAX code, tests, or agent sessions to `/home/benson/evo_ws/src/evo` paths, binaries, or Bazel targets.** Everything communicates strictly over `RAX_MCP_SOCKET` (agent) or read-only `agent.sock` + host wrist captures (operator). If Evo's pure-NumPy `evo_vision` library is ever reused in RAX later, package and consume it as a standalone Python wheel.

3. **AMP1 thin harness + Pixel Code Policy compiled bundles:**
   - **Core platform (`rax/`) and workspace SDK (`sdk/`) are strictly task-agnostic** (inspired by AMP1, `arXiv:2611.09892`). Task campaigns, evaluators, guards, and task-specific helpers live inside self-contained task packs under `tasks/<task>/`.
   - **Dual execution modes:**
     - **Explore / Revise mode (AMP1-style):** A frontier coding agent (`qwen` default, `sol`, `astra`, `neon`, `opus`) interacts over MCP to diagnose scenes, test primitives, and synthesize/revise pure-code policies from structured failure bundles.
     - **Execute mode (Pixel-Code-Policy-style, `--run-policy`):** Runs a compiled, zero-magic-number policy bundle (`policy.py` + `fit.py` + `parameters.{json,npz}` + `structure.json` + offline `replay`) over `RAX_MCP_SOCKET` at CPU speed with no per-step LLM latency or motor thermal soak.

4. **Modern operational flexibility (no artificial paper-era caps):**
   - **Host memory:** Jetson Thor on `jetson-112` has 122 GiB of unified memory shared by the CPU and GPU.
   - **Configurable network access:** Sandbox network access is configurable per session (`allow_network`), allowing online documentation/research lookup when permitted by the operator while keeping private host sockets, Evo internals, and credentials strictly isolated.
   - **Configurable agent-in-the-loop limits:** Time, model-call, pause, thermal, and trial/cycle budgets are operator/campaign-configurable rather than hardcoded in core launcher logic.
   - **Latest frontier models supported across tasks & campaigns:**
     - **`qwen` (default)** uses Qwen3.5-4B on the Thor TensorRT runtime.
     - **`sol`:** `codex` · `gpt-6.2-sol` · `xhigh` · `ultrafast`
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
│   ├── service/                    # Trusted MCP frontend, config, arming, billing, operator, operator_cli, plugins, policy_runner, safe_park
│   ├── robots/                     # Robot backend adapters (registry, mock, evo_v4/ with host-side wrist_captures RGB-D)
│   ├── workspace/                  # Workspace builder, Jinja prompt renderer, recipes, skill_library
│   └── dashboard/                  # Operator web UI and telemetry
│
├── sdk/                            # Thin, task-agnostic agent workspace SDK (deployed as workspace/api/)
│   ├── runtime.py                  # Context / RAX_MCP_SOCKET client
│   ├── evo.py                      # Hip and body motion, preview, safe_park
│   ├── geometry.py                 # Frames and SE(3) transforms
│   ├── evo_kinematics.py           # Client-side FK/IK helpers (including tool orientation constraints)
│   ├── evo_wrist_capture.py        # EVR1 wrist snapshot decoding and trial journaling
│   ├── perception.py               # General RGB-D back-projection, RANSAC plane fit, ECC visual change verification
│   ├── policy_contract.py          # Pixel-Code-Policy bundle contract (PolicyBundle, load_policy, fit_bundle, replay_policy, failure bundles)
│   └── trial.py / base.py / sam.py / evo_table.py
│
├── prompts/                        # Single source of truth for agent prompts, blocks, and skills
│   ├── AGENTS.md                   # Workspace agent instructions Jinja template
│   ├── START_PROMPT.md
│   ├── blocks/                     # Reusable Jinja blocks (blocks.toml + partials)
│   └── skills/                     # Layered by axis: task/ (incl. in-context-action-learning), perception/ (incl. camera-inspection), control/, auto-research/
│
├── tasks/                          # Self-contained task packs (specs, references, campaign plugins, policies)
│   ├── fold_towel/                 # TASK.md, references/goal_ideal.jpg, plugin.py, campaign/guard/review/revision/sol/views
│   └── elevator/                   # Elevator button pressing helpers
│
├── scripts/                        # Thin operator CLI entrypoints (unified `scripts/rax`, `start_session.sh`, `configure_session.py`, `rax-operator`)
├── docs/                           # Architecture, hardware adaptation, harness, and primitive guides
└── tests/                          # unit/, integration/, goldens/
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

## Strict two-CLI separation (agent vs. host operator)

RAX enforces a strict split between the **sandboxed agent perception CLI** and the **human-only host operator CLI** (zero Evo recompiles; never shell out into `/home/benson/evo_ws/src/evo`):

1. **Agent-facing workspace CLI (`python -m api.perception ...`, backed by `sdk/perception.py`):**
   - Runs strictly inside `<session>/agent-workspace` over `RAX_MCP_SOCKET` (plus workspace-local cached `runtime/frames/`), emitting compact typed JSON:
     - `observe [--cameras base left_arm right_arm]` — capture a fresh observation and return compact camera metadata.
     - `project --obs <id> --camera <cam> --pixels u,v ...` — wrap `evo_pixel_to_position` with automatic fallback to `evo_camera_ray`.
     - `overlay --image <path> --calibration <json> --geometry <json> --output <path>` draws projected vertices, paths, plane grids, and pose axes. Use `--obs <id> --camera <cam> --links <links...>` for FK frames.
     - `plane-fit --obs <id> --camera <cam>` — RANSAC + SVD surface normal, height-to-surface, and MAD scatter.
     - `diff --before <obs1> --after <obs2> --camera <cam>` — ECC background-compensated RGB + depth change verification.
     - `sam --obs <id> --camera <cam> --prompt "..."` — synchronous wrapper over `evo_sam_segment` + `evo_sam_result`.

2. **Host operator CLI (`scripts/rax`, backed by `rax/service/operator_cli.py`, human-only on host):**
   - Composes `configure_session.py`, `start_session.sh`, `evo_health_check.py`, `evo_trial_views.py`, `rax-operator`, and `run_dashboard.sh`:
     - `scripts/rax run <task> [--preset qwen|sol|astra|neon|opus] [--policy <bundle>] [--allow-network] [--resume <cfg>]` — single task run in interactive AMP mode (default `qwen`) or zero-LLM-latency compiled Pixel-Code-Policy mode (`--policy`).
     - `scripts/rax learn <task> --trials N [--mode explore|revise-between] [--reset-mode auto|operator] [--preset ...] [--allow-network] [--max-trial-min M] [--thermal-trip-c C]` — bounded learning trial series; in `revise-between` mode runs trial -> safe-park to REST -> multimodal digest -> wakes coding agent between trials while motors cool to revise `policy.py`/`fit.py` and run offline `replay_policy`.
     - `scripts/rax capture <task> --name <label> [--cameras base left_arm right_arm]` — read-only host capture saved directly to `tasks/<task>/references/<label>.jpg` (+ `.meta.json`).
     - `scripts/rax digest <trial-or-session>` — unified offline multimodal review/failure digest combining head and wrist frames, a preview strip, and recorded joint telemetry. Registered depth enables the ECC change check.
     - `scripts/rax health`, `scripts/rax arm|disarm|status|requests|reply|ship`, `scripts/rax dashboard`.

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

- `rax/` **must not** import from `tasks/` or `experiments/`.
- `sdk/` **must not** import from `rax/` (host internals), `tasks/`, or `experiments/`.
- `prompts/` is the **only** source tree for workspace prompts, blocks, and skills (no duplicate `skills/` vs `agent_skills/` trees).
- Robot-specific hardware drivers live under `rax/robots/<robot>/` and expose capabilities dynamically without requiring coordinated Evo rebuilds.
