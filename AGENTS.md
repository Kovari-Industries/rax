# Repository instructions

## Mandatory RAX paradigm

The coding/agent interface MUST act on the robot **only through the RAX tool interface** (`robot` MCP tools and workspace Python calling `api.runtime.Context` over `RAX_MCP_SOCKET` inside a RAX-managed session). Never bypass the RAX harness.

```text
Host repo coding session  --> edits RAX platform code, skills, docs, and unit tests only
RAX-launched agent        --> runs in <session>/agent-workspace via scripts/start_session.sh,
                              acts on the robot ONLY through the RAX MCP / session socket
Human operator            --> starts/arms Evo, runs scripts/rax-operator, launches sessions
```

### Strict role boundaries

1. **Repo coding sessions (working in this checkout):**
   - Develop and test RAX services, harness code, skills, docs, and offline unit tests (`pytest`).
   - Do **not** drive or probe physical robot hardware from a host-privileged coding session.
   - Do **not** start `rax.service.frontend` manually to command the robot or run ad-hoc scripts against `RAX_MCP_SOCKET`, `~/.local/evo/agent/agent.sock`, ROS, or CAN from this checkout.
   - Do **not** bypass `scripts/start_session.sh` by invoking standalone `codex`, `agy`, or `claude` directly against a live robot session or editing active session workspaces/campaign ledgers from outside a managed session to execute trials.
   - When robot work is needed, hand the operator the `scripts/configure_session.py` / `scripts/start_session.sh` command so the robot-facing agent runs inside its sandboxed session.

2. **Robot-facing agent sessions (launched via `scripts/start_session.sh` or `scripts/rax run|learn`):**
   - Confined to `<session>/agent-workspace` (using the rendered `prompts/AGENTS.md`).
   - Must sense, preview, command, and record campaign state **exclusively** through the RAX tool interface (`robot` MCP server or workspace Python via `api.runtime.Context`).
   - Must never access this RAX checkout, Evo source/runtime directories (`~/.local/evo`, `/run/evo`), systemd units, CAN/ROS interfaces, or operator credentials.

3. **Operator controls (human on host):**
   - Physical Evo bring-up, `scripts/rax` (`run`, `learn`, `capture`, `digest`, `health`, `arm|disarm|status|requests|reply|ship`, `dashboard`), launching/resuming sessions via `scripts/start_session.sh`, and host maintenance stay separate from the coding interface.
   - Never couple RAX code, tests, or agent sessions to `/home/benson/evo_ws/src/evo` binaries or Bazel targets.

## Station profile

Use backend `evo-v4` for Kovari Evo v4.3 on `jetson-112` (Jetson Thor).
Use the default `rgb-only` workspace for its three Waveshare cameras.
Select `rgbd` when the station supplies registered depth.
For a contract update, copy the static JSON schemas and fixtures and test offline.
See the [station hardware and motion limits](docs/EVO_V4.md#station-hardware).

## Coding agent harness models

Use `scripts/configure_session.py` with one of the five supported harness presets:

| Preset (`--preset`) | CLI (`--cli`) | Model | Effort | Service tier |
|---|---|---|---|---|
| **`qwen` (default)** | `qwen` | `Qwen/Qwen3.5-4B` | `none` | Local TensorRT |
| **`sol`** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — |

## Skill wiring & PR review

- **Deterministic CI gate (`tests/unit/test_workspace.py`):** Verifies every `prompts/skills/**/SKILL.md` is mounted in at least one `Setup`, listed in `prompts/skills/README.md`, has valid YAML frontmatter (`name` matching folder + non-empty `description`), renders with `StrictUndefined`, has valid relative links, only references real `MCP_CONTRACT.json` tools and `sdk/` modules, and wires CLI skill discovery paths (`.agents/skills`, `.claude/skills`).
- **Semantic LLM review check (PRs touching `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`):** During code review, check for (1) code-vs-skill staleness when Python/tool behavior changes, (2) contradictions across `prompts/AGENTS.md` and skills, (3) clear frontmatter `description` triggers without context bloat, and (4) subtle sandbox/paradigm leaks (see `.github/PULL_REQUEST_TEMPLATE.md`).

## References

- [Architecture & intended repository layout](docs/ARCHITECTURE.md)
- [RAX overview and session launch](README.md)
- [Agent harnesses, sandbox confinement, and MCP setup](docs/AGENT_HARNESSES.md)
- [Evo v4 backend and operator arming](docs/EVO_V4.md)
- [Real-robot adaptation guide](docs/REAL_ROBOT_ADAPTATION.md)
- [Session workspace agent template](prompts/AGENTS.md)
