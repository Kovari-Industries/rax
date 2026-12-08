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

1. **Repo coding sessions (this checkout):**
   - Edit and test RAX platform code, skills, docs, and offline unit tests (`pytest`).
   - Do **not** drive or probe physical hardware, start `rax.service.frontend` manually to command the robot, touch `RAX_MCP_SOCKET` / `~/.local/evo/agent/agent.sock` / ROS / CAN, or bypass `scripts/start_session.sh` by running `codex`/`agy`/`claude` against live sessions.
   - When robot work is needed, hand the operator the `scripts/rax` or `scripts/configure_session.py` + `scripts/start_session.sh` command.

2. **Robot-facing agent sessions (`scripts/start_session.sh` or `scripts/rax run|learn`):**
   - Confined to `<session>/agent-workspace` (rendered from `prompts/AGENTS.md`); act exclusively over `robot` MCP / `RAX_MCP_SOCKET`.
   - Never access this checkout, Evo directories (`~/.local/evo`, `/run/evo`), systemd units, CAN/ROS, or operator credentials.

3. **Operator controls (human on host):**
   - Physical Evo bring-up, `scripts/rax` (`--help`), session launch/resume, and host maintenance stay separate from the coding interface.
   - Never couple RAX code, tests, or agent sessions to `/home/benson/evo_ws/src/evo` binaries or Bazel targets (enforced by `tests/unit/test_repo_layout.py`).

## Coding agent harnesses & CI gates

- **Presets:** Defined in `rax/service/config.py` (`AGENT_HARNESS_PRESETS`; default `sol`). Run `python3 scripts/configure_session.py --help` or see [Agent harnesses](docs/AGENT_HARNESSES.md#coding-agent-harness-models).
- **Automated CI gates:** `tests/unit/test_repo_layout.py`, `tests/unit/test_workspace.py`, and `scripts/check_markdown_links.py` enforce module dependency boundaries, skill mounting/uniqueness/frontmatter, `prompts/skills/README.md` sync, real MCP tool / `api.*` CLI subcommand references, workspace sandbox confinement, zero stale legacy doc paths, preset-table sync, and Markdown links.
- **Semantic PR review:** When changing `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`, verify code-vs-skill semantics and cross-skill consistency (`.github/PULL_REQUEST_TEMPLATE.md`).

## References

- [Architecture & layout](docs/ARCHITECTURE.md) · [Overview & quickstart](README.md) · [Agent harnesses](docs/AGENT_HARNESSES.md)
- [Evo v3 backend](docs/EVO_V3.md) · [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md) · [Workspace prompt template](prompts/AGENTS.md)
