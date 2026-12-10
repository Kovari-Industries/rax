# Repository instructions

## Mandatory RAX paradigm

Robot-facing agents MUST act on the robot **only through the RAX tool interface** (`robot` MCP tools or workspace Python via `api.runtime.Context` over `RAX_MCP_SOCKET`) inside a session launched by `scripts/start_session.sh` or the `run` or `learn` subcommand of `scripts/rax`. Never bypass the harness.

- **Repo coding sessions (this checkout):** Edit platform code, skills, docs, and offline tests (`pytest`). Never drive or probe hardware, start `rax.service.frontend` manually, touch `RAX_MCP_SOCKET` / `~/.local/evo/agent/agent.sock` / ROS / CAN, invoke standalone CLIs against a live session, or couple code/tests to `/home/benson/evo_ws/src/evo`. Hand operators `scripts/configure_session.py` / `scripts/start_session.sh` (or `scripts/rax`) for robot runs.
- **Robot-facing agent sessions (`<session>/agent-workspace`):** Confined to the workspace; never access this checkout, `~/.local/evo`, `/run/evo`, systemd units, CAN/ROS, or operator credentials.
- **Operator controls (human on host):** Own physical Evo bring-up, `scripts/rax`, `scripts/rax-operator`, and session launch.

## Station profile & harness presets

- Backend `evo-v4` on `jetson-112` (Jetson Thor, Evo v4.3), default `rgb-only` observation profile (`--observation-profile rgbd` when registered depth is available). See [station hardware and limits](docs/EVO_V4.md#station-hardware).
- Harness presets live in `rax/service/config.py` (`sol` default; run `python scripts/configure_session.py --help` or see [Agent harnesses](docs/AGENT_HARNESSES.md#coding-agent-harness-models)).
- Contract updates copy static JSON schemas and fixtures into `rax/robots/evo_v4/` and test offline.

## Code-over-docs & CI gates

Prefer enforcing guards, limits, and diagnostics in code (`rax/`, `sdk/`, `tests/unit/`) over adding prose. The [documentation check](tests/README.md#documentation-checks) discovers every task pack automatically. `tests/unit/test_workspace.py`, `tests/unit/test_repo_layout.py`, and `scripts/check_markdown_links.py` deterministically verify layout/DAG rules, skill mounting/frontmatter/links, contract tool & CLI subcommand sync, preset sync, and sandbox confinement. For PRs touching `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`, also review the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.

## References

[Architecture](docs/ARCHITECTURE.md) · [Overview](README.md) · [Agent harnesses](docs/AGENT_HARNESSES.md) · [Evo v4 backend](docs/EVO_V4.md) · [jetson-112 SLAM & mapping](docs/JETSON_112_SLAM.md) · [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md) · [Workspace agent template](prompts/AGENTS.md)
