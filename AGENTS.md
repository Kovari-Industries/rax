# Repository instructions

## Mandatory RAX paradigm

Robot-facing agents MUST act on the robot **only through the RAX tool interface** (`robot` MCP tools or workspace Python via `api.runtime.Context` over `RAX_MCP_SOCKET`) inside a session launched by `scripts/rax` (`run`, `learn`, or `start`). Never bypass the harness.

- **Repo coding sessions (this checkout):** Edit platform code, skills, docs, and offline tests (`pytest`). Never drive or probe hardware, start `rax.service.frontend` manually, touch `RAX_MCP_SOCKET` / `~/.local/evo/agent/agent.sock` / ROS / CAN, invoke standalone CLIs against a live session, or couple code/tests to `/home/benson/evo_ws/src/evo`. Hand operators `scripts/rax` commands for robot runs.
- **Robot-facing agent sessions (`<session>/agent-workspace`):** Confined to the workspace; never access this checkout, `~/.local/evo`, `/run/evo`, systemd units, CAN/ROS, or operator credentials.
- **Operator controls (human on host):** Own physical Evo bring-up, `scripts/rax`, and session launch.

## Station profile & harness presets

- Backend `evo-v4` on the Evo host, default `rgb-only` observation profile (`--observation-profile rgbd` when registered depth is available). See [station hardware and limits](docs/EVO_V4.md#station-hardware).
- Harness presets live in [rax/service/harnesses.toml](rax/service/harnesses.toml) (`sol` default; run `scripts/rax configure --help` or see [Agent harnesses](docs/AGENT_HARNESSES.md#coding-agent-harness-models)).
- Contract updates copy static JSON schemas and fixtures into `rax/robots/evo_v4/` and test offline.

## Code-over-docs, policy hygiene & CI gates

- Prefer enforcing guards, limits, and diagnostics in code (`rax/`, `sdk/`, `tests/unit/`) over adding prose; see [Repo maintenance](docs/REPO_MAINTENANCE.md) for cross-repo promotion, refactoring, and pruning workflows.
- Ask explicitly before adding backwards-compatibility shims. Keep `evo` agent-agnostic (promote only composable, controller-rate primitives — never task-specific heuristics), and sync Evo contracts strictly as static JSON schemas/fixtures (`scripts/ci/sync_evo_contract.py --check`).
- Keep the eager MCP tool surface compact (`scripts/ci/context_budget.py --max-mcp-bytes 3200`) and avoid hardcoded magic numbers, one-run `base_link` poses, hardcoded pixel crops, or open-loop replay in policies and skills (enforced statically by `sdk/policy_contract.py`, `sdk/check.py`, and `skill_library_merge`).
- The [documentation check](tests/README.md#documentation-checks) discovers every task pack automatically. `tests/unit/test_workspace.py`, `tests/unit/test_repo_layout.py`, `scripts/ci/check_markdown_links.py`, `scripts/ci/semantic_check.py`, and `scripts/ci/run_evals.py` deterministically verify layout/DAG rules, skill mounting/frontmatter/dependencies/links, contract tool & CLI subcommand sync, preset sync, semantic hygiene, behavioral/metamorphic evals, and sandbox confinement. For PRs touching `prompts/`, `sdk/`, `rax/robots/`, or `tasks/`, also review the checklist in `.github/PULL_REQUEST_TEMPLATE.md`.

## References

[Architecture](docs/ARCHITECTURE.md) · [Overview](README.md) · [Repo maintenance](docs/REPO_MAINTENANCE.md) · [Agent harnesses](docs/AGENT_HARNESSES.md) · [Evo v4 backend](docs/EVO_V4.md) · [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md) · [Workspace agent template](prompts/AGENTS.md)
