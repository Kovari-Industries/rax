# Evo tests

## Offline unit suite (CI)

Run from the repository root (no robot hardware or model credentials needed):

```bash
uv sync --locked --group test
.venv/bin/ruff check .
.venv/bin/ty check sdk
.venv/bin/python scripts/ci/sync_evo_contract.py --check
.venv/bin/python scripts/ci/check_presets.py
.venv/bin/python scripts/ci/context_budget.py --max-mcp-bytes 3200
.venv/bin/python scripts/ci/semantic_check.py --fail-on medium
.venv/bin/python scripts/ci/run_evals.py
scripts/rax task check
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= .venv/bin/python -m pytest tests/unit -q -ra
.venv/bin/python scripts/ci/check_markdown_links.py
```

Covers the Evo v4 adapter (`fixed_sim_joints`, `joint_bounds`, `allowed_actions`, lease recovery, priority/stop lanes, room mapping, elevator), workspace generation and doc-sync gates, `api.tool` / `api.perception` / `api.mapping` / `api.check` / `api.vision` CLIs, `scripts/rax`, dashboard, OpenCode local inference and Bubblewrap isolation, compiled `PolicyBundle` sandboxing/replay, and towel campaign plugins.

To include the real OpenCode browser and resume fixture, run the following after `./scripts/setup.sh --opencode`. The fixture uses a deterministic loopback model and a synthetic MCP image with no hardware or provider credentials.

```bash
RAX_TEST_OPENCODE_BIN="$HOME/.local/bin/rax-opencode" .venv/bin/python -m pytest -q tests/unit/test_opencode.py
```

## Documentation checks

Run `.venv/bin/python scripts/ci/check_markdown_links.py` from the repository root after the locked install above. The same check runs for pull requests targeting `real/evo-v4` and pushes to that branch, including code-only changes. A repository rule must require the job if a failed check should block merging.

Each new `tasks/<task>/TASK.md` is discovered automatically, including local files before staging. Directories containing only helpers are valid. No task registry or CI edit is needed. Commit task inputs and references with the task. See the [workspace lifecycle](../docs/ARCHITECTURE.md#workspace-lifecycle).

The checker prepares temporary workspaces for each task with RGB-only and RGB-D configurations, including Neon with subscription quota alone and Neon with the optional API tool. Additional fixtures cover mock hardware, campaign modes, optional tools and resume. It uses real templates, SDK files, CLI parsers and frontend tool registration with offline backend data. It skips dependency installation inside each temporary workspace. No example runs against a robot.

Write examples so the checks can verify them.

- Use Markdown links for required files and skills. Resolve links in templates from the installed layout. Use inline code for concrete workspace inputs such as `references/goal_ideal.jpg`. Describe future outputs as outputs and use angle brackets for variable path components.
- Put complete commands on separate lines in shell fences. Give valid choices and numbers. Use `--help` for discovery. A bare subcommand named as a parenthetical alternative is checked for existence.
- Use Python fences for complete examples. The checker parses syntax, explicit SDK imports and literal tool names. Use the template conditions for optional skills and tools.
- Run the full unit suite for station facts, task constraints and negative validator tests. Review free-form instructions, dynamic imports, shell expansion, external station commands and physical assumptions manually. The checks cannot establish physical readiness or prove arbitrary prose consistent.

## Evo runtime integration (isolated simulation)

Start Evo's dedicated mock-actuator simulation profile (refuses to arm unless Evo reports `simulated: true`; see [EVO_V4.md](../docs/EVO_V4.md)) and run:

```bash
EVO_AGENT_TEST_SOCKET=/tmp/evo-agent-simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/tmp/evo-agent-simulation-rax/sessions \
.venv/bin/python -m pytest tests/integration/test_evo_agent_runtime.py -q
```

Without these environment variables, pytest skips integration checks. Results save to `<test-session>/verification.json`. Optional destructive/restart cases require explicit opt-in and running the specific pytest function:

| Case | Extra environment variable |
|---|---|
| Recorder loss during motion | `EVO_AGENT_TEST_RECORDER_PID=<pid>` |
| Request replay after restart | `EVO_AGENT_TEST_PREVIOUS_SESSION=<session_dir>` |
| Shutdown during motion | `EVO_AGENT_TEST_ALLOW_SHUTDOWN=1` |

For SAM integration against Evo's `test/rpc_fixture.py` peer, also set `EVO_SAM_TEST_STATE` and run `.venv/bin/python -m pytest tests/integration/test_evo_sam_runtime.py -q`.
