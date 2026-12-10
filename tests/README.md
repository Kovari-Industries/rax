# Evo tests

## Offline unit suite (CI)

Run from the repository root (no robot hardware or model credentials needed):

```bash
uv sync --locked --group test
.venv/bin/ruff check .
.venv/bin/ty check sdk
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= python3 -m pytest tests/unit -q -ra
python3 scripts/check_markdown_links.py
```

Covers the Evo v4 adapter (`fixed_sim_joints`, `joint_bounds`, `allowed_actions`, lease recovery, priority/stop lanes, room mapping, elevator), workspace generation and doc-sync gates, `api.perception` / `api.mapping` / `api.check` / `api.vision` CLIs, `scripts/rax`, dashboard, local Qwen / Bubblewrap sandbox, compiled `PolicyBundle` sandboxing/replay, and towel campaign plugins.

## Evo runtime integration (isolated simulation)

Start Evo's dedicated mock-actuator simulation profile (refuses to arm unless Evo reports `simulated: true`; see [EVO_V4.md](../docs/EVO_V4.md)) and run:

```bash
EVO_AGENT_TEST_SOCKET=/tmp/evo-agent-simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/tmp/evo-agent-simulation-rax/sessions \
python3 -m pytest tests/integration/test_evo_agent_runtime.py -q
```

Without these environment variables, pytest skips integration checks. Results save to `<test-session>/verification.json`. Optional destructive/restart cases require explicit opt-in and running the specific pytest function:

| Case | Extra environment variable |
|---|---|
| Recorder loss during motion | `EVO_AGENT_TEST_RECORDER_PID=<pid>` |
| Request replay after restart | `EVO_AGENT_TEST_PREVIOUS_SESSION=<session_dir>` |
| Shutdown during motion | `EVO_AGENT_TEST_ALLOW_SHUTDOWN=1` |

For SAM integration against Evo's `test/rpc_fixture.py` peer, also set `EVO_SAM_TEST_STATE` and run `python3 -m pytest tests/integration/test_evo_sam_runtime.py -q`.
