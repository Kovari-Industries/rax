# Evo tests

## Offline unit suite (CI)

Run from the repository root (no robot hardware or model credentials needed):

```bash
uv sync --locked --group test
.venv/bin/ruff check .
.venv/bin/ty check sdk
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= .venv/bin/python -m pytest -p xdist -n auto tests/unit -q -ra
.venv/bin/python scripts/check_markdown_links.py
```

The unit suite exercises the Evo v3 adapter (wrist RGB-D, `fixed_sim_joints`,
`joint_bounds`, lease recovery, priority/stop lanes), workspace generation and doc-sync
gates, `api.perception` / `api.check` / `api.vision` CLIs, `scripts/rax`, compiled
`PolicyBundle` sandboxing/replay, elevator primitives, and towel campaign plugins.

## Evo runtime integration (isolated simulation)

Start Evo's dedicated mock-actuator simulation profile (refuses to arm unless Evo reports
`simulated: true`; see [EVO_V3.md](../docs/EVO_V3.md)) and run:

```bash
EVO_AGENT_TEST_SOCKET=/tmp/evo-agent-simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/tmp/evo-agent-simulation-rax/sessions \
.venv/bin/python -m pytest tests/integration/test_evo_agent_runtime.py -q
```

Without these environment variables, pytest skips the integration checks. Results are
saved to `<test-session>/verification.json`. Optional destructive/restart cases require
explicit opt-in and running the specific pytest function:

| Case | Extra environment variable |
|---|---|
| Recorder loss during motion | `EVO_AGENT_TEST_RECORDER_PID=<pid>` |
| Request replay after restart | `EVO_AGENT_TEST_PREVIOUS_SESSION=<session_dir>` |
| Shutdown during motion | `EVO_AGENT_TEST_ALLOW_SHUTDOWN=1` |

For SAM integration against Evo's `test/rpc_fixture.py` peer, also set `EVO_SAM_TEST_STATE`
and run `.venv/bin/python -m pytest tests/integration/test_evo_sam_runtime.py -q`.
