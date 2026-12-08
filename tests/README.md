# Evo tests

Run the offline unit suite from the repository root. Use a Python environment
with the test dependencies installed.

```bash
python -m pip install -r .github/requirements-tests.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= python -m pytest tests/unit -q -ra
```

The suite uses temporary session directories, fake model responses, and local
TCP and Unix sockets. It exercises the Evo adapter (including host-side unified
optional wrist RGB-D and `evo_pixel_to_position`), the generated workspace and promoted
skills, the agent perception CLI (`api.perception`), the host operator CLI
(`scripts/rax`), Pixel-Code-Policy bundles (`sdk.policy_contract`), elevator
primitives, towel campaign/guard/review plugins, and stop requests during
blocked calls. It needs no robot or model credentials.

The v4 suite checks the robot identity at session open. It exercises the SDK
and sends all 13 PR 2 action fixtures through preview and owned dispatch.
Both RGB-only and RGB-D workspaces render offline.

GitHub Actions runs the same suite on pushes to `real/evo-v4` and pull requests
that target that branch.

## Evo runtime integration

The Evo complete-path check requires the dedicated mock runtime described in
[EVO_V4.md](../docs/EVO_V4.md). It checks the runtime's simulation flag before it arms a test session.
Run it with the isolated socket and session root:

```bash
EVO_AGENT_TEST_SOCKET=/tmp/evo-agent-simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/tmp/evo-agent-simulation-rax/sessions \
python -m pytest tests/integration/test_evo_agent_runtime.py -q
```

The complete-path check also sends cancel and hold through the RAX frontend
socket while an observation is pending, for both base and coordinated arm actions. The action must reach a measured stop
before that observation is released. Unit socket tests cover blocked model work
and image writes; ordinary backend calls remain serialized.

The same test runs a crumpled-to-pile Python program through the frontend socket,
with a reachable half-fold and deterministic perception fixtures. The native
model, bridge, and mock controllers execute every command. The fixture does not
simulate cloth mechanics or supply physical cloth evidence. Separate unit tests
cover two-axis fold patterns, failed handovers, uncertain packet layers and support,
stale geometry, calibration refusal, and the unfold attempt budget. Pair rotation
has a constant-span regression in Evo. Recorder failure also clears retained grips.

The check saves measured results in the test session's `verification.json`.
Without these environment variables, pytest skips this check.

The remaining Evo integration cases require an explicit operator selection:

| Test | Extra setting |
|---|---|
| Recorder loss during motion | `EVO_AGENT_TEST_RECORDER_PID` names this mock runtime's recorder |
| Request replay after restart | `EVO_AGENT_TEST_PREVIOUS_SESSION` names a completed test session |
| Shutdown during motion | `EVO_AGENT_TEST_ALLOW_SHUTDOWN=1` |

Run each selected case by its pytest function name. The recorder and shutdown
checks stop the selected mock process. They check the runtime identity before
sending a signal. Restart Evo before the replay check and before any later motion
check. Each case writes its measured result to the test session directory.

The SAM integration test uses the same isolated Evo runtime plus Evo's
`test/rpc_fixture.py` protocol peer. Set `EVO_SAM_TEST_STATE` to the peer's state
file and set the same socket and session-root variables. Run
`python -m pytest tests/integration/test_evo_sam_runtime.py -q`.
