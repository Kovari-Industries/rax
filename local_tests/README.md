# Evo tests

Run the offline unit suite from the repository root. Use a Python environment
with the test dependencies installed.

```bash
python -m pip install -r .github/requirements-tests.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH= python -m pytest local_tests/unit -q -ra
```

The suite uses temporary session directories, fake model responses, and local
TCP and Unix sockets. It exercises the Evo adapter (including RGB-D wrist depth
PNGs and `evo_pixel_to_position`), the generated workspace, cloth and elevator
primitives, the towel pixel policy, and stop requests during blocked calls. It
needs no robot or model credentials. It also checks the limits and stop checks
in the [historical Evo operator diagnostics](../operator_trials/README.md) with
synthetic feedback.

GitHub Actions runs the same suite on pushes to `real/evo-v3` and pull requests
that target that branch.

## Offline proprioception research tests

The standard suite checks the Python API and validates motion requests with the
RAX tool schemas. It does not require PyTorch, training data, or model weights.
The separate research suite checks the extractor, training code, and cached models.

```text
Standard Python environment  → local_tests/unit
Orin research environment    → local_tests/research + the standard ICL tests
```

[The pinned research packages](../experiments/icl_dynamics/requirements-orin.txt)
describe the tested Linux aarch64 environment with Python 3.13.15 and CUDA 13.0
PyTorch wheels. To restore it from a local directory of matching wheels, run the
following commands. Set `WHEELHOUSE` to that directory first.

```bash
uv venv --offline --python 3.13.15 .venv-icl
uv pip install --offline --no-index --find-links "$WHEELHOUSE" --no-deps \
  --python .venv-icl/bin/python -r experiments/icl_dynamics/requirements-orin.txt
```

The list includes transitive dependencies. The Seldon adapter imports the model
directly because its wrapper requires a different version of
`structured-data-models`. Supply the following model snapshots in the local
Hugging Face cache before running the research tests.

| Model repository | Cached revision used for verification |
|---|---|
| `nvidia/Kumo-Tabular` | `v1.0.1` at `3c3e10bbdb590ace29e7026847f92db3c603096d` and `main` at `c5893d418e162b9f841ae179dc767afefff73831` |
| `Neuralk-AI/seldon-mini` | `9d917b8184d61b70f7f7352a6cc57c25d33e9936` |
| `jingang/TabICL` | `4dcd344ece2c00be9e831fdd35bed57b5ad83e19` |

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-icl/bin/python -m pytest -q -ra \
  local_tests/research local_tests/unit/test_icl_*.py
```

The recorded-bank test uses the local Phase 1 and Phase 3 tables. Pytest
reports missing optional recordings and unavailable CUDA tests as skips.
Neither suite sends commands to a robot.

## Evo runtime integration

The Evo complete-path check requires the dedicated mock runtime described in
[EVO_V3.md](../EVO_V3.md). It checks the runtime's simulation flag before it arms a test session.
Run it with the isolated socket and session root:

```bash
EVO_AGENT_TEST_SOCKET=/tmp/evo-agent-simulation/agent/agent.sock \
EVO_AGENT_TEST_SESSION_ROOT=/tmp/evo-agent-simulation-rax/sessions \
python -m pytest local_tests/integration/test_evo_agent_runtime.py -q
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
`python -m pytest local_tests/integration/test_evo_sam_runtime.py -q`.
