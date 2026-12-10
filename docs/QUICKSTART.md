# Evo v4 operator guide

For daily use, follow the [two-terminal quickstart](../README.md#quickstart-on-realevo-v4). Run these commands as the human operator on the Evo host. Replace example paths with your own paths.

## Prepare the host once

1. Use the `real/evo-v4` checkout. Install Git, uv and the agent CLI. Install Bubblewrap for compiled policies and harnesses that require it. For the default Sol preset, sign in with `codex login`. See [agent setup](AGENT_HARNESSES.md).
2. Configure the exclusive Evo agent profile. Set its trusted `session_root` to the RAX sessions directory (default `~/.local/share/rax/sessions`). If you set `RAX_ARTIFACT_ROOT`, use the same value in each host shell and set the trusted path to its `sessions` subdirectory. Keep artifacts outside the checkout and Evo runtime. Check [station setup](EVO_V4.md) and [hardware qualification](REAL_ROBOT_ADAPTATION.md).
3. In the repository root, install the locked dependencies. The test group includes Jinja2 for workspace templates.

```bash
uv sync --locked --group test
source .venv/bin/activate
./scripts/rax --help
```

The wrapper prefers `RAX_PYTHON`, then the checkout interpreter, then system Python. The launcher creates a separate environment in the agent workspace.

## Choose when to authorize motion

```mermaid
flowchart LR
    E[Start Evo] --> H[Check health]
    H --> R[Launch a managed session]
    R --> V[Review measured result]
    V --> D[Disarm and confirm stop]
    O[Operator] -->|Authorize the Evo run| R
```

Use the README sequence for supervised operation. To start with observation, omit `--supervised` from `evo up active`. Launch the session, then open a free host terminal in the same checkout and activate the host environment. Check `./scripts/rax status` for the intended binding. When ready, use `./scripts/rax arm` and follow the confirmation prompt. Permission applies to the bound Evo run.

If health fails, inspect `./scripts/rax health --json`. Check the profile and socket path. For a custom socket, use `health --socket PATH` and `run --control-socket PATH`. If motion is blocked or an action outcome is unknown, confirm the physical stop and resolve the Evo fault before another attempt.

## Navigation on jetson-112

Use `./scripts/rax run navigate --goal "Find the blue chair in this room"` for a search. Replace the goal with your mission. Use `./scripts/rax run map_room` for a map. Check the [station profile](JETSON_112_SLAM.md) before startup. The towel examples below require a separate manipulation station with grippers for physical execution.

## RAX commands

Prefix each entry with `./scripts/rax`. Use `run --help` and `learn --help` for this branch's presets and options.

| Command | Effect |
|---|---|
| `health` | Read backend, feedback and camera status. The optional `--supervised-motion` requests a physical hold. |
| `run fold_towel` | Start an interactive session from the task pack. Select a harness with `--preset`. |
| `learn fold_towel --trials 3` | Start bounded exploration. The default reset mode uses the operator. |
| `check ./bundle` | Check local code, geometry and policy metadata. Read the report for skipped checks. |
| `capture fold_towel --name setup --cameras base left_arm right_arm` | Save reference images under the task's references directory. Use a new label or `--output-dir`. |
| `digest /path/to/session` | Summarize available frames, results and telemetry in the target's digest directory. Also accepts a trial or policy run. |
| `status` | List recent sessions, permission state and open requests. |
| `arm 10` | Authorize the Evo run bound to the newest session for ten minutes after confirmation. Omit the duration for run-wide permission without a timer. |
| `disarm` | Revoke permission across sessions. Confirm the stop on Evo. |
| `requests` | List pending operator requests in time order. |
| `reply "done"` | Answer the oldest request. Check its session and complete the requested reset first. |
| `dashboard` | Start the local operator web interface. Open the printed address. |
| `ship` | Sweep finished sessions for archive transfer to the configured destination. The sweep can remove shipped local copies under disk pressure. Preview with `./scripts/rax-operator ship --dry-run`. |

## Start, resume and review

```bash
# Print the launch commands.
./scripts/rax run fold_towel --dry-run

# Build the workspace for inspection.
./scripts/rax run fold_towel --prepare-only

# Resume with the saved configuration and remaining time.
./scripts/rax run fold_towel --resume /path/to/operator-input.json
```

Use `--non-interactive` for unattended CLI input while the operator supervises the station. Use `--allow-network` only when the session needs network access. The low-level launch path is `scripts/configure_session.py` followed by `scripts/start_session.sh --config PATH`.

## Run a Python policy

Use a dedicated bundle directory. These examples permit observation and preview by default. For live policy motion, add `--policy-execute` to the run or learning command. Evo authorization and task checks still apply.

```bash
./scripts/rax check ./bundle
./scripts/rax run fold_towel --policy ./bundle
./scripts/rax learn fold_towel --trials 3 --mode revise-between --policy ./bundle
```

Revision uses a workspace copy of the bundle. Inspect the series summary and the trial digest before you reuse a revision. Inside the managed workspace, the agent uses the robot MCP tools or `api.runtime.Context` over the session socket. See [repository architecture](ARCHITECTURE.md).
