# RAX for Kovari Evo v4

This branch runs RAX on Kovari Evo v4.3 (`evo-v4`) on `jetson-112`, a Jetson Thor
with 122 GiB of unified memory. Managed sessions can move the hybrid arms,
OpenArm grippers, hip, carriage, swerve base and neck. The three Waveshare cameras
(`base`, `left_arm`, `right_arm`) supply RGB, so sessions default to `rgb-only`.
Select `--observation-profile rgbd` for a station with registered depth. The four
base-shroud Orbbec cameras and three ME450 LiDARs await backend integration.
See the [station hardware and limits](docs/EVO_V4.md#station-hardware).

```mermaid
flowchart LR
    A[Codex CLI, Antigravity CLI, or Claude Code] -->|MCP| B[RAX tool service]
    P[Workspace Python] -->|Session socket| B
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Enable or disarm the Evo run| C
```

The launcher prepares the workspace, starts the host MCP service and records the session lifecycle. RAX logs tool calls. The managed Claude launcher
also runs a model relay. Evo owns motion, arming checks, action limits, and
measured stop results. For first use
on hardware, follow the [Evo v4 adaptation guide](docs/REAL_ROBOT_ADAPTATION.md).

## Mandatory RAX paradigm

The coding interface must interact with the robot **only through the RAX tool interface** (`robot` MCP tools and workspace Python calling `api.runtime.Context` over `RAX_MCP_SOCKET`) inside a session launched by `scripts/start_session.sh` (or `scripts/rax run|learn`).

- Do **not** command the robot directly from a host-privileged coding session in this checkout, start `rax.service.frontend` manually to bypass the launcher, contact Evo's private socket / ROS / CAN directly, or mix host administration with robot-agent control.
- Keep host/operator actions (Evo bring-up, `scripts/rax-operator arm|disarm`, launching sessions) strictly separate from the sandboxed robot agent. See [AGENTS.md](AGENTS.md) and [Agent harnesses](docs/AGENT_HARNESSES.md).

## Set up the host

1. Install your chosen CLI, Git, and Python with Jinja2, NumPy, and Pillow. Install
   Bubblewrap for compiled policies and the managed Claude Code launcher. Install `uv` on the host. Set
   `RAX_PYTHON` to the service interpreter if it differs from `python3`.
   RAX creates a locked workspace `.venv` for each new agent session.
2. Start the exclusive Evo agent profile. Set its trusted `session_root` to
   the RAX artifact root's `sessions` directory. The default artifact root is
   `~/.local/share/rax`. Keep it outside the checkout and Evo's private runtime directory.
   For Claude Code, set `RAX_PROTECTED_PATHS` to the absolute paths
   of additional robot software or services to hide. For Antigravity, apply the host sandbox settings before launch. See the
   [Evo configuration](docs/EVO_V4.md) for the socket and simulation settings.
3. Sign in with your chosen CLI. Claude Code uses the RAX host relay. Codex
   and Antigravity use their own sign-in. See the
   [harness and credential guide](docs/AGENT_HARNESSES.md).

## Start a session

Run these commands in the checkout on the Evo host. By default, RAX configures
**GPT-6.2 Sol (`xhigh`, `ultrafast`)** via Codex. Select another supported
coding-agent harness with `--preset {sol,astra,neon,opus}` (or `--cli` /
`--agent-model`). All harnesses launch through `scripts/start_session.sh`.

```bash
# Unified host operator CLI (recommended):
scripts/rax run fold_towel                                      # interactive AMP mode (--preset qwen default)
scripts/rax learn fold_towel --trials 10 --mode revise-between --policy <bundle> --allow-network
scripts/rax capture fold_towel --name goal_ideal --cameras base left_arm right_arm
scripts/rax digest <trial-or-session>
scripts/rax health
scripts/rax arm | disarm | status | requests | reply | ship | dashboard

# Or configure and launch directly:
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v4 --task fold_towel \
  --task-file tasks/fold_towel/TASK.md)
bash scripts/start_session.sh --config "$session_config"
```

Inside a launched session workspace, the sandboxed agent accesses robot perception over `RAX_MCP_SOCKET` via `python -m api.perception`
(`observe`, `project`, `overlay`, `plane-fit`, `diff`, `sam`). See
[Architecture](docs/ARCHITECTURE.md#strict-two-cli-separation-agent-vs-host-operator).

To inspect geometry on a saved frame, run the overlay command in the workspace.

```bash
python -m api.perception overlay --image frame.jpg --calibration camera.json \
  --geometry scene.json --output output/overlay.png
```

```text
3-D vertices → optional world-to-camera transform → calibrated pixels → annotated image
```

Supply `k` in the calibration JSON. Add `distortion` for a distorted pinhole image.
Geometry uses metres. Supply `t_cam_from_world` for world coordinates.
For a saved observation, use `--obs <id> --camera <camera>` in place of `--image`.
Set `"frame": "optical"` in the geometry JSON for camera coordinates or
`"frame": "base_link"` for robot coordinates. Add `--links left_palm right_palm`
to draw FK frames. For saved observations, the overlay uses the joint sample
from the selected camera capture, or the recorded observation state for older
files. The result gives the joint source, projected vertices, and visibility counts.

An operator can run `python3 scripts/stage_vision_models.py --benchmark-only` on the staging host.
This refreshes warm inference times and engine sizes in the staged manifest.
The workspace tool menu shows median inference time per image. `vision_status`
also reports the 95th percentile and the device I/O buffer size at warm-up.

### Compiled policies and repeated trials

Place the policy manifest, code, and data in a dedicated bundle directory.
Bubblewrap gives the policy read access to that directory and the session workspace.
It gives write access to the run output directory and private temporary storage.
The policy connects to the session MCP socket. The host must permit user namespaces.
Prepare a new session if an older workspace manifest lacks `python_base`.

In the workspace, run `python -m api.policy_contract check <bundle_dir>` for a
pre-flight report. Use `--capabilities caps.json` to check joint and workspace
margins against saved limits. Use `--live` to read limits from the managed session.
The checker reads Python source without importing the policy. Use a module-level
function for the entrypoint. A bundle module can also re-export that function
from a helper recorded in `source_hashes`. The checker reports an error when
it cannot determine the signature from source. Add `--lint` to include Ruff
and ty results. A missing lint tool appears as skipped.

The frontend permits observation and preview by default for compiled policies.
Use `--policy-execute` to permit motion under the usual operator and campaign checks.
For `learn --mode revise-between`, RAX copies the bundle to `agent-workspace/learn-policy`.
Each revision edits this copy. The series summary records its path.

```text
Prepare workspace → Run policy → Save receipt and evidence
                          ↑                │
                          └── Revise after failure, if another trial remains
```

The optional `--thermal-trip-c` limit requires a monitored towel station with a verified temperature source for the hybrid arms and grippers.
It can lower each joint's trip and restart thresholds. During a cooldown,
send one `evo_move_body` request with the configured rest targets.

For another Evo socket, add `--control-socket /absolute/path/to/agent.sock`.
The default observation profile on `jetson-112` is `rgb-only`.

### Coding agent harness models

| Preset (`--preset`) | CLI (`--cli`) | Model ID | Effort | Speed tier | Notes |
|---|---|---|---|---|---|
| **`qwen` (default)** | `qwen` | `Qwen/Qwen3.5-4B` | `none` | Local TensorRT | [Export on Thor](docs/AGENT_HARNESSES.md#local-qwen-on-thor) |
| **`sol`** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** | **Cloud coding-agent harness** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` | Codex with `--agent-model gpt-6.2-astra` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — | Antigravity CLI default |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — | Claude Code default |

*(The optional `gemini_generate` MCP tool uses Gemini 4 Neon separately from the
coding-agent harness.)* See [Model options](docs/AGENT_HARNESSES.md#coding-agent-harness-models).

### Codex CLI

Run `codex login` before launch. Check the generated workspace path at the
trust prompt. Open `/mcp` and check that `robot` is connected. The shell
profile grants workspace writes and disables network access. Use MCP for robot
calls. [Codex setup and permissions](docs/AGENT_HARNESSES.md#codex-cli)

### Antigravity CLI

Sign in with `agy`. Check **Sandbox Mode** and **Tool Permission** in
`/config` on the mock service before running a physical task. In `/mcp`,
check the connection to `robot`. The launcher writes the session log to
`agy.log`. [Sandbox settings](docs/AGENT_HARNESSES.md#sandbox-and-permissions)
· [Ubuntu AppArmor setup](docs/AGENT_HARNESSES.md#ubuntu-apparmor-setup-for-antigravity)

### Claude Code

Select `--cli claude` (or `--preset opus`) with `scripts/start_session.sh` or `scripts/rax` to use the host Messages relay.
[Claude credentials](docs/AGENT_HARNESSES.md#claude-code)

### Prepare, launch and resume

Use `--prepare-only` to inspect the workspace. Then run the same launch command
without that flag. Use `--non-interactive` for a headless run. After an actual
run stops, use `--resume` to continue with the remaining session time. The
launcher refreshes the harness and the library's `origin/main` on resume.

### Operator controls

Run the operator commands in another terminal with the same `RAX_ARTIFACT_ROOT`.
Ordinary Evo startup permits observation. If motion is needed, clear the
workspace and have a person at the emergency stop. After the adapter connects,
`arm` selects the most recently configured Evo v4 session. Check the printed
session ID before you confirm. Permission applies to its **Evo backend run**,
including later sessions on that run. A supervised Evo startup can grant this
permission at startup. See [Evo motion permission](docs/EVO_V4.md).

```bash
scripts/rax-operator status
scripts/rax-operator arm
scripts/rax-operator requests
scripts/rax-operator disarm
```

Use `disarm` to revoke motion permission across the sessions in this artifact
root. Check the measured stop on Evo. Use `scripts/rax-operator reply "done"`
to answer the oldest pending Evo request. To select a session, run
`bash scripts/run_dashboard.sh` and open the printed URL. The dashboard shows
the latest complete capture. If only partial captures exist, it shows the latest
one and lists the missing cameras. Look under `runtime/frames/` for registered
depth PNGs when a depth source is configured.

## Session data

The session directory holds the agent workspace, saved observations, and tool
logs. The managed Claude launcher also writes model logs. The agent uses
`evo_history` to retrieve recent captures from Evo. Evo manages the robot
recording. The RAX skill library is stored by
default under `~/.local/share/rax/skill-library/evo-v4/`.

| Environment variable | Use |
|---|---|
| `EVO_AGENT_SOCKET` | Socket for the dashboard’s live telemetry. The default is `~/.local/evo/agent/agent.sock`. For a custom session socket, select the same path here. |
| `RAX_PYTHON` | Python for the RAX tool service and host scripts |
| `RAX_AGENT_PYTHON` | Optional base interpreter for the session venv. The session's `--agent-python` takes precedence. |
| `RAX_PROTECTED_PATHS` | Additional paths hidden by the managed Claude launcher, separated by colons |
| `RAX_ARTIFACT_ROOT` | Session and artifact root. The default is `~/.local/share/rax`. |
| `RAX_SKILL_LIBRARY` | Override the skill library directory |
| `RAX_SHIP_DEST` | Destination for session archives in `host:/dir` form. Set it to enable shipping. |

Use `scripts/rax-operator ship --dry-run` to preview a manual shipping run.

## Guides and tests

| Topic | Guide |
|---|---|
| Intended repository layout, dependency DAG, and Evo decoupling | [Architecture](docs/ARCHITECTURE.md) |
| Bring-up, calibration, and physical qualification | [Adapt RAX to Evo v4](docs/REAL_ROBOT_ADAPTATION.md) |
| CLI sign-in, sandbox settings, and managed MCP setup | [Agent harnesses](docs/AGENT_HARNESSES.md) |
| Evo tools, simulation, and stops | [Evo v4 backend](docs/EVO_V4.md) |
| Towel folding declarative task spec | [Fold towel task](tasks/fold_towel/TASK.md) |
| Elevator perception and measured base control | [Elevator primitives](docs/evo/ELEVATOR_PRIMITIVES.md) |
| Agent workspace and skills | [Agent skills](prompts/skills/README.md) |
| Offline unit tests and Evo simulation integration | [Test guide](tests/README.md) |

## License and citation

RAX is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE).

```bibtex
@article{huang2026scaling,
  title={Scaling Online Exploration for Robot Agents},
  author={Huang, Runhan and Zhang, Xiangcheng and Chen, Haoyu and Li, Yitong and Wang, Yen-Jen and Lyu, Bohan and Ye, Haotian and Hong, Chuye and Wang, Yixuan and Su, Chloe and others},
  journal={arXiv preprint arXiv:2610.22496},
  year={2026}
}
```
