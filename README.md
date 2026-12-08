# RAX for Kovari Evo v4

RAX runs sandboxed coding agents and compiled Python policies against Kovari Evo v4.3 (`evo-v4`) on `jetson-112` (Jetson Thor, 122 GiB unified memory). Sessions default to `rgb-only` (`--observation-profile rgbd` when registered depth is available). See [station hardware and limits](docs/EVO_V4.md#station-hardware) and [mandatory role boundaries](AGENTS.md).

```mermaid
flowchart LR
    A[Coding Agent CLI or Local Qwen] -->|MCP| B[RAX tool service]
    P[Workspace Python / Policy] -->|Session socket| B
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Arm / disarm run| C
```

## Host setup

1. Install your chosen agent CLI, Git, `uv`, Bubblewrap (`bwrap`, for compiled policies and local Qwen / Claude sandboxes), and Python with Jinja2, NumPy, and Pillow. Set `RAX_PYTHON` if the service interpreter differs from `python3`.
2. Start Evo's exclusive agent profile with `session_root` set to `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, kept outside this checkout and Evo's private runtime).
3. Authenticate your CLI (see [Agent harnesses](docs/AGENT_HARNESSES.md)) and run `scripts/rax health` before arming.

## Start a session

Run from this checkout on the Evo host (see `scripts/rax --help`, `scripts/configure_session.py --help`, and [Model options](docs/AGENT_HARNESSES.md#coding-agent-harness-models)):

```bash
scripts/rax health                                              # read-only Evo, camera & mapping check
scripts/rax run fold_towel                                      # interactive AMP mode (default preset: sol)
scripts/rax run map_room --robot evo-v4                         # autonomous room mapping (opt-in mapping profile)
scripts/rax learn fold_towel --trials 10 --mode revise-between --policy <bundle> --allow-network
scripts/rax capture fold_towel --name goal_ideal --cameras base left_arm right_arm
scripts/rax digest <trial-or-session>
scripts/rax arm | disarm | status | requests | reply | ship | dashboard

# Or configure and launch directly:
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v4 --task fold_towel --task-file tasks/fold_towel/TASK.md)
bash scripts/start_session.sh --config "$session_config"
```

- **Launcher flags:** `--prepare-only` builds the workspace without launching; `--non-interactive` runs headless; `--resume` continues with remaining budget and refreshes skills/harness.
- **Compiled policies (`--run-policy`):** Place bundle files in a dedicated subdirectory (enforced by `python -m api.check` / `python -m api.policy_contract check --help`). Frontend defaults to read-only preview; pass `--policy-execute` for live motion. `learn --mode revise-between` copies the bundle into `agent-workspace/learn-policy` for iterative offline revision.
- **Workspace CLIs (inside `<session>/agent-workspace`):** `python -m api.perception --help`, `python -m api.mapping --help`, `python -m api.vision --help`, `python -m api.check --help`, `python -m api.policy_contract --help`.
- **Vision staging:** Run `python3 scripts/stage_vision_models.py --benchmark-only` on the staging host to refresh measured latencies in the workspace menu.

## Operator controls & environment

Run operator commands in a second terminal with the same `RAX_ARTIFACT_ROOT` (ordinary Evo startup allows observation; `arm` enables the bound Evo backend run, `disarm` revokes across all sessions, `reply` answers `request_operator`, and `dashboard` opens the loopback web UI). See [Evo v4 backend](docs/EVO_V4.md).

| Environment variable | Use |
|---|---|
| `EVO_AGENT_SOCKET` | Dashboard telemetry socket (default `~/.local/evo/agent/agent.sock`) |
| `RAX_PYTHON` / `RAX_AGENT_PYTHON` | Host service Python / optional base interpreter for session `.venv` |
| `RAX_ARTIFACT_ROOT` | Session and artifact root (default `~/.local/share/rax`) |
| `RAX_PROTECTED_PATHS` | Colon-separated extra host paths hidden from the Claude sandbox |
| `RAX_SKILL_LIBRARY` | Override skill library directory (default `$RAX_ARTIFACT_ROOT/skill-library/evo-v4/`) |
| `RAX_SHIP_DEST` | Optional `host:/dir` archive destination (`scripts/rax ship --dry-run`) |

## Guides

| Topic | Guide |
|---|---|
| Repository layout, dependency DAG, and CLI split | [Architecture](docs/ARCHITECTURE.md) |
| Bring-up, calibration, and physical qualification | [Adapt RAX to Evo v4](docs/REAL_ROBOT_ADAPTATION.md) |
| CLI sign-in, presets, Bubblewrap, and sandbox setup | [Agent harnesses](docs/AGENT_HARNESSES.md) |
| Evo v4 hardware, tool contract, SAM, and Gemini | [Evo v4 backend](docs/EVO_V4.md) |
| Live room mapping and offline `evo_slam` workflow | [jetson-112 SLAM & mapping](docs/JETSON_112_SLAM.md) |
| Elevator perception and measured base control | [Elevator primitives](docs/evo/ELEVATOR_PRIMITIVES.md) |
| Agent workspace skills | [Agent skills](prompts/skills/README.md) |
| Offline unit tests and Evo simulation integration | [Test guide](tests/README.md) |

## License and citation

Licensed under [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).

```bibtex
@article{huang2026scaling,
  title={Scaling Online Exploration for Robot Agents},
  author={Huang, Runhan and Zhang, Xiangcheng and Chen, Haoyu and Li, Yitong and Wang, Yen-Jen and Lyu, Bohan and Ye, Haotian and Hong, Chuye and Wang, Yixuan and Su, Chloe and others},
  journal={arXiv preprint arXiv:2610.22496},
  year={2026}
}
```
