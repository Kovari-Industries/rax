# RAX for Kovari Evo v3

This branch runs RAX on Kovari Evo v3 (`--robot evo-v3`, default `--observation-profile rgbd`; `--observation-profile rgb-only` remains available). Agents and workspace Python programs interact with Evo **only** through the RAX MCP service / `RAX_MCP_SOCKET` inside a managed session; Evo owns motion, arming, limits, and measured stops. See [AGENTS.md](AGENTS.md) for the mandatory role boundaries and [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md) for first hardware bring-up.

```mermaid
flowchart LR
    A[Codex, Antigravity, or Claude Code] -->|MCP| B[RAX tool service]
    P[Workspace Python] -->|RAX_MCP_SOCKET| B
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Arm / disarm| C
```

## Host setup

1. Install your chosen agent CLI, Git, `uv`, Bubblewrap (`bwrap`, for compiled policies and managed Claude), and Python with Jinja2, NumPy, and Pillow. Set `RAX_PYTHON` if the service interpreter differs from `python3` (RAX builds a locked `.venv` per session workspace).
2. Start Evo's exclusive agent profile with `session_root` set to `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, outside this checkout and `~/.local/evo`).
3. Authenticate your CLI and configure host sandbox settings; see [Agent harnesses](docs/AGENT_HARNESSES.md).

## Start a session

Run from this checkout on the Evo host (see `scripts/rax --help`, `scripts/configure_session.py --help`, and [Model presets](docs/AGENT_HARNESSES.md#coding-agent-harness-models); default preset is `sol`):

```bash
# Unified host operator CLI (recommended):
scripts/rax run fold_towel                                      # interactive AMP mode
scripts/rax learn fold_towel --trials 10 --mode revise-between --policy <bundle> --allow-network
scripts/rax capture fold_towel --name goal_ideal --cameras base left_arm right_arm
scripts/rax digest <trial-or-session>
scripts/rax health
scripts/rax check <bundle-or-code>
scripts/rax arm | disarm | status | requests | reply | ship | dashboard

# Or configure and launch directly:
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v3 --task fold_towel --task-file tasks/fold_towel/TASK.md)
bash scripts/start_session.sh --config "$session_config"
```

Inside a session workspace, the sandboxed agent uses `python -m api.perception --help`, `python -m api.check --help`, and (when staged) `python -m api.vision --help` strictly over `RAX_MCP_SOCKET`.

### Launch modes & compiled policies

- **Prepare / headless / resume:** Pass `--prepare-only` to inspect the workspace before launch, `--non-interactive` (or `--exec-prompt`) for headless runs, and `--resume` to continue with remaining session time (refreshing harness files and skill-library `origin/main`).
- **Compiled policies (`--policy` / `--run-policy`):** Place `policy.json`, `policy.py`, `fit.py`, and data in a dedicated bundle directory; Bubblewrap mounts it read-only and connects it to `RAX_MCP_SOCKET`. Dry-run/preview is the default — pass `--policy-execute` to permit motion. In `learn --mode revise-between`, RAX copies the bundle to `agent-workspace/learn-policy` and revises between trials after saving receipts and multimodal digests.
- **Operator controls:** Ordinary Evo startup permits observation; supervised startup (`evo up active --supervised`) or `scripts/rax arm` / the dashboard (`scripts/rax dashboard`) authorizes motion for the Evo backend run (`scripts/rax disarm` revokes it across sessions). Use `scripts/rax reply "done"` to answer operator requests and `scripts/rax ship --dry-run` to preview archive shipping. See [Evo v3 backend](docs/EVO_V3.md).

## Environment variables

| Variable | Purpose |
|---|---|
| `RAX_ARTIFACT_ROOT` | Session and artifact root (default `~/.local/share/rax`; skill library lives under `<root>/skill-library/evo-v3/`) |
| `RAX_PYTHON` | Host Python for RAX services and scripts |
| `RAX_AGENT_PYTHON` | Base interpreter for session `.venv` (`--agent-python` overrides) |
| `RAX_PROTECTED_PATHS` | Colon-separated extra paths hidden by the managed Claude launcher |
| `RAX_SKILL_LIBRARY` | Override skill library directory |
| `RAX_SHIP_DEST` | Session archive destination (`host:/dir`) |
| `EVO_AGENT_SOCKET` | Evo socket for dashboard live telemetry (default `~/.local/evo/agent/agent.sock`) |

## Guides

| Topic | Guide |
|---|---|
| Architecture, dependency DAG, and Evo decoupling | [Architecture](docs/ARCHITECTURE.md) |
| Bring-up, calibration, and physical qualification | [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md) |
| CLI auth, presets, sandboxes, and Gemini tool | [Agent harnesses](docs/AGENT_HARNESSES.md) |
| Evo v3 runtime contract, lanes, and SAM/table helpers | [Evo v3 backend](docs/EVO_V3.md) |
| Towel folding declarative task spec | [Fold towel task](tasks/fold_towel/TASK.md) |
| Elevator perception and lidar base control | [Elevator primitives](docs/evo/ELEVATOR_PRIMITIVES.md) |
| Agent workspace skills | [Agent skills](prompts/skills/README.md) |
| Unit tests and Evo simulation integration | [Test guide](tests/README.md) |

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
