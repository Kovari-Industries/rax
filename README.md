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

## Quickstart

For first-time setup on a fresh host, see [Host setup](#host-setup). Clear the work area and stay at the emergency stop.

1. **Start Evo** (Terminal 1, Evo host). `--supervised` authorizes motion for this Evo run; omit it to start observation-only and arm later with `scripts/rax arm`:

   ```bash
   evo up active --supervised
   ```

2. **Check health and launch a task** (Terminal 2, RAX checkout):

   ```bash
   scripts/rax health
   scripts/rax run fold_towel
   ```

   Confirm `EVO HEALTH: OK` and the camera calibration/depth rows before launching. Start with a flat towel in reach; default observation profile is `rgbd` (pass `--observation-profile rgb-only` on color-only stations).

3. **Monitor and stop.** The default `sol` preset opens Codex in a managed workspace (`--preset` selects another harness). Use another shell for `scripts/rax status`, `scripts/rax requests`, or `scripts/rax reply`. When finished, run `scripts/rax disarm` and confirm the physical stop on Evo.

## Creating new tasks

RAX is not limited to `fold_towel` — any task ID matching `[A-Za-z0-9_-]+` works:

- **One-off task (no repo files needed):** Pass `--task-text` or `--task-file` directly to `scripts/rax run` or `scripts/rax learn`:

  ```bash
  scripts/rax run stack_cups --task-text "Stack the red cup on the blue cup and leave both hands clear."
  scripts/rax run stack_cups --task-file /path/to/stack_cups.md
  ```

- **Reusable task pack (`tasks/<task>/`):**
  1. Create `tasks/<task>/TASK.md` describing the goal (state-defined end criteria or process milestones), constraints, and expected report. `scripts/rax run <task>` and `scripts/rax learn <task>` automatically load `tasks/<task>/TASK.md` when `--task-file` and `--task-text` are omitted. See [tasks/fold_towel/TASK.md](tasks/fold_towel/TASK.md) as an example.
  2. *(Optional)* Capture reference images into `tasks/<task>/references/` — `rax/workspace/build.py` copies that directory into `<session>/agent-workspace/references/` at launch:

     ```bash
     scripts/rax capture <task> --name goal_ideal --cameras base left_arm right_arm
     ```

  3. *(Optional)* For custom host MCP tools or campaign guards, subclass `TaskPlugin` (`rax/service/plugins.py`) inside `tasks/<task>/` and pass `--task-plugin tasks.<task>.plugin:<ClassName>` (keep `rax/` and `sdk/` task-agnostic; see [Architecture](docs/ARCHITECTURE.md)).
  4. Launch interactive exploration or bounded trials:

     ```bash
     scripts/rax run <task>
     scripts/rax learn <task> --trials 5
     ```

## Operator CLI & launch options

Run from this checkout on the Evo host (see `scripts/rax --help`, `scripts/configure_session.py --help`, and [Model presets](docs/AGENT_HARNESSES.md#coding-agent-harness-models); default preset is `sol`):

```bash
# Unified host operator CLI (recommended):
scripts/rax health
scripts/rax run fold_towel                                      # interactive AMP mode
scripts/rax learn fold_towel --trials 10 --mode revise-between --policy <bundle> --allow-network
scripts/rax capture <task> --name goal_ideal --cameras base left_arm right_arm
scripts/rax digest <trial-or-session>
scripts/rax check <bundle-or-code>
scripts/rax arm | disarm | status | requests | reply | ship | dashboard

# Or configure and launch directly:
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v3 --task fold_towel --task-file tasks/fold_towel/TASK.md)
bash scripts/start_session.sh --config "$session_config"
```

Inside a session workspace, the sandboxed agent uses `python -m api.perception --help`, `python -m api.check --help`, and (when staged) `python -m api.vision --help` strictly over `RAX_MCP_SOCKET`.

- **Prepare / headless / resume:** Pass `--dry-run` to print launch commands, `--prepare-only` to inspect the workspace before launch, `--non-interactive` (or `--exec-prompt`) for headless runs, and `--resume <operator-input.json>` to continue with remaining session time (refreshing harness files and skill-library `origin/main`).
- **Compiled policies (`--policy` / `--run-policy`):** Place `policy.json`, `policy.py`, `fit.py`, and data in a dedicated bundle directory; Bubblewrap mounts it read-only and connects it to `RAX_MCP_SOCKET`. Dry-run/preview is the default — pass `--policy-execute` to permit motion. In `learn --mode revise-between`, RAX copies the bundle to `agent-workspace/learn-policy` and revises between trials after saving receipts and multimodal digests.
- **Operator controls:** Ordinary Evo startup permits observation; supervised startup (`evo up active --supervised`) or `scripts/rax arm` / the dashboard (`scripts/rax dashboard`) authorizes motion for the Evo backend run (`scripts/rax disarm` revokes it across sessions). Use `scripts/rax reply "done"` to answer operator requests and `scripts/rax-operator ship --dry-run` to preview archive shipping. See [Evo v3 backend](docs/EVO_V3.md).

## Host setup

1. Install Git, `uv`, your chosen agent CLI (for the default `sol` preset, sign in with `codex login`; see [Agent harnesses](docs/AGENT_HARNESSES.md)), and Bubblewrap (`bwrap`, for compiled policies and managed Claude).
2. In this checkout, install the locked dependencies (`uv sync --locked --group test`). Set `RAX_PYTHON` (or activate `.venv`) if system `python3` lacks Jinja2, NumPy, and Pillow (RAX builds a separate locked `.venv` per session workspace).
3. Configure Evo's exclusive agent profile with `session_root` set to `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, outside this checkout and `~/.local/evo`). See [Real-robot adaptation](docs/REAL_ROBOT_ADAPTATION.md).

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
