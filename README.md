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

## Quickstart on real/evo-v4

Use a configured Evo station with the exclusive agent profile selected. For first use, see [host setup and the RAX command reference](docs/QUICKSTART.md).

On jetson-112, use the drive-only mapping profile. If it is not the station default, follow the [explicit profile startup](docs/JETSON_112_SLAM.md#operator-workflow) and [arm after binding](docs/QUICKSTART.md#choose-when-to-authorize-motion). The documented station has no physical grippers.

**Terminal 1 · Evo host.** Clear the work area. Stay at the emergency stop. Supervised startup authorizes motion for the whole Evo run, including later sessions. Keep Evo running.

```bash
evo up active --supervised
```

**Terminal 2 · RAX checkout.** Start in this branch's repository root.

```bash
source .venv/bin/activate
./scripts/rax health
```

Check for `EVO HEALTH: OK`, fresh feedback, the intended physical robot and permission for motion. For navigation, check that mapping is configured, the sensors are fresh and the station permits base motion. The agent must also check live detector and planner readiness. Resolve any errors before launch.

```bash
./scripts/rax run navigate --goal "Find the blue chair in this room. Stop when it is visible and report its location."
```

Use `./scripts/rax run map_room` to build a room map with a mapping-enabled station. The default observation profile is `rgb-only`. Select `--observation-profile rgbd` only when registered depth is available.

The default preset opens Codex in a managed workspace. Check the workspace path and the `robot` connection in `/mcp`. Follow the task prompt there. Use another host shell for `./scripts/rax status` or operator requests. When finished, run `./scripts/rax disarm` and confirm the physical stop on Evo.

## Other launch options

- **Launcher flags:** `--prepare-only` builds the workspace without launching; `--non-interactive` runs headless; `--resume` continues with remaining budget and refreshes skills/harness.
- **Compiled policies (`run --policy`):** Place bundle files in a dedicated subdirectory (enforced by `python -m api.check` / `python -m api.policy_contract check --help`). Frontend defaults to read-only preview; pass `--policy-execute` for live motion. `learn --mode revise-between` copies the bundle into `agent-workspace/learn-policy` for iterative offline revision.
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
| `RAX_SHIP_DEST` | Optional `host:/dir` archive destination (`scripts/rax-operator ship --dry-run`) |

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
