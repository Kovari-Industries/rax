# RAX for Kovari Evo v3

RAX runs sandboxed coding agents and compiled Python policies against evo-v3. See [station hardware and limits](docs/EVO_V3.md#station-hardware) and [mandatory role boundaries](AGENTS.md).

```mermaid
flowchart LR
    A[Codex / Claude Code / agy / OpenCode] -->|MCP| B[RAX tool service]
    P[Workspace Python / Policy] -->|Session socket| B
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Arm / disarm run| C
```

## Quickstart

From a fresh Linux checkout, run the setup script before bringing up Evo. Include `--opencode` if you will use local models.

```bash
./scripts/setup.sh --opencode
source .venv/bin/activate
```

The script installs the locked Python environment and checks Bubblewrap. It does not start a session or contact the robot. See [Host setup](#host-setup) for prerequisites.

1. **Start Evo** (Terminal 1, Evo host). `--supervised` authorizes motion for this Evo run; omit it for observation only.

   ```bash
   evo up active --supervised
   ```

2. **Check health and launch a task** (Terminal 2, RAX checkout):

   ```bash
   scripts/rax health
   scripts/rax run fold_towel
   ```

   Confirm `EVO HEALTH: OK` before launching.

3. **Monitor and stop.** The default `sol` preset opens Codex in a managed workspace (`--preset` selects another harness). If you started without supervision, wait for the session to bind to Evo. Verify the binding with `scripts/rax status` in another host shell. When the area is clear, use `scripts/rax arm` and verify permission. Handle operator requests in a host shell with `scripts/rax requests` and `scripts/rax reply "done"` after completing the request. When finished, run `scripts/rax disarm` and confirm the physical stop on Evo.

### Inspect a towel without grasping it

`scripts/rax run fold_towel --observe-only` runs the installed policy once. **The arms can move.** With the workspace clear and an operator at the emergency stop, use an authorized Evo run and check `scripts/rax health` first. The service permits only the configured arm waypoints, in order, with previews and verified stops. The arms stay at the viewing pose. Gripper, folding, driving and parking commands are unavailable. Disarm with `scripts/rax disarm` and confirm the stop on Evo.

For a trial digest, use `scripts/rax learn fold_towel --trials 1 --observe-only`. Either command accepts `--dry-run` to print the launch plan without starting a session. A successful observation produces an aligned `snapshot` and an independent `reach_preview` result. `goal_achieved` remains false because no fold was performed. For a stationary capture from the current pose, use `scripts/rax health --snapshot-dir <new-directory>`.

## Creating new tasks

RAX is not limited to the built-in `fold_towel` task — any task ID matching `[A-Za-z0-9_-]+` works:

- **One-off task with CLI flags (no repo files needed):** Pass `--task-text` or `--task-file` to `run` or `learn` alongside any launch flags (for example `--goal` to prepend a `## Mission goal` section, `--preset` to choose a harness, `--observation-profile` to select the camera profile, or `--session-hours` to cap duration):

  ```bash
  # Inline task description with harness, observation profile, and session budget:
  scripts/rax run stack_cups \
    --task-text "Stack the red cup on the blue cup and leave both hands clear." \
    --preset sol --observation-profile rgbd --session-hours 2

  # Task loaded from a Markdown file with a per-run mission goal:
  scripts/rax run stack_cups --task-file /path/to/stack_cups.md --goal "Use the left table."
  ```

- **Reusable task pack (`tasks/<task>/`):**
  1. Scaffold `tasks/<task>/TASK.md` with `scripts/rax task init <task> --with-references` (or create it by hand) describing the goal (state-defined end criteria or mission objective), constraints, and expected report. `scripts/rax run <task>` and `scripts/rax learn <task> --trials 5` automatically load `tasks/<task>/TASK.md` when `--task-file` and `--task-text` are omitted. See [tasks/fold_towel/TASK.md](tasks/fold_towel/TASK.md) as an example.
  2. *(Optional)* Capture reference images into `tasks/<task>/references/` — `rax/workspace/build.py` copies that directory into `<session>/agent-workspace/references/` at launch:

     ```bash
     scripts/rax capture <task> --name goal_ideal --cameras base left_arm right_arm
     ```

     (Use `--cameras base` on stations without wrist cameras.)
  3. *(Optional)* For custom host MCP tools or guards, subclass `TaskPlugin` (`rax/service/plugins.py`) inside `tasks/<task>/` and pass `--task-plugin tasks.<task>.plugin:<ClassName>` (keep `rax/` and `sdk/` task-agnostic; see [Architecture](docs/ARCHITECTURE.md)).
  4. Launch interactive exploration or a bounded multi-trial learning run:

     ```bash
     scripts/rax run <task>
     scripts/rax learn <task> --trials 5
     ```

Run the [offline documentation check](tests/README.md#documentation-checks) before submitting a task. It discovers new task packs automatically.

## Operator CLI & launch options

Activate the locked environment with `source .venv/bin/activate` and run from this checkout on the Evo host. See [CLI ownership](docs/ARCHITECTURE.md#cli-ownership) for the full option matrix (including workspace-internal `python -m api.*` CLIs) and [Model options](docs/AGENT_HARNESSES.md#coding-agent-harness-models) for harness presets.

```bash
scripts/rax health                                              # check Evo status, cameras, allowed actions
scripts/rax run fold_towel                                      # launch the built-in task with the default sol preset
scripts/rax learn fold_towel --trials 10 --mode revise-between --policy <bundle> --allow-network  # run 10 policy trials with offline agent revision between failures
scripts/rax capture <task> --name goal_ideal --cameras base left_arm right_arm  # save read-only reference frames to tasks/<task>/references/
scripts/rax check <bundle-or-code>                              # run offline pre-flight checks (syntax, types, policy hashes, geometry, joint limits)
scripts/rax task init <task> --with-references                  # scaffold a reusable tasks/<task>/TASK.md pack (check with `scripts/rax task check`)
scripts/rax digest <trial-or-session>                           # generate an offline multimodal review summary (frames, diffs, telemetry)
scripts/rax status                                              # print active session status and Evo run-binding state
```

For advanced options not exposed on `scripts/rax run` or `scripts/rax learn` (such as `--agent-limits`, `--subagents`, or `--gemini-key-file`), write the session configuration first and then launch it using the printed path:

```bash
scripts/rax configure --task fold_towel --task-file tasks/fold_towel/TASK.md  # write operator-input.json without launching
scripts/rax start --config /path/to/operator-input.json                       # launch the configured session (substitute the printed path)
```

- **Launcher flags:** `--dry-run` prints launch commands without running; `--prepare-only` builds the workspace without launching; `--non-interactive` runs headless; `--resume <operator-input.json>` continues with remaining budget and refreshes skills/harness; `--allow-network` enables outbound network in harnesses that support it.
- **Compiled policies (`run --policy`):** Place bundle files in a dedicated subdirectory and validate with `scripts/rax check ./bundle` before execution. Policies default to read-only preview; pass `--policy-execute` for live motion. `learn --mode revise-between` copies the bundle into `agent-workspace/learn-policy` for iterative offline revision between failed trials.
- **Vision staging:** Run `python3 scripts/models/stage_vision_models.py --benchmark-only` on the staging host to refresh measured latencies in the workspace menu.

## Host setup

1. Run `./scripts/setup.sh` from the checkout. On apt-based Linux it installs missing Git, curl, Bubblewrap and socat, using sudo only if packages are missing. On other Linux distributions, install the listed packages with the distribution package manager and rerun. The script installs `uv` if needed, syncs the lockfile and tests whether the current user can create the sandbox. If the host blocks user namespaces, follow the [Bubblewrap diagnostics](docs/AGENT_HARNESSES.md#bubblewrap-namespace-setup).
2. Select your harness. Codex, Claude Code and Gemini use the host's native `codex`, `claude` and `agy` executables and their normal sign-in. For local models, `./scripts/setup.sh --opencode` also installs the pinned OpenCode executable; start a compatible model server before launching the session. See [local chat and the Thor example](docs/AGENT_HARNESSES.md#local-models-with-opencode).
3. Configure Evo's exclusive agent profile with `session_root` set to `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, kept outside this checkout and Evo's private runtime). See [Adapt RAX to Evo v3](docs/REAL_ROBOT_ADAPTATION.md).

## Repo maintenance

Maintain this checkout with short prompts to a coding agent (never inside a robot session); see [Repo maintenance prompts](docs/REPO_MAINTENANCE.md) for the full set (promotion execution, code-over-prose audits, startup-token budgets, failure-to-regression tests, pruning, and deterministic maintenance CLIs).

### Promote concepts from RAX to Evo

```text
Audit the RAX and Evo repos read-only and rank concepts prototyped in RAX that should move to Evo for latency, safety, GPU/memory locality, or deduplication. Give pros, cons, scope tradeoffs (inner kernel vs. full behavior), and rollout tradeoffs (clean cutover vs. capability-gated) for each.
```

### Promote session memories to repo memories

```text
Inspect this session's memory, persistent skill library, and run digest. Recommend which verified lessons belong in repo-wide skills, task packs, or SDK guards vs. staying session-specific—with token-cost and generalization tradeoffs—then fold approved items in and run offline checks.
```

### Refactor for concise structure and token efficiency

```text
Audit <area> for structural sprawl, duplicate helpers, and context-token waste across code, prompts, and tool schemas. Propose consolidation options with modularity vs. token-savings tradeoffs, then execute the approved refactor and keep offline checks green.
```

## Guides

| Topic | Guide |
|---|---|
| Repository layout, dependency DAG, CLI split & operator environment | [Architecture](docs/ARCHITECTURE.md) |
| Bring-up, calibration, and physical qualification | [Adapt RAX to Evo v3](docs/REAL_ROBOT_ADAPTATION.md) |
| CLI sign-in, presets, Gemini billing, and sandbox setup | [Agent harnesses](docs/AGENT_HARNESSES.md) |
| Evo v3 hardware, tool contract, and SAM | [Evo v3 backend](docs/EVO_V3.md) |
| Elevator perception and measured base control | [Optional scene interface](docs/evo/ELEVATOR_PRIMITIVES.md) |
| Agent workspace skills | [Agent skills](prompts/skills/README.md) |
| Repo maintenance prompts (RAX → Evo, memories, refactors) | [Repo maintenance](docs/REPO_MAINTENANCE.md) |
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
