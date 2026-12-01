# RAX for Kovari Evo v3

This branch runs RAX on Kovari Evo v3. An agent or a Python program can read the
head and wrist cameras (RGB plus registered wrist depth PNGs when configured),
preview arm and body motion, and check the measured result of each action. The
robot backend is `evo-v3`. Sessions default to the `rgbd` observation profile
(`--observation-profile rgb-only` remains available for setups without depth).

```mermaid
flowchart LR
    A[Claude Code, Codex CLI, or Antigravity CLI] -->|MCP| B[RAX tool service]
    P[Workspace Python] -->|Session socket| B
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Enable or disarm the Evo run| C
```

RAX prepares the workspace and logs tool calls. The managed Claude launcher
also runs a model relay. Evo owns motion, arming checks, action limits, and
measured stop results. For first use
on hardware, follow the [Evo v3 adaptation guide](docs/REAL_ROBOT_ADAPTATION.md).

## Set up the host

1. Install your chosen CLI, Git, and Python with Jinja2 and Pillow. Install
   Bubblewrap for the managed Claude Code launcher. Set
   `RAX_PYTHON` to that Python executable if it differs from `python3`. Use a
   separate environment for the agent's Python programs and set
   `RAX_AGENT_PYTHON` to its executable.
2. Start the exclusive Evo agent profile. Set its trusted `session_root` to
   the RAX artifact root's `sessions` directory. The default artifact root is
   `runtime/` in this checkout. Keep it outside Evo's private runtime directory.
   For the managed launcher, set `RAX_PROTECTED_PATHS` to the absolute paths
   of additional robot software or services to hide. For a manual session,
   configure the chosen CLI's sandbox. See the
   [Evo configuration](EVO_V3.md) for the socket and simulation settings.
3. Sign in with your chosen CLI. Claude Code uses the RAX host relay. Codex
   and Antigravity use their own sign-in. See the
   [harness and credential guide](docs/AGENT_HARNESSES.md).

## Start a session

Create one session for the CLI you plan to use. Run this command from the
checkout on the Evo host. For Codex or Antigravity, first export
`RAX_ARTIFACT_ROOT` to an absolute path outside the checkout and the private
Evo runtime. Set Evo's `session_root` to its `sessions` directory.

```bash
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v3 --task fold_towel --task-file tasks/evo-v3/fold_towel_in_half.md)
```

To select a different Evo socket or timeout, pass `--backend-options` with a
JSON file to `configure_session.py`.

### Claude Code

Start the managed launcher from the same terminal.

```bash
bash scripts/start_agent.sh --config "$session_config"
```

Use `--non-interactive` on the launcher to run without a
terminal UI, or `--resume` to continue a stopped session. Use `--prepare-only`
to generate the workspace without starting services.

### Codex CLI

Install the Codex CLI and run `codex login`. Follow the [manual session
setup](docs/AGENT_HARNESSES.md#prepare-the-workspace-and-start-the-host-service)
using the session you just created. It sets `workspace`, configures the
`robot` MCP server for that workspace, and starts the RAX host service.
Then run this in the same terminal. [Codex CLI setup](https://developers.openai.com/codex/cli/)

```bash
(cd "$workspace" && codex)
```

If Codex asks which workspace to trust, verify the generated workspace path.
Open `/mcp` and check that `robot` is connected. Ask Codex to call
`evo_capabilities` and report the robot ID. Expect `evo-v3`. Then ask it to
read `START_PROMPT.md` and follow the task. [Codex MCP configuration](https://developers.openai.com/codex/mcp)

### Antigravity CLI

Install `agy`, sign in, and configure its [sandbox and
permissions](docs/AGENT_HARNESSES.md#sandbox-and-permissions). Follow the same
[manual session setup](docs/AGENT_HARNESSES.md#prepare-the-workspace-and-start-the-host-service).
Then run this in the preparation terminal. [Antigravity CLI commands](https://antigravity.google/docs/cli/reference)

```bash
(cd "$workspace" && agy --sandbox --mode accept-edits)
```

When Antigravity asks which folder to trust, check that the displayed path is
`$workspace`. In that session, open `/mcp` and look for a check mark beside
`robot` and the tool `evo_capabilities`. Press Esc to return to the prompt.
Ask Antigravity to call `evo_capabilities` and report the robot ID. If it
saves a large reply, ask it to read the output file named by the tool.
[Antigravity MCP configuration](https://antigravity.google/docs/mcp?tab=cli)

Before a physical task, open `/config` and confirm that **Sandbox Mode** is
available and enabled. Some Linux hosts prevent the CLI from starting its sandbox
even with `--sandbox`. Keep the check on the mock service if that setting is
unavailable. If the log names AppArmor, follow the
[Ubuntu host setup](docs/AGENT_HARNESSES.md#ubuntu-apparmor-setup-for-antigravity)
and start a fresh CLI session. Once the robot ID is `evo-v3` and the host is
ready, ask the agent to read `START_PROMPT.md` and follow the task.
[Antigravity terminal sandbox](https://antigravity.google/docs/sandbox#antigravity-cli)

### Operator controls

Run the operator commands in another terminal with the same `RAX_ARTIFACT_ROOT`.
Ordinary Evo startup permits observation. If motion is needed, clear the
workspace and have a person at the emergency stop. After the adapter connects,
`arm` selects the most recently configured Evo v3 session. Check the printed
session ID before you confirm. Permission applies to its **Evo backend run**,
including later sessions on that run. A supervised Evo startup can grant this
permission at startup. See [Evo motion permission](EVO_V3.md).

```bash
scripts/rax-operator status
scripts/rax-operator arm
scripts/rax-operator requests
scripts/rax-operator disarm
```

Use `disarm` to revoke motion permission across the sessions in this artifact
root. Check the measured stop on Evo. Use `scripts/rax-operator reply "done"`
to answer the oldest pending Evo request. To select a specific session or view
its latest complete RGB capture, run `bash scripts/run_dashboard.sh` and open
the printed URL.

## Session data

The session directory holds the agent workspace, saved observations, and tool
logs. The managed Claude launcher also writes model logs. The agent uses
`evo_history` to retrieve recent captures from Evo. Evo manages the robot
recording. The RAX skill library is stored by
default under `runtime/skill-library/evo-v3/`.

| Environment variable | Use |
|---|---|
| `RAX_PYTHON` | Python for the RAX tool service and host scripts |
| `RAX_AGENT_PYTHON` | Python for agent scripts. The session's `--agent-python` takes precedence. |
| `RAX_PROTECTED_PATHS` | Additional paths hidden by the managed Claude launcher, separated by colons |
| `RAX_ARTIFACT_ROOT` | Session and artifact root. The default is `runtime/`. |
| `RAX_SKILL_LIBRARY` | Override the skill library directory |
| `RAX_SHIP_DEST` | Destination for session archives in `host:/dir` form. Set it to enable shipping. |

Use `scripts/rax-operator ship --dry-run` to preview a manual shipping run.

## Guides and tests

| Topic | Guide |
|---|---|
| Bring-up, calibration, and physical qualification | [Adapt RAX to Evo v3](docs/REAL_ROBOT_ADAPTATION.md) |
| CLI sign-in, sandbox settings, and manual MCP setup | [Agent harnesses](docs/AGENT_HARNESSES.md) |
| Evo tools, simulation, and stops | [Evo v3 backend](EVO_V3.md) |
| Cloth perception and actions | [Cloth primitives](CLOTH_PRIMITIVES.md) |
| Elevator perception and measured base control | [Elevator primitives](docs/evo/ELEVATOR_PRIMITIVES.md) |
| Agent workspace and skills | [Agent skills](agent_skills/README.md) |
| Offline unit tests and Evo simulation integration | [Test guide](local_tests/README.md) |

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
