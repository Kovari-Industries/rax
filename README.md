# RAX for Kovari Evo v3

This branch runs RAX on Kovari Evo v3. An agent or a Python program can read the
head and wrist RGB cameras, preview arm and body motion, and check the measured
result of each action. The robot backend is `evo-v3`. Sessions use the
`rgb-only` observation profile.

```mermaid
flowchart LR
    A[Claude Code or agent Python] --> B[RAX tool service]
    B -->|Private Unix socket| C[Evo agent backend]
    C --> D[Evo controllers]
    D -->|Measured state| C
    E[Operator] -->|Enable or disarm the Evo run| C
```

RAX manages the workspace, the model relay, and the tool audit log. Evo owns
motion, arming checks, action limits, and measured stop results. For first use
on hardware, follow the [Evo v3 adaptation guide](docs/REAL_ROBOT_ADAPTATION.md).

## Set up the host

1. Install Claude Code, Bubblewrap, Git, and Python with Jinja2 and Pillow. Set
   `RAX_PYTHON` to that Python executable if it differs from `python3`. Use a
   separate environment for the agent's Python programs and set
   `RAX_AGENT_PYTHON` to its executable.
2. Start the exclusive Evo agent profile. Set its trusted `session_root` to
   the RAX artifact root's `sessions` directory. The default artifact root is
   `runtime/` in this checkout. Keep it outside Evo's private runtime directory.
   Set `RAX_PROTECTED_PATHS` to the absolute paths of any additional robot
   software or services the agent must not access. See the
   [Evo configuration](EVO_V3.md) for the socket and simulation settings.
3. Set up a model credential using the
   [provider instructions](docs/AGENT_HARNESSES.md).

## Start a session

Run these commands from this checkout on the Evo host.

```bash
session_config=$("${RAX_PYTHON:-python3}" scripts/configure_session.py \
  --robot evo-v3 --task fold_towel --task-file tasks/evo-v3/fold_towel_in_half.md)
bash scripts/start_agent.sh --config "$session_config"
```

Use `--backend-options` with a JSON file to set `control_socket` or
`socket_timeout_s`. Use `--non-interactive` on the launcher to run without a
terminal UI, or `--resume` to continue a stopped session. Use `--prepare-only`
to generate the workspace without starting services.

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
and model logs. The agent uses `evo_history` to retrieve recent captures from
Evo. Evo manages the robot recording. The RAX skill library is stored by
default under `runtime/skill-library/evo-v3/`.

| Environment variable | Use |
|---|---|
| `RAX_PYTHON` | Python for the RAX tool service and host scripts |
| `RAX_AGENT_PYTHON` | Python for agent scripts. The session's `--agent-python` takes precedence. |
| `RAX_PROTECTED_PATHS` | Additional paths hidden from the agent, separated by colons |
| `RAX_ARTIFACT_ROOT` | Session and artifact root. The default is `runtime/`. |
| `RAX_SKILL_LIBRARY` | Override the skill library directory |
| `RAX_SHIP_DEST` | Destination for session archives in `host:/dir` form. Set it to enable shipping. |

Use `scripts/rax-operator ship --dry-run` to preview a manual shipping run.

## Guides and tests

| Topic | Guide |
|---|---|
| Bring-up, calibration, and physical qualification | [Adapt RAX to Evo v3](docs/REAL_ROBOT_ADAPTATION.md) |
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
