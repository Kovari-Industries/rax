# Behavioral and metamorphic evaluations

`evals/` verifies composed runtime behavior beyond textual consistency. Scenarios are declared in [scenarios.json](scenarios.json) and executed by [harness.py](harness.py) via [run_evals.py](../scripts/ci/run_evals.py).

## Evaluation classes

| Category | What it verifies |
| --- | --- |
| `invariant` | Sandbox confinement (`RAX_MCP_SOCKET` boundary, `sdk.check`, `api.tool` path guards), `fixed_sim_joints`/`joint_bounds`/`read_only` refusals, and unverified-stop fault latching. |
| `interface` | Progressive MCP-to-CLI tool discovery (`api.tool list`/`schema`/`call` under the 3,200 B eager MCP cap) and `PolicyBundle` preflight + offline replay handoff. |
| `scenario` | Multi-document task composition (`navigate` continuous retargeting vs. blocked stops, `map_room` optional mission bounds, `fold_towel` manual-first + references). |
| `metamorphic` | Invariance across CLI presets (`codex`, `claude`, `agy`, `opencode`), observation profiles (`rgb-only`, `rgbd`), task rephrasings/`--goal`, and workspace resume. |
| `regression` | Historical hardware assumptions, skill frontmatter discovery cues, and single-commander subagent block provenance. |

## Usage

Run the deterministic offline suite (CI default, zero hardware or API credentials):

```bash
.venv/bin/python scripts/ci/run_evals.py
```

Run live LLM behavioral and metamorphic probes against a configured API provider or local OpenCode model server (`rax/service/harnesses.toml`):

```bash
.venv/bin/python scripts/ci/run_evals.py --mode llm --skip-if-no-key
.venv/bin/python scripts/ci/run_evals.py --mode llm --preset qwen
```
