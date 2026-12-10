# Evo agent harnesses and model providers

All agent harnesses launch through `scripts/start_session.sh` (or the `run` or `learn` subcommand of `scripts/rax`) and reach Evo exclusively through the RAX tool interface ([AGENTS.md](../AGENTS.md)). Sessions default to `evo-v4` and `rgb-only` under `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, outside this checkout and Evo's private runtime).

| Harness | CLI | Auth |
|---|---|---|
| Codex CLI (default) | `codex` | `codex login` |
| Antigravity CLI | `agy` | Signed-in host account, included subscription quota |
| Claude Code | `claude` | Host Messages relay (`claude-login`, `anthropic`, `openrouter`) |
| Local Qwen | `qwen` | None after local Thor export |

## Coding agent harness models

Canonical definitions live in `rax/service/config.py` (printed dynamically by `python scripts/configure_session.py --help` and `scripts/rax --help`; verified in CI). See [CLI ownership](ARCHITECTURE.md#cli-ownership) for configuration and launch examples. Set defaults with `--agent-model` and `--agent-effort` on the configuration command. Saved sessions retain their configured provider; `--model` and `--effort` on `scripts/start_session.sh` override at launch and persist for `--resume`.

| Preset (`--preset`) | CLI (`--cli`) | Model ID | Effort | Speed tier |
|---|---|---|---|---|
| **`sol` (default)** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — |
| `qwen` | `qwen` | `Qwen/Qwen3.5-4B` | `none` | Local TensorRT |

## Local Qwen on Thor

Run `scripts/export_qwen_thor.sh` once on the target Jetson Thor (JetPack 7.1, TensorRT, `uv`, internet needed for initial staging). It builds both TensorRT engines, runs the color-image check, and records timings in `${RAX_QWEN_HOME:-~/.cache/rax/qwen}/ready.json`. Rebuild after a TensorRT or GPU change.

The launcher keeps the model loaded on a host-private Unix socket (thinking disabled, zero network/GPU/cloud credentials in the Bubblewrap agent sandbox) and logs per-call latency/tokens to `model-usage.jsonl`. Missing export or failed Bubblewrap preflight aborts before starting the robot service.

### Bubblewrap namespace setup

Run `python -m rax.harness.bwrap` as the session user (starts no model or robot service). On Ubuntu 24.04 with `kernel.apparmor_restrict_unprivileged_userns=1`, a failure prints the exact AppArmor remediation command (`apparmor-profiles` + `/etc/apparmor.d/bwrap-userns-restrict` + `apparmor_parser -r`) or `aa-status`/`journalctl` diagnostics directly from `rax/harness/bwrap.py`. Keep `kernel.apparmor_restrict_unprivileged_userns=1` enabled.

### Thor verification

```sh
RAX_TEST_QWEN_EXPORT="${RAX_QWEN_HOME:-$HOME/.cache/rax/qwen}" .venv/bin/python -m pytest -q tests/unit/test_qwen.py
```

Measured on `jetson-112` (Jetson Thor, TensorRT 10.13.3.9, Edge-LLM 0.11.1, excluding engine load/robot I/O): first 224×224 image 154 ms, warm median 146 ms (142–160 ms), 3-call fixture tool + pixel loop 2.20 s. Physical room-mapping trials require separate qualification.

## Codex CLI

Run `codex login` (or `codex login --device-auth` over SSH; check `codex login status`). The launcher writes `.codex/config.toml` with the `robot` MCP server and `permissions.rax` filesystem/Unix-socket confinement (disabling outbound web access unless `--allow-network`), and sets `model_auto_compact_token_limit` to `150000` (override with `--codex-auto-compact-tokens <N>`, or `0` for Codex default; persisted on resume).

## Antigravity CLI (`agy`)

For Neon, sign in to Antigravity on the host with an account on an included-quota plan. Check the plan in the CLI before first use or after switching accounts. A [Google Cloud Pay As You Go login](https://antigravity.google/docs/pay-as-you-go/) bills every model request and has no included quota. It is unsupported for this preset. RAX does not inspect private login records to identify the plan. The managed CLI uses the signed-in account and passes `useG1Credits=false` for interactive and unattended sessions. After the included quota runs out, wait for refresh. RAX supplies no ADC override, Gemini API key or alternate endpoint to this process. The launcher keeps the terminal sandbox and workspace access restrictions enabled. These are session settings and do not modify account preferences. See Google's [CLI settings](https://antigravity.google/docs/cli/reference/) and [credit-overage controls](https://antigravity.google/docs/cli/credits/).

### Sandbox and permissions

Configure host `permissions` in `~/.gemini/antigravity-cli/settings.json` with absolute paths (and avoid a global `robot` server in `~/.gemini/config/mcp_config.json`):

```json
{
  "permissions": {
    "allow": ["mcp(robot/*)", "read_file(/home/<user>/envs/rax-agent)", "write_file(/tmp/rax-<uid>)"],
    "deny": ["read_file(/abs/path/to/rax)", "read_file(/home/<user>/.config/rax)", "read_file(/home/<user>/.gemini)",
             "read_file(/home/<user>/.local/evo)", "read_file(/home/<user>/evo_ws)", "read_file(/run/evo)"]
  }
}
```

Add each `RAX_PROTECTED_PATHS` entry to `permissions.deny`. Verify **Sandbox Mode** in `/config` (and check `<session>/agy.log` for `Terminal sandbox unavailable`).

### Ubuntu AppArmor setup for Antigravity

If `agy.log` cites `kernel.apparmor_restrict_unprivileged_userns`, install the verified binary at a root-owned path and attach a userns profile (re-copy after CLI updates):

```bash
sudo install -D -o root -g root -m 0755 "$HOME/.local/bin/agy" /opt/antigravity-cli/bin/agy
sudo tee /etc/apparmor.d/antigravity-cli >/dev/null <<'EOF'
abi <abi/4.0>,
include <tunables/global>
profile antigravity-cli /opt/antigravity-cli/bin/agy flags=(unconfined) { userns, }
EOF
sudo apparmor_parser -r /etc/apparmor.d/antigravity-cli
export PATH="/opt/antigravity-cli/bin:$PATH"
```

## Claude Code

Select `--preset opus` during configuration. The launcher delegates Claude Code to the host Messages relay (`claude-login`, `anthropic`, or `openrouter`). For `claude-login`, run `bash scripts/setup_claude_experiment_login.sh` (stores credentials in `${RAX_CLAUDE_EXPERIMENT_DIR:-~/.config/rax}`). For an API key, select the provider when saving the configuration. Pass the owner-readable key file outside the checkout at launch. Substitute the printed configuration path.

```bash
python scripts/configure_session.py --task navigate --task-file tasks/navigate/TASK.md --goal "Find the blue chair" --preset opus --agent-provider anthropic
scripts/start_session.sh --config /path/to/operator-input.json --key-file /private/anthropic.key
```

## Optional `gemini_generate` tool

Set these options on `scripts/start_session.sh`. For Neon, the optional API tool requires an explicit `--gemini-key-file`. The launcher remembers that choice on resume. Legacy Neon sessions without a recorded opt-in require the key path again. Other eligible harnesses can use the default OpenRouter key. API calls share a $10 session reservation ledger. Subscription quota and credits are separate. The tool uses Gemini 4 Neon via OpenRouter (`~/.config/rax/openrouter.key`, model `google/gemini-4-neon`) or Google (`--gemini-provider google --gemini-key-file ...`, model `gemini-4-neon`); omit with `--no-gemini`. Keys stay on the host frontend with a separate session budget. Google's [OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai) does not report billed USD here. RAX retains the full estimated reservation for each Google call. The local ledger cannot enforce an account-wide invoice cap.
