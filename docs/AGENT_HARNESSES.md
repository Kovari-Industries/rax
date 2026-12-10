# Evo agent harnesses and model providers

All agent harnesses launch through `scripts/start_session.sh` (or the `run` or `learn` subcommand of `scripts/rax`) and reach Evo exclusively through the RAX tool interface ([AGENTS.md](../AGENTS.md)). Sessions default to `evo-v4` and `rgb-only` under `$RAX_ARTIFACT_ROOT/sessions` (default `~/.local/share/rax/sessions`, outside this checkout and Evo's private runtime).

| Harness | CLI | Auth |
|---|---|---|
| Codex CLI (default) | `codex` | `codex login` |
| Antigravity CLI | `agy` | Signed-in host account, included subscription quota |
| Claude Code | `claude` | Existing Claude Code sign-in by default. Optional Anthropic or OpenRouter API key. |
| Local models | `opencode` | Local inference server, optionally with a host-side API key |

## Coding agent harness models

Canonical presets, provider defaults, local model limits and relay timeouts live in [harnesses.toml](../rax/service/harnesses.toml) (printed dynamically by `python scripts/configure_session.py --help` and `scripts/rax --help`; verified in CI). See [CLI ownership](ARCHITECTURE.md#cli-ownership) for configuration and launch examples. Set defaults with `--agent-model` and `--agent-effort` on the configuration command. Saved sessions retain their configured provider; `--model` and `--effort` on `scripts/start_session.sh` override at launch and persist for `--resume`.

| Preset (`--preset`) | CLI (`--cli`) | Model ID | Effort | Speed tier |
|---|---|---|---|---|
| **`sol` (default)** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — |
| `opencode` (alias `qwen`) | `opencode` | `Qwen/Qwen3.5-4B` | `none` | Local server |

## Local models with OpenCode

Run `./scripts/setup.sh --opencode` once. Keep your inference server running on the host and use its exact model ID. It must list that ID at `GET /v1/models` and support streaming and function calls at `POST /v1/chat/completions`. The server stays warm across browser turns and RAX sessions. To use an existing native OpenCode v2 executable, set `RAX_OPENCODE_BIN` to its absolute path.

```bash
scripts/rax run navigate --preset opencode --agent-model my-local-model --local-model-port 8080
```

The launcher prints the path of a private, temporary file containing the browser pairing URL and fallback credentials. Open the URL from that file. Over SSH, use the exact port-forward printed by the launcher first. The chat uses its own loopback address. Select the existing RAX conversation in the session list to continue the starter prompt. Keep the launcher running while chatting. To run unattended, add `--non-interactive`. A normal `--resume` reopens the same OpenCode conversation. A legacy Qwen session keeps its workspace and starts a new chat.

OpenCode and its tools run inside Bubblewrap. The sandbox gets the workspace, the session's robot MCP socket, and a model relay limited to that session. It has no host networking or GPU devices. The relay meters calls across restarts, streams the response and records token counts when the server supplies them. If the model server requires a bearer key, set `RAX_LOCAL_MODEL_API_KEY` in the operator's environment. To change the model's advertised context or enable images for a custom vision model, pass e.g. `--agent-limits '{"local_input_tokens":16384,"local_output_tokens":2048,"local_vision":true}'` to `scripts/configure_session.py`. Match these limits to the deployed server.

## Local Qwen on Thor

On the target Jetson Thor, export once with JetPack 7.1, TensorRT, `uv` and internet for initial staging. The first command builds the language and vision engines and checks synthetic color images. The second serves the export on loopback through [NVIDIA's TensorRT Edge-LLM HTTP server](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/v0.11.1/docs/source/user_guide/examples/experimental-server.md). Leave it running in a separate terminal.

```bash
scripts/export_qwen_thor.sh
scripts/serve_qwen_thor.sh
```

Launch with `scripts/rax run navigate --preset qwen` on the configured station. The preset enables vision and disables thinking for this Qwen model. Rebuild after changing GPU, TensorRT or engine profile. Use `RAX_QWEN_HOME` to override the export directory.

### Bubblewrap namespace setup

Run `python -m rax.harness.bwrap` as the session user (starts no model or robot service). On Ubuntu 24.04 with `kernel.apparmor_restrict_unprivileged_userns=1`, a failure prints the exact AppArmor remediation command (`apparmor-profiles` + `/etc/apparmor.d/bwrap-userns-restrict` + `apparmor_parser -r`) or `aa-status`/`journalctl` diagnostics directly from `rax/harness/bwrap.py`. Keep `kernel.apparmor_restrict_unprivileged_userns=1` enabled.

### Thor verification

The export records its model revision, engine profile and synthetic image timings in `${RAX_QWEN_HOME:-~/.cache/rax/qwen}/ready.json`. The server verifies the manifest before loading the engine. These timings measure engine inference only. For OpenCode session latency, use the `latency_ms` field in the session's `model-usage.jsonl`. No end-to-end Thor performance measurement for this adapter is included. The [offline test guide](../tests/README.md#offline-unit-suite-ci) covers the browser, MCP images and resume without a GPU or robot.

For reference, the previous Thor engine test on `jetson-112` recorded the following direct calls on TensorRT 10.13.3.9 and Edge-LLM 0.11.1. Both used a synthetic 224×224 image and excluded engine load and robot I/O.

| Engine measurement | Latency |
|---|---:|
| First image | 154 ms |
| Warm images | 146 ms median (142–160 ms) |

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

Select `--preset opus` to run the native `claude` CLI using the host's normal Claude Code sign-in (`claude-login`). If already signed in, nothing else is needed. RAX respects `CLAUDE_CONFIG_DIR` when set and does not read, copy or export login tokens. It starts Claude Code v2.1.248 or later in [restricted mode](https://code.claude.com/docs/en/cli-reference#cli-flags) with explicit workspace permissions and the session's robot MCP server. Claude manages its subscription quota. RAX enforces session time and robot limits. Native login does not pass through the request counter.

RAX records the session's conversation ID for [native Claude Code resume](https://code.claude.com/docs/en/sessions#where-transcripts-are-stored). When resuming a session created with the old experiment login, RAX keeps its workspace and starts a fresh native chat. The original transcript stays in the session archive.

For API-key billing or an enforced per-request model-call budget, configure `anthropic` or `openrouter` explicitly. Only these modes start the Messages relay. Supply an owner-only key file outside the workspace or set the provider's API-key environment variable in the operator shell.

```bash
python scripts/configure_session.py --task navigate --task-file tasks/navigate/TASK.md --goal "Find the blue chair" --preset opus --agent-provider anthropic
scripts/start_session.sh --config /path/to/operator-input.json --key-file /private/anthropic.key
```

## Optional `gemini_generate` tool

Set these options on `scripts/start_session.sh`. For Neon, the optional API tool requires an explicit `--gemini-key-file`. The launcher remembers that choice on resume. Legacy Neon sessions without a recorded opt-in require the key path again. Other eligible harnesses can use the default OpenRouter key. API calls share a $10 session reservation ledger. Subscription quota and credits are separate. The tool uses Gemini 4 Neon via OpenRouter (`~/.config/rax/openrouter.key`, model `google/gemini-4-neon`) or Google (`--gemini-provider google --gemini-key-file ...`, model `gemini-4-neon`); omit with `--no-gemini`. Keys stay on the host frontend with a separate session budget. Google's [OpenAI-compatible endpoint](https://ai.google.dev/gemini-api/docs/openai) does not report billed USD here. RAX retains the full estimated reservation for each Google call. The local ledger cannot enforce an account-wide invoice cap.
