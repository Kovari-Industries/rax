# Agent harnesses and model providers

Every agent harness runs inside a launcher-managed session workspace (`scripts/start_session.sh` or `scripts/rax run|learn`) and reaches Evo exclusively through the `robot` MCP server / `RAX_MCP_SOCKET`. See [AGENTS.md](../AGENTS.md) for role boundaries and [README](../README.md) for general launch flags (`--prepare-only`, `--non-interactive`, `--resume`).

| Harness | CLI | Launch path | Model authentication |
|---|---|---|---|
| Codex CLI (default) | `codex` | `scripts/start_session.sh` | `codex login` |
| Antigravity CLI | `agy` | `scripts/start_session.sh` | Google OAuth, ADC, or Gemini API key |
| Claude Code | `claude` | `scripts/start_session.sh` | Host Messages relay |

## Coding agent harness models

Presets are defined in `rax/service/config.py` (`AGENT_HARNESS_PRESETS`; verified in CI against this table and printed by `scripts/configure_session.py --help`):

| Preset (`--preset`) | CLI (`--cli`) | Model ID | Effort | Speed tier |
|---|---|---|---|---|
| **`sol` (default)** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — |

At launch, `--model` and `--effort` override configured values and are saved for `--resume`.
[Codex service tiers](https://learn.chatgpt.com/docs/config-file/config-reference) · [Antigravity models](https://antigravity.google/docs/models)

## Codex CLI

RAX sets the top-level Codex setting `model_auto_compact_token_limit` to 150,000 tokens
in the workspace configuration and on the Codex command line. To change the limit for
a new session, pass `--codex-auto-compact-tokens 100000` to `scripts/rax run` or
`scripts/rax learn`. With `scripts/configure_session.py`, pass
`--agent-limits '{"model_auto_compact_token_limit": 100000}'`. A value of `0` omits
the RAX override and lets Codex select its threshold.

Run `codex login` (or `codex login --device-auth` on headless hosts; check with `codex login status`). The launcher writes the `robot` MCP definition and shell permission profile to `<workspace>/.codex/config.toml`. Confirm `robot` is connected in `/mcp`. [Codex CLI setup](https://developers.openai.com/codex/cli/) · [Codex permissions](https://developers.openai.com/codex/permissions)

## Antigravity CLI (`agy`)

Antigravity loads the workspace `AGENTS.md`, `.agents/skills/*/SKILL.md`, and `.agents/mcp_config.json` natively and writes its session log to `agy.log`.

### Install and authenticate

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy --version
```

| Auth method | Setup |
|---|---|
| Google OAuth | Run `agy` and select **Google OAuth** (opens browser locally or prints auth URL over SSH). |
| Google Cloud / Gemini Enterprise | Select **Use a Google Cloud project** (or BYOID/WIF SSO). Headless ADC: `gcloud auth application-default login --project <PROJECT>` and `export AGY_ADC_AUTH=true`. |
| Gemini API key | Set `"modelProvider": "gemini"` in `~/.gemini/antigravity-cli/settings.json` and export `GEMINI_API_KEY` (optional `GOOGLE_GEMINI_BASE_URL`). |

### Sandbox and permissions

Configure `~/.gemini/antigravity-cli/settings.json` with absolute paths (not `~`) before physical use, and confirm **Sandbox Mode** and **Tool Permission** in `/config` on the mock service. If `/config` hides Sandbox Mode or `agy.log` reports `Terminal sandbox unavailable`, apply the AppArmor profile below. [Sandbox availability](https://antigravity.google/docs/sandbox#antigravity-cli)

- Rules evaluate `deny > ask > allow`; denying `read_file` hides the path in the sandbox.
- Keep `RAX_ARTIFACT_ROOT` outside the RAX checkout and `~/.local/evo` so denying the checkout does not block `<session>/agent-workspace`.
- Avoid defining a global `robot` server in `~/.gemini/config/mcp_config.json`.
- Add `read_file(<agent_venv_root>)` if `RAX_AGENT_PYTHON` is outside `/usr`, `write_file(/tmp/rax-<uid>)` for `RAX_MCP_SOCKET`, and every `RAX_PROTECTED_PATHS` entry under `permissions.deny`.

```json
{
  "agentMode": "accept-edits",
  "enableTerminalSandbox": true,
  "toolPermission": "proceed-in-sandbox",
  "allowNonWorkspaceAccess": false,
  "permissions": {
    "allow": [
      "mcp(robot/*)",
      "read_file(/home/<user>/envs/rax-agent)",
      "write_file(/tmp/rax-<uid>)"
    ],
    "deny": [
      "read_file(/abs/path/to/rax)",
      "read_file(/home/<user>/.config/rax)",
      "read_file(/home/<user>/.gemini)",
      "read_file(/home/<user>/.local/evo)",
      "read_file(/home/<user>/evo_ws)",
      "read_file(/run/evo)"
    ]
  }
}
```

### Ubuntu AppArmor setup for Antigravity

If `agy.log` cites `kernel.apparmor_restrict_unprivileged_userns`, grant userns access to a root-owned copy of the verified `agy` binary instead of disabling host restrictions ([Ubuntu 24.04 release notes](https://documentation.ubuntu.com/release-notes/24.04/#unprivileged-user-namespace-restrictions)):

```bash
sudo install -D -o root -g root -m 0755 "$HOME/.local/bin/agy" /opt/antigravity-cli/bin/agy
sudo tee /etc/apparmor.d/antigravity-cli >/dev/null <<'EOF'
abi <abi/4.0>,
include <tunables/global>

profile antigravity-cli /opt/antigravity-cli/bin/agy flags=(unconfined) {
  userns,
}
EOF
sudo apparmor_parser -r /etc/apparmor.d/antigravity-cli
export PATH="/opt/antigravity-cli/bin:$PATH"
command -v agy   # must print /opt/antigravity-cli/bin/agy
```

Verify on the mock service that `readlink /proc/self/ns/user` differs between host and agent sandbox. Repeat `sudo install` after upgrading `agy`.

## Claude Code

`scripts/start_session.sh` (`--cli claude` / `--preset opus`) runs a host Messages relay so credentials never enter the sandbox:

| `--agent-provider` | Credential |
|---|---|
| `claude-login` (default) | Setup token via `bash scripts/setup_claude_experiment_login.sh` (stored in `~/.config/rax/`, override with `RAX_CLAUDE_EXPERIMENT_DIR`) |
| `anthropic` / `openrouter` | Pass `--key-file /abs/private/key` to `scripts/start_session.sh` (owner-readable, outside checkout) |

## Optional `gemini_generate` tool

The optional `gemini_generate` MCP tool uses Gemini 4 Neon separately from the main coding harness and keeps credentials strictly on the host:

- **Default (OpenRouter):** `~/.config/rax/openrouter.key` (`google/gemini-4-neon`). Override key with `--gemini-key-file` or disable with `--no-gemini`.
- **Google endpoint (`--gemini-provider google --gemini-key-file /abs/private/key`):** Uses the [OpenAI-compatible Gemini endpoint](https://ai.google.dev/gemini-api/docs/openai) (`gemini-4-neon`), refuses redirects, rejects OpenRouter-only `reasoning` fields, and fetches no remote URLs. Because Google omits billed USD on this endpoint, RAX retains the full conservative cost reservation (use provider-side quotas for a hard billing cap).
- [OpenRouter pricing](https://openrouter.ai/google/gemini-4-neon) · [Google Gemini pricing](https://aistudio.google.com/docs/pricing)
