# Evo agent harnesses and model providers

RAX runs the Evo robot service (`services.controller.frontend`) on the host and
exposes the robot tools over MCP. An agent harness runs in the session workspace
and controls Evo only through those tools.

| Harness | CLI | Launch path | Model authentication |
|---|---|---|---|
| Claude Code | `claude` | `scripts/start_agent.sh` (manages workspace, host Messages relay, sandbox, and robot service) | Host relay (`claude-login`, `anthropic`, or `openrouter`) |
| Antigravity CLI | `agy` | Manual host robot service + `agy` in the session workspace | Google OAuth, Google Cloud / ADC, or `GEMINI_API_KEY` |

## Claude Code

Claude Code is the default managed harness. `scripts/start_agent.sh` starts a
host relay that gives Claude Code a Messages endpoint and keeps model
credentials on the host.

| Session provider | Credential |
|---|---|
| `claude-login` (default) | A Claude setup token from the experiment account |
| `anthropic` | An Anthropic API key |
| `openrouter` | An OpenRouter API key |

For `claude-login`, run `bash scripts/setup_claude_experiment_login.sh` and follow
the prompts. This script also rotates the token. The default credential
directory is `~/.config/rax/`. Set `RAX_CLAUDE_EXPERIMENT_DIR` to override it.

For an API provider, set `--agent-provider` when you create the session. Supply
`--key-file` to `scripts/start_agent.sh` and keep the file outside the checkout
with access restricted to its owner. Use `--agent-model` when creating the
session to select a provider-specific model.

## Antigravity CLI (`agy`)

`scripts/start_agent.sh` currently launches Claude Code only. To run
[Antigravity CLI](https://antigravity.google/docs/getting-started) (`agy`) on
Evo, start the RAX robot service on the host and connect `agy` to it through a
workspace MCP config. Antigravity natively loads the generated `AGENTS.md` rule,
`.agents/skills/*/SKILL.md` skills, and `.agents/mcp_config.json` from the
session workspace.

### Install and authenticate

Install `agy` on the Evo host (default binary location: `~/.local/bin/agy`):

```bash
curl -fsSL https://antigravity.google/cli/install.sh | bash
agy --version
```

Authenticate using one of the supported CLI methods:

| Auth method | Setup |
|---|---|
| Google OAuth (personal account) | Run `agy` and select **Google OAuth**. Locally this opens a browser; over SSH it prints an authorization URL and prompts for the returned code. |
| Google Cloud / Gemini Enterprise | Run `agy` and select **Use a Google Cloud project** (or **Use advanced SSO config** for BYOID/WIF). For headless ADC runs, run `gcloud auth application-default login --project <PROJECT>` and export `AGY_ADC_AUTH=true`. |
| Gemini API key | Set `"modelProvider": "gemini"` in `~/.gemini/antigravity-cli/settings.json` and export `GEMINI_API_KEY` (optionally set `GOOGLE_GEMINI_BASE_URL` for a custom Gemini-compatible endpoint). |

Run `agy models` to list available model slugs. Pass `--model <slug>` and
`--effort <low|medium|high|xhigh|max>` at launch, or switch interactively with
`/model` and `/effort`.

### Sandbox and permissions

Configure `~/.gemini/antigravity-cli/settings.json` before launching on the
robot. Use absolute paths (not `~`) in `read_file` and `write_file` rules when
the terminal sandbox is enabled.

- **Confine the agent to the workspace:** `agy` starts in `auto` mode where
  available, which allows non-workspace file reads without prompting and
  automatically approves commands it classifies as safe outside the sandbox. For
  stricter confinement closer to the Claude Code launcher, set
  `"agentMode": "accept-edits"`, `"enableTerminalSandbox": true`,
  `"toolPermission": "proceed-in-sandbox"`, and
  `"allowNonWorkspaceAccess": false`.
- **Allow the robot MCP server and Python runtime:** Unconfigured MCP tools
  default to **Ask** (and are soft-denied in headless `-p` mode). Add
  `"mcp(robot/*)"` to `permissions.allow`. If `RAX_AGENT_PYTHON` lives outside
  `/usr`, add `read_file(<agent_venv_root>)` so sandboxed scripts can run it.
  Add `write_file(/tmp/rax-<uid>)` (your `id -u`) so sandboxed Python scripts
  using `api.runtime.Context()` can connect to `RAX_MCP_SOCKET`.
- **Block protected host paths:** Rules evaluate as `deny > ask > allow`, and
  denying `read_file` also denies `write_file` and hides the path inside the
  sandbox. Set `RAX_ARTIFACT_ROOT` to a directory **outside** both the RAX
  checkout and Evo's private runtime directory so denying the RAX checkout does
  not block `<session>/agent-workspace` and `agy` does not traverse up into the
  RAX Git repository.

Example `~/.gemini/antigravity-cli/settings.json` (replace `/abs/path/to/...`
and `<user>` / `<uid>` with your host's absolute paths):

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
      "read_file(/home/<user>/.local/evo)",
      "read_file(/home/<user>/evo_ws)",
      "read_file(/run/evo)"
    ]
  }
}
```

Add each path from `RAX_PROTECTED_PATHS` to `permissions.deny` as well. Avoid
defining a global server named `robot` in `~/.gemini/config/mcp_config.json` so
the per-session workspace server takes effect.

### Prepare and start a session

Run these commands from the RAX checkout on the Evo host with
`RAX_ARTIFACT_ROOT` pointing outside the RAX checkout and outside Evo's private
runtime directory (and set Evo's trusted `session_root` to
`$RAX_ARTIFACT_ROOT/sessions`):

```bash
export RAX_ARTIFACT_ROOT=/abs/path/to/rax-runtime
PY="${RAX_PYTHON:-python3}"

session_config=$("$PY" scripts/configure_session.py \
  --robot evo-v3 --task fold_towel --task-file tasks/evo-v3/fold_towel_in_half.md)

{ read -r workspace; read -r rax_socket; } < <(PYTHONPATH="$PWD" "$PY" - "$session_config" <<'PY'
import json, sys
from services.controller.config import Configuration
from harness.claude_cli.launcher import PROJECT, populate_workspace, socket_path

config = Configuration.load(sys.argv[1])
workspace = config.root / "agent-workspace"
workspace.mkdir(mode=0o700, exist_ok=True)
# Set gemini=True if you also pass --key-file to services.controller.frontend below.
populate_workspace(config, workspace, gemini=False)
sock = socket_path(config.root)
(workspace / ".agents" / "mcp_config.json").write_text(json.dumps({
    "mcpServers": {
        "robot": {
            "command": sys.executable,
            "args": [str(PROJECT / "harness/claude_cli/mcp_bridge.py"), str(sock)],
            "timeoutSeconds": 3600,
        }
    }
}, indent=2) + "\n")
print(workspace)
print(sock)
PY
)
```

`populate_workspace` must run before the robot service starts so `skill-library/`
is checked out and `skill_library_merge` is enabled. Setting `timeoutSeconds` to
`3600` (or `-1`) raises `agy`'s default 180-second MCP tool timeout so long
actions and `request_operator` waits (default 900 s, up to 3600 s) do not time
out.

1. **Start the host robot service** in one terminal (leave it running for the
   session):

   ```bash
   PYTHONPATH="$PWD" "$PY" -m services.controller.frontend \
     --config "$session_config" \
     --socket "$rax_socket" \
     --started-at "$(date +%s)"
   ```

2. **Launch `agy`** in another terminal from `"$workspace"` with the session
   environment:

   ```bash
   agent_bin="$(dirname "${RAX_AGENT_PYTHON:-$(command -v python3)}")"
   (
     cd "$workspace"
     RAX_MCP_SOCKET="$rax_socket" \
     PYTHONPATH="$workspace:$workspace/.pylib" \
     PYTHONDONTWRITEBYTECODE=1 \
     PATH="$agent_bin:$PATH" \
       agy --sandbox -i "$(cat START_PROMPT.md)"
   )
   ```

   Inside the interactive TUI, run `/mcp` to confirm the `robot` server is
   connected and `/skills` to confirm the workspace skills loaded. For
   non-interactive runs, replace `-i "$(cat START_PROMPT.md)"` with
   `-p "$(cat START_PROMPT.md)" --output-format stream-json` (and add
   `--model <slug>` or `--effort <level>` as needed). Resume an interrupted
   conversation with `agy --continue` (`-c`), `agy --conversation <id>`, or
   `/resume`.

3. **Arm, disarm, and answer requests** from a third terminal with the same
   `RAX_ARTIFACT_ROOT` using `scripts/rax-operator` (`status`, `arm`,
   `requests`, `reply`, `disarm`), as described in the
   [session setup](../README.md#start-a-session).

Because `agy` runs outside `scripts/start_agent.sh`, it talks directly to its
configured model provider instead of RAX's host Messages relay. As a result,
`model-usage.jsonl`, `model-calls.json`, and `agent-lifecycle.json` are not
written, usage-limit waits and automatic shipping do not run (use
`scripts/rax-operator ship` to archive manually), and the dashboard's Launch,
Stop, and transcript views apply only to Claude Code sessions—though the
dashboard still shows session status, frames, `mcp.jsonl`, arming controls, and
operator requests.

## Optional `gemini_generate` tool

The optional `gemini_generate` tool uses an OpenRouter key at
`~/.config/rax/openrouter.key` by default. With `scripts/start_agent.sh`, pass a
different file with `--gemini-key-file`, add `--gemini-provider google` with a
Google key file for Google's endpoint, or pass `--no-gemini` to omit the tool.
When starting `services.controller.frontend` manually for `agy`, pass
`--key-file /abs/path/to/key` (and optionally `--gemini-provider google`) and
set `gemini=True` in `populate_workspace`. See the
[session setup](../README.md#start-a-session) and [Evo Gemini notes](../EVO_V3.md#google-gemini).
