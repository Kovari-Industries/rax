# Evo agent harnesses and model providers

RAX runs the Evo robot service (`services.controller.frontend`) on the host and
exposes the robot tools over MCP. An agent harness runs in the session workspace
and controls Evo only through those tools.

| Harness | CLI | Launch path | Model authentication |
|---|---|---|---|
| Claude Code | `claude` | `scripts/start_agent.sh` (manages workspace, host Messages relay, sandbox, and robot service) | Host relay (`claude-login`, `anthropic`, or `openrouter`) |
| Codex CLI | `codex` | Manual host robot service and a workspace `.codex/config.toml` | `codex login` |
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

## Codex CLI

Install the Codex CLI and run `codex login` as the CLI user. On a headless
host, use `codex login --device-auth` if your account supports device sign-in.
Use `codex login status` to check the login. [Codex CLI setup](https://developers.openai.com/codex/cli/)

The shared setup below writes the `robot` MCP definition to the new
workspace's `.codex/config.toml`. It also sets a shell permission profile
with access to system tools and the workspace. The CLI starts the stdio bridge
and calls RAX tools through it. For this profile, use the MCP tools directly.
Python controllers that open the session socket from a sandboxed shell need
access to that socket under the site's permission profile. Keep Evo's native
socket and operator files private. [Codex permissions](https://developers.openai.com/codex/permissions)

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

Check **Sandbox Mode** in `/config` on the target host before physical use.
If the CLI hides that option, check the startup log for
`Terminal sandbox unavailable`. To select the log location, add
`--log-file "$(dirname "$session_config")/agy.log"` to the launch command.
On Linux, AppArmor can block the unprivileged user namespaces the CLI needs.
An MCP call to a mock robot can still succeed in this state. [Sandbox availability](https://antigravity.google/docs/sandbox#antigravity-cli)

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

### Ubuntu AppArmor setup for Antigravity

Use this procedure if the startup log names
`kernel.apparmor_restrict_unprivileged_userns`. Keep the host setting enabled.
Give the installed CLI permission to create the user namespace for its terminal
sandbox. The profile attaches to one executable at a root-owned path.
[Ubuntu user namespace restrictions](https://documentation.ubuntu.com/release-notes/24.04/#unprivileged-user-namespace-restrictions)

After the Google installer verifies the download, run these commands on the
host. The `sudo` commands require a host administrator.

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
```

In the operator shell, select the profiled executable before you start the
session. Confirm that `command -v agy` prints `/opt/antigravity-cli/bin/agy`.
To keep this selection for new shells, add the export to your shell startup
file after other changes to `PATH`.

```bash
export PATH="/opt/antigravity-cli/bin:$PATH"
command -v agy
```

Start a fresh CLI session. In `/config`, check that **Sandbox Mode** is on
and **Tool Permission** is `proceed-in-sandbox`. To check isolation on the
mock service, run `readlink /proc/self/ns/user` in the host shell. Ask the
agent to run the same command in its terminal sandbox. The namespace IDs
must differ. After a CLI update, copy the new verified executable to the
same root-owned path.

## Prepare the workspace and start the host service

For Codex or Antigravity, create a fresh session with the command under
[Start a session](../README.md#start-a-session). Keep the same Bash terminal
open in the RAX checkout. It holds `session_config` and the exported
`RAX_ARTIFACT_ROOT`. Run the following once for this session.

```bash
host_python="${RAX_PYTHON:-python3}"
workspace="$(dirname "$session_config")/agent-workspace"
rax_socket=$("$host_python" - "$session_config" <<'PY'
import json
import sys
from harness.claude_cli.launcher import PROJECT, populate_workspace, socket_path
from services.controller.config import Configuration

config = Configuration.load(sys.argv[1])
workspace = config.root / "agent-workspace"
workspace.mkdir(mode=0o700)
populate_workspace(config, workspace, gemini=False)
sock = socket_path(config.root)
args = ["-I", str(PROJECT / "harness/claude_cli/mcp_bridge.py"), str(sock)]

codex = workspace / ".codex"
codex.mkdir()
(codex / "config.toml").write_text(f"""\
default_permissions = "rax"

[permissions.rax.filesystem]
":minimal" = "read"
":workspace_roots" = "write"

[permissions.rax.network]
enabled = false

[mcp_servers.robot]
command = {json.dumps(sys.executable, ensure_ascii=False)}
args = {json.dumps(args, ensure_ascii=False)}
tool_timeout_sec = 3660
required = true
""")
server = {"command": sys.executable, "args": args, "timeoutSeconds": 3660}
(workspace / ".agents/mcp_config.json").write_text(
    json.dumps({"mcpServers": {"robot": server}}, indent=2) + "\n"
)
print(sock)
PY
)
```

This prepares the task, skills, and skill library. Both client configurations
point to the same session socket. Their timeouts allow a full operator wait.
Start the frontend once, after the preparation command succeeds.

```bash
PYTHONPATH="$PWD" "$host_python" -m services.controller.frontend \
  --config "$session_config" --socket "$rax_socket" --started-at "$(date +%s)" &
rax_service_pid=$!
```

Wait for `MCP listening on` and check that the printed path matches
`$rax_socket`. Set the client environment in this terminal. If the session
sets `--agent-python`, use that interpreter for `RAX_AGENT_PYTHON` here.

```bash
export RAX_MCP_SOCKET="$rax_socket"
export PYTHONPATH="$workspace:$workspace/.pylib"
export PYTHONDONTWRITEBYTECODE=1
export PATH="$(dirname "${RAX_AGENT_PYTHON:?Set the absolute agent Python path}"):$PATH"
```

Start **one** client from the README. Review the generated workspace path
before accepting the trust prompt. Check the `robot` connection with
`/mcp` in that session. In Antigravity, the standalone `agy mcp list` command
can show an empty list when the session has an active workspace server.
The `/skills` command also lists the workspace
skills. For a later Antigravity run, `-i "$(cat START_PROMPT.md)"` supplies an
initial interactive prompt. For a headless run, use `-p "$(cat START_PROMPT.md)"
--output-format stream-json` from the workspace. Use `agy --continue` to
resume a conversation. [Codex CLI](../README.md#codex-cli) · [Antigravity CLI](../README.md#antigravity-cli)

Use a second operator terminal with the same artifact root for arming, disarming,
and replies. At the end of the run, disarm and confirm the measured stop, exit
the CLI, and stop the host frontend in the preparation terminal.

```bash
kill "$rax_service_pid"
wait "$rax_service_pid"
```

Manual clients use their own model accounts. RAX still records MCP calls,
frames, and operator requests. The dashboard's launcher, transcript, model
usage, and automatic shipping depend on the managed Claude launcher.

## Optional `gemini_generate` tool

The optional `gemini_generate` tool uses an OpenRouter key at
`~/.config/rax/openrouter.key` by default. With `scripts/start_agent.sh`, pass a
different file with `--gemini-key-file`, add `--gemini-provider google` with a
Google key file for Google's endpoint, or pass `--no-gemini` to omit the tool.
When starting `services.controller.frontend` manually for Codex or Antigravity, pass
`--key-file /abs/path/to/key` (and optionally `--gemini-provider google`) and
set `gemini=True` in `populate_workspace`. See the
[session setup](../README.md#start-a-session) and [Evo Gemini notes](../EVO_V3.md#google-gemini).
