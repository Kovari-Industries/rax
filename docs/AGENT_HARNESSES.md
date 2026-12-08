# Evo agent harnesses and model providers

RAX runs the Evo robot service (`rax.service.frontend`) on the host and
exposes the robot tools over MCP. **This boundary is mandatory:** an agent
harness must run inside a launcher-managed session workspace
(`scripts/start_session.sh` or `scripts/rax run|learn`) and interact with Evo
**only** through the RAX tool interface (`robot` MCP tools or workspace Python
using `api.runtime.Context` over `RAX_MCP_SOCKET`). Do not bypass the launcher
by driving the robot or `rax.service.frontend` from an unsandboxed
host-repo coding session. See [`AGENTS.md`](../AGENTS.md).

| Harness | CLI | Launch path | Model authentication |
|---|---|---|---|
| Local Qwen (default) | `qwen` | `scripts/start_session.sh` | None after export |
| Codex CLI | `codex` | `scripts/start_session.sh` | `codex login` |
| Antigravity CLI | `agy` | `scripts/start_session.sh` | Google OAuth, ADC or Gemini API key |
| Claude Code | `claude` | `scripts/start_session.sh` | Host Messages relay |

Create the session under `~/.local/share/rax/sessions`. To use a different
artifact root, set `RAX_ARTIFACT_ROOT` outside the RAX checkout and Evo's
private runtime. Set Evo's trusted `session_root` to the selected root's
`sessions` directory. Choose `--cli codex` or `--cli agy`.

```bash
session_config=$(python3 scripts/configure_session.py --cli agy --task inspect \
  --task-text 'Inspect the camera images and report the robot status.')
bash scripts/start_session.sh --config "$session_config"
```

The launcher installs the workspace and starts the host frontend. It passes the
start prompt to the CLI and stops both processes at session exit. For headless
use, add `--non-interactive` or `--exec-prompt "Read status."`. Use
`--prepare-only` to inspect files before launch. Launch that prepared session
with the same command and omit `--prepare-only`. Use `--resume` after a run
stops. Codex resumes its last conversation for that workspace. Antigravity
receives the resume prompt in the same workspace and reads the saved progress.

The default Evo workspace on `jetson-112` uses `evo-v4` and `rgb-only`.
All harness presets use the same RAX tool contract. Select
`--observation-profile rgbd` when the station supplies registered depth.

## Coding agent harness models

New sessions use Qwen3.5-4B on the station. Saved sessions retain their configured provider.

| Preset (`--preset`) | CLI (`--cli`) | Model ID | Effort | Speed tier |
|---|---|---|---|---|
| **`qwen` (default)** | `qwen` | `Qwen/Qwen3.5-4B` | `none` | Local TensorRT |
| **`sol`** | **`codex`** | **`gpt-6.2-sol`** | **`xhigh`** | **`ultrafast`** |
| `astra` | `codex` | `gpt-6.2-astra` | `xhigh` | `fast` |
| `neon` | `agy` | `gemini-4-neon-high` | `high` | — |
| `opus` | `claude` | `claude-opus-5-5` (`anthropic/claude-opus-5.5` on OpenRouter) | `xhigh` | — |

Pass `--preset qwen|sol|astra|neon|opus` (or `--cli`, `--agent-model`, and
`--agent-effort`) to `scripts/configure_session.py`. When `--preset` and
`--cli` are omitted, the launcher selects the local Qwen export. At launch, `--model` and `--effort`
override those settings, and the launcher saves its selections for `--resume`.
[Codex service tiers](https://learn.chatgpt.com/docs/config-file/config-reference)
· [Antigravity model selection](https://antigravity.google/docs/models)

## Local Qwen on Thor

Run `scripts/export_qwen_thor.sh` once on the target GPU with JetPack 7.1, system TensorRT and `uv` installed. Internet access is needed to stage the pinned Qwen checkpoint and NVIDIA runtime. The exporter builds both TensorRT engines and checks image inference. It writes the build profile and first and warm image timings to `~/.cache/rax/qwen/ready.json`. Set `RAX_QWEN_HOME` to use another operator-owned directory outside all agent workspaces. Rebuild after a TensorRT or GPU change.

```text
Thor GPU and TensorRT <── private inference socket ── sandboxed Qwen agent
                                                       │
                                                       └── RAX MCP ── Evo
```

The launcher keeps the model in memory for the session and disables thinking. The agent can inspect images, call session tools and run workspace Python. Images use a separate local model call to record visible evidence before the next action. Each inference counts against the session budget. The usage log records elapsed time and token counts. It has no network, GPU device or cloud credential. The local harness runs the task without a chat prompt. A missing export or failed Bubblewrap preflight stops startup before the robot service starts. On Ubuntu, see [Bubblewrap namespace setup](#bubblewrap-namespace-setup). Use an explicit cloud preset when you need its interactive CLI. Resuming starts a new inference context with workspace progress and the remaining call budget.

### Bubblewrap namespace setup

Run the preflight on `jetson-112` as the account that will start Qwen. It uses the launcher's namespace and capability flags to run `/usr/bin/true` in the sandbox. It starts no model or robot service.

```bash
cd /home/benson/rax
.venv/bin/python -c 'from rax.harness.qwen import preflight; preflight(); print("PASS: Qwen Bubblewrap sandbox")'
```

If this passes, no change is needed. On Ubuntu 24.04, an error such as `Failed RTM_NEWADDR: Operation not permitted` can occur when the unprivileged user namespace restriction is enabled and the Bubblewrap profile is missing. On this Thor, the launcher selects the system binary at `/usr/bin/bwrap`. Keep `kernel.apparmor_restrict_unprivileged_userns=1`. [Ubuntu describes the namespace restriction in its release notes.](https://documentation.ubuntu.com/release-notes/24.04/#unprivileged-user-namespace-restrictions)

When no other AppArmor profile attaches to `/usr/bin/bwrap`, a station administrator can enable Ubuntu's packaged profile. It permits Bubblewrap to set up the namespace and denies capabilities to the programs it starts. Review the APT transaction before accepting it. Run these commands in a host terminal.

```bash
(
  set -e
  sudo apt-get install --no-install-recommends apparmor-profiles
  src=/usr/share/apparmor/extra-profiles/bwrap-userns-restrict
  dst=/etc/apparmor.d/bwrap-userns-restrict
  [ "$src" -ef "$dst" ] || sudo ln -sT "$src" "$dst"
  sudo /usr/sbin/apparmor_parser -r "$dst"
)
```

The link keeps the profile active across boots and uses the copy maintained by APT. Loading the profile takes effect for the next Bubblewrap process. Run the **same preflight as the session user without sudo**. A pass confirms namespace setup. If it still fails, keep the session stopped and have the administrator inspect the loaded profiles and the kernel log immediately after the failed check.

```bash
sudo aa-status | grep -E 'bwrap|unpriv_bwrap'
sudo journalctl -k --since '5 minutes ago' -g 'apparmor.*(bwrap|userns)' --no-pager
```

### Thor verification

Run the export script to record local latency. To test the model, image bridge and action loop without a robot, run the following command from this checkout with the test dependencies installed.

```sh
RAX_TEST_QWEN_EXPORT="${RAX_QWEN_HOME:-$HOME/.cache/rax/qwen}" .venv/bin/python -m pytest -q tests/unit/test_qwen.py
```

The following measurements used the Jetson Thor in `jetson-112`, TensorRT 10.13.3.9 and Edge-LLM 0.11.1. Engine load time and robot I/O are excluded.

| Offline test | Observed inference time |
|---|---:|
| First 224 × 224 image, one-word color answer | 154 ms |
| Three warm color answers, median (range) | 146 ms (142–160 ms) |
| Select the fixture tool, inspect pixels, report the result | 2.20 s total over three model calls |

Prompt length, image size, output length and other GPU workloads can change the result. A physical room-mapping trial needs separate qualification.

## Codex CLI

Install the Codex CLI and run `codex login` as the CLI user. On a headless
host, use `codex login --device-auth` if your account supports device sign-in.
Use `codex login status` to check the login. [Codex CLI setup](https://developers.openai.com/codex/cli/)

The launcher writes the `robot` MCP definition to the new
workspace's `.codex/config.toml`. It also sets a shell permission profile
with access to system tools and the workspace. The CLI starts the stdio bridge
and calls RAX tools through it. For this profile, use the MCP tools directly.
Python controllers that open the session socket from a sandboxed shell need
access to that socket under the site's permission profile. Keep Evo's native
socket and operator files private. [Codex permissions](https://developers.openai.com/codex/permissions)

## Antigravity CLI (`agy`)

Antigravity natively loads the generated `AGENTS.md` rule,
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
`Terminal sandbox unavailable`. Read `agy.log` in the session directory.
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
      "read_file(/home/<user>/.gemini)",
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

## Claude Code

Select `--cli claude` (or `--preset opus`) to use Claude Code. `scripts/start_session.sh` delegates Claude sessions to the host Messages relay and keeps model credentials on the host.

| Session provider | Credential |
|---|---|
| `claude-login` (default) | A Claude setup token from the experiment account |
| `anthropic` | An Anthropic API key |
| `openrouter` | An OpenRouter API key |

For `claude-login`, run `bash scripts/setup_claude_experiment_login.sh` and follow
the prompts. This script also rotates the token. The default credential
directory is `~/.config/rax/`. Set `RAX_CLAUDE_EXPERIMENT_DIR` to override it.

For an API provider, set `--agent-provider` when you create the session. Supply
`--key-file` to `scripts/start_session.sh` and keep the file outside the checkout
with access restricted to its owner. Use `--agent-model` when creating the
session to select a provider-specific model.

## Optional `gemini_generate` tool

The optional `gemini_generate` tool uses an OpenRouter key at
`~/.config/rax/openrouter.key` by default. With `scripts/start_session.sh`, pass
`--gemini-key-file` to select a different credential file. Add
`--gemini-provider google` for Google's endpoint. Use `--no-gemini` to omit
the tool. When changing providers on resume, select the new provider's key file.
Only the host frontend needs the key. [Evo Gemini notes](EVO_V4.md#google-gemini)

Both providers use Gemini 4 Neon. OpenRouter uses `google/gemini-4-neon`.
The Google endpoint uses `gemini-4-neon`. The tool has a separate session
budget and reserves cost at Neon's standard rates. The session's main model
uses its own account and budget. [OpenRouter model and pricing](https://openrouter.ai/google/gemini-4-neon)
· [Google Gemini API pricing](https://aistudio.google.com/docs/pricing)
