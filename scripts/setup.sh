#!/usr/bin/env bash
# Bootstrap the checkout on Linux. This never starts a session or contacts Evo.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
    "") local_cli=false ;;
    --opencode) local_cli=true ;;
    -h|--help) echo "Usage: scripts/setup.sh [--opencode]"; exit ;;
    *) echo "Usage: scripts/setup.sh [--opencode]" >&2; exit 2 ;;
esac
[[ $# -le 1 && $(uname -s) == Linux ]] || { echo "Expected Linux and at most one option." >&2; exit 2; }
export PATH="$HOME/.local/bin:$PATH"
packages=()
for dep in git:git curl:curl bwrap:bubblewrap socat:socat; do
    command -v "${dep%:*}" >/dev/null || packages+=("${dep#*:}")
done
if (( ${#packages[@]} )); then
    command -v apt-get >/dev/null || { echo "Install these packages then rerun: ${packages[*]}" >&2; exit 1; }
    sudo_cmd=()
    if (( EUID != 0 )); then sudo_cmd=(sudo); fi
    "${sudo_cmd[@]}" apt-get update
    "${sudo_cmd[@]}" apt-get install -y --no-install-recommends "${packages[@]}"
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/install.sh -o "$tmp/install-uv.sh"
    UV_UNMANAGED_INSTALL="$HOME/.local/bin" sh "$tmp/install-uv.sh"
fi
uv sync --locked --group test
mkdir -p "$HOME/.local/bin"
ln -sfn "$PWD/scripts/rax" "$HOME/.local/bin/rax"
ln -sfn "$PWD/scripts/rax" "$PWD/.venv/bin/rax"
if "$local_cli"; then
    case "$(uname -m)" in aarch64|arm64) arch=arm64 ;; x86_64) arch=x64 ;; *) echo "Unsupported OpenCode architecture" >&2; exit 1 ;; esac
    pkg="cli-linux-$arch"
    read -r digest archive < <(grep -F "  $pkg-" rax/harness/opencode.sha512)
    version=${archive#"$pkg-"}
    dest="$HOME/.local/bin/rax-opencode"
    if [[ ! -x "$dest" ]] || [[ "$(HOME="$tmp" "$dest" --version 2>/dev/null || true)" != "opencode v${version%.tgz}" ]]; then
        curl -fsSL --retry 2 --connect-timeout 15 "https://registry.npmjs.org/@opencode/$pkg/-/$archive" -o "$tmp/$archive"
        (cd "$tmp" && echo "$digest  $archive" | sha512sum --check --status)
        tar -xOzf "$tmp/$archive" package/bin/opencode > "$tmp/opencode"
        install -D -m 755 "$tmp/opencode" "$dest"
    fi
fi
.venv/bin/python -m rax.harness.bwrap
echo 'Ready. Run `rax --help` (ensure ~/.local/bin is on PATH, or activate with: source .venv/bin/activate).'
