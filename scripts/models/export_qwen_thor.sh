#!/usr/bin/env bash
# One-time operator build on the target Thor. No robot service is used.
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
home="${RAX_QWEN_HOME:-${HOME}/.cache/rax/qwen}"
mkdir -p "$home"
uv venv --allow-existing --system-site-packages --python /usr/bin/python3 "$home/venv"
uv pip install --python "$home/venv/bin/python" "$("$home/venv/bin/python" -I "$root/scripts/models/thor_model.py" requirement)" huggingface-hub pillow
exec "$home/venv/bin/python" -I "$root/scripts/models/thor_model.py" export --home "$home"
