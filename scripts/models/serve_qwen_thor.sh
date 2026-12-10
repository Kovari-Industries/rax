#!/usr/bin/env bash
# Operator-owned inference only. May remain running across RAX sessions.
set -euo pipefail
home="${RAX_QWEN_HOME:-$HOME/.cache/rax/qwen}"
[[ -f "$home/ready.json" ]] || { echo "Run scripts/models/export_qwen_thor.sh first." >&2; exit 1; }
export HF_HUB_OFFLINE=1
exec "$home/venv/bin/python" -I "$(dirname "$0")/thor_model.py" serve --home "$home" "$@"
