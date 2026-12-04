#!/usr/bin/env bash
# Start the CLI and the trusted robot service for one operator configuration.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$project_root"
exec "${RAX_PYTHON:-python3}" "$project_root/rax/harness/session_launcher.py" "$@"
