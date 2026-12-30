"""Lightweight CLI argument definitions shared by the session launcher and `scripts/rax start`."""
from __future__ import annotations

import argparse
from pathlib import Path

from rax.service.harnesses import CLIS

DEFAULT_GEMINI_KEY = Path.home() / '.config/rax/openrouter.key'


def add_launcher_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument('--config', type=Path, required=True, help='Operator configuration JSON')
    parser.add_argument(
        '--gemini-key-file',
        type=Path,
        help=f'OpenRouter key enabling gemini_generate (default: {DEFAULT_GEMINI_KEY} if present)',
    )
    parser.add_argument('--gemini-provider', choices=('openrouter', 'google'))
    parser.add_argument('--no-gemini', action='store_true', help='Run without gemini_generate')
    parser.add_argument('--prepare-only', action='store_true', help='Build the session; start no service or model')
    parser.add_argument('--exec-prompt', help='Run non-interactively with this prompt')
    parser.add_argument('--non-interactive', action='store_true', help='Run START_PROMPT.md without a terminal UI')
    parser.add_argument('--resume', action='store_true', help="Continue a stopped session's own conversation")
    parser.add_argument('--model', help='CLI model override')
    parser.add_argument('--effort', help='CLI reasoning effort override')
    parser.add_argument('--defer-shipping', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--revision', action='store_true', help='Start a fresh read-only revision in this session')
    parser.add_argument(
        '--seed-policy',
        type=Path,
        help='Seed a compiled PolicyBundle into agent-workspace/code/<task>_policy/ for live in-episode agent handoff',
    )
    return parser


def add_session_launcher_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    add_launcher_arguments(parser)
    parser.add_argument('--cli', choices=CLIS, help='Override the configured CLI')
    parser.add_argument(
        '--run-policy',
        type=Path,
        help='Run a compiled PolicyBundle (policy.json or directory) directly over RAX MCP',
    )
    parser.add_argument('--observe-only', action='store_true', help='Permit only the installed wrist observation path')
    parser.add_argument(
        '--policy-execute',
        action='store_true',
        help='Allow --run-policy to dispatch live robot motions',
    )
    parser.add_argument(
        '--policy-episodes',
        type=int,
        default=1,
        help='Number of sequential episodes for --run-policy (default 1)',
    )
    parser.add_argument('--park-after-policy', type=Path, help=argparse.SUPPRESS)
    return parser
