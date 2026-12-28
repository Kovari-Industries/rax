#!/usr/bin/env python3
"""Run RAX behavioral, composition, metamorphic, and regression evaluations.

Host-only maintenance and CI script; refuses to run inside a robot-facing RAX session.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.harness import CATEGORIES, run_evals


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host eval command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def format_text(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"BEHAVIORAL EVALS: {'OK' if payload['ok'] else 'FAIL'} "
        f"(mode={payload['mode']}, passed={s['passed']}/{s['total']}, llm={payload['llm_status']})"
    ]
    for r in payload["results"]:
        tag = "PASS" if r["ok"] else "FAIL"
        lines.append(f"  [{tag}] {r['category']:<12s} {r['mode']:<7s} {r['id']} ({r['duration_ms']} ms)")
        if not r["ok"]:
            if "error" in r:
                lines.append(f"         ERROR: {r['error']}")
            else:
                lines.append(f"         DETAIL: {json.dumps(r.get('detail', {}))[:240]}")
    return "\n".join(lines)


def format_markdown(payload: dict[str, Any]) -> str:
    s = payload["summary"]
    lines = [
        f"## RAX Behavioral Evals: {'PASS' if payload['ok'] else 'FAIL'}",
        "",
        f"- **Mode:** `{payload['mode']}` (`{payload['llm_status']}`)",
        f"- **Passed:** {s['passed']}/{s['total']}",
        "",
        "| Status | Category | Mode | Scenario | Duration |",
        "|---|---|---|---|---|",
    ]
    for r in payload["results"]:
        lines.append(
            f"| `{'PASS' if r['ok'] else 'FAIL'}` | `{r['category']}` | `{r['mode']}` | `{r['id']}` | {r['duration_ms']} ms |"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    parser.add_argument("--mode", choices=("offline", "llm", "all"), default="offline")
    parser.add_argument("--category", action="append", choices=CATEGORIES, help="Filter by eval category (repeatable)")
    parser.add_argument("--id", action="append", dest="ids", help="Filter by scenario ID (repeatable)")
    parser.add_argument("--preset", help="Harness preset from rax/service/harnesses.toml for --mode llm (e.g. qwen, neon)")
    parser.add_argument("--provider", choices=("openrouter", "google", "openai"), help="LLM API provider")
    parser.add_argument("--model", help="Override LLM model ID for --mode llm")
    parser.add_argument("--base-url", help="Override OpenAI-compatible chat-completions URL")
    parser.add_argument("--skip-if-no-key", action="store_true", help="Skip LLM probes cleanly when no credentials are set")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--markdown", action="store_true", help="Emit Markdown summary table")
    return parser


def main(argv: list[str] | None = None) -> int:
    require_host_checkout()
    args = build_parser().parse_args(argv)
    payload = run_evals(
        args.root.resolve(),
        mode=args.mode,
        categories=args.category,
        ids=args.ids,
        preset=args.preset,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        skip_if_no_key=args.skip_if_no_key,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif args.markdown:
        print(format_markdown(payload))
    else:
        print(format_text(payload))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
