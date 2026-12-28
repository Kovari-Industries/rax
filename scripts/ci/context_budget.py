#!/usr/bin/env python3
"""Measure rendered agent-workspace startup context and eager MCP tool budgets offline.

Host-only maintenance script; refuses to run inside a robot-facing RAX session.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rax.harness import launcher
from rax.robots.evo_v4.contract import CLIENT_TOOLS, CORE_TOOL_NAMES, slim_tool_schema
from rax.robots.mock import MockBackend
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.service.harnesses import CLIS, PROFILES
from rax.workspace import Setup, recipes
from scripts.ci.workspace_docs import discover

STARTUP_FILES = (
    "AGENTS.md",
    "START_PROMPT.md",
    "TASK.md",
    "MCP_SESSION.md",
    "CLAUDE.md",
    "skill-library/INDEX.md",
)
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)


def approx_tokens(byte_count: int) -> int:
    """Rough 4-bytes/token estimate for fast, dependency-free budget comparisons."""
    return math.ceil(byte_count / 4) if byte_count > 0 else 0


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host repo-maintenance command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def _measure_task(
    root: Path,
    task: str,
    task_body: str,
    *,
    cli: str,
    robot: str,
    profile: str,
    local_vision: bool,
    gemini: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="rax-budget-") as tmp:
        scratch = Path(tmp)
        env = {
            "RAX_ARTIFACT_ROOT": str(scratch),
            "RAX_SKILL_LIBRARY": str(scratch / "library"),
        }
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, env))
            stack.enter_context(patch("rax.workspace.build.PROJECT", root))
            config = Configuration(
                root=scratch / "session",
                task=task,
                task_description=task_body,
                agent_cli=cli,
                robot=robot,
                observation_profile=profile,
                subagents=2 if gemini else 0,
            )
            ws = config.root / "agent-workspace"
            if (root / "prompts" / "skills").is_dir():
                stack.enter_context(patch("rax.workspace.build.SKILL_SOURCE", root / "prompts" / "skills"))
            if (root / "prompts").is_dir() and (root / "sdk").is_dir():
                stack.enter_context(
                    patch(
                        "rax.workspace.recipes.AGENT",
                        replace(recipes.AGENT, template=root / "prompts", sdk=root / "sdk"),
                    )
                )
            stack.enter_context(patch("rax.workspace.setup.staged_models_ready", return_value=local_vision))
            stack.enter_context(patch("rax.workspace.setup.staged_vision_menu", return_value=[]))
            stack.enter_context(patch.object(launcher.agent_env, "sync"))

            setup = Setup.from_config(config, gemini=gemini, local_vision=local_vision)
            launcher.populate_workspace(config, ws, gemini=gemini)

            backend = (
                MockBackend(config)
                if robot == "mock"
                else SimpleNamespace(
                    tools=lambda: [slim_tool_schema(t) for t in CLIENT_TOOLS],
                    core_tools=CORE_TOOL_NAMES,
                )
            )
            with patch("rax.service.frontend.LocalVisionService.try_create", return_value=None):
                frontend = Frontend(SimpleNamespace(config=config), backend, gemini=gemini, vision=local_vision)
                mcp_list = frontend.mcp_tools()
                all_list = frontend.tools()

        startup_files: dict[str, dict[str, int]] = {}
        startup_files_bytes = 0
        for rel in STARTUP_FILES:
            path = ws / rel
            if path.is_file():
                size = path.stat().st_size
                startup_files[rel] = {"bytes": size, "tokens_est": approx_tokens(size)}
                startup_files_bytes += size

        mcp_wire = json.dumps(mcp_list, separators=(",", ":")).encode("utf-8")
        all_wire = json.dumps(all_list, separators=(",", ":")).encode("utf-8")
        mcp_by_tool = sorted(
            (
                {
                    "name": t["name"],
                    "bytes": len(json.dumps(t, separators=(",", ":")).encode("utf-8")),
                }
                for t in mcp_list
            ),
            key=lambda item: (-item["bytes"], item["name"]),
        )

        skills: list[dict[str, Any]] = []
        frontmatter_bytes = 0
        skills_total_bytes = 0
        for skill_md in sorted((ws / ".agents" / "skills").glob("*/SKILL.md")):
            raw = skill_md.read_bytes()
            text = raw.decode("utf-8", errors="replace")
            fm_match = FRONTMATTER_RE.match(text)
            fm_size = len(fm_match.group(1).encode("utf-8")) if fm_match else 0
            frontmatter_bytes += fm_size
            skills_total_bytes += len(raw)
            skills.append(
                {
                    "name": skill_md.parent.name,
                    "bytes": len(raw),
                    "tokens_est": approx_tokens(len(raw)),
                    "frontmatter_bytes": fm_size,
                }
            )
        skills.sort(key=lambda item: (-item["bytes"], item["name"]))

        startup_total_bytes = startup_files_bytes + len(mcp_wire) + frontmatter_bytes
        return {
            "task": task,
            "cli": cli,
            "robot": robot,
            "profile": profile,
            "local_vision": local_vision,
            "gemini": gemini,
            "startup_files": startup_files,
            "startup_files_bytes": startup_files_bytes,
            "eager_mcp_bytes": len(mcp_wire),
            "eager_mcp_tokens_est": approx_tokens(len(mcp_wire)),
            "eager_mcp_count": len(mcp_list),
            "all_tools_bytes": len(all_wire),
            "all_tools_count": len(all_list),
            "eager_mcp_tools": mcp_by_tool,
            "skill_frontmatter_bytes": frontmatter_bytes,
            "skill_frontmatter_tokens_est": approx_tokens(frontmatter_bytes),
            "startup_total_bytes": startup_total_bytes,
            "startup_total_tokens_est": approx_tokens(startup_total_bytes),
            "skills_count": len(skills),
            "skills_total_bytes": skills_total_bytes,
            "skills_total_tokens_est": approx_tokens(skills_total_bytes),
            "skills": skills,
            "setup_tools_count": len(setup.tools),
        }


def measure_budgets(
    root: Path = ROOT,
    *,
    tasks: list[str] | None = None,
    cli: str = "codex",
    robot: str = "evo-v4",
    profile: str = "rgb-only",
    local_vision: bool = False,
    gemini: bool = False,
    max_mcp_bytes: int | None = None,
    max_startup_bytes: int | None = None,
    max_skills_bytes: int | None = None,
) -> dict[str, Any]:
    issues: list[str] = []
    discovered = discover(root, issues)
    if issues:
        raise ValueError("Task discovery failed: " + "; ".join(issues))

    selected = list(tasks) if tasks else sorted(discovered)
    unknown = [t for t in selected if t not in discovered]
    if unknown:
        raise ValueError(f"Unknown task(s): {', '.join(unknown)} (available: {', '.join(sorted(discovered))})")

    reports = [
        _measure_task(
            root,
            name,
            discovered[name],
            cli=cli,
            robot=robot,
            profile=profile,
            local_vision=local_vision,
            gemini=gemini,
        )
        for name in selected
    ]

    violations: list[str] = []
    for rep in reports:
        t = rep["task"]
        if max_mcp_bytes is not None and rep["eager_mcp_bytes"] > max_mcp_bytes:
            violations.append(f"{t}: eager MCP surface {rep['eager_mcp_bytes']} B > {max_mcp_bytes} B")
        if max_startup_bytes is not None and rep["startup_total_bytes"] > max_startup_bytes:
            violations.append(f"{t}: startup total {rep['startup_total_bytes']} B > {max_startup_bytes} B")
        if max_skills_bytes is not None and rep["skills_total_bytes"] > max_skills_bytes:
            violations.append(f"{t}: skills total {rep['skills_total_bytes']} B > {max_skills_bytes} B")

    return {
        "ok": not violations,
        "violations": violations,
        "reports": reports,
    }


def format_report(payload: dict[str, Any], *, top: int = 8) -> str:
    lines: list[str] = []
    for rep in payload["reports"]:
        lines.append(
            f"=== {rep['task']} ({rep['robot']} / {rep['cli']} / {rep['profile']}"
            f"{' / vision' if rep['local_vision'] else ''}{' / gemini' if rep['gemini'] else ''}) ==="
        )
        lines.append(
            f"Startup total: {rep['startup_total_bytes']:,} B (~{rep['startup_total_tokens_est']:,} tok)  "
            f"[files={rep['startup_files_bytes']:,} B, eager_mcp={rep['eager_mcp_bytes']:,} B "
            f"({rep['eager_mcp_count']}/{rep['all_tools_count']} tools), "
            f"skill_index={rep['skill_frontmatter_bytes']:,} B]"
        )
        for name, info in rep["startup_files"].items():
            lines.append(f"  {name:<26s} {info['bytes']:>7,} B  (~{info['tokens_est']:,} tok)")
        lines.append(
            f"Mounted skills ({rep['skills_count']}): {rep['skills_total_bytes']:,} B "
            f"(~{rep['skills_total_tokens_est']:,} tok on demand)"
        )
        shown = rep["skills"] if top <= 0 else rep["skills"][:top]
        for item in shown:
            lines.append(
                f"  {item['name']:<26s} {item['bytes']:>7,} B  (~{item['tokens_est']:,} tok, "
                f"frontmatter {item['frontmatter_bytes']} B)"
            )
    if payload["violations"]:
        lines.append("BUDGET VIOLATIONS:")
        for v in payload["violations"]:
            lines.append(f"  - {v}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", help="Task ID to measure (repeatable; default: all tasks)")
    parser.add_argument("--cli", choices=CLIS, default="codex")
    parser.add_argument("--robot", choices=("evo-v4", "mock"), default="evo-v4")
    parser.add_argument("--profile", choices=PROFILES, default="rgb-only")
    parser.add_argument("--local-vision", action="store_true")
    parser.add_argument("--gemini", action="store_true")
    parser.add_argument("--top", type=int, default=8, help="Show top N largest mounted skills (0 for all)")
    parser.add_argument("--max-mcp-bytes", type=int, help="Fail if eager MCP wire JSON exceeds N bytes")
    parser.add_argument("--max-startup-bytes", type=int, help="Fail if startup total exceeds N bytes")
    parser.add_argument("--max-skills-bytes", type=int, help="Fail if total mounted skills exceed N bytes")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    require_host_checkout()
    args = build_parser().parse_args(argv)
    payload = measure_budgets(
        root,
        tasks=args.task,
        cli=args.cli,
        robot=args.robot,
        profile=args.profile,
        local_vision=args.local_vision,
        gemini=args.gemini,
        max_mcp_bytes=args.max_mcp_bytes,
        max_startup_bytes=args.max_startup_bytes,
        max_skills_bytes=args.max_skills_bytes,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(format_report(payload, top=args.top))
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
