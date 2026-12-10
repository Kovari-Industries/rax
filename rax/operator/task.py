"""Host-only task-pack scaffolding and offline hygiene checks (`scripts/rax task`).

Never imports `tasks/` statically (preserving the `rax/` dependency DAG) and
refuses to run inside a robot-facing RAX agent session (`RAX_MCP_SOCKET`).
"""
from __future__ import annotations

import argparse
import ast
import os
from pathlib import Path
import re
from typing import Any

from rax.storage_root import PROJECT as PROJECT_ROOT
from sdk.policy_contract import check_policy_bundle

TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
INLINE_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]*)\)")
FENCE_RE = re.compile(r"(^|\n)([`~]{3,})[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)
FORBIDDEN_AGENT_SNIPPETS = (
    "evo_ws",
    "/run/evo",
    "~/.local/evo",
    "agent.sock",
    "torso camera",
    "no physical grippers",
    "absent on current hardware",
    "fresh torso and wrist",
    "jetson-112",
)


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host task-pack command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def _strip_code(text: str) -> str:
    cleaned = FENCE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    return re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), cleaned)


def _starter_task_md(task: str, *, goal: str | None = None) -> str:
    title = task.replace("_", " ").replace("-", " ").strip().capitalize()
    goal_text = (goal or f"Complete the `{task}` task cleanly and report measured outcomes.").strip()
    return (
        f"# {title}\n\n"
        "## Goal\n\n"
        f"{goal_text}\n\n"
        "## Constraints\n\n"
        "- Act only through the workspace `robot` MCP tools or `api.runtime.Context`.\n"
        "- Inspect fresh observations before and after each physical action, and verify measured stops.\n\n"
        "## Report\n\n"
        "- Summarize key observations, actions taken, measured outcome, and any open issues.\n"
    )


def init_task(
    task: str,
    *,
    goal: str | None = None,
    with_references: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Scaffold a minimal `tasks/<task>/TASK.md` pack without clobbering existing files."""
    require_host_checkout()
    if not TASK_ID_RE.fullmatch(task):
        raise ValueError(f"Invalid task ID {task!r}; use only [A-Za-z0-9_-]+")
    task_dir = (project_root / "tasks" / task).resolve()
    tasks_root = (project_root / "tasks").resolve()
    if not task_dir.is_relative_to(tasks_root):
        raise ValueError(f"Task directory escapes tasks/: {task!r}")
    task_file = task_dir / "TASK.md"
    if task_file.exists():
        raise FileExistsError(f"Task already exists: {task_file.relative_to(project_root)}")

    task_dir.mkdir(parents=True, exist_ok=True)
    task_file.write_text(_starter_task_md(task, goal=goal), encoding="utf-8")
    references_dir: str | None = None
    if with_references:
        ref = task_dir / "references"
        ref.mkdir(exist_ok=True)
        references_dir = str(ref.relative_to(project_root))

    return {
        "ok": True,
        "task": task,
        "task_file": str(task_file.relative_to(project_root)),
        "references_dir": references_dir,
        "next_steps": [
            f"scripts/rax task check {task}",
            f"scripts/rax run {task}",
        ],
    }


def _check_one_pack(task_dir: Path, project_root: Path) -> dict[str, Any]:
    task = task_dir.name
    errors: list[str] = []
    warnings: list[str] = []
    policy_reports: list[dict[str, Any]] = []
    python_files = 0
    reference_files = 0

    if not TASK_ID_RE.fullmatch(task):
        errors.append(f"Invalid task directory name {task!r}; expected [A-Za-z0-9_-]+")

    task_md = task_dir / "TASK.md"
    if not task_md.is_file():
        lower_matches = [p.name for p in task_dir.iterdir() if p.is_file() and p.name.lower() == "task.md"]
        if lower_matches:
            errors.append(f"Expected exact filename TASK.md, found {lower_matches[0]!r}")
        else:
            errors.append("Missing TASK.md")
    else:
        text = task_md.read_text(encoding="utf-8")
        if not text.strip():
            errors.append("TASK.md is empty")
        lowered = text.lower()
        for forbidden in FORBIDDEN_AGENT_SNIPPETS:
            if forbidden in lowered:
                errors.append(f"TASK.md contains forbidden host/stale snippet: {forbidden!r}")
        prose = _strip_code(text)
        for match in INLINE_LINK_RE.finditer(prose):
            raw_target = match.group(2).strip()
            if not raw_target or raw_target == "#":
                errors.append(f"TASK.md has empty link target for [{match.group(1)}]")
                continue
            target = raw_target.split()[0].strip("<>")
            if target.startswith("file://"):
                errors.append(f"TASK.md contains forbidden file:// URI: {target}")
                continue
            if target.startswith(("http://", "https://", "mailto:", "#")) or "<" in target:
                continue
            path_part = target.partition("#")[0]
            if not path_part:
                continue
            resolved = (task_md.parent / path_part).resolve()
            if not resolved.is_relative_to(task_dir.resolve()):
                errors.append(f"TASK.md link escapes task pack: {target}")
            elif not resolved.exists():
                errors.append(f"TASK.md broken link: {target}")

    refs_dir = task_dir / "references"
    if refs_dir.exists():
        if refs_dir.is_symlink() or not refs_dir.is_dir():
            errors.append("references must be a real directory")
        else:
            for item in sorted(refs_dir.rglob("*")):
                if item.is_symlink():
                    errors.append(f"Symlink not allowed in references/: {item.relative_to(task_dir)}")
                elif item.is_file():
                    reference_files += 1
                    if item.stat().st_size == 0:
                        errors.append(f"Empty reference file: {item.relative_to(task_dir)}")

    for py_file in sorted(task_dir.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        if py_file.is_symlink():
            errors.append(f"Symlink not allowed in task pack: {py_file.relative_to(task_dir)}")
            continue
        python_files += 1
        try:
            ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except SyntaxError as exc:
            errors.append(f"{py_file.relative_to(task_dir)}:{exc.lineno}: syntax error: {exc.msg}")

    for policy_json in sorted(task_dir.rglob("policy.json")):
        if "__pycache__" in policy_json.parts:
            continue
        report = check_policy_bundle(policy_json.parent, verify_hashes=True)
        policy_reports.append(
            {
                "bundle": str(policy_json.parent.relative_to(project_root)),
                "ok": report["ok"],
                "errors": report["errors"],
            }
        )
        if not report["ok"]:
            for err in report["errors"]:
                errors.append(f"{policy_json.parent.relative_to(task_dir)}: {err}")

    return {
        "task": task,
        "path": str(task_dir.relative_to(project_root)),
        "ok": not errors,
        "python_files": python_files,
        "reference_files": reference_files,
        "policy_bundles": policy_reports,
        "errors": errors,
        "warnings": warnings,
    }


def check_tasks(task: str | None = None, *, project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Validate one named task pack or all discovered task packs under ``tasks/``."""
    require_host_checkout()
    tasks_root = (project_root / "tasks").resolve()
    if task is not None:
        if not TASK_ID_RE.fullmatch(task):
            raise ValueError(f"Invalid task ID {task!r}; use only [A-Za-z0-9_-]+")
        target = (tasks_root / task).resolve()
        if not target.is_relative_to(tasks_root) or not target.is_dir():
            raise FileNotFoundError(f"Task directory not found: tasks/{task}")
        pack_dirs = [target]
    else:
        pack_dirs = sorted(
            child
            for child in tasks_root.iterdir()
            if child.is_dir()
            and not child.name.startswith((".", "_"))
            and any(p.is_file() and p.name.lower() == "task.md" for p in child.iterdir())
        )

    results = [_check_one_pack(d, project_root) for d in pack_dirs]
    return {
        "ok": all(r["ok"] for r in results) and bool(results),
        "checked": len(results),
        "tasks": results,
    }


def format_check_report(report: dict[str, Any]) -> str:
    lines = [f"TASK PACK CHECK: {'OK' if report['ok'] else 'FAIL'} ({report['checked']} pack(s))"]
    for item in report["tasks"]:
        status = "OK" if item["ok"] else "FAIL"
        lines.append(
            f"  [{status}] {item['task']:<16s} refs={item['reference_files']} "
            f"py={item['python_files']} policies={len(item['policy_bundles'])}"
        )
        for err in item["errors"]:
            lines.append(f"         ERROR: {err}")
    return "\n".join(lines)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="task_command", required=True)

    p_init = sub.add_parser("init", help="Scaffold a new tasks/<task>/TASK.md pack.")
    p_init.add_argument("task", help="Task ID matching [A-Za-z0-9_-]+")
    p_init.add_argument("--goal", help="Initial goal summary written into TASK.md")
    p_init.add_argument("--with-references", action="store_true", help="Also create tasks/<task>/references/")

    p_check = sub.add_parser("check", help="Validate one task pack or all discovered task packs offline.")
    p_check.add_argument("task", nargs="?", help="Optional task ID (default: check all task packs)")
    p_check.add_argument("--json", action="store_true", help="Emit machine-readable JSON")


def cmd_task(args: argparse.Namespace, *, project_root: Path = PROJECT_ROOT) -> tuple[dict[str, Any], int]:
    if args.task_command == "init":
        return (
            init_task(
                args.task,
                goal=args.goal,
                with_references=args.with_references,
                project_root=project_root,
            ),
            0,
        )
    if args.task_command == "check":
        report = check_tasks(args.task, project_root=project_root)
        return report, 0 if report["ok"] else 1
    raise ValueError(f"Unknown task subcommand: {args.task_command!r}")
