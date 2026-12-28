#!/usr/bin/env python3
"""Check repository links, examples and generated agent workspaces offline.

Discover task packs on disk. Validate their deployed instructions against the
SDK, registered tools and parsers. See tests/README.md for coverage and limits.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SKIP_PARTS = frozenset({".git", ".venv", ".local-runtime", ".pytest_cache", "node_modules"})
INLINE_LINK_RE = re.compile(r"!?\[([^\]]*)\]\(([^)]*)\)")
REF_DEF_RE = re.compile(r"^\s{0,3}\[([^\]]+)\]:\s*(\S+)", re.MULTILINE)
HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)
FENCE_RE = re.compile(r"(^|\n)([`~]{3,})[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)


def _strip_code(text: str) -> str:
    """Remove fenced code blocks and inline code spans while keeping line count aligned."""
    def _blank(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    cleaned = FENCE_RE.sub(_blank, text)
    return re.sub(r"`[^`\n]*`", lambda m: " " * len(m.group(0)), cleaned)


def heading_slugs(md_text: str) -> set[str]:
    """Return GitHub Flavored Markdown heading slugs (handling duplicate `-1`, `-2` suffixes)."""
    cleaned = FENCE_RE.sub("", md_text)
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    for match in HEADING_RE.finditer(cleaned):
        raw = match.group(1)
        raw = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
        raw = re.sub(r"<[^>]+>", "", raw)
        raw = raw.replace("`", "")
        slug = raw.strip().lower()
        slug = re.sub(r"[^\w\s-]", "", slug)
        slug = re.sub(r"\s", "-", slug)
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        slugs.add(slug if seen == 0 else f"{slug}-{seen}")
    return slugs


def _line_number(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def check_markdown_file(md_path: Path, root: Path, *, slug_cache: dict[Path, set[str]] | None = None) -> list[str]:
    """Check every inline and reference link in `md_path` relative to `root`."""
    root = root.resolve()
    md_path = md_path.resolve()
    rel = md_path.relative_to(root).as_posix()
    slug_cache = {} if slug_cache is None else slug_cache

    text = md_path.read_text(encoding="utf-8")
    prose = _strip_code(text)
    issues: list[str] = []

    matches: list[tuple[int, str, str]] = []
    for m in INLINE_LINK_RE.finditer(prose):
        matches.append((_line_number(prose, m.start()), m.group(1), m.group(2).strip()))
    for m in REF_DEF_RE.finditer(prose):
        matches.append((_line_number(prose, m.start()), m.group(1), m.group(2).strip()))

    for line, label, raw_target in matches:
        if not raw_target or raw_target == "#":
            issues.append(f"{rel}:{line}: empty link target for [{label}]")
            continue
        target = raw_target.split()[0].strip("<>")
        if target.startswith("file://"):
            issues.append(f"{rel}:{line}: forbidden local file:// URI: {target}")
            continue
        if target.startswith(("http://", "https://", "mailto:")) or "<" in target:
            continue

        path_part, has_hash, frag = target.partition("#")
        dest = (md_path.parent / path_part).resolve() if path_part else md_path
        if not dest.is_relative_to(root):
            issues.append(f"{rel}:{line}: link escapes root ({root.name}): {target}")
            continue
        if not dest.exists():
            issues.append(f"{rel}:{line}: broken link target: {target}")
            continue
        if has_hash:
            if not frag:
                issues.append(f"{rel}:{line}: empty anchor fragment: {target}")
            elif dest.is_file() and dest.suffix.lower() == ".md":
                slugs = slug_cache.get(dest)
                if slugs is None:
                    slugs = heading_slugs(dest.read_text(encoding="utf-8"))
                    slug_cache[dest] = slugs
                if frag not in slugs:
                    issues.append(
                        f"{rel}:{line}: missing heading anchor #{frag} in {dest.relative_to(root).as_posix()}"
                    )
    return issues


def discover_repo_docs(root: Path = ROOT) -> list[Path]:
    """Return repository-level Markdown files (excluding Jinja prompt templates checked via render)."""
    root = root.resolve()
    candidates: list[Path]
    try:
        out = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md"], cwd=root, text=True, stderr=subprocess.DEVNULL
        )
        candidates = [root / line for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        candidates = sorted(root.rglob("*.md"))

    prompts_dir = root / "prompts"
    docs: list[Path] = []
    for path in sorted(set(candidates)):
        if not path.is_file():
            continue
        rel_parts = path.resolve().relative_to(root).parts
        if any(part in SKIP_PARTS for part in rel_parts):
            continue
        # Workspace templates under prompts/ (except README.md) use flattened .agents/skills/
        # paths and Jinja expressions; they are verified after rendering in check_rendered_workspaces().
        if path.resolve().is_relative_to(prompts_dir) and path.name != "README.md":
            continue
        docs.append(path.resolve())
    return docs


def check_repo_docs(root: Path = ROOT) -> tuple[int, list[str]]:
    """Validate all repository-level Markdown files under `root`."""
    from scripts.ci.doc_examples import check_table, examples

    root = root.resolve()
    docs = discover_repo_docs(root)
    cache: dict[Path, set[str]] = {}
    issues: list[str] = []
    for md in docs:
        issues.extend(check_markdown_file(md, root, slug_cache=cache))
        rel = md.relative_to(root).as_posix()
        if rel.startswith('tasks/') and md.name == 'TASK.md':
            continue  # Checked in the deployed layout.
        text = md.read_text()
        for line, problem in examples(text, root):
            issues.append(f'{rel}:{line}: {problem}')
        if rel == 'docs/ARCHITECTURE.md':
            for line, problem in check_table(text):
                issues.append(f'{rel}:{line}: {problem}')
    return len(docs), issues


def check_rendered_workspaces(root=ROOT, *, report=False):
    from scripts.ci.workspace_docs import validate
    return validate(root.resolve(), check_markdown_file, report=report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to check")
    parser.add_argument("--skip-workspaces", action="store_true", help="Skip rendered workspace checks")
    args = parser.parse_args(argv)

    doc_count, issues = check_repo_docs(args.root.resolve())
    ws_count = 0
    if not args.skip_workspaces:
        ws_count, ws_issues = check_rendered_workspaces(args.root, report=True)
        issues.extend(ws_issues)

    if issues:
        print(f"Found {len(issues)} documentation problem(s):", file=sys.stderr)
        for item in sorted(issues):
            print(f"  - {item}", file=sys.stderr)
        return 1
    print(f"Documentation OK ({doc_count} repo docs, {ws_count} rendered workspace docs checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
