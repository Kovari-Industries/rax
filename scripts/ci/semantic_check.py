#!/usr/bin/env python3
"""Prompt/skill dependency graph, deterministic semantic hygiene linter, and optional fresh-context LLM reviewer.

Host-only maintenance and CI script; refuses to run inside a robot-facing RAX session.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.request
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rax.workspace import CAPABILITIES, Setup, build, parse_skill_frontmatter, recipe_for
from rax.workspace.templates import BLOCKS as DEFAULT_BLOCKS_DIR, registry as default_block_registry

AUTHORITY_HIERARCHY = (
    "1. Live host/robot runtime guards and checked-in tool schemas (rax/robots/evo_v3/*.json, rax/service/dispatch.py, sdk/check.py)",
    "2. Generated session contract (MCP_CONTRACT.json, MCP_SESSION.md from rax/workspace/contract_files.py)",
    "3. Canonical core blocks (prompts/blocks/blocks.toml, tier=core) and workspace constitution (prompts/AGENTS.md)",
    "4. Task packs (tasks/*/TASK.md) — within AGENTS.md safety bounds, TASK.md overrides general skills when they disagree",
    "5. Read-only harness skills (prompts/skills/**/SKILL.md)",
    "6. Agent-authored persistent skills (skill-library/)",
)

INCONSISTENCY_TYPES = (
    "contradiction",
    "terminology_drift",
    "interface_mismatch",
    "implicit_dependency",
    "scope_conflict",
    "temporal_inconsistency",
    "objective_conflict",
    "undefined_behavior",
    "stale_assumption",
    "duplication",
)
SEVERITIES = ("high", "medium", "low")
SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1, "none": 0}
PASSES = ("local", "dependency", "global")
DUAL_DOC_REQUIRED_TYPES = frozenset({"contradiction", "scope_conflict", "duplication"})

OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL = "google/gemini-4-neon"
GOOGLE_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GOOGLE_MODEL = "gemini-4-neon"
OPENAI_ENDPOINT = "https://api.openai.com/v1/chat/completions"
MAX_LLM_RESPONSE_BYTES = 2 * 1024 * 1024

BLOCK_CALL_RE = re.compile(r"""\{\{\s*block\(\s*["']([^"']+)["']""")
SKILL_LINK_RE = re.compile(r"\((?:\.\./|\.agents/skills/)([a-z0-9-]+)/SKILL\.md(?:#[^)]*)?\)")
TOOL_RE = re.compile(
    r"`((?:evo|rax|vision|mock)_[a-z0-9_]+|gemini_generate|request_operator|skill_library_merge)`"
)
TOOL_WILDCARD_RE = re.compile(r"`((?:evo|rax|vision|mock)_[a-z0-9_]*\*[a-z0-9_]*)`")
HEADLINE_TOOL_RE = re.compile(
    r"^\s*(?:-\s+\*\*`((?:evo|rax|vision|mock)_[a-z0-9_]+)`(?:\s*\([^)]*\))?:?\*\*|#{2,3}\s+.*`((?:evo|rax|vision|mock)_[a-z0-9_]+)`)",
    re.MULTILINE,
)
FENCE_RE = re.compile(r"(^|\n)([`~]{3,})[^\n]*\n.*?\n\2[ \t]*(?=\n|$)", re.DOTALL)
JINJA_RE = re.compile(r"\{%.*?%\}|\{\{.*?\}\}|\{#.*?#\}", re.DOTALL)
FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
INLINE_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
WORD_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
        "it", "of", "on", "or", "that", "the", "this", "to", "with", "when", "if",
    }
)
CONTRACT_TOOL_FILES = (
    "rax/robots/evo_v3/tools.json",
    "rax/robots/evo_v3/elevator_tools.json",
)
GLOBAL_WORKSPACE_CODE = (
    "rax/workspace/setup.py",
    "rax/workspace/recipes.py",
    "rax/workspace/build.py",
    "rax/workspace/templates.py",
    "rax/workspace/contract_files.py",
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host repo-maintenance command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def _load_blocks_registry(root: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load prompts/blocks/blocks.toml under `root` without relying on module-level cache."""
    import tomllib

    blocks_dir = root / "prompts" / "blocks"
    toml_path = blocks_dir / "blocks.toml"
    findings: list[dict[str, Any]] = []
    if not toml_path.is_file():
        return {}, [
            _finding(
                pass_name="local",
                kind="implicit_dependency",
                severity="high",
                documents=["prompts/blocks/blocks.toml"],
                evidence=[{"document": "prompts/blocks/blocks.toml", "quote": "missing file"}],
                suggested_resolution="Restore prompts/blocks/blocks.toml block registry.",
                source="deterministic",
            )
        ]

    if root.resolve() == ROOT.resolve() and blocks_dir.resolve() == DEFAULT_BLOCKS_DIR.resolve():
        # Sanity-check the runtime loader too.
        default_block_registry()

    raw = tomllib.loads(toml_path.read_text(encoding="utf-8")).get("block", [])
    result: dict[str, dict[str, Any]] = {}
    for entry in raw:
        bid = entry.get("id")
        rel_path = entry.get("path")
        tier = entry.get("tier")
        if set(entry) != {"id", "path", "tier"} or tier not in ("core", "mutable"):
            findings.append(
                _finding(
                    pass_name="local",
                    kind="interface_mismatch",
                    severity="high",
                    documents=["prompts/blocks/blocks.toml"],
                    rules=[str(bid or "")],
                    evidence=[{"document": "prompts/blocks/blocks.toml", "quote": str(entry)}],
                    suggested_resolution="Ensure every [[block]] entry has id, path, and tier in {core, mutable}.",
                    source="deterministic",
                )
            )
            continue
        if bid in result:
            findings.append(
                _finding(
                    pass_name="local",
                    kind="contradiction",
                    severity="high",
                    documents=["prompts/blocks/blocks.toml"],
                    rules=[bid],
                    evidence=[{"document": "prompts/blocks/blocks.toml", "quote": f'id = "{bid}"'}],
                    suggested_resolution="Assign unique, never-reused block IDs.",
                    source="deterministic",
                )
            )
            continue
        full = blocks_dir / rel_path
        if not full.is_file():
            findings.append(
                _finding(
                    pass_name="dependency",
                    kind="implicit_dependency",
                    severity="high",
                    documents=["prompts/blocks/blocks.toml"],
                    rules=[bid],
                    evidence=[{"document": "prompts/blocks/blocks.toml", "quote": f'path = "{rel_path}"'}],
                    suggested_resolution=f"Create prompts/blocks/{rel_path} or remove stale block {bid}.",
                    source="deterministic",
                )
            )
            continue
        result[bid] = {
            "id": bid,
            "path": f"prompts/blocks/{rel_path}",
            "tier": tier,
            "used_by": [],
        }
    return result, findings


def _finding(
    *,
    pass_name: str,
    kind: str,
    severity: str,
    documents: list[str],
    evidence: list[dict[str, str]],
    suggested_resolution: str,
    rules: list[str] | None = None,
    source: str = "deterministic",
    advisory_confidence: float | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "pass": pass_name,
        "type": kind,
        "severity": severity,
        "documents": list(dict.fromkeys(documents)),
        "rules": list(rules or []),
        "evidence": evidence,
        "suggested_resolution": suggested_resolution,
        "source": source,
    }
    if advisory_confidence is not None:
        item["advisory_confidence"] = advisory_confidence
    return item


def build_dependency_graph(root: Path = ROOT) -> dict[str, Any]:
    """Build the explicit dependency graph across contracts, blocks, prompts, skills, and tasks."""
    root = root.resolve()
    blocks, block_findings = _load_blocks_registry(root)

    contract_tools: dict[str, str] = {}
    for rel in CONTRACT_TOOL_FILES:
        path = root / rel
        if not path.is_file():
            continue
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(items, list):
            for entry in items:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    contract_tools[entry["name"]] = rel

    skills: dict[str, dict[str, Any]] = {}
    skill_paths_by_slug: dict[str, str] = {}
    skills_root = root / "prompts" / "skills"
    if skills_root.is_dir():
        for skill_md in sorted(skills_root.rglob("SKILL.md")):
            slug = skill_md.parent.name
            rel = skill_md.relative_to(root).as_posix()
            text = skill_md.read_text(encoding="utf-8")
            try:
                meta, body = parse_skill_frontmatter(text, label=rel)
                fm_error = None
            except ValueError as exc:
                meta, body = {}, text
                fm_error = str(exc)
            used_blocks = sorted(set(BLOCK_CALL_RE.findall(text)))
            linked_skills = sorted(set(SKILL_LINK_RE.findall(body)) - {slug})
            tools_mentioned = sorted(set(TOOL_RE.findall(body)))
            skills[slug] = {
                "slug": slug,
                "path": rel,
                "description": str(meta.get("description") or ""),
                "requires": list(meta.get("requires", ())),
                "uses": list(meta.get("uses", ())),
                "blocks": used_blocks,
                "linked_skills": linked_skills,
                "tools_mentioned": tools_mentioned,
                "frontmatter_error": fm_error,
            }
            skill_paths_by_slug[slug] = rel

    prompts: dict[str, dict[str, Any]] = {}
    for name in ("AGENTS.md", "START_PROMPT.md"):
        path = root / "prompts" / name
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        prompts[rel] = {
            "path": rel,
            "blocks": sorted(set(BLOCK_CALL_RE.findall(text))),
            "linked_skills": sorted(set(SKILL_LINK_RE.findall(text))),
            "tools_mentioned": sorted(set(TOOL_RE.findall(text))),
        }

    tasks: dict[str, dict[str, Any]] = {}
    tasks_root = root / "tasks"
    if tasks_root.is_dir():
        for task_md in sorted(tasks_root.glob("*/TASK.md")):
            task_id = task_md.parent.name
            rel = task_md.relative_to(root).as_posix()
            text = task_md.read_text(encoding="utf-8")
            inline_codes = set(re.findall(r"`([a-z0-9-]+)`", text))
            mentioned_skills = sorted((inline_codes & set(skills)) | set(SKILL_LINK_RE.findall(text)))
            refs_dir = task_md.parent / "references"
            refs = (
                sorted(p.relative_to(root).as_posix() for p in refs_dir.rglob("*") if p.is_file())
                if refs_dir.is_dir()
                else []
            )
            tasks[task_id] = {
                "task": task_id,
                "path": rel,
                "skills_mentioned": mentioned_skills,
                "tools_mentioned": sorted(set(TOOL_RE.findall(text))),
                "references": refs,
            }

    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()

    def add_edge(src: str, dst: str, kind: str) -> None:
        key = (src, dst, kind)
        if src != dst and key not in seen_edges:
            seen_edges.add(key)
            edges.append({"from": src, "to": dst, "kind": kind})

    # Record block usage and edges from prompts and skills.
    for rel, info in prompts.items():
        for bid in info["blocks"]:
            if bid in blocks:
                blocks[bid]["used_by"].append(rel)
                add_edge(rel, blocks[bid]["path"], "block")
        for slug in info["linked_skills"]:
            if slug in skill_paths_by_slug:
                add_edge(rel, skill_paths_by_slug[slug], "skill_link")
        for tool in info["tools_mentioned"]:
            if tool in contract_tools:
                add_edge(rel, contract_tools[tool], "contract_tool")

    for slug, info in skills.items():
        rel = info["path"]
        for bid in info["blocks"]:
            if bid in blocks:
                blocks[bid]["used_by"].append(rel)
                add_edge(rel, blocks[bid]["path"], "block")
        for dep in info["uses"]:
            if dep in skill_paths_by_slug:
                add_edge(rel, skill_paths_by_slug[dep], "skill_uses")
        for linked in info["linked_skills"]:
            if linked in skill_paths_by_slug:
                add_edge(rel, skill_paths_by_slug[linked], "skill_link")
        for tool in info["tools_mentioned"]:
            if tool in contract_tools:
                add_edge(rel, contract_tools[tool], "contract_tool")

    for info in tasks.values():
        rel = info["path"]
        if "prompts/AGENTS.md" in prompts:
            add_edge(rel, "prompts/AGENTS.md", "constitution")
        for slug in info["skills_mentioned"]:
            if slug in skill_paths_by_slug:
                add_edge(rel, skill_paths_by_slug[slug], "task_skill")
        for tool in info["tools_mentioned"]:
            if tool in contract_tools:
                add_edge(rel, contract_tools[tool], "contract_tool")

    for binfo in blocks.values():
        binfo["used_by"] = sorted(set(binfo["used_by"]))

    return {
        "authority_hierarchy": list(AUTHORITY_HIERARCHY),
        "blocks": blocks,
        "block_registry_findings": block_findings,
        "prompts": prompts,
        "skills": skills,
        "tasks": tasks,
        "contract_tools_count": len(contract_tools),
        "edges": sorted(edges, key=lambda e: (e["from"], e["to"], e["kind"])),
    }


def _all_audit_doc_paths(graph: dict[str, Any]) -> list[str]:
    paths: set[str] = set()
    paths.update(graph["prompts"].keys())
    paths.update(info["path"] for info in graph["blocks"].values())
    paths.update(info["path"] for info in graph["skills"].values())
    paths.update(info["path"] for info in graph["tasks"].values())
    return sorted(paths)


def impacted_documents(graph: dict[str, Any], changed_paths: list[str]) -> dict[str, Any]:
    """Calculate the transitive closure of prompt/skill/task docs affected by `changed_paths`."""
    normalized = sorted({p.strip().lstrip("./") for p in changed_paths if p and p.strip()})
    all_docs = set(_all_audit_doc_paths(graph))

    # Build reverse graph over normative dependency edges (exclude informal prose "See also" links
    # so changing a leaf skill does not blow up the transitive closure via index/footer links).
    normative_kinds = frozenset({"block", "skill_uses", "task_skill", "constitution", "contract_tool"})
    dependents: dict[str, set[str]] = {}
    for edge in graph["edges"]:
        if edge["kind"] in normative_kinds:
            dependents.setdefault(edge["to"], set()).add(edge["from"])

    seeds: set[str] = set()
    full_blast = False
    for path in normalized:
        if path in GLOBAL_WORKSPACE_CODE or path == "prompts/blocks/blocks.toml":
            full_blast = True
        seeds.add(path)
        # Changing a skill resource file affects that skill's SKILL.md.
        if path.startswith("prompts/skills/"):
            for info in graph["skills"].values():
                skill_dir = str(Path(info["path"]).parent) + "/"
                if path.startswith(skill_dir):
                    seeds.add(info["path"])
        # Changing a task reference file affects that task's TASK.md.
        if path.startswith("tasks/"):
            for info in graph["tasks"].values():
                task_dir = str(Path(info["path"]).parent) + "/"
                if path.startswith(task_dir):
                    seeds.add(info["path"])

    if full_blast:
        return {
            "changed": normalized,
            "directly_impacted": sorted(all_docs),
            "transitively_impacted": sorted(all_docs),
            "audit_scope": sorted(all_docs),
        }

    direct: set[str] = set()
    transitive: set[str] = set()
    queue: deque[str] = deque()
    for seed in sorted(seeds):
        if seed in all_docs:
            direct.add(seed)
            transitive.add(seed)
        queue.append(seed)
        for dep in dependents.get(seed, ()):
            direct.add(dep)

    visited = set(seeds)
    while queue:
        cur = queue.popleft()
        for nxt in sorted(dependents.get(cur, ())):
            if nxt in all_docs:
                transitive.add(nxt)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)

    # Include direct upstream normative dependencies of impacted docs so dependency consistency can be checked.
    upstream: set[str] = set()
    for edge in graph["edges"]:
        if edge["kind"] in normative_kinds and edge["from"] in transitive and edge["to"] in all_docs:
            upstream.add(edge["to"])
    if "prompts/AGENTS.md" in all_docs and transitive:
        upstream.add("prompts/AGENTS.md")

    audit_scope = sorted((transitive | upstream) & all_docs)
    return {
        "changed": normalized,
        "directly_impacted": sorted(direct & all_docs),
        "transitively_impacted": sorted(transitive & all_docs),
        "audit_scope": audit_scope,
    }


def _find_uses_cycles(skills: dict[str, dict[str, Any]]) -> list[list[str]]:
    """Return canonical list of cycles in skill frontmatter `uses:`."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen_keys: set[tuple[str, ...]] = set()

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in skills.get(node, {}).get("uses", ()):
            if nxt not in skills:
                continue
            if state.get(nxt, 0) == 1:
                idx = stack.index(nxt)
                cyc = stack[idx:] + [nxt]
                canon = tuple(sorted(set(cyc)))
                if canon not in seen_keys:
                    seen_keys.add(canon)
                    cycles.append(cyc)
            elif state.get(nxt, 0) == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for slug in sorted(skills):
        if state.get(slug, 0) == 0:
            dfs(slug)
    return cycles


def _normalize_quote(text: str) -> str:
    cleaned = text.replace("`", "").replace("**", "").replace("*", "")
    return " ".join(cleaned.lower().split())


def _extract_prose_clauses(text: str) -> list[tuple[int, str, list[str]]]:
    """Extract normalized prose sentences/clauses with 1-based line numbers (excluding fences/tables/Jinja)."""
    text = FRONTMATTER_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = FENCE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    text = JINJA_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)

    clauses: list[tuple[int, str, list[str]]] = []
    para_lines: list[tuple[int, str]] = []

    def flush() -> None:
        if not para_lines:
            return
        start_line = para_lines[0][0]
        joined = " ".join(line.strip() for _, line in para_lines)
        joined = INLINE_LINK_RE.sub(r"\1", joined)
        # Split on sentence punctuation when followed by whitespace.
        for sentence in re.split(r"(?<=[.!?])\s+", joined):
            raw = sentence.strip().lstrip("-*0123456789. ").strip()
            words = WORD_RE.findall(raw.lower())
            if len(words) >= 12:
                clauses.append((start_line, raw, words))
        para_lines.clear()

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith("```")
        ):
            flush()
            continue
        if stripped.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", stripped):
            flush()
            para_lines.append((lineno, stripped))
        else:
            para_lines.append((lineno, stripped))
    flush()
    return clauses


def _detect_duplicate_clauses(root: Path, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Detect long verbatim or near-verbatim duplicated normative sentences across distinct source docs."""
    doc_paths = _all_audit_doc_paths(graph)
    clauses_by_doc: dict[str, list[tuple[int, str, list[str], set[str], set[tuple[str, ...]]]]] = {}
    for rel in doc_paths:
        path = root / rel
        if not path.is_file():
            continue
        entries = []
        for lineno, raw, words in _extract_prose_clauses(path.read_text(encoding="utf-8")):
            content = {w for w in words if w not in STOPWORDS and len(w) > 2}
            shingles = {tuple(words[i : i + 10]) for i in range(max(0, len(words) - 9))}
            if len(content) >= 8:
                entries.append((lineno, raw, words, content, shingles))
        clauses_by_doc[rel] = entries

    findings: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()
    ordered = sorted(clauses_by_doc)
    for i, doc_a in enumerate(ordered):
        for doc_b in ordered[i + 1 :]:
            if (doc_a, doc_b) in seen_pairs:
                continue
            for line_a, raw_a, _, content_a, sh_a in clauses_by_doc[doc_a]:
                matched = False
                for line_b, raw_b, _, content_b, sh_b in clauses_by_doc[doc_b]:
                    union = content_a | content_b
                    jaccard = len(content_a & content_b) / len(union) if union else 0.0
                    shared_run = bool(sh_a & sh_b)
                    if shared_run or (min(len(content_a), len(content_b)) >= 11 and jaccard >= 0.72):
                        seen_pairs.add((doc_a, doc_b))
                        findings.append(
                            _finding(
                                pass_name="global",
                                kind="duplication",
                                severity="medium",
                                documents=[doc_a, doc_b],
                                evidence=[
                                    {"document": doc_a, "quote": f"L{line_a}: {raw_a[:220]}"},
                                    {"document": doc_b, "quote": f"L{line_b}: {raw_b[:220]}"},
                                ],
                                suggested_resolution=(
                                    "Consolidate the shared rule into prompts/blocks/blocks.toml "
                                    "or link to a single canonical owner document."
                                ),
                                source="deterministic",
                            )
                        )
                        matched = True
                        break
                if matched:
                    break
    return findings


def _check_frontmatter_tool_drift(root: Path, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Flag when a skill description enumerates specific MCP tools but omits a primary bullet-headlined tool."""
    findings: list[dict[str, Any]] = []
    for slug, info in sorted(graph["skills"].items()):
        rel = info["path"]
        desc = info["description"]
        desc_tools = set(TOOL_RE.findall(desc))
        if len(desc_tools) < 2:
            continue  # Only check descriptions that explicitly enumerate multiple concrete tool names.
        wildcards = TOOL_WILDCARD_RE.findall(desc)
        wildcard_prefixes = [w.split("*", 1)[0] for w in wildcards]

        text = (root / rel).read_text(encoding="utf-8")
        _, body = parse_skill_frontmatter(text, label=rel)
        headlined: list[str] = []
        for match in HEADLINE_TOOL_RE.finditer(body):
            tool = match.group(1) or match.group(2)
            if tool and tool not in headlined:
                headlined.append(tool)

        missing = [
            tool
            for tool in headlined
            if tool not in desc_tools and not any(tool.startswith(pfx) for pfx in wildcard_prefixes)
        ]
        if missing:
            findings.append(
                _finding(
                    pass_name="local",
                    kind="interface_mismatch",
                    severity="medium",
                    documents=[rel],
                    rules=[slug],
                    evidence=[
                        {"document": rel, "quote": f"description: {desc}"},
                        {"document": rel, "quote": f"headlined tool(s) omitted from description: {', '.join(missing)}"},
                    ],
                    suggested_resolution=(
                        f"Mention {', '.join(missing)} in {rel} frontmatter description so progressive discovery surfaces it."
                    ),
                    source="deterministic",
                )
            )
    return findings


def _check_mount_closure(root: Path, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify `build()` succeeds across representative setups so all skill `requires:` and `uses:` close cleanly."""
    from dataclasses import replace
    from unittest.mock import patch

    findings: list[dict[str, Any]] = []
    if not (root / "prompts" / "skills").is_dir():
        return findings

    test_setups = (
        Setup("evo-v3", cli="codex", observation_profile="rgb-only", gemini=True, local_vision=False),
        Setup("evo-v3", cli="agy", observation_profile="rgbd", gemini=True, local_vision=True),
        Setup("evo-v3", cli="opencode", observation_profile="rgb-only", gemini=False, local_vision=False),
        Setup("mock", cli="codex", observation_profile="rgb-only", gemini=False, local_vision=False),
    )
    recipe = replace(recipe_for(), template=root / "prompts", sdk=root / "sdk" if (root / "sdk").is_dir() else None)
    from rax.workspace import templates as ws_templates

    blocks_dir = root / "prompts" / "blocks"
    custom_blocks = blocks_dir.resolve() != DEFAULT_BLOCKS_DIR.resolve()
    with tempfile.TemporaryDirectory(prefix="rax-sem-") as tmp:
        try:
            with (
                patch("rax.workspace.build.PROJECT", root),
                patch("rax.workspace.build.SKILL_SOURCE", root / "prompts" / "skills"),
                patch("rax.workspace.templates.BLOCKS", blocks_dir),
                patch("rax.workspace.setup.staged_models_ready", side_effect=lambda: False),
                patch("rax.workspace.setup.staged_vision_menu", return_value=[]),
            ):
                if custom_blocks:
                    ws_templates.environment.cache_clear()
                    ws_templates.registry.cache_clear()
                for idx, setup in enumerate(test_setups):
                    ws = Path(tmp) / f"ws-{idx}"
                    try:
                        with patch("rax.workspace.setup.staged_models_ready", return_value=setup.local_vision):
                            build(recipe, setup, ws)
                    except ValueError as exc:
                        findings.append(
                            _finding(
                                pass_name="dependency",
                                kind="implicit_dependency",
                                severity="high",
                                documents=["prompts/skills/README.md"],
                                evidence=[
                                    {
                                        "document": "prompts/skills/README.md",
                                        "quote": f"setup={setup.robot}/{setup.cli}/{setup.observation_profile}: {exc}",
                                    }
                                ],
                                suggested_resolution="Fix unmet skill `requires:` or `uses:` dependency for that setup.",
                                source="deterministic",
                            )
                        )
        finally:
            if custom_blocks:
                ws_templates.environment.cache_clear()
                ws_templates.registry.cache_clear()
    return findings


def run_deterministic_checks(root: Path, graph: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all offline deterministic semantic-hygiene checks."""
    findings: list[dict[str, Any]] = list(graph.get("block_registry_findings", ()))

    # 1. Unreferenced blocks in blocks.toml
    for bid, info in sorted(graph["blocks"].items()):
        if not info["used_by"]:
            findings.append(
                _finding(
                    pass_name="global",
                    kind="stale_assumption",
                    severity="medium",
                    documents=["prompts/blocks/blocks.toml", info["path"]],
                    rules=[bid],
                    evidence=[
                        {"document": "prompts/blocks/blocks.toml", "quote": f'id = "{bid}"'},
                        {"document": info["path"], "quote": "block is not referenced by any prompt or skill"},
                    ],
                    suggested_resolution=f"Reference {{{{ block(\"{bid}\") }}}} in a source or remove unused block {bid}.",
                    source="deterministic",
                )
            )

    # 2. Skill frontmatter validity, capability names, uses targets, and cycle detection
    skills = graph["skills"]
    for slug, info in sorted(skills.items()):
        rel = info["path"]
        if info["frontmatter_error"]:
            findings.append(
                _finding(
                    pass_name="local",
                    kind="interface_mismatch",
                    severity="high",
                    documents=[rel],
                    rules=[slug],
                    evidence=[{"document": rel, "quote": info["frontmatter_error"]}],
                    suggested_resolution="Fix YAML frontmatter syntax and types.",
                    source="deterministic",
                )
            )
            continue
        for cap in info["requires"]:
            if cap not in CAPABILITIES:
                findings.append(
                    _finding(
                        pass_name="dependency",
                        kind="implicit_dependency",
                        severity="high",
                        documents=[rel],
                        rules=[slug],
                        evidence=[{"document": rel, "quote": f"requires: ... {cap}"}],
                        suggested_resolution=f"Use a supported capability from {sorted(CAPABILITIES)}.",
                        source="deterministic",
                    )
                )
        for dep in info["uses"]:
            if dep == slug:
                findings.append(
                    _finding(
                        pass_name="local",
                        kind="temporal_inconsistency",
                        severity="high",
                        documents=[rel],
                        rules=[slug],
                        evidence=[{"document": rel, "quote": f"uses: ... {dep}"}],
                        suggested_resolution=f"Remove self-dependency {slug!r} from `uses`.",
                        source="deterministic",
                    )
                )
            elif dep not in skills:
                findings.append(
                    _finding(
                        pass_name="dependency",
                        kind="implicit_dependency",
                        severity="high",
                        documents=[rel],
                        rules=[slug],
                        evidence=[{"document": rel, "quote": f"uses: ... {dep}"}],
                        suggested_resolution=f"Point `uses` at an existing skill in prompts/skills/ instead of {dep!r}.",
                        source="deterministic",
                    )
                )

    for cycle in _find_uses_cycles(skills):
        docs = [skills[s]["path"] for s in cycle if s in skills]
        findings.append(
            _finding(
                pass_name="dependency",
                kind="temporal_inconsistency",
                severity="high",
                documents=docs,
                rules=cycle,
                evidence=[
                    {"document": skills[s]["path"], "quote": f"uses: {skills[s]['uses']}"}
                    for s in dict.fromkeys(cycle)
                    if s in skills
                ],
                suggested_resolution=f"Break skill dependency cycle: {' -> '.join(cycle)}.",
                source="deterministic",
            )
        )

    # 3. Mount closure across representative setups
    findings.extend(_check_mount_closure(root, graph))

    # 4. Frontmatter vs body tool coverage drift
    findings.extend(_check_frontmatter_tool_drift(root, graph))

    # 5. Cross-document duplicated normative prose
    findings.extend(_detect_duplicate_clauses(root, graph))

    return findings


def build_review_prompt(
    root: Path,
    graph: dict[str, Any],
    *,
    focus_docs: list[str] | None = None,
    diff_text: str | None = None,
) -> tuple[str, str, dict[str, str]]:
    """Construct the fresh-context 3-pass semantic review prompt and document content map."""
    all_docs = _all_audit_doc_paths(graph)
    selected = sorted(set(focus_docs) & set(all_docs)) if focus_docs else all_docs
    doc_contents: dict[str, str] = {}
    for rel in selected:
        path = root / rel
        if path.is_file():
            doc_contents[rel] = path.read_text(encoding="utf-8")

    system_prompt = (
        "You are an independent, fresh-context semantic linter for the RAX robotics prompt repository.\n"
        "Treat prompts, blocks, skills, and task packs as natural-language source code governed by an "
        "authority hierarchy:\n"
        + "\n".join(f"  {line}" for line in AUTHORITY_HIERARCHY)
        + "\n\n"
        "Perform three passes:\n"
        "1. local: internal coherence and frontmatter-vs-body alignment within each document.\n"
        "2. dependency: consistency of each document with its declared `uses:`, `requires:`, blocks, "
        "and higher-authority documents.\n"
        "3. global: cross-document contradictions, terminology drift, interface mismatches, implicit "
        "dependencies, scope conflicts, temporal inconsistencies, objective conflicts, undefined behavior, "
        "stale assumptions, or duplicated normative rules across documents that do not declare a dependency.\n\n"
        "Rules:\n"
        "- Report ONLY genuine, actionable defects. Return {\"findings\": []} if everything is consistent.\n"
        "- Every finding MUST include exact verbatim quotes from the cited document(s) in `evidence`.\n"
        "- Every contradiction, scope_conflict, or duplication MUST cite verified quotes from at least two documents.\n"
        "- Never invent file paths or quotes. `advisory_confidence` is uncalibrated metadata only.\n"
        "- Respond with STRICT JSON matching:\n"
        '  {"findings": [{"pass": "local|dependency|global", '
        '"type": "contradiction|terminology_drift|interface_mismatch|implicit_dependency|scope_conflict|'
        'temporal_inconsistency|objective_conflict|undefined_behavior|stale_assumption|duplication", '
        '"severity": "high|medium|low", "documents": ["rel/path.md"], "rules": ["optional-id"], '
        '"evidence": [{"document": "rel/path.md", "quote": "exact quote"}], '
        '"suggested_resolution": "...", "advisory_confidence": 0.0}]}'
    )

    sections = []
    if diff_text:
        sections.append("## Pull request diff\n\n```diff\n" + diff_text.strip() + "\n```")
    sections.append(
        "## Dependency edges\n\n```json\n"
        + json.dumps(
            [e for e in graph["edges"] if e["from"] in doc_contents or e["to"] in doc_contents],
            indent=2,
        )
        + "\n```"
    )
    sections.append("## Audited documents")
    for rel, content in doc_contents.items():
        sections.append(f"### `{rel}`\n\n````markdown\n{content.rstrip()}\n````")

    user_prompt = "\n\n".join(sections)
    return system_prompt, user_prompt, doc_contents


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM semantic reviewer response must be a JSON object")
    return parsed


def verify_llm_findings(
    raw_payload: dict[str, Any],
    doc_contents: dict[str, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate LLM findings and verify every evidence quote is grounded in its cited document."""
    raw_list = raw_payload.get("findings")
    if not isinstance(raw_list, list):
        raise ValueError("LLM semantic reviewer JSON must contain a `findings` array")

    norm_docs = {rel: _normalize_quote(content) for rel, content in doc_contents.items()}
    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in raw_list:
        if not isinstance(item, dict):
            rejected.append({"raw": item, "rejection_reason": "finding is not an object"})
            continue
        pass_name = item.get("pass")
        kind = item.get("type")
        severity = item.get("severity")
        documents = item.get("documents")
        evidence = item.get("evidence")
        resolution = item.get("suggested_resolution")

        if pass_name not in PASSES:
            rejected.append({"raw": item, "rejection_reason": f"invalid pass {pass_name!r}"})
            continue
        if kind not in INCONSISTENCY_TYPES:
            rejected.append({"raw": item, "rejection_reason": f"invalid type {kind!r}"})
            continue
        if severity not in SEVERITIES:
            rejected.append({"raw": item, "rejection_reason": f"invalid severity {severity!r}"})
            continue
        if not isinstance(documents, list) or not documents or not all(isinstance(d, str) for d in documents):
            rejected.append({"raw": item, "rejection_reason": "missing or invalid documents list"})
            continue
        unknown_docs = [d for d in documents if d not in norm_docs]
        if unknown_docs:
            rejected.append({"raw": item, "rejection_reason": f"unknown document(s): {unknown_docs}"})
            continue
        if not isinstance(evidence, list) or not evidence:
            rejected.append({"raw": item, "rejection_reason": "missing evidence quotes"})
            continue

        grounded_evidence: list[dict[str, str]] = []
        evidence_docs: set[str] = set()
        grounding_error = None
        for ev in evidence:
            if not isinstance(ev, dict):
                grounding_error = "evidence entry must be an object with document and quote"
                break
            ev_doc = ev.get("document")
            ev_quote = ev.get("quote")
            if not isinstance(ev_doc, str) or ev_doc not in norm_docs:
                grounding_error = f"evidence cites unknown document {ev_doc!r}"
                break
            if not isinstance(ev_quote, str) or len(ev_quote.strip()) < 6:
                grounding_error = f"evidence quote too short or empty for {ev_doc!r}"
                break
            if _normalize_quote(ev_quote) not in norm_docs[ev_doc]:
                grounding_error = f"evidence quote not found verbatim in {ev_doc!r}"
                break
            grounded_evidence.append({"document": ev_doc, "quote": ev_quote.strip()})
            evidence_docs.add(ev_doc)

        if grounding_error:
            rejected.append({"raw": item, "rejection_reason": grounding_error})
            continue

        if kind in DUAL_DOC_REQUIRED_TYPES and len(evidence_docs) < 2:
            rejected.append(
                {
                    "raw": item,
                    "rejection_reason": f"{kind} finding requires grounded evidence from at least 2 documents",
                }
            )
            continue

        conf = item.get("advisory_confidence")
        conf_val = float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else None
        rules = item.get("rules")
        rules_list = [str(r) for r in rules] if isinstance(rules, list) else []
        verified.append(
            _finding(
                pass_name=pass_name,
                kind=kind,
                severity=severity,
                documents=sorted(set(documents) | evidence_docs),
                rules=rules_list,
                evidence=grounded_evidence,
                suggested_resolution=str(resolution or "").strip() or "Resolve inconsistency against authoritative source.",
                source="llm",
                advisory_confidence=conf_val,
            )
        )

    return verified, rejected


def resolve_llm_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> tuple[str, str, str, str] | None:
    """Resolve (provider, endpoint, model, api_key) from CLI options or environment variables."""
    if provider == "openrouter" or (provider is None and os.environ.get("OPENROUTER_API_KEY")):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            return None
        return ("openrouter", base_url or OPENROUTER_ENDPOINT, model or OPENROUTER_MODEL, key)
    if provider == "google" or (provider is None and os.environ.get("GEMINI_API_KEY")):
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            return None
        return ("google", base_url or GOOGLE_ENDPOINT, model or GOOGLE_MODEL, key)
    if provider == "openai" or (provider is None and os.environ.get("OPENAI_API_KEY")):
        key = os.environ.get("OPENAI_API_KEY")
        if not key and not base_url:
            return None
        return ("openai", base_url or OPENAI_ENDPOINT, model or "gpt-5", key or "local")
    return None


def call_llm_endpoint(
    system_prompt: str,
    user_prompt: str,
    *,
    endpoint: str,
    model: str,
    api_key: str,
    timeout: int = 90,
) -> str:
    """Invoke an OpenAI-compatible chat completions endpoint with strict JSON output."""
    payload = {
        "model": model,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_LLM_RESPONSE_BYTES + 1)
    if len(raw) > MAX_LLM_RESPONSE_BYTES:
        raise ValueError("LLM semantic reviewer response exceeded 2 MiB limit")
    data = json.loads(raw.decode("utf-8"))
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("LLM semantic reviewer returned empty choices")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("LLM semantic reviewer returned empty message content")
    return content


def git_changed_and_diff(root: Path, base_ref: str) -> tuple[list[str], str]:
    """Return (changed_paths, diff_text) relative to `base_ref`."""
    names = subprocess.check_output(
        ["git", "diff", "--name-only", base_ref], cwd=root, text=True, stderr=subprocess.DEVNULL
    )
    changed = [line.strip() for line in names.splitlines() if line.strip()]
    diff = subprocess.check_output(
        ["git", "diff", "--unified=3", base_ref, "--", "prompts/", "tasks/", "rax/robots/evo_v3/"],
        cwd=root,
        text=True,
        stderr=subprocess.DEVNULL,
    )
    return changed, diff


def run_semantic_check(
    root: Path = ROOT,
    *,
    changed: list[str] | None = None,
    base_ref: str | None = None,
    run_llm: bool = False,
    skip_if_no_key: bool = False,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    fail_on: str = "high",
    llm_caller: Callable[[str, str], str] | None = None,
) -> dict[str, Any]:
    """Run deterministic checks, incremental impact calculation, and optional fresh-context LLM review."""
    root = root.resolve()
    graph = build_dependency_graph(root)

    diff_text: str | None = None
    changed_paths = list(changed or [])
    if base_ref:
        git_changed, diff_text = git_changed_and_diff(root, base_ref)
        changed_paths = sorted(set(changed_paths) | set(git_changed))

    impact = impacted_documents(graph, changed_paths) if changed_paths else None
    det_findings = run_deterministic_checks(root, graph)

    llm_status = "disabled"
    llm_findings: list[dict[str, Any]] = []
    rejected_llm_findings: list[dict[str, Any]] = []
    llm_meta: dict[str, Any] = {}

    if run_llm:
        focus = impact["audit_scope"] if impact is not None else None
        if impact is not None and not focus:
            llm_status = "skipped_no_impacted_docs"
        else:
            system_prompt, user_prompt, doc_contents = build_review_prompt(
                root, graph, focus_docs=focus, diff_text=diff_text
            )
            llm_meta["audited_documents"] = sorted(doc_contents)
            if llm_caller is not None:
                raw_reply = llm_caller(system_prompt, user_prompt)
                llm_status = "ran"
                parsed = _extract_json_object(raw_reply)
                llm_findings, rejected_llm_findings = verify_llm_findings(parsed, doc_contents)
            else:
                cfg = resolve_llm_config(provider=provider, model=model, base_url=base_url)
                if cfg is None:
                    if skip_if_no_key:
                        llm_status = "skipped_no_credentials"
                    else:
                        raise RuntimeError(
                            "No LLM credentials found for --llm (set OPENROUTER_API_KEY, GEMINI_API_KEY, "
                            "or OPENAI_API_KEY, or pass --skip-if-no-key)."
                        )
                else:
                    prov, endpoint, resolved_model, api_key = cfg
                    llm_meta.update({"provider": prov, "model": resolved_model})
                    raw_reply = call_llm_endpoint(
                        system_prompt, user_prompt, endpoint=endpoint, model=resolved_model, api_key=api_key
                    )
                    llm_status = "ran"
                    parsed = _extract_json_object(raw_reply)
                    llm_findings, rejected_llm_findings = verify_llm_findings(parsed, doc_contents)

    all_findings = det_findings + llm_findings
    threshold = SEVERITY_RANK[fail_on]
    blocking = [f for f in all_findings if threshold > 0 and SEVERITY_RANK.get(f["severity"], 0) >= threshold]

    return {
        "ok": not blocking,
        "fail_on": fail_on,
        "summary": {
            "blocks": len(graph["blocks"]),
            "prompts": len(graph["prompts"]),
            "skills": len(graph["skills"]),
            "tasks": len(graph["tasks"]),
            "edges": len(graph["edges"]),
            "deterministic_findings": len(det_findings),
            "llm_findings": len(llm_findings),
            "llm_rejected_ungrounded": len(rejected_llm_findings),
            "blocking_findings": len(blocking),
            "llm_status": llm_status,
        },
        "impact": impact,
        "llm": llm_meta,
        "findings": all_findings,
        "rejected_llm_findings": rejected_llm_findings,
        "graph": graph,
    }


def format_text_report(result: dict[str, Any], *, include_graph: bool = False) -> str:
    s = result["summary"]
    lines = [
        f"SEMANTIC CHECK: {'OK' if result['ok'] else 'FAIL'} "
        f"(blocks={s['blocks']}, skills={s['skills']}, tasks={s['tasks']}, edges={s['edges']}, "
        f"det={s['deterministic_findings']}, llm={s['llm_findings']} [{s['llm_status']}], "
        f"blocking={s['blocking_findings']})"
    ]
    if result.get("impact"):
        imp = result["impact"]
        lines.append(
            f"Impact scope: changed={len(imp['changed'])}, "
            f"transitive={len(imp['transitively_impacted'])}, audit_scope={len(imp['audit_scope'])}"
        )
        for doc in imp["audit_scope"]:
            lines.append(f"  - {doc}")
    for f in result["findings"]:
        docs = ", ".join(f["documents"])
        lines.append(
            f"  [{f['severity'].upper()}][{f['source']}/{f['pass']}/{f['type']}] {docs}"
        )
        for ev in f["evidence"]:
            lines.append(f"    evidence ({ev['document']}): {ev['quote']}")
        lines.append(f"    resolution: {f['suggested_resolution']}")
    if result["rejected_llm_findings"]:
        lines.append(f"  (dropped {len(result['rejected_llm_findings'])} ungrounded LLM finding(s))")
    if include_graph:
        lines.append("Dependency edges:")
        for edge in result["graph"]["edges"]:
            lines.append(f"  {edge['from']} --[{edge['kind']}]--> {edge['to']}")
    return "\n".join(lines)


def format_markdown_report(result: dict[str, Any]) -> str:
    s = result["summary"]
    status = "PASS" if result["ok"] else "FAIL"
    lines = [
        f"## RAX Semantic Check: {status}",
        "",
        f"- **Graph:** {s['blocks']} blocks, {s['skills']} skills, {s['tasks']} tasks, {s['edges']} edges",
        f"- **Findings:** {s['deterministic_findings']} deterministic, {s['llm_findings']} verified LLM "
        f"(`{s['llm_status']}`), {s['llm_rejected_ungrounded']} rejected ungrounded, **{s['blocking_findings']} blocking**",
    ]
    if result.get("impact"):
        lines.append(f"- **Audit scope:** {', '.join(f'`{d}`' for d in result['impact']['audit_scope']) or 'none'}")
    if result["findings"]:
        lines.extend(["", "| Severity | Pass / Type | Documents | Resolution |", "|---|---|---|---|"])
        for f in result["findings"]:
            docs = ", ".join(f"`{d}`" for d in f["documents"])
            lines.append(
                f"| `{f['severity']}` | `{f['pass']}` / `{f['type']}` | {docs} | {f['suggested_resolution']} |"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to inspect")
    parser.add_argument("--changed", action="append", help="Changed repo-relative path (repeatable)")
    parser.add_argument("--base-ref", help="Git base ref to compute changed paths and PR diff (e.g. origin/real/evo-v3)")
    parser.add_argument("--llm", action="store_true", help="Run fresh-context LLM semantic review pass")
    parser.add_argument("--skip-if-no-key", action="store_true", help="Skip --llm cleanly when no API key is set")
    parser.add_argument("--provider", choices=("openrouter", "google", "openai"), help="LLM API provider")
    parser.add_argument("--model", help="Override LLM model ID for --llm")
    parser.add_argument("--base-url", help="Override OpenAI-compatible chat-completions URL")
    parser.add_argument("--fail-on", choices=("high", "medium", "low", "none"), default="high")
    parser.add_argument("--graph", action="store_true", help="Print dependency graph edges")
    parser.add_argument("--dump-prompt", action="store_true", help="Print the fresh-context LLM review prompt and exit")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--markdown", action="store_true", help="Emit GitHub-flavored Markdown summary")
    return parser


def main(argv: list[str] | None = None) -> int:
    require_host_checkout()
    args = build_parser().parse_args(argv)
    root = args.root.resolve()

    if args.dump_prompt:
        graph = build_dependency_graph(root)
        changed = list(args.changed or [])
        diff_text = None
        if args.base_ref:
            git_changed, diff_text = git_changed_and_diff(root, args.base_ref)
            changed = sorted(set(changed) | set(git_changed))
        focus = impacted_documents(graph, changed)["audit_scope"] if changed else None
        sys_p, user_p, _ = build_review_prompt(root, graph, focus_docs=focus, diff_text=diff_text)
        print("=== SYSTEM PROMPT ===\n" + sys_p + "\n\n=== USER PROMPT ===\n" + user_p)
        return 0

    result = run_semantic_check(
        root,
        changed=args.changed,
        base_ref=args.base_ref,
        run_llm=args.llm,
        skip_if_no_key=args.skip_if_no_key,
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        fail_on=args.fail_on,
    )
    if args.json:
        out = dict(result)
        if not args.graph:
            out.pop("graph", None)
        print(json.dumps(out, indent=2, sort_keys=True))
    elif args.markdown:
        print(format_markdown_report(result))
    else:
        print(format_text_report(result, include_graph=args.graph))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
