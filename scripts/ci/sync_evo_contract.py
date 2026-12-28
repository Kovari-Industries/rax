#!/usr/bin/env python3
"""Verify and optionally sync static Evo v3 contracts under rax/robots/evo_v3/.

Host-only maintenance script; refuses to run inside a robot-facing RAX session
and never hardcodes local Evo checkout paths. Pass ``--from <contract-dir>``
explicitly to diff or sync against an exported Evo contract directory.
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

from rax.robots.evo_v3.backend import EvoV3Backend
from rax.robots.evo_v3.contract import (
    ACTION_KINDS,
    CORE_TOOL_NAMES,
    MOTION,
    slim_tool_schema,
    validate_value,
)
from rax.service.dispatch import PREVIEW_TOOLS
from rax.service.tools import OPERATOR, SKILL_MERGE, STATUS, WAIT_ACTION

DEFAULT_CONTRACT_DIR = ROOT / "rax" / "robots" / "evo_v3"
TOOL_FILES = ("tools.json", "elevator_tools.json")
FIXTURE_TARGET = "protocol_fixtures.json"
DEFAULT_MAX_MCP_BYTES = 3200
# Documented RAX client-only display parameters stripped before RPC to Evo.
CLIENT_ONLY_TOOL_PROPERTIES: dict[str, tuple[str, ...]] = {
    "evo_observe": ("include_images",),
    "evo_preview": ("include_trajectory",),
}


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host repo-maintenance command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tool_map(entries: Any, label: str, errors: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not isinstance(entries, list):
        errors.append(f"{label}: expected a JSON array of tool definitions")
        return out
    for idx, item in enumerate(entries):
        if not isinstance(item, dict):
            errors.append(f"{label}[{idx}]: tool entry must be an object")
            continue
        name = item.get("name")
        desc = item.get("description")
        schema = item.get("inputSchema")
        if not isinstance(name, str) or not name.strip():
            errors.append(f"{label}[{idx}]: missing non-empty tool name")
            continue
        if name in out:
            errors.append(f"{label}: duplicate tool name {name!r}")
            continue
        if not isinstance(desc, str) or not desc.strip():
            errors.append(f"{label}:{name}: missing non-empty description")
        if not isinstance(schema, dict) or schema.get("type") != "object":
            errors.append(f"{label}:{name}: inputSchema must be a JSON object schema")
        out[name] = item
    return out


def check_contract_dir(
    target_dir: Path = DEFAULT_CONTRACT_DIR,
    *,
    max_mcp_bytes: int | None = DEFAULT_MAX_MCP_BYTES,
) -> dict[str, Any]:
    """Validate checked-in static Evo schemas, fixtures, and RAX dispatch invariants."""
    errors: list[str] = []
    warnings: list[str] = []
    by_name: dict[str, dict[str, Any]] = {}
    counts_by_file: dict[str, int] = {}

    for filename in TOOL_FILES:
        path = target_dir / filename
        if not path.is_file():
            errors.append(f"Missing contract file: {filename}")
            continue
        try:
            raw = _load_json(path)
        except (OSError, ValueError) as exc:
            errors.append(f"{filename}: invalid JSON ({exc})")
            continue
        parsed = _tool_map(raw, filename, errors)
        counts_by_file[filename] = len(parsed)
        dups = set(by_name) & set(parsed)
        if dups:
            errors.append(f"{filename}: duplicate tool names across contract files: {sorted(dups)}")
        by_name.update(parsed)

    all_names = set(by_name)
    classified = (PREVIEW_TOOLS | EvoV3Backend.mutating | EvoV3Backend.stop_tools) & all_names
    unclassified = sorted(all_names - classified)
    if unclassified:
        errors.append(
            "Unclassified Evo tools (add to PREVIEW_TOOLS, EvoV3Backend.mutating, or stop_tools): "
            + ", ".join(unclassified)
        )

    overlap = sorted(PREVIEW_TOOLS & EvoV3Backend.mutating)
    if overlap:
        errors.append("Mutating tools must not appear in PREVIEW_TOOLS: " + ", ".join(overlap))

    for label, members in (
        ("CORE_TOOL_NAMES", CORE_TOOL_NAMES),
        ("MOTION", MOTION),
        ("EvoV3Backend.priority_tools", EvoV3Backend.priority_tools),
        ("EvoV3Backend.stop_tools", EvoV3Backend.stop_tools),
        ("EvoV3Backend.cancel_tools", EvoV3Backend.cancel_tools),
    ):
        missing = sorted(members - all_names)
        if missing:
            errors.append(f"{label} references unknown contract tool(s): {', '.join(missing)}")

    # Verify evo_preview oneOf branches match ACTION_KINDS 1-to-1.
    preview_tool = by_name.get("evo_preview")
    if preview_tool:
        one_of = (
            preview_tool.get("inputSchema", {})
            .get("properties", {})
            .get("action", {})
            .get("oneOf")
        )
        if not isinstance(one_of, list) or not one_of:
            errors.append("evo_preview: missing action.oneOf variants")
        else:
            oneof_kinds = {
                branch.get("properties", {}).get("kind", {}).get("const")
                for branch in one_of
                if isinstance(branch, dict)
            }
            oneof_kinds.discard(None)
            expected_kinds = set(ACTION_KINDS)
            if oneof_kinds != expected_kinds:
                only_preview = sorted(oneof_kinds - expected_kinds)
                only_motion = sorted(expected_kinds - oneof_kinds)
                errors.append(
                    f"evo_preview action.oneOf mismatch with ACTION_KINDS "
                    f"(only_in_preview={only_preview}, only_in_motion={only_motion})"
                )

    # Validate protocol_fixtures.json against checked-in schemas.
    fixtures_path = target_dir / FIXTURE_TARGET
    fixture_actions = 0
    if not fixtures_path.is_file():
        errors.append(f"Missing fixture file: {FIXTURE_TARGET}")
    else:
        try:
            fixtures = _load_json(fixtures_path)
        except (OSError, ValueError) as exc:
            errors.append(f"{FIXTURE_TARGET}: invalid JSON ({exc})")
            fixtures = None
        if isinstance(fixtures, dict):
            for required_key in ("capabilities_request", "accepted_response", "refused_response"):
                if required_key not in fixtures:
                    errors.append(f"{FIXTURE_TARGET}: missing required fixture key {required_key!r}")
            cloth_actions = fixtures.get("cloth_actions")
            if isinstance(cloth_actions, list) and preview_tool:
                for idx, action in enumerate(cloth_actions):
                    try:
                        validate_value({"action": action}, preview_tool["inputSchema"])
                        fixture_actions += 1
                    except ValueError as exc:
                        errors.append(f"{FIXTURE_TARGET}: cloth_actions[{idx}] failed preview schema: {exc}")
            ik_req = fixtures.get("ik_carriage_request")
            ik_tool = by_name.get("evo_ik")
            if isinstance(ik_req, dict) and ik_tool:
                params = ik_req.get("params")
                if not isinstance(params, dict):
                    errors.append(f"{FIXTURE_TARGET}: ik_carriage_request missing params object")
                else:
                    try:
                        validate_value(params, ik_tool["inputSchema"])
                    except ValueError as exc:
                        errors.append(f"{FIXTURE_TARGET}: ik_carriage_request failed evo_ik schema: {exc}")
            probe_resps = fixtures.get("probe_surface_responses")
            if probe_resps is not None:
                if not isinstance(probe_resps, dict):
                    errors.append(f"{FIXTURE_TARGET}: probe_surface_responses must be an object")
                else:
                    for key in ("qualified_contact", "insufficient_travel", "completed_no_contact"):
                        ps = probe_resps.get(key)
                        if not isinstance(ps, dict) or not isinstance(ps.get("contact_qualified"), bool) or not isinstance(ps.get("min_travel_met"), bool):
                            errors.append(f"{FIXTURE_TARGET}: probe_surface_responses.{key} missing valid probe_surface payload")
        elif fixtures is not None:
            errors.append(f"{FIXTURE_TARGET}: expected a JSON object")

    # Eager core MCP wire size estimate (core Evo tools + core harness tools).
    core_tools = [
        STATUS,
        OPERATOR,
        WAIT_ACTION,
        SKILL_MERGE,
        *(slim_tool_schema(by_name[name]) for name in sorted(CORE_TOOL_NAMES) if name in by_name),
    ]
    eager_mcp_bytes = len(json.dumps(core_tools, separators=(",", ":")).encode("utf-8"))
    if max_mcp_bytes is not None and eager_mcp_bytes > max_mcp_bytes:
        errors.append(f"Eager core MCP wire size {eager_mcp_bytes} B exceeds budget {max_mcp_bytes} B")

    return {
        "ok": not errors,
        "target_dir": str(target_dir),
        "tool_counts": counts_by_file,
        "total_tools": len(by_name),
        "fixture_actions_validated": fixture_actions,
        "eager_mcp_bytes": eager_mcp_bytes,
        "errors": errors,
        "warnings": warnings,
    }


def _resolve_source_mapping(source_dir: Path) -> dict[str, Path]:
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source contract directory does not exist: {source_dir}")
    mapping: dict[str, Path] = {}
    for filename in TOOL_FILES:
        candidate = source_dir / filename
        if candidate.is_file():
            mapping[filename] = candidate

    raw_fixtures = source_dir / "fixtures.json"
    proto_fixtures = source_dir / FIXTURE_TARGET
    if raw_fixtures.is_file() and proto_fixtures.is_file():
        raise ValueError(f"Ambiguous fixtures in {source_dir}: both fixtures.json and {FIXTURE_TARGET} exist")
    if proto_fixtures.is_file():
        mapping[FIXTURE_TARGET] = proto_fixtures
    elif raw_fixtures.is_file():
        mapping[FIXTURE_TARGET] = raw_fixtures

    if not mapping:
        raise ValueError(
            f"No recognized Evo contract files found in {source_dir} "
            f"(expected any of {', '.join((*TOOL_FILES, 'fixtures.json', FIXTURE_TARGET))})"
        )
    return mapping


def _strip_client_extensions(entries: Any) -> Any:
    if not isinstance(entries, list):
        return entries
    cleaned = []
    for item in entries:
        if not isinstance(item, dict):
            cleaned.append(item)
            continue
        extra_keys = CLIENT_ONLY_TOOL_PROPERTIES.get(str(item.get("name", "")), ())
        if not extra_keys:
            cleaned.append(item)
            continue
        copy_item = json.loads(json.dumps(item))
        props = copy_item.get("inputSchema", {}).get("properties")
        if isinstance(props, dict):
            for key in extra_keys:
                props.pop(key, None)
        cleaned.append(copy_item)
    return cleaned


def _diff_tool_lists(current: Any, incoming: Any) -> dict[str, list[str]]:
    if not isinstance(current, list) or not isinstance(incoming, list):
        return {"added": [], "removed": [], "changed": []}
    cur_map = {item["name"]: item for item in current if isinstance(item, dict) and "name" in item}
    new_map = {item["name"]: item for item in incoming if isinstance(item, dict) and "name" in item}
    added = sorted(new_map.keys() - cur_map.keys())
    removed = sorted(cur_map.keys() - new_map.keys())
    changed = sorted(name for name in cur_map.keys() & new_map.keys() if cur_map[name] != new_map[name])
    return {"added": added, "removed": removed, "changed": changed}


def sync_from_dir(
    source_dir: Path,
    target_dir: Path = DEFAULT_CONTRACT_DIR,
    *,
    apply: bool = False,
    allow_client_extensions: bool = False,
    max_mcp_bytes: int | None = DEFAULT_MAX_MCP_BYTES,
) -> dict[str, Any]:
    """Compare or apply exported Evo contract files into ``target_dir``."""
    mapping = _resolve_source_mapping(source_dir)
    file_diffs: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []

    for dest_name, src_path in sorted(mapping.items()):
        incoming = _load_json(src_path)
        dest_path = target_dir / dest_name
        current = _load_json(dest_path) if dest_path.is_file() else None
        cmp_current = (
            _strip_client_extensions(current)
            if allow_client_extensions and dest_name in TOOL_FILES
            else current
        )
        same = cmp_current == incoming
        entry: dict[str, Any] = {"source": str(src_path), "changed": not same}
        if dest_name in TOOL_FILES:
            entry.update(_diff_tool_lists(cmp_current or [], incoming))
        elif isinstance(current, dict) and isinstance(incoming, dict):
            entry["added_keys"] = sorted(incoming.keys() - current.keys())
            entry["removed_keys"] = sorted(current.keys() - incoming.keys())
            entry["changed_keys"] = sorted(
                k for k in current.keys() & incoming.keys() if current[k] != incoming[k]
            )
        file_diffs[dest_name] = entry
        if not same:
            drifted.append(dest_name)
            if apply:
                _write_json(dest_path, incoming)

    internal = check_contract_dir(target_dir, max_mcp_bytes=max_mcp_bytes)
    ok = internal["ok"] and (apply or not drifted)
    return {
        "ok": ok,
        "mode": "apply" if apply else "check",
        "source_dir": str(source_dir),
        "drifted_files": drifted,
        "files": file_diffs,
        "check": internal,
    }


def format_output(result: dict[str, Any]) -> str:
    lines: list[str] = []
    if "files" in result:
        lines.append(f"Evo contract sync ({result['mode']}): source={result['source_dir']}")
        for name, info in result["files"].items():
            if not info["changed"]:
                lines.append(f"  {name}: in sync")
                continue
            detail_parts = []
            for key in ("added", "removed", "changed", "added_keys", "removed_keys", "changed_keys"):
                vals = info.get(key)
                if vals:
                    detail_parts.append(f"{key}={vals}")
            lines.append(f"  {name}: DRIFT ({', '.join(detail_parts) or 'content differs'})")
        check = result["check"]
    else:
        check = result

    lines.append(
        f"Contract check: {'OK' if check['ok'] else 'FAIL'} "
        f"({check['total_tools']} tools, {check['fixture_actions_validated']} fixture actions, "
        f"eager_mcp={check['eager_mcp_bytes']} B)"
    )
    for err in check["errors"]:
        lines.append(f"  ERROR: {err}")
    for warn in check["warnings"]:
        lines.append(f"  WARN: {warn}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from",
        dest="source_dir",
        type=Path,
        help="Optional exported Evo contract directory to diff or sync from",
    )
    parser.add_argument(
        "--target",
        type=Path,
        default=DEFAULT_CONTRACT_DIR,
        help="Target static contract directory (default: rax/robots/evo_v3)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify parity and invariants without writing (default)")
    mode.add_argument("--apply", action="store_true", help="Copy updated JSON contracts from --from into --target")
    parser.add_argument(
        "--allow-client-extensions",
        action="store_true",
        help="Ignore documented RAX client-only display options (include_images, include_trajectory) when diffing against Evo",
    )
    parser.add_argument(
        "--max-mcp-bytes",
        type=int,
        default=DEFAULT_MAX_MCP_BYTES,
        help=f"Maximum allowed eager core MCP wire JSON size in bytes (default: {DEFAULT_MAX_MCP_BYTES})",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    require_host_checkout()
    args = build_parser().parse_args(argv)
    if args.apply and args.source_dir is None:
        raise SystemExit("--apply requires --from <contract-dir>")

    if args.source_dir is not None:
        result = sync_from_dir(
            args.source_dir,
            args.target,
            apply=args.apply,
            allow_client_extensions=args.allow_client_extensions,
            max_mcp_bytes=args.max_mcp_bytes,
        )
    else:
        result = check_contract_dir(args.target, max_mcp_bytes=args.max_mcp_bytes)

    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(format_output(result))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
