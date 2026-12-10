"""Progressive-discovery CLI for RAX session tools over `RAX_MCP_SOCKET`.

Lists live authorized tools, inspects compact schemas on demand, and invokes any
session tool with JSON or schema-typed `key=value` arguments without inflating
the agent's eager MCP tool list:

    python -m api.tool list [--prefix evo_move] [--query grip] [--cli-only]
    python -m api.tool schema evo_follow_path [evo_set_grip ...] [--raw]
    python -m api.tool call evo_fk '{"links":["left_palm"]}'
    python -m api.tool call evo_set_grip side=left position_rad=-0.4 retain=true
"""
from __future__ import annotations

import argparse
import base64
from collections.abc import Sequence
import difflib
import json
import math
from pathlib import Path
import sys
from typing import Any

from .runtime import Context


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def _first_sentence(text: str, *, limit: int = 120) -> str:
    clean = " ".join(text.split())
    if not clean:
        return ""
    dot = clean.find(". ")
    summary = clean[: dot + 1] if 0 < dot < limit else clean
    if len(summary) > limit:
        return summary[: limit - 1].rstrip() + "…"
    return summary


def _bound_suffix(schema: dict[str, Any]) -> str:
    lo = schema.get("minimum")
    ex_lo = schema.get("exclusiveMinimum")
    hi = schema.get("maximum")
    ex_hi = schema.get("exclusiveMaximum")
    if lo is None and ex_lo is None and hi is None and ex_hi is None:
        return ""
    left = f"({ex_lo}" if ex_lo is not None else f"[{'' if lo is None else lo}"
    right = f"{ex_hi})" if ex_hi is not None else f"{'' if hi is None else hi}]"
    return f"{left}..{right}"


def _compact_type(schema: dict[str, Any]) -> Any:
    if "const" in schema:
        return repr(schema["const"])
    if "enum" in schema:
        vals = "|".join(str(v) for v in schema["enum"])
        return f"enum({vals})"
    for keyword in ("oneOf", "anyOf"):
        if keyword in schema and "properties" not in schema:
            return {keyword: [_compact_type(choice) for choice in schema[keyword]]}
    kind = schema.get("type")
    if kind in ("number", "integer"):
        default = f"={schema['default']}" if "default" in schema else ""
        return f"{kind}{_bound_suffix(schema)}{default}"
    if kind == "boolean":
        return f"boolean={str(schema['default']).lower()}" if "default" in schema else "boolean"
    if kind == "string":
        parts = []
        if "minLength" in schema or "maxLength" in schema:
            parts.append(f"{schema.get('minLength', 0)}..{schema.get('maxLength', '')}")
        suffix = f"[{','.join(parts)}]" if parts else ""
        return f"string{suffix}"
    if kind == "array":
        item_desc = _compact_type(schema.get("items", {}))
        lo = schema.get("minItems")
        hi = schema.get("maxItems")
        if lo is not None and lo == hi:
            size = str(lo)
        elif lo is not None or hi is not None:
            size = f"{'' if lo is None else lo}..{'' if hi is None else hi}"
        else:
            size = ""
        if isinstance(item_desc, str):
            return f"{item_desc}[{size}]"
        out: dict[str, Any] = {"items": item_desc}
        if size:
            out["count"] = size
        return out
    if kind == "object" or "properties" in schema:
        props = schema.get("properties")
        extra = schema.get("additionalProperties")
        if props:
            req = set(schema.get("required", ()))
            body: dict[str, Any] = {}
            for name, prop in props.items():
                key = name if name in req else f"{name}?"
                body[key] = _compact_type(prop)
            if extra is True:
                body["..."] = "any"
            for keyword in ("oneOf", "anyOf"):
                if keyword in schema:
                    body[keyword] = [
                        choice["required"]
                        if isinstance(choice, dict) and set(choice) == {"required"}
                        else _compact_type(choice)
                        for choice in schema[keyword]
                    ]
            return body
        if isinstance(extra, dict):
            val_desc = _compact_type(extra)
            lo = schema.get("minProperties")
            hi = schema.get("maxProperties")
            bounds = f"({'' if lo is None else lo}..{'' if hi is None else hi})" if (lo is not None or hi is not None) else ""
            return f"map<string,{val_desc}>{bounds}"
        return "object"
    return "any"


def summarize_tool_schema(tool: dict[str, Any], *, surface: str, raw: bool = False) -> dict[str, Any]:
    """Build a compact or raw schema descriptor for one tool."""
    if raw:
        return {
            "name": tool["name"],
            "surface": surface,
            "description": tool.get("description", ""),
            "inputSchema": tool.get("inputSchema", {}),
        }
    schema = tool.get("inputSchema") or {}
    props = schema.get("properties") or {}
    req = list(schema.get("required") or ())
    entry: dict[str, Any] = {
        "name": tool["name"],
        "surface": surface,
        "description": tool.get("description", ""),
    }
    if req:
        entry["required"] = req
    if props:
        entry["args"] = {name: _compact_type(prop) for name, prop in props.items()}
    else:
        entry["args"] = {}
    for keyword in ("oneOf", "anyOf"):
        if keyword in schema:
            entry[keyword] = [
                choice["required"]
                if isinstance(choice, dict) and set(choice) == {"required"}
                else _compact_type(choice)
                for choice in schema[keyword]
            ]
    return entry


def _coerce_value(raw: str, schema: dict[str, Any]) -> Any:
    """Strictly coerce a CLI `key=value` string according to its JSON Schema."""
    if "const" in schema:
        expected = schema["const"]
        if isinstance(expected, str):
            if raw != expected:
                raise ValueError(f"expected {expected!r}, got {raw!r}")
            return raw
        parsed = json.loads(raw)
        if parsed != expected or type(parsed) is not type(expected):
            raise ValueError(f"expected {expected!r}, got {raw!r}")
        return parsed

    for keyword in ("oneOf", "anyOf"):
        if keyword in schema and "type" not in schema:
            # Prefer structured types (boolean/integer/number/array/object) over string fallback.
            ordered = sorted(
                schema[keyword],
                key=lambda s: 1 if isinstance(s, dict) and s.get("type") == "string" else 0,
            )
            for choice in ordered:
                try:
                    return _coerce_value(raw, choice)
                except (ValueError, json.JSONDecodeError):
                    continue
            raise ValueError(f"value {raw!r} did not match any allowed schema alternative")

    kind = schema.get("type")
    if kind is None and "enum" in schema:
        choices = schema["enum"]
        if all(isinstance(v, str) for v in choices):
            if raw not in choices:
                raise ValueError(f"expected one of {choices}, got {raw!r}")
            return raw
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = raw
        if parsed not in choices:
            raise ValueError(f"expected one of {choices}, got {raw!r}")
        return parsed

    if kind == "string":
        return raw
    if kind == "boolean":
        low = raw.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        raise ValueError(f"expected boolean true/false, got {raw!r}")
    if kind == "integer":
        try:
            return int(raw, 10)
        except ValueError as exc:
            raise ValueError(f"expected integer, got {raw!r}") from exc
    if kind == "number":
        try:
            val = float(raw)
        except ValueError as exc:
            raise ValueError(f"expected finite number, got {raw!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"expected finite number, got {raw!r}")
        return val
    if kind == "array":
        val = json.loads(raw)
        if not isinstance(val, list):
            raise ValueError(f"expected JSON array, got {type(val).__name__}")
        return val
    if kind == "object":
        val = json.loads(raw)
        if not isinstance(val, dict):
            raise ValueError(f"expected JSON object, got {type(val).__name__}")
        return val

    # Untyped or open schema: accept explicit JSON literals (objects/arrays/booleans/numbers/null), else string.
    stripped = raw.strip()
    if stripped and (stripped[0] in "{[\"-0123456789" or stripped in ("true", "false", "null")):
        try:
            parsed = json.loads(stripped)
            if not (isinstance(parsed, float) and not math.isfinite(parsed)):
                return parsed
        except json.JSONDecodeError:
            pass
    return raw


def parse_call_arguments(
    tool_name: str,
    input_schema: dict[str, Any],
    *,
    tokens: Sequence[str] = (),
    json_arg: str | None = None,
    args_file: Path | None = None,
    from_stdin: bool = False,
    stdin_stream: Any = None,
) -> dict[str, Any]:
    """Parse tool call arguments from JSON or schema-typed `key=value` tokens."""
    sources = sum(bool(x) for x in (json_arg is not None, args_file is not None, from_stdin))
    if sources > 1:
        raise ValueError("Specify at most one of --json, --args-file, or --stdin")

    raw_json_obj: str | None = None
    kv_tokens: list[str] = list(tokens)
    if json_arg is not None:
        raw_json_obj = json_arg
    elif args_file is not None:
        raw_json_obj = _confined_path(args_file).read_text(encoding="utf-8")
    elif from_stdin:
        stream = sys.stdin if stdin_stream is None else stdin_stream
        raw_json_obj = stream.read()
    elif len(kv_tokens) == 1 and kv_tokens[0].lstrip().startswith("{"):
        raw_json_obj = kv_tokens.pop(0)

    if raw_json_obj is not None and kv_tokens:
        raise ValueError("Do not mix a JSON argument payload with positional key=value arguments")

    if raw_json_obj is not None:
        parsed = json.loads(raw_json_obj)
        if not isinstance(parsed, dict):
            raise ValueError("Tool arguments must be a JSON object")
        return parsed

    properties = input_schema.get("properties") or {}
    extra = input_schema.get("additionalProperties", True)
    arguments: dict[str, Any] = {}
    for token in kv_tokens:
        if "=" not in token:
            raise ValueError(
                f"Expected JSON object '{{...}}' or key=value argument, got {token!r}"
            )
        key, raw_val = token.split("=", 1)
        if not key:
            raise ValueError(f"Empty argument name in {token!r}")
        if extra is False and key not in properties:
            allowed = ", ".join(sorted(properties))
            raise ValueError(f"Unknown argument {key!r} for {tool_name} (allowed: {allowed or 'none'})")
        if key in arguments:
            raise ValueError(f"Duplicate argument {key!r}")
        prop_schema = properties.get(key, extra if isinstance(extra, dict) else {})
        try:
            arguments[key] = _coerce_value(raw_val, prop_schema)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid value for {tool_name}.{key}: {exc}") from exc
    return arguments


def _confined_path(path: Path) -> Path:
    resolved = path.resolve()
    if __package__ == "api":
        root = Path(__file__).resolve().parents[1].resolve()
        if not resolved.is_relative_to(root):
            raise PermissionError(f"Path must stay inside the agent workspace: {path}")
    return resolved


def _catalog(ctx: Any) -> tuple[list[dict[str, Any]], set[str]]:
    if hasattr(ctx, "list_tools"):
        all_tools = list(ctx.list_tools(scope="all"))
        mcp_names = {t["name"] for t in ctx.list_tools()}
    else:
        all_tools = list(ctx.request("tools/list", {"scope": "all"})["tools"])
        mcp_names = {t["name"] for t in ctx.request("tools/list", {})["tools"]}
    return all_tools, mcp_names


def _full_catalog(ctx: Any) -> tuple[list[dict[str, Any]], set[str]]:
    if hasattr(ctx, "list_tools"):
        all_tools = list(ctx.list_tools(scope="full"))
        mcp_names = {t["name"] for t in ctx.list_tools()}
    else:
        all_tools = list(ctx.request("tools/list", {"scope": "full"})["tools"])
        mcp_names = {t["name"] for t in ctx.request("tools/list", {})["tools"]}
    return all_tools, mcp_names


def cli_list(
    ctx: Any,
    *,
    prefix: str | None = None,
    query: str | None = None,
    mcp_only: bool = False,
    cli_only: bool = False,
    names_only: bool = False,
) -> dict[str, Any]:
    all_tools, mcp_names = _catalog(ctx)
    q = query.lower() if query else None
    rows = []
    for tool in sorted(all_tools, key=lambda item: item["name"]):
        name = tool["name"]
        surface = "mcp" if name in mcp_names else "cli"
        if mcp_only and surface != "mcp":
            continue
        if cli_only and surface != "cli":
            continue
        if prefix and not name.startswith(prefix):
            continue
        desc = tool.get("description", "")
        if q and q not in name.lower() and q not in desc.lower():
            continue
        if names_only:
            rows.append(name)
        else:
            req = list((tool.get("inputSchema") or {}).get("required") or ())
            row: dict[str, Any] = {"name": name, "surface": surface, "desc": _first_sentence(desc)}
            if req:
                row["required"] = req
            rows.append(row)
    return {"ok": True, "count": len(rows), "tools": rows}


def cli_schema(ctx: Any, names: list[str], *, raw: bool = False) -> tuple[dict[str, Any], int]:
    catalog, mcp_names = _full_catalog(ctx) if raw else _catalog(ctx)
    by_name = {t["name"]: t for t in catalog}
    missing = [name for name in names if name not in by_name]
    if missing:
        known = sorted(by_name)
        suggestions = {
            name: difflib.get_close_matches(name, known, n=4, cutoff=0.45)
            for name in missing
        }
        return {
            "ok": False,
            "error": f"Unknown or unavailable tool(s): {', '.join(missing)}",
            "suggestions": {k: v for k, v in suggestions.items() if v},
        }, 1
    entries = [
        summarize_tool_schema(by_name[name], surface="mcp" if name in mcp_names else "cli", raw=raw)
        for name in names
    ]
    if len(entries) == 1:
        return {"ok": True, "tool": entries[0]}, 0
    return {"ok": True, "tools": entries}, 0


def cli_call(
    ctx: Any,
    tool_name: str,
    *,
    tokens: Sequence[str] = (),
    json_arg: str | None = None,
    args_file: Path | None = None,
    from_stdin: bool = False,
    save_images: Path | None = None,
    raw: bool = False,
    stdin_stream: Any = None,
) -> tuple[dict[str, Any], int]:
    catalog, _ = _full_catalog(ctx)
    by_name = {t["name"]: t for t in catalog}
    if tool_name not in by_name:
        suggestions = difflib.get_close_matches(tool_name, sorted(by_name), n=4, cutoff=0.45)
        payload: dict[str, Any] = {"ok": False, "error": f"Unknown or unavailable tool: {tool_name}"}
        if suggestions:
            payload["suggestions"] = suggestions
        return payload, 1

    arguments = parse_call_arguments(
        tool_name,
        by_name[tool_name].get("inputSchema") or {},
        tokens=list(tokens),
        json_arg=json_arg,
        args_file=args_file,
        from_stdin=from_stdin,
        stdin_stream=stdin_stream,
    )
    result = ctx.request("tools/call", {"name": tool_name, "arguments": arguments})
    content = result.get("content") or []
    text_block = next((b.get("text", "") for b in content if b.get("type") == "text"), "")
    images = [b for b in content if b.get("type") == "image"]

    saved_paths: list[str] = []
    if images and save_images is not None:
        target_dir = _confined_path(save_images)
        target_dir.mkdir(parents=True, exist_ok=True)
        for idx, block in enumerate(images):
            mime = str(block.get("mimeType", "image/jpeg"))
            ext = ".png" if mime.endswith("png") else ".jpg"
            dest = target_dir / f"{tool_name}_{idx}{ext}"
            dest.write_bytes(base64.b64decode(block["data"]))
            saved_paths.append(str(dest))

    try:
        decoded: Any = json.loads(text_block) if text_block else {}
    except json.JSONDecodeError:
        decoded = {"text": text_block}

    if result.get("isError"):
        out = decoded if isinstance(decoded, dict) else {"error": decoded}
        out.setdefault("ok", False)
        return out, 1

    if raw:
        out_raw: dict[str, Any] = {"ok": True, "tool": tool_name, "result": decoded}
        if images:
            out_raw["inline_images"] = len(images)
        if saved_paths:
            out_raw["saved_images"] = saved_paths
        return out_raw, 0

    if isinstance(decoded, dict):
        out = dict(decoded)
        if images:
            out.setdefault("inline_images", len(images))
        if saved_paths:
            out["saved_images"] = saved_paths
        return out, 0

    out_wrap: dict[str, Any] = {"ok": True, "result": decoded}
    if images:
        out_wrap["inline_images"] = len(images)
    if saved_paths:
        out_wrap["saved_images"] = saved_paths
    return out_wrap, 0


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m api.tool",
        description="Progressive-discovery CLI for RAX session tools over RAX_MCP_SOCKET.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List live authorized tools with 1-line summaries.")
    p_list.add_argument("--prefix", help="Filter tool names by prefix (e.g. evo_move, rax_map_, vision_)")
    p_list.add_argument("--query", help="Case-insensitive substring match on name or description")
    surface = p_list.add_mutually_exclusive_group()
    surface.add_argument("--mcp-only", action="store_true", help="Show only direct MCP tools")
    surface.add_argument("--cli-only", action="store_true", help="Show only CLI progressive-discovery tools")
    p_list.add_argument("--names-only", action="store_true", help="Emit only matching tool names")

    p_schema = sub.add_parser("schema", help="Inspect compact or raw JSON schema for one or more tools.")
    p_schema.add_argument("names", nargs="+", help="Tool name(s) to inspect")
    p_schema.add_argument("--raw", action="store_true", help="Emit exact full inputSchema JSON")

    p_call = sub.add_parser("call", help="Invoke a session tool via JSON or schema-typed key=value arguments.")
    p_call.add_argument("tool", help="Tool name to call")
    p_call.add_argument("args", nargs="*", help="JSON object '{...}' or schema-typed key=value pairs")
    p_call.add_argument("--json", dest="json_arg", help="JSON object string of arguments")
    p_call.add_argument("--args-file", type=Path, help="Read JSON object arguments from a file")
    p_call.add_argument("--stdin", action="store_true", help="Read JSON object arguments from stdin")
    p_call.add_argument("--save-images", type=Path, help="Optional workspace directory for inline MCP image blocks")
    p_call.add_argument("--raw", action="store_true", help="Wrap decoded response in an envelope")
    return parser


def main(argv: list[str] | None = None, *, context_factory: Any | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    factory = Context if context_factory is None else context_factory
    try:
        with factory() as ctx:
            if args.command == "list":
                out = cli_list(
                    ctx,
                    prefix=args.prefix,
                    query=args.query,
                    mcp_only=args.mcp_only,
                    cli_only=args.cli_only,
                    names_only=args.names_only,
                )
                code = 0
            elif args.command == "schema":
                out, code = cli_schema(ctx, args.names, raw=args.raw)
            elif args.command == "call":
                out, code = cli_call(
                    ctx,
                    args.tool,
                    tokens=args.args,
                    json_arg=args.json_arg,
                    args_file=args.args_file,
                    from_stdin=args.stdin,
                    save_images=args.save_images,
                    raw=args.raw,
                )
            else:
                parser.error(f"Unknown command: {args.command}")
    except (OSError, PermissionError, RuntimeError, ValueError, json.JSONDecodeError) as exc:
        print(_compact_json({"ok": False, "error": str(exc)}))
        return 1
    print(_compact_json(out))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
