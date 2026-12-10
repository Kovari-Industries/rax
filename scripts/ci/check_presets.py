#!/usr/bin/env python3
"""Verify harness presets, OpenCode checksum pins, Gemini pricing caps, and doc parity.

Host-only maintenance script; refuses to run inside a robot-facing RAX session.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tomllib
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rax.service.gemini.pricing import MAX_PRICE, SESSION_LIMIT
from rax.service.harnesses import AGENT_EFFORTS

SHA512_LINE_RE = re.compile(r"^([0-9a-f]{128})  (\S+)$")


def require_host_checkout() -> None:
    """Fail closed if invoked from inside a robot-facing RAX agent session."""
    if os.environ.get("RAX_MCP_SOCKET"):
        raise RuntimeError(
            "Refusing to run host repo-maintenance command inside a RAX agent session "
            "(RAX_MCP_SOCKET is set)."
        )


def check_presets(root: Path = ROOT) -> dict[str, Any]:
    """Validate harnesses.toml, opencode.sha512, Gemini pricing caps, and AGENT_HARNESSES.md."""
    errors: list[str] = []
    toml_path = root / "rax" / "service" / "harnesses.toml"
    sha_path = root / "rax" / "harness" / "opencode.sha512"
    doc_path = root / "docs" / "AGENT_HARNESSES.md"

    presets: dict[str, dict[str, Any]] = {}
    aliases: dict[str, str] = {}
    default_preset: str | None = None

    # 1. harnesses.toml structure & bounds
    if not toml_path.is_file():
        errors.append(f"Missing {toml_path.relative_to(root)}")
        catalog: dict[str, Any] = {}
    else:
        try:
            catalog = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            errors.append(f"harnesses.toml: invalid TOML ({exc})")
            catalog = {}

    if catalog:
        cli_defaults = catalog.get("cli_defaults")
        raw_presets = catalog.get("presets")
        raw_aliases = catalog.get("aliases", {})
        default_cli = catalog.get("default_cli")

        if not isinstance(cli_defaults, dict) or not cli_defaults:
            errors.append("harnesses.toml: cli_defaults must be a non-empty table")
            cli_defaults = {}
        if not isinstance(raw_presets, dict) or not raw_presets:
            errors.append("harnesses.toml: presets must be a non-empty table")
            raw_presets = {}
        if not isinstance(raw_aliases, dict):
            errors.append("harnesses.toml: aliases must be a table")
            raw_aliases = {}

        presets = {k: v for k, v in raw_presets.items() if isinstance(v, dict)}
        aliases = {k: v for k, v in raw_aliases.items() if isinstance(v, str)}

        if default_cli not in cli_defaults:
            errors.append(f"harnesses.toml: default_cli {default_cli!r} not in cli_defaults")
        else:
            default_preset = cli_defaults[default_cli]
            if default_preset not in presets:
                errors.append(f"harnesses.toml: default preset {default_preset!r} missing from presets")

        for cli_name, preset_name in cli_defaults.items():
            if preset_name not in presets:
                errors.append(f"harnesses.toml: cli_defaults.{cli_name} -> unknown preset {preset_name!r}")
            elif presets[preset_name].get("cli") != cli_name:
                errors.append(
                    f"harnesses.toml: cli_defaults.{cli_name} points to preset {preset_name!r} "
                    f"with cli={presets[preset_name].get('cli')!r}"
                )

        for name, spec in presets.items():
            cli_val = spec.get("cli")
            model_val = spec.get("model")
            effort_val = spec.get("effort")
            tier_val = spec.get("service_tier")
            if cli_val not in cli_defaults:
                errors.append(f"harnesses.toml: presets.{name}.cli {cli_val!r} not in cli_defaults")
            if not isinstance(model_val, str) or not model_val.strip():
                errors.append(f"harnesses.toml: presets.{name}.model must be a non-empty string")
            if effort_val not in AGENT_EFFORTS:
                errors.append(
                    f"harnesses.toml: presets.{name}.effort {effort_val!r} not in {AGENT_EFFORTS}"
                )
            if tier_val is not None and (not isinstance(tier_val, str) or not tier_val.strip()):
                errors.append(f"harnesses.toml: presets.{name}.service_tier must be a non-empty string")

        for alias, target in aliases.items():
            if alias in presets:
                errors.append(f"harnesses.toml: alias {alias!r} collides with canonical preset")
            if target not in presets:
                errors.append(f"harnesses.toml: alias {alias!r} -> unknown preset {target!r}")

        valid_preset_names = set(presets) | set(aliases)
        for lm_key in (catalog.get("local_models") or {}):
            if lm_key not in valid_preset_names:
                errors.append(f"harnesses.toml: local_models.{lm_key} does not match any preset or alias")

        local = catalog.get("local") or {}
        for key, lo, hi in (("port", 1, 65535), ("input_tokens", 1024, 10_000_000), ("output_tokens", 128, 1_000_000)):
            val = local.get(key)
            if not isinstance(val, int) or isinstance(val, bool) or not lo <= val <= hi:
                errors.append(f"harnesses.toml: local.{key}={val!r} outside [{lo}, {hi}]")

        relay = catalog.get("relay") or {}
        for key in ("request_timeout", "local_readiness_timeout", "local_inference_timeout"):
            val = relay.get(key)
            if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
                errors.append(f"harnesses.toml: relay.{key}={val!r} must be finite and positive")

        thor = catalog.get("thor") or {}
        for key in ("revision", "edge_version", "tool_call_parser"):
            if not isinstance(thor.get(key), str) or not thor[key].strip():
                errors.append(f"harnesses.toml: thor.{key} must be a non-empty string")
        max_img = thor.get("max_image_tokens")
        per_img = thor.get("max_image_tokens_per_image")
        if (
            not isinstance(max_img, int)
            or not isinstance(per_img, int)
            or per_img <= 0
            or per_img > max_img
        ):
            errors.append(
                f"harnesses.toml: invalid thor image token limits "
                f"(per_image={per_img!r}, total={max_img!r})"
            )

    # 2. opencode.sha512 pin file
    pins: dict[str, str] = {}
    if not sha_path.is_file():
        errors.append(f"Missing {sha_path.relative_to(root)}")
    else:
        for lineno, raw_line in enumerate(sha_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw_line.strip()
            if not line:
                continue
            match = SHA512_LINE_RE.match(line)
            if not match:
                errors.append(f"opencode.sha512:{lineno}: malformed SHA-512 entry")
                continue
            digest, filename = match.groups()
            if filename in pins:
                errors.append(f"opencode.sha512:{lineno}: duplicate pin for {filename!r}")
            pins[filename] = digest
        if not pins:
            errors.append("opencode.sha512: no checksum entries found")
        else:
            if not any("x64" in name for name in pins):
                errors.append("opencode.sha512: missing linux-x64 archive checksum")
            if not any("arm64" in name for name in pins):
                errors.append("opencode.sha512: missing linux-arm64 archive checksum")

    # 3. Gemini pricing caps
    if not isinstance(SESSION_LIMIT, int) or SESSION_LIMIT <= 0:
        errors.append(f"gemini pricing: SESSION_LIMIT must be positive integer (got {SESSION_LIMIT!r})")
    for key in ("prompt", "completion", "request", "image"):
        val = MAX_PRICE.get(key)
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            errors.append(f"gemini pricing: MAX_PRICE[{key!r}]={val!r} must be finite and non-negative")

    # 4. docs/AGENT_HARNESSES.md preset table sync
    if not doc_path.is_file():
        errors.append(f"Missing {doc_path.relative_to(root)}")
    elif presets:
        doc_text = doc_path.read_text(encoding="utf-8")
        if default_preset and (
            f"**`{default_preset}` (default)**" not in doc_text
            and f"**`{default_preset} (default)`**" not in doc_text
        ):
            errors.append(f"AGENT_HARNESSES.md: default preset {default_preset!r} is not marked as default")
        for name, spec in presets.items():
            if f"`{name}`" not in doc_text and f"`{name} (default)`" not in doc_text:
                errors.append(f"AGENT_HARNESSES.md: missing preset `{name}`")
            for field in ("cli", "model", "effort"):
                val = spec.get(field)
                if val and f"`{val}`" not in doc_text:
                    errors.append(f"AGENT_HARNESSES.md: missing {field} `{val}` for preset `{name}`")
            tier = spec.get("service_tier")
            if tier and f"`{tier}`" not in doc_text:
                errors.append(f"AGENT_HARNESSES.md: missing service_tier `{tier}` for preset `{name}`")
        for alias in aliases:
            if f"`{alias}`" not in doc_text:
                errors.append(f"AGENT_HARNESSES.md: missing alias `{alias}`")

    return {
        "ok": not errors,
        "presets": sorted(presets),
        "aliases": dict(sorted(aliases.items())),
        "default_preset": default_preset,
        "opencode_pins": sorted(pins),
        "errors": errors,
    }


def format_output(report: dict[str, Any]) -> str:
    lines = [
        f"PRESET CHECK: {'OK' if report['ok'] else 'FAIL'} "
        f"(default={report['default_preset']}, presets={len(report['presets'])}, "
        f"aliases={len(report['aliases'])}, opencode_pins={len(report['opencode_pins'])})"
    ]
    for err in report["errors"]:
        lines.append(f"  ERROR: {err}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    return parser


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    require_host_checkout()
    args = build_parser().parse_args(argv)
    report = check_presets(root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_output(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
