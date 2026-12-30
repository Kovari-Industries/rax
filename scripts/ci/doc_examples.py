"""Check documented interfaces without executing examples or importing user code."""

import argparse
import ast
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from functools import lru_cache
import importlib
from io import StringIO
from pathlib import Path
import re
import shlex
import textwrap

from rax.operator import cli as operator_cli
import sdk


@lru_cache
def parsers():
    operator_parser = operator_cli.build_parser()
    result = {
        "rax": operator_parser,
        "scripts/rax": operator_parser,
    }
    sdk_root = Path(sdk.__file__).parent
    for path in sorted(sdk_root.iterdir()):
        if path.is_file() and path.suffix == ".py" and path.name != "__init__.py":
            if "build_cli_parser" in exports(path.read_text()):
                module = importlib.import_module(f"sdk.{path.stem}")
                result[f"api.{path.stem}"] = module.build_cli_parser()
        elif path.is_dir() and (path / "__init__.py").is_file():
            if "build_cli_parser" in exports((path / "__init__.py").read_text()):
                module = importlib.import_module(f"sdk.{path.name}")
                result[f"api.{path.name}"] = module.build_cli_parser()
    return result


def subcommands(parser):
    return next((a.choices for a in parser._actions if isinstance(a, argparse._SubParsersAction)), {})


def ownership():
    """Public long options across rax subcommands (run, configure, start)."""
    commands = subcommands(parsers()["rax"])
    result = {}
    for name in ("run", "configure", "start"):
        parser = commands[name]
        for action in parser._actions:
            if action.help == argparse.SUPPRESS or isinstance(action, argparse._HelpAction):
                continue
            for flag in action.option_strings:
                if flag.startswith("--"):
                    result.setdefault(flag, {})[name] = "flag" if action.nargs == 0 else "value"
    return result


def check_table(text):
    expected = ownership()
    seen = set()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.startswith("| `--"):
            continue
        cells = [s.strip() for s in line.strip("|").split("|")]
        if len(cells) != 5:
            yield n, "expected option, three ownership columns and usage"
            continue
        for flag in re.findall(r"`(--[\w-]+)`", cells[0]):
            if flag in seen:
                yield n, f"duplicate option {flag}"
            seen.add(flag)
            actual = dict(zip(("run", "configure", "start"), cells[1:4], strict=True))
            wanted = expected.get(flag, {})
            if not wanted or any(v != wanted.get(k, "—") for k, v in actual.items()):
                yield n, f"{flag} expected {wanted}"
    for flag in sorted(expected.keys() - seen):
        yield 1, f"missing CLI ownership row for {flag}"


def command_error(example, counts, *, reference=False, inline=False):
    # Parse arguments only. Never invoke a CLI handler, shell or example.
    match = re.match(
        r"(?:(?:python3?|bash)\s+)?(?:-m\s+)?(?:\./)?"
        r"(scripts/rax|rax|api\.\w+)(?=\s|$)",
        example,
    )
    if not match:
        return
    name = match[1]
    if name.startswith("api.") and "-m " not in match[0]:
        return
    if name in ("rax", "scripts/rax") and example == name:
        return  # A bare repo/path name, not an invocation.
    counts["commands"] += 1
    parser = parsers().get(name)
    if not parser:
        return f"unknown workspace CLI {name}"
    try:
        args = shlex.split(example[match.end() :], comments=True)
    except ValueError as exc:
        return str(exc)
    # A parenthetical alternative (or bare inline `rax <subcommand>` mention) checks subcommand existence.
    if (reference or (inline and name in ("rax", "scripts/rax"))) and len(args) == 1 and args[0] in subcommands(parser):
        return
    # argparse exits immediately on --help, even if earlier options were invalid.
    if "--help" in args or "-h" in args:
        if args[-1] not in ("--help", "-h") or (args[:-1] and (len(args) != 2 or args[0] not in subcommands(parser))):
            return "use a command or subcommand followed by --help"
    if name in ("rax", "scripts/rax") and args[:1] == ["check"]:
        parser, args = parsers()["api.check"], args[1:]
    errors = StringIO()
    try:
        with redirect_stdout(StringIO()), redirect_stderr(errors):
            parser.parse_args(args)
    except SystemExit as exc:
        if exc.code:
            return errors.getvalue().strip().splitlines()[-1]


@lru_cache(maxsize=128)
def exports(source):
    names = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def sdk_error(api, ref):
    parts = ref.split(".")[1:]
    folder = api
    for i, name in enumerate(parts):
        module = folder / (name + ".py")
        if module.is_file():
            if len(parts) > i + 1 and parts[i + 1] not in exports(module.read_text()):
                return f"unknown SDK symbol {ref}"
            return
        pkg_dir = folder / name
        pkg_init = pkg_dir / "__init__.py"
        if not pkg_init.is_file():
            return f"missing workspace module {ref}"
        if len(parts) > i + 1:
            nxt = parts[i + 1]
            if (pkg_dir / (nxt + ".py")).is_file() or (pkg_dir / nxt / "__init__.py").is_file():
                folder = pkg_dir
                continue
            if nxt not in exports(pkg_init.read_text()):
                return f"unknown SDK symbol {ref}"
            return
        folder = pkg_dir


def python_errors(code, api, tools):
    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError as exc:
        yield exc.lineno or 1, exc.msg
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "api":
            for alias in node.names:
                if alias.name != "*" and (error := sdk_error(api, f"{node.module}.{alias.name}")):
                    yield node.lineno, error
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("call", "value")
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("ctx", "context", "session")
        ):
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                name = node.args[0].value
                if tools is not None and name not in tools:
                    yield node.lineno, f"unavailable MCP tool {name}"


BLOCK = re.compile(r"^[ \t]*```(\w*)[^\n]*\n(.*?)^[ \t]*```[ \t]*$|`([^`\n]+)`", re.M | re.S)
TOOL = re.compile(
    r"(?<![.\w])((?:evo|rax|vision|towel|mock)_[a-z0-9_]+|gemini_generate|sol_inspect|request_operator|skill_library_merge)(?=\(|$)"
)
PATH = re.compile(r"(?:[.\w-]+/)+[.\w-]+/?")
INPUT_ROOTS = {"references", ".agents", "api", "skill-library"}
REPO_ROOTS = {"docs", "rax", "sdk", "prompts", "scripts", "tasks", "tests"}


def examples(text, root: Path, *, tools=None, counts=None, skills=()):
    """Yield line and diagnostic. A tool set identifies a rendered workspace."""
    if counts is None:
        counts = Counter()
    api = root / ("api" if tools is not None else "sdk")
    for m in BLOCK.finditer(text):
        language, body, inline = m.groups()
        code = inline or body or ""
        line = text.count("\n", 0, m.start()) + (1 if inline else 2)
        for ref in re.findall(r"(?<![/\w])api\.\w+(?:\.\w+)*", code):
            counts["interfaces"] += 1
            if error := sdk_error(api, ref):
                yield line, error
        if inline and tools is not None:
            for name in re.findall(r"""\bctx\.(?:call|value)\(\s*["'](\w+)["']""", code):
                if name not in tools:
                    yield line, f"unavailable MCP tool {name}"
        if language in ("python", "py") or (inline and re.match(r"(?:from api\b|import api\b)", code)):
            for offset, error in python_errors(code, api, tools):
                yield line + offset - 1, error
        if inline or language in ("sh", "bash", "shell"):
            for i, command in enumerate(code.replace("\\\n", " ").splitlines()):
                reference = bool(inline and text[: m.start()].endswith("(or "))
                if error := command_error(command.strip(), counts, reference=reference, inline=bool(inline)):
                    yield line + i, f"{command.strip()} — {error}"
        if not inline:
            continue
        if tools is not None and re.match(
            r"(?:bash |python3? )?(?:\./)?(?:rax\s+|scripts/(?:rax\b|models/|tools/|ci/|start_session\.sh|configure_session\.py))",
            code,
        ):
            yield line, "host command unavailable in the agent workspace"
        if tools is not None and code in skills and not (root / ".agents/skills" / code / "SKILL.md").is_file():
            yield line, f"unavailable skill {code}"
        if tools is not None and (tool := TOOL.match(code)):
            counts["interfaces"] += 1
            if tool[1] not in tools:
                yield line, f"unavailable MCP tool {tool[1]}"
        roots = INPUT_ROOTS if tools is not None else REPO_ROOTS
        if PATH.fullmatch(code) and code.split("/")[0] in roots:
            counts["paths"] += 1
            path = (root / code).resolve()
            if not path.is_relative_to(root) or not path.exists():
                yield line, f"missing input path {code}"
