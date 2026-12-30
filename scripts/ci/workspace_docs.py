"""Exercise the real workspace layout offline. Never start a service or run an example."""

from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from rax.harness import launcher
from rax.robots.evo_v3.contract import CLIENT_TOOLS, CORE_TOOL_NAMES
from rax.robots.mock import MockBackend
from rax.service.config import Configuration
from rax.operator import configure
from rax.operator.run import build_configure_cmd
from rax.service.frontend import Frontend
from rax.workspace import Setup, recipes
from rax.workspace.contract_files import manifest
from scripts.ci.doc_examples import examples


def _stub_sync(_project, venv, _python):
    interpreter = venv / "bin/python"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    return interpreter


@dataclass(frozen=True)
class Case:
    task: str
    body: str
    cli: str = "codex"
    robot: str = "evo-v3"
    profile: str = "rgbd"
    vision: bool = False
    gemini: bool = False
    resume: bool = False
    custom: str = ""
    guarded: bool = False
    allow_network: bool = False


def discover(root, issues):
    tasks = {}
    for path in sorted((root / "tasks").glob("*/*")):
        if path.name.lower() != "task.md":
            continue
        task = path.parent.name
        if path.name != "TASK.md" or not re.fullmatch(r"[A-Za-z0-9_-]+", task) or not path.is_file():
            issues.append(f"{path.relative_to(root)}:1: expected tasks/<valid-id>/TASK.md")
            continue
        body = path.read_text()
        if not body.strip():
            issues.append(f"{path.relative_to(root)}:1: empty task")
        tasks[task] = body
    return tasks


def cases(tasks):
    for name, body in tasks.items():
        yield Case(name, body)
        yield Case(name, body, cli="agy")
        yield Case(name, body, cli="agy", profile="rgbd", gemini=True, vision=True)
    # Additional fixtures exercise rendering axes independently of the task inventory.
    yield Case("sample", "Inspect the scene.", cli="opencode", resume=True, custom="text")
    yield Case("sample", "Inspect the simulated state.", robot="mock", profile="rgbd", custom="file")
    yield Case(
        "fold_towel",
        tasks.get("fold_towel", "Guarded fixture"),
        cli="claude",
        profile="rgbd",
        custom="" if "fold_towel" in tasks else "text",
        resume=True,
        guarded=True,
        allow_network=True,
    )


def description(root, scratch, case):
    """Use the same task selection and goal composition as the operator wrapper."""
    kwargs = {}
    if case.custom == "text":
        kwargs = {"task_text": case.body, "goal": "Offline example"}
    elif case.custom == "file":
        file = scratch / "external.md"
        file.write_text(case.body)
        kwargs = {"task_file": file, "goal": "Offline example"}
    cmd = build_configure_cmd(task=case.task, preset="sol", project_root=root, **kwargs)
    args = configure.build_parser().parse_args(cmd[3:])
    return configure.task_description(args)


def registered(config, setup):
    # Frontend.tools() assembles the full callable catalog and mcp_tools() assembles
    # the eager MCP surface. Supply static backend data offline.
    backend = (
        MockBackend(config)
        if setup.robot == "mock"
        else SimpleNamespace(tools=lambda: CLIENT_TOOLS, core_tools=CORE_TOOL_NAMES)
    )
    with patch("rax.service.frontend.LocalVisionService.try_create", return_value=None):
        frontend = Frontend(SimpleNamespace(config=config), backend, gemini=setup.gemini, vision=setup.local_vision)
        return (
            {tool["name"] for tool in frontend.tools()},
            {tool["name"] for tool in frontend.mcp_tools()},
        )


def contract_errors(ws, setup, tools, *, mcp_tools=None):
    for name in (
        "AGENTS.md",
        "START_PROMPT.md",
        "TASK.md",
        "MCP_SESSION.md",
        "MCP_CONTRACT.json",
        "skill-library/INDEX.md",
        "api/runtime.py",
        "api/tool.py",
    ):
        if not (ws / name).is_file():
            yield f"{name}:1: missing startup file"
    start = ws / "START_PROMPT.md"
    if start.exists():
        for name in re.findall(r"[\w./-]+\.md\b", start.read_text()):
            if not (ws / name).is_file():
                yield f"START_PROMPT.md:1: missing startup input {name}"
    if setup.cli == "claude" and not (ws / "CLAUDE.md").is_file():
        yield "CLAUDE.md:1: missing Claude entry point"
    path = ws / "MCP_CONTRACT.json"
    if path.exists():
        data = json.loads(path.read_text())
        if data != manifest(setup):
            yield "MCP_CONTRACT.json:1: contract differs from configuration"
        if set(data["tools"]) != tools:
            yield f"MCP_CONTRACT.json:1: registration mismatch {sorted(set(data['tools']) ^ tools)}"
        if mcp_tools is not None and set(data.get("mcp_tools", ())) != mcp_tools:
            yield f"MCP_CONTRACT.json:1: mcp_tools mismatch {sorted(set(data.get('mcp_tools', ())) ^ mcp_tools)}"
    path = ws / "MCP_SESSION.md"
    if path.exists():
        listing = path.read_text().partition("Tools: ")[2].split(".", 1)[0]
        if set(re.findall(r"`(\w+)`", listing)) != tools:
            yield "MCP_SESSION.md:1: tool summary differs from registered schemas"


def check_case(root, scratch, case, check_links, counts, mounted, sources):
    options = (
        {"fixed_sim_joints": ["neck_yaw_joint"], "joint_bounds": {"left_joint1": [0, 1]}} if case.guarded else {}
    )
    scratch.mkdir()
    config = Configuration(
        root=scratch / "session",
        task=case.task,
        task_description=description(root, scratch, case),
        agent_cli=case.cli,
        robot=case.robot,
        observation_profile=case.profile,
        backend_options=options,
        subagents=2 if case.gemini else 0,
        allow_network=case.allow_network,
    )
    if case.custom and "Offline example" not in config.task_description:
        yield "TASK.md:1: custom mission goal lost"
    ws = config.root / "agent-workspace"
    setup = Setup.from_config(config, gemini=case.gemini)
    built = launcher.populate_workspace(config, ws, gemini=case.gemini)
    tools, mcp_tools = registered(config, setup)
    phases = ["fresh", "resume"] if case.resume else ["fresh"]
    for phase in phases:
        if phase == "resume":
            (config.root / "workspace-manifest.json").write_text(json.dumps(built))
            (ws / "memory/PROGRESS.md").write_text("saved")
            (ws / "MCP_SESSION.md").write_text("stale")
            launcher.refresh_workspace(config, ws, gemini=case.gemini)
            if (ws / "memory/PROGRESS.md").read_text() != "saved":
                yield "memory/PROGRESS.md:1: lost on resume"
        counts["workspaces"] += 1
        yield from contract_errors(ws, setup, tools, mcp_tools=mcp_tools)
        skills = ws / ".agents/skills"
        mounted.update(p.parent.name for p in skills.glob("*/SKILL.md"))
        cache = {}
        for path in sorted(ws.rglob("*.md")):
            counts["documents"] += 1
            rel = path.relative_to(ws)
            source = str(rel)
            if source == "TASK.md" and not case.custom:
                source = f"tasks/{case.task}/TASK.md"
            elif rel.parts[:2] == (".agents", "skills") and rel.parts[2] in sources:
                template = sources[rel.parts[2]].parent.joinpath(*rel.parts[3:])
                source = f"{template} (rendered {rel})"
            elif source in ("AGENTS.md", "START_PROMPT.md"):
                source = f"prompts/{source} (rendered)"
            for error in check_links(path, ws, slug_cache=cache):
                if rel.name == "TASK.md" and error.startswith("TASK.md:"):
                    _, number, detail = error.split(":", 2)
                    yield f"{source}:{max(1, int(number) - 2)}:{detail}"
                else:
                    yield error.replace(f"{rel}:", f"{source}:", 1)
            text = path.read_text()
            for line, error in examples(text, ws, tools=tools, counts=counts, skills=sources):
                location = max(1, line - 2) if rel.name == "TASK.md" else line
                yield f"{source}:{location}: {error} ({phase})"
            if re.search(r"\{[%#]|\{\{\s*\w", text):
                yield f"{source}:1: unresolved template"
        if (ws / "TASK.md").exists() and case.body.strip() not in (ws / "TASK.md").read_text():
            yield "TASK.md:1: missing configured task text"


def validate(root: Path, check_links, *, report=False):
    issues, counts, mounted = [], Counter(), set()
    tasks = discover(root, issues)
    sources = {p.parent.name: p.relative_to(root) for p in (root / "prompts/skills").rglob("SKILL.md")}
    with tempfile.TemporaryDirectory(prefix="rax-docs-") as tmp:
        for i, case in enumerate(cases(tasks)):
            label = f"{case.task}/{case.robot}/{case.cli}/{case.profile}/{'guarded' if case.guarded else 'ordinary'}"
            scratch = Path(tmp) / str(i)
            env = {
                "RAX_ARTIFACT_ROOT": str(scratch),
                "RAX_SKILL_LIBRARY": str(scratch / "library"),
            }
            try:
                with ExitStack() as stack:
                    stack.enter_context(patch.dict(os.environ, env))
                    stack.enter_context(patch("rax.workspace.build.PROJECT", root))
                    if (root / "prompts" / "skills").is_dir():
                        stack.enter_context(patch("rax.workspace.build.SKILL_SOURCE", root / "prompts" / "skills"))
                    if (root / "prompts").is_dir() and (root / "sdk").is_dir():
                        stack.enter_context(
                            patch("rax.workspace.recipes.AGENT", replace(recipes.AGENT, template=root / "prompts", sdk=root / "sdk"))
                        )
                    stack.enter_context(patch("rax.workspace.setup.staged_models_ready", return_value=case.vision))
                    stack.enter_context(patch("rax.workspace.setup.staged_vision_menu", return_value=[]))
                    stack.enter_context(patch.object(launcher.agent_env, "sync", side_effect=_stub_sync))
                    for error in check_case(root, scratch, case, check_links, counts, mounted, sources):
                        issues.append(f"{error} [{label}]")
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                issues.append(f"[{label}] workspace preparation failed: {exc}")
    for name in sorted(sources.keys() - mounted):
        issues.append(f"prompts/skills:1: skill never installed: {name}")
    if report:
        print(f"Tasks ({len(tasks)}): {', '.join(tasks)}")
        print(f"Skills mounted: {len(mounted & sources.keys())}/{len(sources)}")
        print(", ".join(f"{key}: {value}" for key, value in sorted(counts.items())))
    return counts["documents"], issues
