"""Regression tests for documentation that is delivered to future sessions."""

import json
from pathlib import Path
from uuid import uuid4

import pytest

from rax.workspace import Setup, build, recipe_for
from scripts.ci.check_markdown_links import check_rendered_workspaces
from scripts.ci.doc_examples import check_table, examples
from scripts.ci.workspace_docs import contract_errors, discover

ROOT = Path(__file__).resolve().parents[2]


def test_new_task_is_checked_without_registration(tmp_path):
    name = "new_" + uuid4().hex
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    task = tmp_path / "tasks" / name / "TASK.md"
    task.parent.mkdir(parents=True)
    task.write_text("Read `api.runtime.Context` and call `status`.")
    (task.parent.parent / "helpers").mkdir()
    assert discover(tmp_path, []) == {name: task.read_text()}
    assert check_rendered_workspaces(tmp_path)[1] == []

    task.write_text("Read `references/object.jpg`.\nImport `api.removed`.\nUse `.agents/skills/missing/SKILL.md`.")
    errors = "\n".join(check_rendered_workspaces(tmp_path)[1])
    for line, name in enumerate(("references/object.jpg", "api.removed", "missing/SKILL.md"), 1):
        assert any(f"{task.relative_to(tmp_path)}:{line}:" in e and name in e for e in errors.splitlines())


def test_task_entry_names(tmp_path):
    for name in ("bad id/TASK.md", "good/task.md"):
        path = tmp_path / "tasks" / name
        path.parent.mkdir(parents=True)
        path.write_text("Test")
    issues = []
    assert not discover(tmp_path, issues)
    assert len(issues) == 2


@pytest.mark.parametrize(
    ("example", "reason"),
    [
        ("`api.elevator.Elevator`", "missing workspace module"),
        ("`api.runtime.removed`", "unknown SDK symbol"),
        ("```python\nfrom api.runtime import removed\n```", "unknown SDK symbol"),
        ("```python\nif :\n```", "syntax"),
        ("`vision_detect`", "unavailable MCP tool"),
        ('`ctx.value("new_missing_tool")`', "unavailable MCP tool"),
        ("`local-vision`", "unavailable skill"),
        ("`scripts/rax run demo --gemini-provider google`", "unrecognized arguments"),
        ("```bash\npython -m api.perception overlay\n```", "required"),
        ("`python -m api.mapping removed`", "invalid choice"),
        ("`scripts/rax learn demo --trials many`", "invalid int"),
    ],
)
def test_invalid_interfaces(tmp_path, example, reason):
    (tmp_path / "api").mkdir()
    (tmp_path / "api/runtime.py").write_text("class Context: pass")
    assert any(reason in error for _, error in examples(example, tmp_path, tools={"status"}, skills={"local-vision"}))


def test_missing_startup_input_and_contract_drift(tmp_path):
    setup = Setup()
    build(recipe_for(), setup, tmp_path)
    (tmp_path / "START_PROMPT.md").write_text("Read MISSING.md")
    path = tmp_path / "MCP_CONTRACT.json"
    data = json.loads(path.read_text())
    data["tools"].append("phantom")
    path.write_text(json.dumps(data))
    errors = "\n".join(contract_errors(tmp_path, setup, set(setup.tools)))
    assert "MISSING.md" in errors and "phantom" in errors
    assert "missing startup file" in errors


def test_ownership_changes_are_detected():
    table = (ROOT / "docs/ARCHITECTURE.md").read_text()
    assert not list(check_table(table))
    assert list(check_table(table.replace("`--resume` | value", "`--resume` | flag")))


def test_station_and_task_instructions():
    station = (ROOT / "docs/EVO_V4.md").read_text()
    assert "installed OpenArm grippers" in station
    assert "jetson-112" not in station.lower()
    for skill in (ROOT / "prompts/skills").rglob("*.md"):
        assert "jetson-112" not in skill.read_text().lower(), skill
    docs = [
        ROOT / "README.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "prompts").rglob("*.md"),
        ROOT / "rax/workspace/setup.py",
    ]
    for path in docs:
        text = path.read_text().lower()
        for stale in ("torso camera", "no physical grippers", "absent on current hardware", "fresh torso and wrist"):
            assert stale not in text, path
    task = (ROOT / "tasks/map_room/TASK.md").read_text()
    assert "only when the mission requests" in task
    skill = (ROOT / "prompts/skills/navigation/evo-v4/room-mapping/SKILL.md").read_text()
    assert "automatic return route" in skill
    for text in (task, skill):
        assert "Before each translation" not in text and "Before translating, inspect" not in text
    memory = (ROOT / "prompts/skills/task/experience-memory/SKILL.md").read_text()
    assert "fresh session has its own memory" in memory


def test_new_skill_must_reach_a_workspace(tmp_path, monkeypatch):
    from functools import partial
    from importlib import import_module
    import shutil

    builder = import_module("rax.workspace.build")
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    skills = tmp_path / "prompts/skills"
    shutil.copytree(ROOT / "prompts/skills", skills)
    monkeypatch.setattr(builder, "install_skills", partial(builder.install_skills, source=skills))
    task = tmp_path / "tasks/demo/TASK.md"
    task.parent.mkdir(parents=True)
    task.write_text("Read the `example-skill` skill.")
    skill = skills / "task/example-skill/SKILL.md"
    skill.parent.mkdir()
    skill.write_text("---\nname: example-skill\ndescription: Example\n---\nUse `status`.")
    assert check_rendered_workspaces(tmp_path)[1] == []
    (skills / "unused-layer").mkdir()
    skill.parent.rename(skills / "unused-layer/example-skill")
    errors = "\n".join(check_rendered_workspaces(tmp_path)[1])
    assert "skill never installed" in errors
    assert "unavailable skill example-skill" in errors
