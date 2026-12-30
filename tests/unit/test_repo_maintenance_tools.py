"""Unit and session-confinement tests for host-only repo maintenance CLIs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from rax.operator import cli as operator_cli
from rax.operator import task as task_cli
from rax.robots.evo_v3.contract import CLIENT_TOOLS, CORE_TOOL_NAMES
from rax.service.config import Configuration
from rax.service.frontend import Frontend
from rax.service.harnesses import CLIS, PROFILES
from rax.workspace import Setup, build, recipe_for
from scripts.ci import check_presets, context_budget, sync_evo_contract
from scripts.ci.doc_examples import examples

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. RAX session confinement — maintenance tools must NEVER leak or execute
#    inside robot-facing RAX agent sessions.
# ---------------------------------------------------------------------------

def test_maintenance_clis_refuse_execution_inside_rax_session(monkeypatch):
    monkeypatch.setenv("RAX_MCP_SOCKET", "/tmp/fake-session/mcp.sock")

    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        context_budget.main(["--task", "fold_towel"])
    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        sync_evo_contract.main(["--check"])
    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        check_presets.main([])
    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        task_cli.init_task("demo_confined")
    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        task_cli.check_tasks()


def test_scripts_rax_task_subprocess_refuses_inside_rax_session():
    env = {**os.environ, "RAX_MCP_SOCKET": "/tmp/fake-session/mcp.sock"}
    proc = subprocess.run(
        [sys.executable, "-m", "rax.operator.cli", "task", "check"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "RAX_MCP_SOCKET" in (proc.stderr + proc.stdout)


@pytest.mark.parametrize("cli", CLIS)
@pytest.mark.parametrize("profile", PROFILES)
def test_generated_agent_workspace_excludes_all_repo_maintenance_artifacts(tmp_path, cli, profile):
    ws = tmp_path / f"ws-{cli}-{profile}"
    setup = Setup("evo-v3", cli=cli, observation_profile=profile, gemini=True, local_vision=True)
    build(recipe_for(), setup, ws)

    forbidden_tokens = (
        "REPO_MAINTENANCE",
        "context_budget",
        "sync_evo_contract",
        "check_presets",
        "rax task",
        "scripts/rax task",
    )
    for path in ws.rglob("*"):
        if not path.is_file() or ".venv" in path.parts:
            continue
        rel = path.relative_to(ws).as_posix()
        for tok in forbidden_tokens:
            assert tok not in rel, f"Maintenance artifact leaked into workspace: {rel}"
        if path.suffix in (".md", ".json", ".py", ".toml"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            for tok in forbidden_tokens:
                assert tok not in text, f"Maintenance reference {tok!r} leaked into workspace file {rel}"


def test_frontend_mcp_surfaces_never_register_maintenance_tools(tmp_path):
    cfg = Configuration(root=tmp_path / "sessions/s1", task="fold_towel", robot="evo-v3")
    cfg.root.mkdir(parents=True)
    (cfg.root / "agent-workspace").mkdir(parents=True)
    backend = SimpleNamespace(tools=lambda: CLIENT_TOOLS, core_tools=CORE_TOOL_NAMES)
    frontend = Frontend(SimpleNamespace(config=cfg), backend, gemini=False, vision=False)
    names = {t["name"] for t in frontend.tools()} | {t["name"] for t in frontend.mcp_tools()}
    for name in names:
        assert not any(
            marker in name for marker in ("maintenance", "context_budget", "sync_evo", "preset", "task_init")
        ), f"Unexpected maintenance tool on MCP surface: {name}"


def test_workspace_doc_checker_blocks_host_maintenance_commands(tmp_path):
    (tmp_path / "api").mkdir()
    doc = (
        "Run `rax task check` or `scripts/rax task check` or `scripts/ci/context_budget.py` "
        "or `scripts/ci/sync_evo_contract.py` or `scripts/ci/check_presets.py`."
    )
    found = [msg for _, msg in examples(doc, tmp_path, tools={"status"})]
    assert len(found) == 5
    assert all("host command unavailable in the agent workspace" in msg for msg in found)


def test_rax_symlink_cli_runs_from_checkout_and_outside_and_blocks_in_session(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    rax_link = bin_dir / "rax"
    rax_link.symlink_to(ROOT / "scripts/rax")
    base_env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
    base_env.pop("RAX_MCP_SOCKET", None)

    for cwd in (ROOT, tmp_path):
        proc = subprocess.run(
            ["rax", "review", "--help"],
            cwd=cwd,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "usage: rax review" in proc.stdout

    confined = subprocess.run(
        ["rax", "review", "--help"],
        cwd=ROOT,
        env={**base_env, "RAX_MCP_SOCKET": "/tmp/fake-session/mcp.sock"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert confined.returncode != 0
    assert "RAX_MCP_SOCKET" in (confined.stderr + confined.stdout)


# ---------------------------------------------------------------------------
# 2. Startup-context & MCP surface budget CLI (`scripts/ci/context_budget.py`)
# ---------------------------------------------------------------------------

def test_context_budget_measures_tasks_and_enforces_limits(capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    rc = context_budget.main(["--task", "fold_towel", "--max-mcp-bytes", "3200", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert len(payload["reports"]) == 1
    rep = payload["reports"][0]
    assert rep["task"] == "fold_towel"
    assert rep["startup_files"]["AGENTS.md"]["bytes"] > 0
    assert rep["eager_mcp_bytes"] < 3200
    assert rep["skills_count"] >= 10
    assert rep["skills"] == sorted(rep["skills"], key=lambda s: (-s["bytes"], s["name"]))

    # Exceeding budget returns non-zero with explicit violation message.
    rc_fail = context_budget.main(["--task", "fold_towel", "--max-mcp-bytes", "100", "--json"])
    assert rc_fail == 1
    fail_payload = json.loads(capsys.readouterr().out)
    assert fail_payload["ok"] is False
    assert any("eager MCP surface" in v for v in fail_payload["violations"])


# ---------------------------------------------------------------------------
# 3. Evo contract check & sync CLI (`scripts/ci/sync_evo_contract.py`)
# ---------------------------------------------------------------------------

def test_sync_evo_contract_check_passes_on_repo(capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    rc = sync_evo_contract.main(["--check", "--json"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert report["total_tools"] == len(CLIENT_TOOLS)
    assert report["fixture_actions_validated"] > 0
    assert report["eager_mcp_bytes"] < 3200


def test_sync_evo_contract_detects_drift_and_flags_unclassified_tools(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    target = tmp_path / "target"
    source = tmp_path / "source"
    shutil.copytree(ROOT / "rax" / "robots" / "evo_v3", target)
    source.mkdir()

    # Copy exact tools.json & fixtures.json -> in sync.
    shutil.copy2(target / "tools.json", source / "tools.json")
    shutil.copy2(target / "protocol_fixtures.json", source / "fixtures.json")
    assert sync_evo_contract.main(["--from", str(source), "--target", str(target), "--check", "--json"]) == 0
    synced = json.loads(capsys.readouterr().out)
    assert synced["ok"] is True and synced["drifted_files"] == []

    # Add a new unclassified tool in source -> --check detects drift without modifying target.
    tools = json.loads((source / "tools.json").read_text())
    tools.append(
        {
            "name": "evo_new_unclassified_tool",
            "description": "Brand new tool.",
            "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
        }
    )
    (source / "tools.json").write_text(json.dumps(tools, indent=2) + "\n")
    original_target_text = (target / "tools.json").read_text()

    assert sync_evo_contract.main(["--from", str(source), "--target", str(target), "--check", "--json"]) == 1
    drift = json.loads(capsys.readouterr().out)
    assert drift["ok"] is False
    assert drift["drifted_files"] == ["tools.json"]
    assert drift["files"]["tools.json"]["added"] == ["evo_new_unclassified_tool"]
    assert (target / "tools.json").read_text() == original_target_text

    # --apply copies the new schema and fails the post-sync check because the tool is unclassified.
    assert sync_evo_contract.main(["--from", str(source), "--target", str(target), "--apply", "--json"]) == 1
    applied = json.loads(capsys.readouterr().out)
    assert applied["ok"] is False
    assert any("evo_new_unclassified_tool" in err for err in applied["check"]["errors"])
    assert "evo_new_unclassified_tool" in (target / "tools.json").read_text()


def test_sync_evo_contract_rejects_ambiguous_fixtures(tmp_path, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    (tmp_path / "fixtures.json").write_text("{}")
    (tmp_path / "protocol_fixtures.json").write_text("{}")
    with pytest.raises(ValueError, match="Ambiguous fixtures"):
        sync_evo_contract.sync_from_dir(tmp_path, ROOT / "rax" / "robots" / "evo_v3")


def test_sync_evo_contract_allow_client_extensions_ignores_display_fields_only(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    target = tmp_path / "target"
    source = tmp_path / "source"
    shutil.copytree(ROOT / "rax" / "robots" / "evo_v3", target)
    source.mkdir()

    # Strip documented RAX client-only display options from source to simulate raw Evo contract export.
    tools = json.loads((target / "tools.json").read_text())
    for item in tools:
        if item["name"] == "evo_observe":
            item["inputSchema"]["properties"].pop("include_images", None)
        if item["name"] == "evo_preview":
            item["inputSchema"]["properties"].pop("include_trajectory", None)
    (source / "tools.json").write_text(json.dumps(tools, indent=2) + "\n")
    shutil.copy2(target / "protocol_fixtures.json", source / "fixtures.json")

    assert sync_evo_contract.main(["--from", str(source), "--target", str(target), "--check", "--json"]) == 1
    capsys.readouterr()
    assert sync_evo_contract.main(
        ["--from", str(source), "--target", str(target), "--allow-client-extensions", "--check", "--json"]
    ) == 0
    ok_payload = json.loads(capsys.readouterr().out)
    assert ok_payload["ok"] is True and ok_payload["drifted_files"] == []


# ---------------------------------------------------------------------------
# 4. Task-pack CLI (`scripts/rax task init | check`) & preset checker
# ---------------------------------------------------------------------------

def test_task_cli_init_and_check_round_trip(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    (tmp_path / "tasks").mkdir()

    # Init a new pack via operator_cli.main
    rc = operator_cli.main(
        ["task", "init", "stack_cups", "--goal", "Stack red cup on blue cup.", "--with-references"],
        project_root=tmp_path,
    )
    assert rc == 0
    created = json.loads(capsys.readouterr().out)
    assert created["ok"] is True
    assert created["task_file"] == "tasks/stack_cups/TASK.md"
    assert (tmp_path / "tasks/stack_cups/TASK.md").is_file()
    assert (tmp_path / "tasks/stack_cups/references").is_dir()

    # Refuses to overwrite existing task pack.
    with pytest.raises(FileExistsError):
        task_cli.init_task("stack_cups", project_root=tmp_path)

    # Check passes on the freshly scaffolded pack.
    rc_check = operator_cli.main(["task", "check", "stack_cups", "--json"], project_root=tmp_path)
    assert rc_check == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["ok"] is True and checked["checked"] == 1

    # Broken link & forbidden host path in TASK.md are rejected.
    (tmp_path / "tasks/stack_cups/TASK.md").write_text(
        "# Stack cups\nRead [missing](nope.md) and `/home/user/evo_ws/src/evo`.\n"
    )
    bad_md = task_cli.check_tasks("stack_cups", project_root=tmp_path)
    assert bad_md["ok"] is False
    errs = "\n".join(bad_md["tasks"][0]["errors"])
    assert "broken link" in errs and "evo_ws" in errs


def test_task_check_passes_on_real_repo_packs(capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    rc = operator_cli.main(["task", "check", "--json"], project_root=ROOT)
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is True
    assert {t["task"] for t in report["tasks"]} >= {"fold_towel"}


def test_check_presets_passes_on_repo_and_catches_drift(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("RAX_MCP_SOCKET", raising=False)
    assert check_presets.main(["--json"]) == 0
    ok_rep = json.loads(capsys.readouterr().out)
    assert ok_rep["ok"] is True and ok_rep["default_preset"] == "sol"

    # Copy minimal files to tmp_path and introduce doc drift + corrupt sha512 pin.
    for rel in (
        "rax/service/harnesses.toml",
        "rax/harness/opencode.sha512",
        "docs/AGENT_HARNESSES.md",
    ):
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    (tmp_path / "rax/harness/opencode.sha512").write_text("not-a-valid-sha512  cli-linux-x64.tgz\n")
    (tmp_path / "docs/AGENT_HARNESSES.md").write_text("# Harnesses\n(empty)\n")
    bad = check_presets.check_presets(tmp_path)
    assert bad["ok"] is False
    joined = "\n".join(bad["errors"])
    assert "malformed SHA-512" in joined
    assert "AGENT_HARNESSES.md" in joined
