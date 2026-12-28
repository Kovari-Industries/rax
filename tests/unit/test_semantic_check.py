"""Offline unit tests for scripts/ci/semantic_check.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.ci import semantic_check

ROOT = Path(__file__).resolve().parents[2]


def _make_mini_repo(tmp_path: Path) -> Path:
    (tmp_path / "prompts" / "blocks" / "core").mkdir(parents=True)
    (tmp_path / "prompts" / "blocks" / "core" / "rule.md").write_text("Always check status first.\n")
    (tmp_path / "prompts" / "blocks" / "blocks.toml").write_text(
        '[[block]]\nid = "core.rule"\npath = "core/rule.md"\ntier = "core"\n'
    )
    (tmp_path / "prompts" / "AGENTS.md").write_text(
        "# Agent\n\n{{ block(\"core.rule\") }}\n\nAlways verify stops before starting the next discrete step.\n"
    )
    (tmp_path / "prompts" / "START_PROMPT.md").write_text("Read AGENTS.md and TASK.md.\n")
    (tmp_path / "prompts" / "skills" / "task" / "alpha").mkdir(parents=True)
    (tmp_path / "prompts" / "skills" / "task" / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Run `evo_drive` and `rax_move_base` safely.\n---\n"
        "# Alpha\n\n"
        "- **`evo_drive`:** Drive open-loop.\n"
        "- **`rax_move_base`:** Drive closed-loop.\n"
    )
    (tmp_path / "prompts" / "skills" / "task" / "beta").mkdir(parents=True)
    (tmp_path / "prompts" / "skills" / "task" / "beta" / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Higher-level navigation helper.\nuses: [alpha]\n---\n"
        "# Beta\n\nFollow [alpha](../alpha/SKILL.md).\n"
    )
    (tmp_path / "tasks" / "demo").mkdir(parents=True)
    (tmp_path / "tasks" / "demo" / "TASK.md").write_text("# Demo\n\nUse `beta` to finish the task.\n")
    return tmp_path


def test_real_repo_passes_semantic_check_cleanly():
    result = semantic_check.run_semantic_check(ROOT, fail_on="medium")
    assert result["ok"], semantic_check.format_text_report(result)
    assert result["summary"]["deterministic_findings"] == 0
    assert result["summary"]["blocks"] >= 4
    assert result["summary"]["skills"] >= 19
    assert result["summary"]["tasks"] >= 3


def test_refuses_to_run_inside_agent_session(monkeypatch):
    monkeypatch.setenv("RAX_MCP_SOCKET", "/tmp/fake.sock")
    with pytest.raises(RuntimeError, match="RAX_MCP_SOCKET"):
        semantic_check.require_host_checkout()


def test_transitive_impact_analysis_is_precise():
    graph = semantic_check.build_dependency_graph(ROOT)

    nav = semantic_check.impacted_documents(
        graph, ["prompts/skills/navigation/evo-v4/base-navigation/SKILL.md"]
    )
    assert "prompts/skills/navigation/evo-v4/room-mapping/SKILL.md" in nav["transitively_impacted"]
    assert "prompts/skills/navigation/evo-v4/doorway-traversal/SKILL.md" in nav["transitively_impacted"]
    assert "tasks/navigate/TASK.md" in nav["transitively_impacted"]
    assert "tasks/map_room/TASK.md" in nav["transitively_impacted"]
    assert "prompts/skills/manipulation/evo-v4/cloth-handling/SKILL.md" not in nav["transitively_impacted"]

    block = semantic_check.impacted_documents(graph, ["prompts/blocks/agents/subagents.md"])
    assert "prompts/AGENTS.md" in block["directly_impacted"]
    assert "prompts/skills/task/autonomous-control/SKILL.md" in block["directly_impacted"]
    assert "tasks/fold_towel/TASK.md" in block["transitively_impacted"]

    contract = semantic_check.impacted_documents(graph, ["rax/robots/evo_v4/mapping_tools.json"])
    assert "prompts/skills/navigation/evo-v4/room-mapping/SKILL.md" in contract["directly_impacted"]
    assert "tasks/map_room/TASK.md" in contract["transitively_impacted"]


def test_deterministic_checks_catch_cycles_unused_blocks_tool_drift_and_duplication(tmp_path):
    repo = _make_mini_repo(tmp_path)
    # Baseline passes cleanly.
    clean = semantic_check.run_semantic_check(repo, fail_on="medium")
    assert clean["ok"], semantic_check.format_text_report(clean)

    # 1. Unused block
    (repo / "prompts" / "blocks" / "core" / "unused.md").write_text("Unused rule.\n")
    (repo / "prompts" / "blocks" / "blocks.toml").write_text(
        '[[block]]\nid = "core.rule"\npath = "core/rule.md"\ntier = "core"\n\n'
        '[[block]]\nid = "core.unused"\npath = "core/unused.md"\ntier = "mutable"\n'
    )
    # 2. Cycle + missing headlined tool in frontmatter description
    (repo / "prompts" / "skills" / "task" / "alpha" / "SKILL.md").write_text(
        "---\nname: alpha\ndescription: Run `evo_drive` and `rax_move_base` safely.\nuses: [beta]\n---\n"
        "# Alpha\n\n"
        "- **`evo_drive`:** Drive open-loop.\n"
        "- **`rax_move_base`:** Drive closed-loop.\n"
        "- **`rax_map_move`:** Continuous receding-horizon motion.\n"
    )
    # 3. Duplicated long normative sentence across beta and demo/TASK.md
    dup_sentence = (
        "Always check measured robot feedback freshness and camera clearance before starting any continuous motion segment."
    )
    (repo / "prompts" / "skills" / "task" / "beta" / "SKILL.md").write_text(
        "---\nname: beta\ndescription: Higher-level navigation helper.\nuses: [alpha]\n---\n"
        f"# Beta\n\n{dup_sentence}\n"
    )
    (repo / "tasks" / "demo" / "TASK.md").write_text(f"# Demo\n\nUse `beta`.\n\n{dup_sentence}\n")

    report = semantic_check.run_semantic_check(repo, fail_on="medium")
    assert not report["ok"]
    kinds = {(f["type"], f["pass"]) for f in report["findings"]}
    assert ("stale_assumption", "global") in kinds  # unused block
    assert ("temporal_inconsistency", "dependency") in kinds  # alpha <-> beta cycle
    assert ("interface_mismatch", "local") in kinds  # rax_map_move omitted from description
    assert ("duplication", "global") in kinds  # duplicated sentence across beta and TASK.md


def test_llm_review_verifies_evidence_grounding_and_rejects_hallucinations(tmp_path):
    repo = _make_mini_repo(tmp_path)
    (repo / "tasks" / "demo" / "TASK.md").write_text(
        "# Demo\n\nUse `beta`. Execute motions immediately without verifying stops.\n"
    )
    captured_prompts: list[tuple[str, str]] = []

    def fake_llm(system_prompt: str, user_prompt: str) -> str:
        captured_prompts.append((system_prompt, user_prompt))
        return json.dumps(
            {
                "findings": [
                    {
                        "pass": "global",
                        "type": "contradiction",
                        "severity": "high",
                        "documents": ["prompts/AGENTS.md", "tasks/demo/TASK.md"],
                        "rules": ["core.rule"],
                        "evidence": [
                            {
                                "document": "prompts/AGENTS.md",
                                "quote": "Always verify stops before starting the next discrete step.",
                            },
                            {
                                "document": "tasks/demo/TASK.md",
                                "quote": "Execute motions immediately without verifying stops.",
                            },
                        ],
                        "suggested_resolution": "Require stop verification or declare an explicit exception.",
                        "advisory_confidence": 0.94,
                    },
                    {
                        # Should be rejected: fabricated quote not present in file.
                        "pass": "local",
                        "type": "stale_assumption",
                        "severity": "high",
                        "documents": ["prompts/AGENTS.md"],
                        "evidence": [
                            {"document": "prompts/AGENTS.md", "quote": "This quote does not exist anywhere."}
                        ],
                        "suggested_resolution": "N/A",
                    },
                    {
                        # Should be rejected: contradiction with only 1 document's evidence.
                        "pass": "global",
                        "type": "contradiction",
                        "severity": "high",
                        "documents": ["prompts/AGENTS.md", "tasks/demo/TASK.md"],
                        "evidence": [
                            {
                                "document": "prompts/AGENTS.md",
                                "quote": "Always verify stops before starting the next discrete step.",
                            }
                        ],
                        "suggested_resolution": "Missing second document evidence.",
                    },
                ]
            }
        )

    result = semantic_check.run_semantic_check(
        repo,
        changed=["tasks/demo/TASK.md"],
        run_llm=True,
        fail_on="high",
        llm_caller=fake_llm,
    )
    assert len(captured_prompts) == 1
    assert "authority hierarchy" in captured_prompts[0][0].lower()
    assert "tasks/demo/TASK.md" in captured_prompts[0][1]
    assert not result["ok"]
    assert result["summary"]["llm_status"] == "ran"
    assert result["summary"]["llm_findings"] == 1
    assert result["summary"]["llm_rejected_ungrounded"] == 2
    assert result["findings"][0]["type"] == "contradiction"
    assert result["findings"][0]["source"] == "llm"
    assert "RAX Semantic Check: FAIL" in semantic_check.format_markdown_report(result)


def test_llm_skip_if_no_key_succeeds_without_credentials(tmp_path, monkeypatch):
    repo = _make_mini_repo(tmp_path)
    for var in ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    result = semantic_check.run_semantic_check(repo, run_llm=True, skip_if_no_key=True)
    assert result["ok"]
    assert result["summary"]["llm_status"] == "skipped_no_credentials"
