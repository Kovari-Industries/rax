"""Unit tests for scripts/ci/check_markdown_links.py and the docs-links CI workflow."""
from pathlib import Path
import yaml

from scripts.ci import check_markdown_links as checker

ROOT = Path(__file__).resolve().parents[2]


def test_repo_docs_and_rendered_workspaces_have_valid_links():
    doc_count, doc_issues = checker.check_repo_docs(ROOT)
    assert doc_count >= 10
    assert not doc_issues, "\n".join(doc_issues)

    ws_count, ws_issues = checker.check_rendered_workspaces()
    assert ws_count >= 20
    assert not ws_issues, "\n".join(ws_issues)


def test_checker_catches_broken_targets_anchors_empty_and_file_uris(tmp_path):
    (tmp_path / "target.md").write_text("# Target Title\n\n## Repeated\n\n## Repeated\n")
    doc = tmp_path / "doc.md"
    doc.write_text(
        "\n".join(
            [
                "# Doc",
                "Valid: [ok](target.md#target-title) and [dup](target.md#repeated-1).",
                "Code ignored: `[fake](missing.md)`",
                "```markdown",
                "[ignored](also-missing.md#nope)",
                "```",
                "Broken target: [missing](does-not-exist.md)",
                "Broken anchor: [bad](target.md#nonexistent-heading)",
                "Empty link: [empty]()",
                "Local URI: [local](file:///etc/hosts)",
                "Escapes root: [escape](../outside.md)",
                "[refbad]: missing-ref.md",
            ]
        )
        + "\n"
    )
    issues = checker.check_markdown_file(doc, tmp_path)
    joined = "\n".join(issues)
    assert len(issues) == 6, joined
    assert "broken link target: does-not-exist.md" in joined
    assert "missing heading anchor #nonexistent-heading" in joined
    assert "empty link target" in joined
    assert "forbidden local file:// URI" in joined
    assert "escapes root" in joined
    assert "broken link target: missing-ref.md" in joined


def test_docs_links_workflow_and_markdownlint_config_are_valid():
    workflow_path = ROOT / ".github" / "workflows" / "docs-links.yml"
    assert workflow_path.is_file()
    workflow = yaml.safe_load(workflow_path.read_text())
    steps = workflow["jobs"]["markdown-links"]["steps"]
    assert any("markdownlint-cli2-action@" in str(s.get("uses", "")) for s in steps)
    assert any(s.get("run") == "uv sync --locked --group test" for s in steps)
    assert any("scripts/ci/check_markdown_links.py" in str(s.get("run", "")) for s in steps)
    assert (ROOT / ".markdownlint-cli2.jsonc").is_file()
