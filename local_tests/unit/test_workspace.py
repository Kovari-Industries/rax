"""Workspace generation for the real-robot agent: template, skills, blocks and contract."""
from pathlib import Path

import pytest

from services.workspace import Setup, build, recipe_for, render
from services.workspace.templates import registry

ROOT = Path(__file__).resolve().parents[2]


def test_subagent_text_only_with_subagents(tmp_path):
    build(recipe_for(), Setup(subagents=0), tmp_path/'none')
    build(recipe_for(), Setup(subagents=2), tmp_path/'two')
    assert 'subagents' not in (tmp_path/'none/AGENTS.md').read_text()
    assert "Claude Code's subagents" in (tmp_path/'two/AGENTS.md').read_text()


def test_blocks_registry_and_unknown_names_fail():
    assert set(registry()) == {'session.contract-pointer', 'images.forwarding'}
    with pytest.raises(ValueError, match='Unknown workspace template name'):
        render('{{ nonexistent }}', Setup())
    with pytest.raises(ValueError, match='Unknown workspace block'):
        render('{{ block("missing") }}', Setup())


def test_every_template_variable_is_a_setup_fact():
    """Sources only use names Setup.context() and vocab provide (StrictUndefined renders all)."""
    for path in [*ROOT.glob('auto_research_agent/*.md'), *ROOT.glob('agent_skills/**/*.md'),
                 *ROOT.glob('agent_blocks/**/*.md')]:
        if path.name == 'README.md' and path.parent.name == 'agent_skills':
            continue
        render(path.read_text(), Setup())


def test_cloth_api_modules_are_available_in_generated_workspace(tmp_path):
    build(recipe_for(), Setup('evo-v3'), tmp_path/'ws')
    for name in ('cloth_actions', 'cloth_vision', 'cloth_trial', 'towel_planner'):
        assert (tmp_path/'ws'/'api'/f'{name}.py').read_bytes() == (ROOT/'auto_research_agent'/'api'/f'{name}.py').read_bytes()
