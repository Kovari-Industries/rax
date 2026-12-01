"""Workspace generation for the real-robot agent: template, skills, blocks and contract."""
from itertools import product
from pathlib import Path
import re

import pytest

from services.controller.config import CLIS, PROFILES
from services.workspace import Setup, build, recipe_for, render
from services.workspace.templates import registry

ROOT = Path(__file__).resolve().parents[2]


def test_subagent_text_only_with_subagents(tmp_path):
    build(recipe_for(), Setup(subagents=0), tmp_path/'none')
    build(recipe_for(), Setup(subagents=2), tmp_path/'two')
    assert 'subagents' not in (tmp_path/'none/AGENTS.md').read_text()
    assert "CLI's subagents" in (tmp_path/'two/AGENTS.md').read_text()


def test_blocks_registry_and_unknown_names_fail():
    assert set(registry()) == {'session.contract-pointer', 'images.forwarding'}
    with pytest.raises(ValueError, match='Unknown workspace template name'):
        render('{{ nonexistent }}', Setup())
    with pytest.raises(ValueError, match='Unknown workspace block'):
        render('{{ block("missing") }}', Setup())


def test_every_template_variable_is_a_setup_fact():
    """Sources only use names Setup.context() and vocab provide (StrictUndefined renders all)."""
    paths = [path for folder in ('auto_research_agent', 'agent_skills', 'agent_blocks')
             for path in (ROOT/folder).rglob('*.md')]
    for cli, profile, robot in product(CLIS, PROFILES, ('mock', 'evo-v3')):
        for subagents in (0, 2):
            setup = Setup(robot, cli=cli, observation_profile=profile, subagents=subagents)
            for path in paths:
                render(path.read_text(), setup)


@pytest.mark.parametrize('cli,profile,robot', product(CLIS, PROFILES, ('evo-v3', 'mock')))
def test_generated_workspace_links_and_cli_guidance(tmp_path, cli, profile, robot):
    from harness.claude_cli.launcher import populate_workspace
    from services.controller.config import Configuration
    config = Configuration(root=tmp_path/'sessions/test', task='inspect', robot=robot, agent_cli=cli,
                           observation_profile=profile, subagents=2)
    ws = config.root/'agent-workspace'
    setup = Setup.from_config(config)
    populate_workspace(config, ws)
    for path in ws.rglob('*'):
        if path.is_symlink():
            assert path.resolve().is_relative_to(ws) and path.exists()
    for md in ws.rglob('*.md'):
        # A Markdown link inside a code span or code fence is a literal example.
        prose = re.sub(r'```.*?```|`[^`]*`', '', md.read_text(), flags=re.S)
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', prose):
            if target.startswith(('https://', 'http://', '#')) or '<' in target:
                continue
            resolved = (md.parent/target.split('#')[0]).resolve()
            assert resolved.is_relative_to(ws) and resolved.exists(), (md, target)
    assert not list(ws.rglob('robot-model'))
    assert 'cloth-handling' not in dict(setup.context()['robot']['first_reads'])
    for path in ('AGENTS.md', '.agents/skills/autonomous-control/SKILL.md'):
        instructions = (ws/path).read_text()
        assert ('haiku' in instructions) == (cli == 'claude')
        assert ('invoke_subagent' in instructions) == (cli == 'agy')
        assert ('Codex' in instructions) == (cli == 'codex')


def test_cloth_api_modules_are_available_in_generated_workspace(tmp_path):
    build(recipe_for(), Setup('evo-v3'), tmp_path/'ws')
    for name in ('cloth_actions', 'cloth_vision', 'cloth_trial', 'towel_planner'):
        assert (tmp_path/'ws'/'api'/f'{name}.py').read_bytes() == (ROOT/'auto_research_agent'/'api'/f'{name}.py').read_bytes()


def test_evo_v3_workspace_has_valid_links_no_outside_paths_and_observation_profiles(tmp_path):
    import re

    for profile, expected_session, expected_gemini in (
        ('rgbd', 'depth and camera calibration', 'evo_pixel_to_position'),
        ('rgb-only', 'calibrated camera rays', 'evo_camera_ray'),
    ):
        ws = tmp_path / f'ws-{profile}'
        build(recipe_for(), Setup('evo-v3', observation_profile=profile, subagents=0), ws)
        session_doc = (ws / 'MCP_SESSION.md').read_text()
        assert expected_session in session_doc
        assert expected_gemini in (ws / '.agents/skills/gemini/SKILL.md').read_text()
        autonomous = (ws / '.agents/skills/autonomous-control/SKILL.md').read_text()
        assert '"subagent": "haiku"' not in autonomous
        assert 'evo_follow_path' in autonomous and 'evo_set_grip' in autonomous
        for md in sorted((ws / '.agents/skills').rglob('*.md')):
            text = md.read_text()
            for match in re.finditer(r'\[([^\]]+)\]\(([^)]+)\)', text):
                target = match.group(2)
                if target.startswith(('http', '#')) or '<' in target:
                    continue
                resolved = (md.parent / target.split('#')[0]).resolve()
                assert resolved.exists(), f'Broken link in {md.relative_to(ws)}: {target}'
            for forbidden in ('docs/', 'EVO_V3.md', 'scripts/evo_trial_views.py', 'evaluate_trial_geometry', 'CLOTH_PRIMITIVES'):
                assert forbidden not in text, f'Out-of-sandbox reference {forbidden!r} in {md.relative_to(ws)}'
