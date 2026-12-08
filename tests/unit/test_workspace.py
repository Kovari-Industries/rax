"""Workspace generation for the real-robot agent: template, skills, blocks and contract."""
from functools import cache
from itertools import product
import json
from pathlib import Path
import re

import pytest
import yaml

pytestmark = pytest.mark.usefixtures('mock_uv_sync')

from rax.service.config import CLIS, PROFILES
from rax.workspace import Setup, build, recipe_for, render
from rax.workspace.templates import LEFTOVERS, environment, registry

ROOT = Path(__file__).resolve().parents[2]
TOWEL_SETUP = Setup('evo-v4', cli='codex', observation_profile='rgbd', subagents=0, gemini=False,
                    towel_campaign=True)


@pytest.fixture(scope='module')
def workspace_for(tmp_path_factory):
    """Generate each setup once for tests that only read the workspace."""
    @cache
    def generate(setup):
        ws = tmp_path_factory.mktemp('workspace')
        build(recipe_for(), setup, ws)
        return ws
    return generate


def test_subagent_text_only_with_subagents(workspace_for):
    assert 'subagents' not in (workspace_for(Setup(subagents=0))/'AGENTS.md').read_text()
    assert "CLI's subagents" in (workspace_for(Setup(subagents=2))/'AGENTS.md').read_text()


def test_blocks_registry_and_unknown_names_fail():
    assert set(registry()) == {'session.contract-pointer', 'images.forwarding'}
    with pytest.raises(ValueError, match='Unknown workspace template name'):
        render('{{ nonexistent }}', Setup())
    with pytest.raises(ValueError, match='Unknown workspace block'):
        render('{{ block("missing") }}', Setup())


def test_every_template_variable_is_a_setup_fact():
    """Sources only use names Setup.context() and vocab provide (StrictUndefined renders all)."""
    paths = list((ROOT/'prompts').rglob('*.md'))
    setups = [Setup(robot, cli=cli, observation_profile=profile, subagents=subagents)
              for cli, profile, robot, subagents in product(CLIS, PROFILES, ('mock', 'evo-v4'), (0, 2))]
    setups.append(TOWEL_SETUP)
    for path in paths:
        source = path.read_text()
        has_template = any(token != 'data' for _, token, _ in environment().lex(source))
        cases = setups if has_template else setups[:1]
        for setup in cases:
            render(source, setup)


def check_workspace_links(ws):
    for path in ws.rglob('*'):
        if path.relative_to(ws).parts[0] == '.venv':
            continue  # uv links the system interpreter in the virtual environment.
        if path.is_symlink():
            assert path.resolve().is_relative_to(ws) and path.exists()
    for md in ws.rglob('*.md'):
        if md.relative_to(ws).parts[0] == '.venv':
            continue  # Third-party package documentation.
        text = md.read_text()
        assert not any(marker in text for marker in LEFTOVERS), md
        # A Markdown link inside a code span or code fence is a literal example.
        prose = re.sub(r'```.*?```|`[^`]*`', '', text, flags=re.S)
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', prose):
            if target.startswith(('https://', 'http://', '#')) or '<' in target:
                continue
            resolved = (md.parent/target.split('#')[0]).resolve()
            assert resolved.is_relative_to(ws) and resolved.exists(), (md, target)


@pytest.mark.parametrize('cli,profile,robot', list(product(CLIS, PROFILES, ('evo-v4', 'mock'))))
def test_generated_workspace_links_and_cli_guidance(tmp_path, cli, profile, robot):
    from rax.harness.launcher import populate_workspace
    from rax.service.config import Configuration
    config = Configuration(root=tmp_path/'sessions/test', task='inspect', robot=robot, agent_cli=cli,
                           observation_profile=profile, subagents=2)
    ws = config.root/'agent-workspace'
    setup = Setup.from_config(config)
    populate_workspace(config, ws)
    check_workspace_links(ws)
    assert not list(ws.rglob('robot-model'))
    assert (ws/'.agents/skills/in-context-action-learning/SKILL.md').is_file()
    assert (ws/'.agents/skills/camera-inspection/SKILL.md').is_file() == (robot == 'evo-v4')
    assert (ws/'.agents/skills/visual-servoing/SKILL.md').is_file() == (robot == 'evo-v4')
    assert 'cloth-handling' not in dict(setup.context()['robot']['first_reads'])
    for path in ('AGENTS.md', '.agents/skills/autonomous-control/SKILL.md'):
        instructions = (ws/path).read_text()
        assert ('haiku' in instructions) == (cli == 'claude')
        assert ('invoke_subagent' in instructions) == (cli == 'agy')
        assert ('Codex' in instructions) == (cli == 'codex')


def test_thin_sdk_modules_are_available_in_generated_workspace(workspace_for):
    ws = workspace_for(Setup('evo-v4'))
    for name in ('runtime', 'evo', 'geometry', 'evo_kinematics',
                 'base', 'evo_table', 'evo_wrist_capture', 'sam', 'trial'):
        assert (ws/'api'/f'{name}.py').read_bytes() == (ROOT/'sdk'/f'{name}.py').read_bytes()
    # Task-specific helpers must not bloat generic agent workspaces.
    for task_mod in ('cloth.py', 'towel_reset.py', 'towel_planner.py', 'elevator.py'):
        assert not (ws/'api'/task_mod).exists()


def test_task_references_are_copied_into_workspace(workspace_for):
    ws = workspace_for(Setup('evo-v4', task='fold_towel'))
    assert (ws/'references/goal_ideal.jpg').is_file()


@pytest.mark.parametrize('setup,expected_session,expected_gemini', [
    (Setup('evo-v4', observation_profile='rgbd'), 'depth and camera calibration', 'evo_pixel_to_position'),
    (Setup('evo-v4', observation_profile='rgb-only'), 'calibrated camera rays', 'evo_camera_ray'),
    (TOWEL_SETUP, 'depth and camera calibration', None),
])
def test_evo_v4_workspace_has_valid_links_no_outside_paths_and_observation_profiles(
        workspace_for, setup, expected_session, expected_gemini):
    ws = workspace_for(setup)
    check_workspace_links(ws)
    session_doc = (ws/'MCP_SESSION.md').read_text()
    assert expected_session in session_doc
    gemini = ws/'.agents/skills/gemini/SKILL.md'
    if expected_gemini:
        assert expected_gemini in gemini.read_text()
    else:
        assert not gemini.exists()
        assert 'sol_inspect' not in session_doc and 'towel_cycle_start' in session_doc
        assert (ws/'.agents/skills/fold-towel-in-half/SKILL.md').is_file()
        instructions = (ws/'AGENTS.md').read_text()
        assert all(name in instructions for name in ('towel_reset_start', 'towel_reset_finish', 'towel_start(kind="practice")'))
        assert '`request_operator` (kind `reset`)' not in instructions
    autonomous = (ws/'.agents/skills/autonomous-control/SKILL.md').read_text()
    assert '"subagent": "haiku"' not in autonomous
    assert 'evo_follow_path' in autonomous and 'evo_set_grip' in autonomous
    for md in ws.rglob('*.md'):
        text = md.read_text()
        for forbidden in (
            'docs/', 'EVO_V4.md', 'scripts/evo_trial_views.py', 'evaluate_trial_geometry', 'CLOTH_PRIMITIVES',
            'api.cloth', 'api.towel_fold_geometry', 'api.towel_pad_projection',
        ):
            assert forbidden not in text, f'Out-of-sandbox or deleted reference {forbidden!r} in {md.relative_to(ws)}'


def test_cloth_pickup_and_autonomous_persistence_guidance(workspace_for):
    ws = workspace_for(Setup('evo-v4', cli='codex', observation_profile='rgbd'))
    agents = (ws/'AGENTS.md').read_text()
    cloth = (ws/'.agents/skills/cloth-handling/SKILL.md').read_text()
    visual = (ws/'.agents/skills/visual-servoing/SKILL.md').read_text()
    assert 'Do not give up or stop the session' in agents
    assert 'continue autonomously with a different approach' in agents
    assert 'occludes the far pad' in cloth and 'proof lift' in cloth
    assert 'occludes the far pad' in visual and 'proof lift' in visual


def test_measured_vision_menu_in_generated_agent_and_skill(tmp_path, monkeypatch):
    import json
    from rax.workspace import setup as setup_module

    models = tmp_path / 'models'
    models.mkdir()
    monkeypatch.setenv('RAX_VISION_MODELS_DIR', str(models))
    manifest = {'models': {'dinov3': {'name': 'dinov3_vits16', 'input_hw': [576, 576],
                                      'warm_median_ms': 13.75, 'engine_mb': 42.5}}}
    (models / 'manifest.json').write_text(json.dumps(manifest))
    ws = tmp_path / 'workspace'
    enabled = Setup(local_vision=True)
    assert enabled.context()['vision_menu'][0]['tool'] == 'vision_dino_match'
    build(recipe_for(), enabled, ws)
    for path in ['AGENTS.md', '.agents/skills/local-vision/SKILL.md']:
        doc = (ws / path).read_text()
        assert 'vision_dino_match' in doc and 'dinov3_vits16' in doc
        assert '[~13.75 ms warm, 42.5 MB engine, offline]' in doc
    assert '576 × 576' in (ws / '.agents/skills/local-vision/SKILL.md').read_text()

    monkeypatch.setattr(setup_module, 'staged_vision_menu', lambda: pytest.fail('menu read when disabled'))
    disabled = Setup(local_vision=False)
    assert disabled.context()['vision_menu'] == []
    source = (ROOT / 'prompts/AGENTS.md').read_text()
    assert '## Local vision' not in render(source, disabled)


def test_offline_clis_in_generated_api(tmp_path, monkeypatch):
    import json
    import subprocess
    import sys

    import cv2
    import numpy as np
    from sdk.policy_contract import file_sha256, PolicyBundle

    build(recipe_for(), Setup(local_vision=False), tmp_path)
    monkeypatch.delenv('RAX_MCP_SOCKET', raising=False)

    def run(module, *args):
        proc = subprocess.run([sys.executable, '-m', 'api.' + module, *args], cwd=tmp_path,
                              text=True, capture_output=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        return json.loads(proc.stdout)

    bundle = tmp_path / 'code' / 'bundle'
    bundle.mkdir(parents=True)
    entry = bundle / 'policy.py'
    helper = bundle / 'bundle_helper.py'
    entry.write_text('from bundle_helper import run\n')
    helper.write_text('from api.runtime import Context\ndef run(ctx: Context, parameters): raise AssertionError\n')
    hashes = {p.name: file_sha256(p) for p in (entry, helper)}
    PolicyBundle(task='inspect', entrypoint='policy.py:run', source_hashes=hashes, parameters={}).save(bundle)
    assert run('policy_contract', 'check', 'code/bundle')['ok']

    assert cv2.imwrite(str(tmp_path / 'frame.png'), np.zeros((16, 16, 3), dtype=np.uint8))
    overlay = run('perception', 'overlay', '--image', 'frame.png', '--calibration', '{"k":[16,0,8,0,16,8,0,0,1]}',
                  '--geometry', '{"points":[{"xyz":[0,0,1]}]}', '--output', 'view.png')
    assert overlay['visible'] == 1 and (tmp_path / 'view.png').is_file()


def test_every_skill_source_is_mounted_and_documented(workspace_for):
    """Every SKILL.md under prompts/skills/ must be installed by at least one Setup and listed in README."""
    skill_sources = sorted((ROOT/'prompts/skills').rglob('SKILL.md'))
    assert skill_sources
    source_names = {p.parent.name for p in skill_sources}
    setups = (
        Setup('evo-v4', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True),
        Setup('evo-v4', cli='codex', observation_profile='rgb-only', gemini=True),
        TOWEL_SETUP,
        Setup('mock', cli='codex', observation_profile='rgb-only', gemini=False),
    )
    installed = set()
    for setup in setups:
        ws = workspace_for(setup)
        installed.update(p.parent.name for p in (ws/'.agents/skills').glob('*/SKILL.md'))
    assert source_names <= installed, f'Unmounted orphan skills: {sorted(source_names - installed)}'

    omit_names = {rule.skill for rule in recipe_for().omit_skills}
    assert omit_names <= source_names, f'omit_skills references unknown skill(s): {sorted(omit_names - source_names)}'

    readme = (ROOT/'prompts/skills/README.md').read_text()
    missing_docs = sorted(name for name in source_names if f'`{name}`' not in readme)
    assert not missing_docs, f'Skills missing from prompts/skills/README.md: {missing_docs}'


def test_every_skill_has_valid_frontmatter():
    """Every SKILL.md must carry valid YAML frontmatter with matching name and non-empty description."""
    by_name: dict[str, list[Path]] = {}
    for skill_md in sorted((ROOT/'prompts/skills').rglob('SKILL.md')):
        rel = skill_md.relative_to(ROOT)
        match = re.match(r'^---\n(.*?)\n---\n', skill_md.read_text(), re.S)
        assert match, f'Missing YAML frontmatter in {rel}'
        fm = yaml.safe_load(match.group(1))
        assert isinstance(fm, dict), f'Frontmatter must be a mapping in {rel}'
        assert fm.get('name') == skill_md.parent.name, f'Frontmatter name mismatch in {rel}: {fm.get("name")!r}'
        desc = fm.get('description')
        assert isinstance(desc, str) and desc.strip(), f'Missing/empty description in {rel}'
        by_name.setdefault(skill_md.parent.name, []).append(rel)

    allowed_profile_overrides = {'object-localization'}
    unexpected_dups = {
        name: [str(p) for p in paths]
        for name, paths in by_name.items()
        if len(paths) > 1 and name not in allowed_profile_overrides
    }
    assert not unexpected_dups, f'Unexpected duplicate skill names across layers: {unexpected_dups}'


@pytest.mark.parametrize('setup', [
    Setup('evo-v4', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True),
    Setup('evo-v4', cli='codex', observation_profile='rgb-only', gemini=True),
    TOWEL_SETUP,
])
def test_rendered_skills_reference_valid_contract_tools_and_sdk_modules(workspace_for, setup):
    """Catch stale/renamed evo_*/towel_* tool names and api.<module> references in rendered workspaces."""
    ws = workspace_for(setup)
    contract_tools = set(json.loads((ws/'MCP_CONTRACT.json').read_text())['tools'])
    elevator_tools = {t['name'] for t in json.loads((ROOT/'rax/robots/evo_v4/elevator_tools.json').read_text())}
    mapping_tools = {t['name'] for t in json.loads((ROOT/'rax/robots/evo_v4/mapping_tools.json').read_text())}
    known_tools = contract_tools | elevator_tools | mapping_tools | {'evo_agent_backend'}

    sdk_modules = {p.stem for p in (ROOT/'sdk').glob('*.py') if p.stem != '__init__'}
    known_api_modules = sdk_modules | {'elevator'}

    unknown_tools: dict[str, list[str]] = {}
    unknown_modules: dict[str, list[str]] = {}
    for md in sorted(ws.rglob('*.md')):
        if md.relative_to(ws).parts[0] == '.venv':
            continue
        text = md.read_text()
        rel = str(md.relative_to(ws))
        bad_tools = sorted({tok for tok in re.findall(r'`((?:evo|towel)_[a-z0-9_]+)`', text) if tok not in known_tools})
        if bad_tools:
            unknown_tools[rel] = bad_tools
        bad_mods = sorted({
            mod
            for mod in re.findall(r'(?<![/\w])api\.([a-zA-Z_][a-zA-Z0-9_]*)(?!\.md\b)', text)
            if mod not in known_api_modules
        })
        if bad_mods:
            unknown_modules[rel] = bad_mods
    assert not unknown_tools, f'Unknown evo_*/towel_* tool references: {unknown_tools}'
    assert not unknown_modules, f'Unknown api.<module> references: {unknown_modules}'


@pytest.mark.parametrize('cli', CLIS)
def test_cli_skill_discovery_paths_are_wired(tmp_path, cli):
    """Each supported CLI must have its expected skill discovery directory wired to .agents/skills."""
    from rax.harness.launcher import populate_workspace
    from rax.service.config import Configuration

    config = Configuration(root=tmp_path/'sessions/test', task='fold_towel', robot='evo-v4', agent_cli=cli,
                           observation_profile='rgbd', subagents=2)
    ws = config.root/'agent-workspace'
    populate_workspace(config, ws)

    skills_dir = ws/'.agents/skills'
    assert skills_dir.is_dir() and list(skills_dir.glob('*/SKILL.md'))
    assert '.agents/skills/' in (ws/'AGENTS.md').read_text()
    if cli == 'claude':
        claude_skills = ws/'.claude/skills'
        assert claude_skills.is_symlink() and claude_skills.resolve() == skills_dir.resolve()
        assert (ws/'CLAUDE.md').is_file()
