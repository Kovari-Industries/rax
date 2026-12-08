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
TOWEL_SETUP = Setup('evo-v3', cli='codex', observation_profile='rgbd', subagents=0, gemini=False,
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
              for cli, profile, robot, subagents in product(CLIS, PROFILES, ('mock', 'evo-v3'), (0, 2))]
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


@pytest.mark.parametrize('cli,profile,robot', list(product(CLIS, PROFILES, ('evo-v3', 'mock'))))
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
    assert (ws/'.agents/skills/camera-inspection/SKILL.md').is_file() == (robot == 'evo-v3')
    assert (ws/'.agents/skills/visual-servoing/SKILL.md').is_file() == (robot == 'evo-v3')
    assert 'cloth-handling' not in dict(setup.context()['robot']['first_reads'])
    for path in ('AGENTS.md', '.agents/skills/autonomous-control/SKILL.md'):
        instructions = (ws/path).read_text()
        assert ('haiku' in instructions) == (cli == 'claude')
        assert ('invoke_subagent' in instructions) == (cli == 'agy')
        assert ('Codex' in instructions) == (cli == 'codex')


def test_thin_sdk_modules_are_available_in_generated_workspace(workspace_for):
    ws = workspace_for(Setup('evo-v3'))
    for name in ('runtime', 'evo', 'geometry', 'evo_kinematics', 'dynamics_impedance',
                 'base', 'evo_table', 'evo_wrist_capture', 'sam', 'trial'):
        assert (ws/'api'/f'{name}.py').read_bytes() == (ROOT/'sdk'/f'{name}.py').read_bytes()
    # Task-specific helpers must not bloat generic agent workspaces.
    for task_mod in ('cloth.py', 'towel_reset.py', 'towel_planner.py', 'elevator.py'):
        assert not (ws/'api'/task_mod).exists()


def test_task_references_are_copied_into_workspace(workspace_for):
    ws = workspace_for(Setup('evo-v3', task='fold_towel'))
    assert (ws/'references/goal_ideal.jpg').is_file()


@pytest.mark.parametrize('setup,expected_session,expected_gemini', [
    (Setup('evo-v3', observation_profile='rgbd'), 'depth and camera calibration', 'evo_pixel_to_position'),
    (Setup('evo-v3', observation_profile='rgb-only'), 'calibrated camera rays', 'evo_camera_ray'),
    (TOWEL_SETUP, 'depth and camera calibration', None),
])
def test_evo_v3_workspace_has_valid_links_no_outside_paths_and_observation_profiles(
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
            'docs/', 'EVO_V3.md', 'scripts/evo_trial_views.py', 'evaluate_trial_geometry', 'CLOTH_PRIMITIVES',
            'api.cloth', 'api.towel_fold_geometry', 'api.towel_pad_projection',
            'agent.sock', 'evo_ws/src/evo', '/run/evo', '~/.local/evo',
            'scripts/rax', 'scripts/start_session.sh', 'scripts/configure_session.py',
            'rax.service', 'rax.robots',
        ):
            assert forbidden not in text, f'Out-of-sandbox or deleted reference {forbidden!r} in {md.relative_to(ws)}'


def test_cloth_pickup_and_autonomous_persistence_guidance(workspace_for):
    ws = workspace_for(Setup('evo-v3', cli='codex', observation_profile='rgbd'))
    agents = re.sub(r'\s+', ' ', (ws/'AGENTS.md').read_text())
    cloth = (ws/'.agents/skills/cloth-handling/SKILL.md').read_text()
    visual = (ws/'.agents/skills/visual-servoing/SKILL.md').read_text()
    assert 'Do not give up or stop the session' in agents
    assert 'continue autonomously with a different approach' in agents
    assert 'occludes the far pad' in cloth and 'proof lift' in cloth
    assert '../cloth-handling/SKILL.md' in visual


def test_setup_propagates_station_guards_to_session_contract_and_sdk_loaders(tmp_path):
    from types import SimpleNamespace
    from sdk.runtime import load_module, load_skill

    cfg = SimpleNamespace(
        robot='evo-v3',
        task='fold_towel',
        agent_cli='codex',
        observation_profile='rgbd',
        subagents=0,
        towel_station=None,
        backend_options={
            'fixed_sim_joints': ['carriage_joint', 'drivetrain'],
            'joint_bounds': {'left_joint5': [-1.3, 1.3]},
        },
    )
    setup = Setup.from_config(cfg, gemini=False, local_vision=False)
    ws = tmp_path / 'ws'
    build(recipe_for(), setup, ws)
    contract = json.loads((ws / 'MCP_CONTRACT.json').read_text())
    assert contract['fixed_sim_joints'] == ['carriage_joint', 'drivetrain']
    assert contract['joint_bounds'] == {'left_joint5': [-1.3, 1.3]}
    session_md = (ws / 'MCP_SESSION.md').read_text()
    assert '`carriage_joint`' in session_md and '`drivetrain`' in session_md
    assert '`left_joint5`' in session_md

    # sdk.runtime.load_module and load_skill replace manual importlib boilerplate.
    helper_py = tmp_path / 'helper.py'
    helper_py.write_text('VALUE = 42\n')
    assert load_module(helper_py).VALUE == 42
    skill_dir = tmp_path / 'skill-library' / 'skills' / 'demo-skill' / 'code'
    skill_dir.mkdir(parents=True)
    (skill_dir / 'run.py').write_text('def main(ctx): return {"ok": True, "ctx": ctx}\n')
    mod = load_skill('demo-skill', root=tmp_path / 'skill-library' / 'skills')
    assert mod.main('c') == {'ok': True, 'ctx': 'c'}


def test_configure_session_derives_fixed_sim_joints_from_towel_profile_and_formats_presets(tmp_path):
    import os
    import subprocess
    import sys
    from rax.service.config import AGENT_HARNESS_PRESETS, format_harness_presets

    formatted = format_harness_presets()
    for name, spec in AGENT_HARNESS_PRESETS.items():
        assert f'--preset {name}' in formatted and spec['model'] in formatted

    from tasks.fold_towel.campaign import JOINTS

    station = tmp_path / 'station.json'
    station.write_text(json.dumps({
        'campaign_id': 'towel-test',
        'temperature_file': str(tmp_path / 'temps.json'),
        'limits_c': {k: [60, 55] for k in JOINTS},
        'practice': [f'p{i}' for i in range(20)],
        'evaluation': [f'e{i}' for i in range(5)],
    }))
    profile = tmp_path / 'robot-active.yaml'
    profile.write_text(yaml.safe_dump({
        'left_arm': {'mode': 'real'},
        'right_arm': {'mode': 'real'},
        'left_gripper': {'mode': 'real'},
        'right_gripper': {'mode': 'real'},
        'carriage': {'mode': 'sim'},
        'drivetrain': {'mode': 'sim'},
        'neck': {'mode': 'disabled'},
        'evo_agent_backend': {'mode': 'exclusive'},
    }))
    artifacts = tmp_path / 'artifacts'
    proc = subprocess.run(
        [
            sys.executable, str(ROOT / 'scripts/configure_session.py'),
            '--task', 'fold_towel', '--towel-station', str(station), '--towel-profile', str(profile),
        ],
        capture_output=True, text=True, check=True,
        env={**os.environ, 'RAX_ARTIFACT_ROOT': str(artifacts)},
    )
    cfg = json.loads(Path(proc.stdout.strip()).read_text())
    assert cfg['backend_options']['fixed_sim_joints'] == [
        'carriage_joint', 'drivetrain', 'neck_pitch_joint', 'neck_yaw_joint',
    ]


def test_every_skill_source_is_mounted_and_documented(workspace_for):
    """Every SKILL.md under prompts/skills/ must be installed by at least one Setup and listed in README."""
    skill_sources = sorted((ROOT/'prompts/skills').rglob('SKILL.md'))
    assert skill_sources
    source_names = {p.parent.name for p in skill_sources}
    setups = (
        Setup('evo-v3', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True),
        Setup('evo-v3', cli='codex', observation_profile='rgb-only', gemini=True),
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
    # Also ensure README table does not list deleted/nonexistent skills.
    table_section = readme.split('| Layer |', 1)[1]
    documented_names = set()
    for line in table_section.splitlines():
        if line.startswith('| `'):
            cols = [c.strip() for c in line.strip('|').split('|')]
            if len(cols) >= 2:
                for tok in re.findall(r'`([a-z0-9-]+)`', cols[1]):
                    if tok not in ('rgbd', 'rgb-only'):
                        documented_names.add(tok)
    stale_docs = sorted(documented_names - source_names)
    assert not stale_docs, f'Stale skills in prompts/skills/README.md: {stale_docs}'


def test_every_skill_has_valid_frontmatter():
    """Every SKILL.md must carry valid YAML frontmatter with matching unique name and non-empty description."""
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

    dups = {name: [str(p) for p in paths] for name, paths in by_name.items() if len(paths) > 1}
    assert not dups, f'Duplicate skill names across layers (use Jinja conditionals instead): {dups}'


def _cli_subcommands(parser) -> set[str]:
    import argparse
    found = set()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            found.update(action.choices.keys())
    return found


@pytest.mark.parametrize('setup', [
    Setup('evo-v3', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True),
    Setup('evo-v3', cli='codex', observation_profile='rgb-only', gemini=True),
    TOWEL_SETUP,
])
def test_rendered_skills_reference_valid_contract_tools_and_sdk_modules(workspace_for, setup):
    """Catch stale/renamed tool names, api.<module> references, and api.<cli> subcommands in rendered workspaces."""
    from sdk import perception as sdk_perception, vision as sdk_vision

    ws = workspace_for(setup)
    contract_tools = set(json.loads((ws/'MCP_CONTRACT.json').read_text())['tools'])
    elevator_tools = {t['name'] for t in json.loads((ROOT/'rax/robots/evo_v3/elevator_tools.json').read_text())}
    known_tools = contract_tools | elevator_tools | {'evo_agent_backend'}

    sdk_modules = {p.stem for p in (ROOT/'sdk').glob('*.py') if p.stem != '__init__'}
    known_api_modules = sdk_modules | {'elevator'}
    cli_subcmds = {
        'perception': _cli_subcommands(sdk_perception.build_cli_parser()),
        'vision': _cli_subcommands(sdk_vision.build_cli_parser()),
    }

    unknown_tools: dict[str, list[str]] = {}
    unknown_modules: dict[str, list[str]] = {}
    unknown_subcmds: dict[str, list[str]] = {}
    for md in sorted(ws.rglob('*.md')):
        if md.relative_to(ws).parts[0] == '.venv':
            continue
        text = md.read_text()
        rel = str(md.relative_to(ws))
        bad_tools = sorted({
            tok for tok in re.findall(r'`((?:evo|towel|rax|vision)_[a-z0-9_]+)`', text)
            if tok not in known_tools
        })
        if bad_tools:
            unknown_tools[rel] = bad_tools
        bad_mods = sorted({
            mod
            for mod in re.findall(r'(?<![/\w])api\.([a-zA-Z_][a-zA-Z0-9_]*)(?!\.md\b)', text)
            if mod not in known_api_modules
        })
        if bad_mods:
            unknown_modules[rel] = bad_mods
        bad_cmds = []
        for mod, sub in re.findall(r'python -m api\.(perception|vision)\s+([a-z][a-z0-9_-]*)', text):
            if sub not in cli_subcmds[mod]:
                bad_cmds.append(f'api.{mod} {sub}')
        if bad_cmds:
            unknown_subcmds[rel] = sorted(set(bad_cmds))
    assert not unknown_tools, f'Unknown tool references: {unknown_tools}'
    assert not unknown_modules, f'Unknown api.<module> references: {unknown_modules}'
    assert not unknown_subcmds, f'Unknown CLI subcommands: {unknown_subcmds}'


def test_docs_have_no_stale_legacy_references_and_match_harness_presets():
    """Enforce code-vs-doc sync for harness presets and ban stale deleted paths across Markdown."""
    from rax.service.config import AGENT_HARNESS_PRESETS, DEFAULT_AGENT_PRESET

    skip_parts = {'.git', '.venv', '.local-runtime', '.local-data', '.pytest_cache', 'node_modules'}
    md_files = sorted(
        p for p in ROOT.rglob('*.md')
        if not (set(p.relative_to(ROOT).parts) & skip_parts)
    )
    stale_tokens = (
        'auto_research_agent', 'agent_skills/', 'agent_blocks/',
        'CLOTH_PRIMITIVES', 'evo_pixel_fold.py', 'start_agent.sh',
    )
    stale_hits = []
    for path in md_files:
        text = path.read_text(encoding='utf-8')
        rel = path.relative_to(ROOT).as_posix()
        for tok in stale_tokens:
            if tok in text:
                stale_hits.append(f'{rel}: {tok}')
    assert not stale_hits, 'Stale deleted references in docs:\n' + '\n'.join(stale_hits)

    harnesses_doc = (ROOT / 'docs/AGENT_HARNESSES.md').read_text(encoding='utf-8')
    for name, spec in AGENT_HARNESS_PRESETS.items():
        assert f'`{name}`' in harnesses_doc, f'Preset {name!r} missing from docs/AGENT_HARNESSES.md'
        assert f"`{spec['cli']}`" in harnesses_doc
        assert f"`{spec['model']}`" in harnesses_doc
        assert f"`{spec['effort']}`" in harnesses_doc
        if spec.get('service_tier'):
            assert f"`{spec['service_tier']}`" in harnesses_doc
    assert f'**`{DEFAULT_AGENT_PRESET}` (default)**' in harnesses_doc


@pytest.mark.parametrize('cli', CLIS)
def test_cli_skill_discovery_paths_are_wired(tmp_path, cli):
    """Each supported CLI must have its expected skill discovery directory wired to .agents/skills."""
    from rax.harness.launcher import populate_workspace
    from rax.service.config import Configuration

    config = Configuration(root=tmp_path/'sessions/test', task='fold_towel', robot='evo-v3', agent_cli=cli,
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
