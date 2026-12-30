"""Workspace generation for the real-robot agent: template, skills, blocks and contract."""
from functools import cache
from itertools import product
import json
from pathlib import Path
import re

import pytest
import yaml

pytestmark = pytest.mark.usefixtures('mock_uv_sync')

from rax.service.harnesses import CLIS, PROFILES
from rax.workspace import CAPABILITIES, Setup, build, parse_skill_frontmatter, recipe_for, render
from rax.workspace.templates import LEFTOVERS, SKILL_BUILD_META_KEYS, environment, registry

ROOT = Path(__file__).resolve().parents[2]
OFFLINE_OPENCODE_SETUP = Setup('evo-v3', cli='opencode', observation_profile='rgb-only', subagents=0, gemini=False)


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
    assert set(registry()) == {
        'session.contract-pointer', 'images.forwarding', 'agents.subagents', 'operator.escalation',
    }
    with pytest.raises(ValueError, match='Unknown workspace template name'):
        render('{{ nonexistent }}', Setup())
    with pytest.raises(ValueError, match='Unknown workspace block'):
        render('{{ block("missing") }}', Setup())


def test_every_template_variable_is_a_setup_fact():
    """Sources only use names Setup.context() and vocab provide (StrictUndefined renders all)."""
    paths = list((ROOT/'prompts').rglob('*.md'))
    setups = [Setup(robot, cli=cli, observation_profile=profile, subagents=subagents)
              for cli, profile, robot, subagents in product(CLIS, PROFILES, ('mock', 'evo-v3'), (0, 2))]
    setups.append(OFFLINE_OPENCODE_SETUP)
    setups.append(Setup('evo-v3', cli='agy', observation_profile='rgb-only', gemini=False, allow_network=True))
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
    assert (ws/'.agents/skills/manual-robot-control/SKILL.md').is_file()
    assert not (ws/'.agents/skills/in-context-action-learning').exists()
    assert not (ws/'.agents/skills/autonomous-control').exists()
    assert (ws/'.agents/skills/camera-inspection/SKILL.md').is_file() == (robot == 'evo-v3')
    assert (ws/'.agents/skills/visual-servoing/SKILL.md').is_file() == (robot == 'evo-v3')
    assert (ws/'.agents/skills/tabletop-contact/SKILL.md').is_file() == (robot == 'evo-v3')
    assert (ws/'.agents/skills/cloth-folding/SKILL.md').is_file() == (robot == 'evo-v3')
    first_reads = dict(setup.context()['robot']['first_reads'])
    assert 'cloth-handling' not in first_reads and 'cloth-folding' not in first_reads
    instructions = (ws/'AGENTS.md').read_text()
    assert ('haiku' in instructions) == (cli == 'claude')
    assert ('invoke_subagent' in instructions) == (cli == 'agy')
    assert ('Codex' in instructions) == (cli == 'codex')


def test_thin_sdk_modules_are_available_in_generated_workspace(workspace_for):
    ws = workspace_for(Setup('evo-v3'))
    for name in ('runtime', 'evo', 'geometry', 'gripper', 'tabletop',
                 'contact_ik', 'check', 'base', 'evo_wrist_capture', 'vision', 'trial'):
        assert (ws/'api'/f'{name}.py').read_bytes() == (ROOT/'sdk'/f'{name}.py').read_bytes()
    assert (ws/'api'/'gripper_profiles.json').read_bytes() == (ROOT/'sdk'/'gripper_profiles.json').read_bytes()
    for path in sorted((ROOT/'sdk'/'perception').glob('*.py')):
        assert (ws/'api'/'perception'/path.name).read_bytes() == path.read_bytes()
    # Task-specific helpers and retired/host-only modules must not bloat agent workspaces.
    for mod in ('cloth.py', 'towel_reset.py', 'towel_planner.py', 'elevator.py',
                'policy_contract.py', 'evo_table.py', 'dynamics_impedance.py'):
        assert not (ws/'api'/mod).exists()
    # Navigation/elevator skills mount for mobile/generic sessions, but are omitted for tabletop fold_towel.
    assert (ws/'.agents/skills/base-navigation/SKILL.md').is_file()
    assert (ws/'.agents/skills/elevator-button-pressing/SKILL.md').is_file()
    towel_ws = workspace_for(Setup('evo-v3', task='fold_towel'))
    for nav_skill in ('base-navigation', 'doorway-traversal', 'elevator-button-pressing'):
        assert not (towel_ws/'.agents/skills'/nav_skill).exists()


def test_task_references_are_copied_into_workspace(workspace_for):
    for observation_profile in ('rgb-only', 'rgbd'):
        ws = workspace_for(Setup('evo-v3', task='fold_towel', observation_profile=observation_profile))
        assert (ws/'references/goal_ideal.jpg').is_file()
        assert not (ws/'api/task_planner').exists()
    assert not (workspace_for(Setup('evo-v3'))/'api/task_planner').exists()


@pytest.mark.parametrize('setup,expected_session,expected_gemini', [
    (Setup('evo-v3', observation_profile='rgbd'), 'depth and camera calibration', 'evo_pixel_to_position'),
    (Setup('evo-v3', observation_profile='rgb-only'), 'calibrated camera rays', 'evo_camera_ray'),
    (Setup('evo-v3', cli='agy', observation_profile='rgb-only', gemini=False), 'calibrated camera rays', 'Key practices'),
    (OFFLINE_OPENCODE_SETUP, 'calibrated camera rays', None),
])
def test_evo_v3_workspace_has_valid_links_no_outside_paths_and_observation_profiles(
        workspace_for, setup, expected_session, expected_gemini):
    ws = workspace_for(setup)
    check_workspace_links(ws)
    session_doc = (ws/'MCP_SESSION.md').read_text()
    assert expected_session in session_doc
    gemini = ws/'.agents/skills/gemini/SKILL.md'
    if expected_gemini:
        text = gemini.read_text()
        assert expected_gemini in text
        if not setup.gemini:
            assert 'gemini_generate' not in text and 'Key practices' in text
            assert not (ws/'.agents/skills/gemini/scripts').exists()
            assert not (ws/'.agents/skills/gemini/references').exists()
    else:
        assert not gemini.exists()
        assert 'uv add' not in (ws/'AGENTS.md').read_text()
    manual = (ws/'.agents/skills/manual-robot-control/SKILL.md').read_text()
    assert '"subagent": "haiku"' not in manual
    robot_if = (ws/'.agents/skills/robot-interface/SKILL.md').read_text()
    assert 'evo_probe_surface' in robot_if and 'evo_follow_path' in robot_if and 'evo_set_grip' in robot_if
    for md in ws.rglob('*.md'):
        text = md.read_text()
        for forbidden in (
            'docs/', 'EVO_V3.md', 'scripts/evo_trial_views.py', 'scripts/tools/evo_trial_views.py',
            'scripts/models/', 'scripts/ci/', 'evaluate_trial_geometry', 'CLOTH_PRIMITIVES',
            'api.cloth', 'api.towel_fold_geometry', 'api.towel_pad_projection',
            'agent.sock', 'evo_ws/src/evo', '/run/evo', '~/.local/evo',
            'scripts/rax', 'scripts/start_session.sh', 'scripts/configure_session.py',
            'rax.service', 'rax.robots',
        ):
            assert forbidden not in text, f'Out-of-sandbox or deleted reference {forbidden!r} in {md.relative_to(ws)}'


def test_cloth_pickup_and_autonomous_persistence_guidance(workspace_for):
    ws = workspace_for(Setup('evo-v3', cli='codex', observation_profile='rgbd', task='fold_towel'))
    agents = ' '.join((ws/'AGENTS.md').read_text().split())
    tabletop = (ws/'.agents/skills/tabletop-contact/SKILL.md').read_text()
    cloth = (ws/'.agents/skills/cloth-handling/SKILL.md').read_text()
    folding = (ws/'.agents/skills/cloth-folding/SKILL.md').read_text()
    visual = (ws/'.agents/skills/visual-servoing/SKILL.md').read_text()
    assert 'Instruction precedence:' in agents and 'Unconditional safety rules above always take precedence' in agents and 'TASK.md' in agents
    assert 'Contact-only impedance:' in agents
    assert 'Do not give up or stop the session' in agents
    assert 'Never call `evo_set_impedance` before free-space moves or surface probes.' in tabletop
    assert 'evo_probe_surface' in tabletop and 'TablePlane' in tabletop
    assert 'evo_probe_surface' in cloth and 'proof lift' in cloth
    assert 'Clearing parked arms' in cloth and 'Flattening and centering first' in cloth
    assert 'Descend independently' in cloth and 'contact_stop' in cloth
    assert 'Fold 1' in folding and 'Fold 2' in folding and 'anchor' in folding
    assert '../tabletop-contact/SKILL.md' in visual and '../cloth-handling/SKILL.md' in visual


def test_setup_propagates_station_guards_to_session_contract_and_sdk_loaders(tmp_path):
    from rax.service.config import Configuration
    from sdk.runtime import load_module, load_skill

    cfg = Configuration(
        root=tmp_path/'sessions/s1',
        task='fold_towel',
        robot='evo-v3',
        backend_options={
            'fixed_sim_joints': ['carriage_joint', 'drivetrain'],
            'joint_bounds': {'left_joint1': [0.0, 0.35]},
        },
    )
    setup = Setup.from_config(cfg)
    assert setup.fixed_sim_joints == ('carriage_joint', 'drivetrain')
    assert setup.joint_bounds == (('left_joint1', 0.0, 0.35),)
    ws = tmp_path/'ws'
    build(recipe_for(), setup, ws)
    contract = json.loads((ws/'MCP_CONTRACT.json').read_text())
    assert contract['fixed_sim_joints'] == ['carriage_joint', 'drivetrain']
    assert contract['joint_bounds'] == {'left_joint1': [0.0, 0.35]}
    session_md = (ws/'MCP_SESSION.md').read_text()
    assert 'carriage_joint' in session_md and 'left_joint1' in session_md

    # sdk.runtime.load_module and load_skill helpers.
    mod_file = tmp_path/'helper.py'
    mod_file.write_text('VALUE = 42\n')
    assert load_module(mod_file, name='test_helper_mod').VALUE == 42
    skill_code = tmp_path/'skills/demo-skill/code'
    skill_code.mkdir(parents=True)
    (skill_code/'policy.py').write_text('ANSWER = 7\n')
    assert load_skill('demo-skill', 'policy', root=tmp_path/'skills').ANSWER == 7


def test_configure_session_backend_options_and_formats_presets(tmp_path):
    import subprocess
    import sys
    from rax.service.harnesses import AGENT_HARNESS_PRESETS, DEFAULT_AGENT_PRESET, format_harness_presets

    summary = format_harness_presets()
    assert f'--preset {DEFAULT_AGENT_PRESET}' in summary and '(default)' in summary
    for name, preset in AGENT_HARNESS_PRESETS.items():
        assert name in summary and preset['cli'] in summary and preset['model'] in summary

    opts = tmp_path/'backend_options.json'
    opts.write_text(json.dumps({
        'fixed_sim_joints': ['left_joint1', 'carriage_joint', 'neck_yaw_joint', 'neck_pitch_joint', 'drivetrain'],
    }))
    task_file = tmp_path/'TASK.md'
    task_file.write_text('Fold the towel.\n')
    out_dir = tmp_path/'artifacts'
    proc = subprocess.run(
        [
            sys.executable, '-m', 'rax.operator.configure',
            '--task', 'fold_towel', '--task-file', str(task_file),
            '--backend-options', str(opts),
        ],
        env={**__import__('os').environ, 'RAX_ARTIFACT_ROOT': str(out_dir)},
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    cfg = json.loads(Path(proc.stdout.strip()).read_text())
    assert set(cfg['backend_options']['fixed_sim_joints']) == {
        'left_joint1', 'carriage_joint', 'neck_yaw_joint', 'neck_pitch_joint', 'drivetrain',
    }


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

    build(recipe_for(), Setup(local_vision=False), tmp_path)
    monkeypatch.delenv('RAX_MCP_SOCKET', raising=False)

    def run(module, *args):
        proc = subprocess.run([sys.executable, '-m', 'api.' + module, *args], cwd=tmp_path,
                              text=True, capture_output=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout
        return json.loads(proc.stdout)

    helper = tmp_path / 'code' / 'helper.py'
    helper.parent.mkdir(parents=True, exist_ok=True)
    helper.write_text('from api.runtime import Context\ndef run(ctx: Context): return ctx.value("evo_observe")\n')
    assert run('check', 'code/helper.py', '--skip-lint', '--skip-types', '--json')['ok']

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
        Setup('evo-v3', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True),
        Setup('evo-v3', cli='codex', observation_profile='rgb-only', gemini=True),
        OFFLINE_OPENCODE_SETUP,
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
    # Also ensure README table does not list stale/nonexistent skills.
    listed_in_table = set()
    for line in readme.splitlines():
        if line.startswith('| `') and line.count('|') >= 3:
            skills_col = re.sub(r'\([^)]*\)', '', line.split('|')[2])
            listed_in_table.update(re.findall(r'`([a-z0-9-]+)`', skills_col))
    stale_docs = sorted(listed_in_table - source_names)
    assert not stale_docs, f'Stale skills in prompts/skills/README.md: {stale_docs}'


def test_every_skill_has_valid_frontmatter(workspace_for):
    """Every SKILL.md must carry valid YAML frontmatter, valid requires/uses DAG, and strip build keys on render."""
    by_name: dict[str, list[Path]] = {}
    uses_graph: dict[str, list[str]] = {}
    for skill_md in sorted((ROOT/'prompts/skills').rglob('SKILL.md')):
        rel = skill_md.relative_to(ROOT)
        match = re.match(r'^---\n(.*?)\n---\n', skill_md.read_text(), re.S)
        assert match, f'Missing YAML frontmatter in {rel}'
        fm, _ = parse_skill_frontmatter(skill_md.read_text(), label=str(rel))
        assert fm.get('name') == skill_md.parent.name, f'Frontmatter name mismatch in {rel}: {fm.get("name")!r}'
        desc = fm.get('description')
        assert isinstance(desc, str) and desc.strip(), f'Missing/empty description in {rel}'
        for cap in fm['requires']:
            assert cap in CAPABILITIES, f'Unknown capability {cap!r} in {rel}'
        by_name.setdefault(skill_md.parent.name, []).append(rel)
        uses_graph[skill_md.parent.name] = fm['uses']

    unexpected_dups = {
        name: [str(p) for p in paths]
        for name, paths in by_name.items()
        if len(paths) > 1
    }
    assert not unexpected_dups, f'Unexpected duplicate skill names across layers: {unexpected_dups}'

    # All `uses:` targets exist and form an acyclic DAG.
    for slug, deps in uses_graph.items():
        for dep in deps:
            assert dep in by_name, f'Skill {slug!r} declares unknown `uses` target {dep!r}'
    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(node: str) -> None:
        assert node not in visiting, f'Cycle detected in skill `uses` graph at {node!r}'
        if node in visited:
            return
        visiting.add(node)
        for nxt in uses_graph.get(node, ()):
            _visit(nxt)
        visiting.remove(node)
        visited.add(node)

    for slug in sorted(uses_graph):
        _visit(slug)

    # Rendered workspace skills strip build-only frontmatter keys (zero extra startup tokens).
    ws = workspace_for(Setup('evo-v3', cli='codex', observation_profile='rgbd', gemini=True, local_vision=True))
    for rendered_md in sorted((ws/'.agents/skills').glob('*/SKILL.md')):
        match = re.match(r'^---\n(.*?)\n---\n', rendered_md.read_text(), re.S)
        assert match
        rendered_fm = yaml.safe_load(match.group(1))
        for key in SKILL_BUILD_META_KEYS:
            assert key not in rendered_fm, f'Build-only key {key!r} leaked into {rendered_md}'


def test_skill_frontmatter_requires_and_uses_fail_closed(tmp_path, monkeypatch):
    """Unknown `requires` capability or unmet `uses` dependency must fail workspace build."""
    from functools import partial
    from importlib import import_module

    builder = import_module('rax.workspace.build')
    skills_src = tmp_path / 'skills'
    (skills_src / 'task' / 'alpha').mkdir(parents=True)
    (skills_src / 'task' / 'alpha' / 'SKILL.md').write_text(
        '---\nname: alpha\ndescription: Alpha.\nrequires: [nonexistent_cap]\n---\nBody.\n'
    )
    monkeypatch.setattr(builder, 'install_skills', partial(builder.install_skills, source=skills_src))
    with pytest.raises(ValueError, match='Unknown skill capability requirement'):
        build(recipe_for(), Setup('mock'), tmp_path / 'ws1')

    (skills_src / 'task' / 'alpha' / 'SKILL.md').write_text(
        '---\nname: alpha\ndescription: Alpha.\nuses: [missing_dep]\n---\nBody.\n'
    )
    with pytest.raises(ValueError, match='not mounted for this setup'):
        build(recipe_for(), Setup('mock'), tmp_path / 'ws2')

    # Manifest records blocks and skills provenance cleanly when valid.
    (skills_src / 'task' / 'beta').mkdir(parents=True)
    (skills_src / 'task' / 'beta' / 'SKILL.md').write_text('---\nname: beta\ndescription: Beta.\n---\nBody.\n')
    (skills_src / 'task' / 'alpha' / 'SKILL.md').write_text(
        '---\nname: alpha\ndescription: Alpha.\nuses: [beta]\n---\nBody.\n'
    )
    built = build(recipe_for(), Setup('mock', subagents=2), tmp_path / 'ws3')
    assert built['skills']['alpha'] == {'requires': [], 'uses': ['beta']}
    assert 'agents.subagents' in built['files']['AGENTS.md']['blocks']
    assert 'operator.escalation' in built['files']['AGENTS.md']['blocks']


def test_docs_have_no_stale_legacy_references_and_match_harness_presets():
    """Guard against stale legacy names in repo docs and preset drift in docs/AGENT_HARNESSES.md."""
    from rax.service.harnesses import AGENT_HARNESS_PRESETS, DEFAULT_AGENT_PRESET

    stale_tokens = (
        'auto_research_agent', 'agent_skills/', 'agent_blocks/',
        'CLOTH_PRIMITIVES', 'evo_pixel_fold.py', 'start_agent.sh',
        'towel_joint_temperatures.py', 'rax-operator', 'run_dashboard.sh',
        'configure_session.py', 'start_session.sh', 'evo_health_check.py',
    )
    hits = []
    for md in sorted(ROOT.rglob('*.md')):
        if any(part.startswith('.') or part in ('sessions', 'runs', 'artifacts') for part in md.relative_to(ROOT).parts):
            continue
        text = md.read_text()
        for tok in stale_tokens:
            if tok in text:
                hits.append(f'{md.relative_to(ROOT)}: {tok}')
    assert not hits, f'Stale legacy references in docs: {hits}'

    harnesses_doc = (ROOT/'docs/AGENT_HARNESSES.md').read_text()
    assert f'**`{DEFAULT_AGENT_PRESET}` (default)**' in harnesses_doc or f'**`{DEFAULT_AGENT_PRESET} (default)`**' in harnesses_doc
    for name, preset in AGENT_HARNESS_PRESETS.items():
        assert f'`{name}`' in harnesses_doc or f'`{name} (default)`' in harnesses_doc, f'Missing preset {name}'
        assert f"`{preset['cli']}`" in harnesses_doc, f'Missing cli for {name}'
        assert f"`{preset['model']}`" in harnesses_doc, f'Missing model for {name}'
        assert f"`{preset['effort']}`" in harnesses_doc, f'Missing effort for {name}'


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


def test_workspace_build_rejects_symlinked_task_and_nested_reference_symlinks(tmp_path, monkeypatch):
    from importlib import import_module

    builder = import_module('rax.workspace.build')
    fake_proj = tmp_path / 'proj'
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'secret.txt').write_text('secret')

    # 1. Symlinked task directory must fail closed.
    (fake_proj / 'tasks').mkdir(parents=True)
    (fake_proj / 'tasks' / 'linked_task').symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(builder, 'PROJECT', fake_proj)
    with pytest.raises(ValueError, match='symlinked task'):
        build(recipe_for(), Setup('mock', task='linked_task'), tmp_path / 'ws_link_task')

    # 2. Nested symlink inside tasks/<task>/references/ must fail closed.
    refs = fake_proj / 'tasks' / 'nested_task' / 'references'
    refs.mkdir(parents=True)
    (refs / 'leak.jpg').symlink_to(outside / 'secret.txt')
    with pytest.raises(ValueError, match='symlinked task references'):
        build(recipe_for(), Setup('mock', task='nested_task'), tmp_path / 'ws_nested_ref')
