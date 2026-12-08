"""Structural CI guardrails enforcing docs/ARCHITECTURE.md layout and dependency DAG."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _imported_top_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split('.')[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split('.')[0])
    return found


def test_intended_top_level_layout_and_no_legacy_trees():
    for required in (
        'AGENTS.md',
        'README.md',
        'docs/ARCHITECTURE.md',
        'rax/harness',
        'rax/service',
        'rax/robots',
        'rax/robots/evo_v4/wrist_captures.py',
        'rax/service/policy_runner.py',
        'rax/service/safe_park.py',
        'rax/service/operator_cli.py',
        'scripts/rax',
        'rax/workspace',
        'rax/dashboard',
        'sdk',
        'sdk/check.py',
        'sdk/perception.py',
        'sdk/policy_contract.py',
        'prompts/AGENTS.md',
        'prompts/blocks/blocks.toml',
        'prompts/skills',
        'prompts/skills/perception/common/camera-inspection/SKILL.md',
        'prompts/skills/task/in-context-action-learning/SKILL.md',
        'tasks/fold_towel/TASK.md',
        'tasks/fold_towel/references/goal_ideal.jpg',
        'tests/unit',
    ):
        assert (ROOT / required).exists(), f'Missing codified layout path: {required}'

    for deprecated in (
        'services',
        'harness',
        'auto_research_agent',
        'skills',
        'agent_skills',
        'agent_blocks',
        'local_tests',
        'experiments/icl_dynamics',
        'tests/research',
        'operator_trials',
        'prompts/reference_skills',
        'tasks/fold_towel/helpers',
        'tasks/fold_towel/towel-pixel',
        'scripts/evo_pixel_fold.py',
        'scripts/start_agent.sh',
        'EVO_V4.md',
        'CLOTH_PRIMITIVES.md',
        'docs/CLOTH_PRIMITIVES.md',
        'docs/evo_trials_2026_10_20.md',
    ):
        assert not (ROOT / deprecated).exists(), f'Legacy path must not exist: {deprecated}'


def test_core_rax_never_statically_imports_tasks_or_experiments():
    violations = []
    for py_file in sorted((ROOT / 'rax').rglob('*.py')):
        bad = _imported_top_modules(py_file) & {'tasks', 'experiments'}
        if bad:
            violations.append(f'{py_file.relative_to(ROOT)} imports {sorted(bad)}')
    assert not violations, 'Core rax/ violated dependency DAG:\n' + '\n'.join(violations)


def test_sdk_never_statically_imports_host_rax_or_tasks():
    violations = []
    for py_file in sorted((ROOT / 'sdk').rglob('*.py')):
        bad = _imported_top_modules(py_file) & {'rax', 'tasks', 'experiments', 'services', 'harness', 'api'}
        if bad:
            violations.append(f'{py_file.relative_to(ROOT)} imports {sorted(bad)}')
    assert not violations, 'Workspace sdk/ violated dependency DAG:\n' + '\n'.join(violations)


def test_rax_and_sdk_never_couple_to_evo_workspace_paths():
    violations = []
    for folder in ('rax', 'sdk'):
        for py_file in sorted((ROOT / folder).rglob('*.py')):
            text = py_file.read_text(errors='ignore')
            if 'evo_ws/src/evo' in text:
                violations.append(str(py_file.relative_to(ROOT)))
    assert not violations, 'RAX/SDK must never reference /home/benson/evo_ws/src/evo paths:\n' + '\n'.join(violations)
