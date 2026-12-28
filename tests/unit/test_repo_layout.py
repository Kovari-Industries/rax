"""Structural CI guardrails enforcing docs/ARCHITECTURE.md layout and dependency DAG."""
import ast
from importlib.util import resolve_name
from pathlib import Path
import subprocess
import sys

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
        'rax/harness/cli_args.py',
        'rax/harness/opencode.sha512',
        'rax/service',
        'rax/service/harnesses.py',
        'rax/service/requests.py',
        'rax/service/gemini/client.py',
        'rax/robots',
        'rax/robots/evo_v4/wrist_captures.py',
        'rax/harness/policy_runner.py',
        'rax/robots/evo_v4/safe_park.py',
        'rax/operator/cli.py',
        'rax/operator/configure.py',
        'rax/operator/controls.py',
        'rax/operator/health.py',
        'rax/operator/task.py',
        'rax/vision',
        'scripts/rax',
        'scripts/setup.sh',
        'scripts/models',
        'scripts/tools',
        'scripts/ci',
        'scripts/ci/check_presets.py',
        'scripts/ci/context_budget.py',
        'scripts/ci/run_evals.py',
        'scripts/ci/semantic_check.py',
        'scripts/ci/sync_evo_contract.py',
        'docs/REPO_MAINTENANCE.md',
        'evals/README.md',
        'evals/harness.py',
        'evals/scenarios.json',
        'rax/workspace',
        'rax/dashboard',
        'sdk',
        'sdk/check.py',
        'sdk/perception/__init__.py',
        'sdk/perception/cli.py',
        'sdk/policy_contract.py',
        'sdk/vision.py',
        'prompts/AGENTS.md',
        'prompts/blocks/blocks.toml',
        'prompts/blocks/agents/subagents.md',
        'prompts/blocks/operator/escalation.md',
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
        'scripts/towel_joint_temperatures.py',
        'scripts/rax-operator',
        'scripts/run_dashboard.sh',
        'scripts/configure_session.py',
        'scripts/start_session.sh',
        'scripts/evo_health_check.py',
        'scripts/opencode.sha512',
        'sdk/sam.py',
        'sdk/evo_kinematics.py',
        'sdk/perception.py',
        'rax/service/timing.py',
        'rax/service/operator.py',
        'rax/service/gemini/openrouter.py',
        'rax/service/gemini/google.py',
        'EVO_V4.md',
        'CLOTH_PRIMITIVES.md',
        'docs/CLOTH_PRIMITIVES.md',
        'docs/evo_trials_2026_10_20.md',
    ):
        assert not (ROOT / deprecated).exists(), f'Legacy path must not exist: {deprecated}'


def test_core_rax_never_statically_imports_tasks_or_experiments():
    violations = []
    for py_file in sorted((ROOT / 'rax').rglob('*.py')):
        bad = _imported_top_modules(py_file) & {'tasks', 'experiments', 'evals'}
        if bad:
            violations.append(f'{py_file.relative_to(ROOT)} imports {sorted(bad)}')
    assert not violations, 'Core rax/ violated dependency DAG:\n' + '\n'.join(violations)


def test_robot_adapters_do_not_import_the_host_service_or_operator_workflows():
    for path in (ROOT / 'rax/robots').rglob('*.py'):
        package = '.'.join(path.parent.relative_to(ROOT).parts)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name('.' * node.level + (node.module or ''), package)
                imports = [module, *(f'{module}.{alias.name}' for alias in node.names)]
            else:
                continue
            for name in imports:
                assert name.split('.')[:2] not in (['rax', 'service'], ['rax', 'operator']), (path, name)


def test_contract_generation_and_offline_digest_do_not_load_runtime_implementations(tmp_path):
    # A fresh interpreter avoids hiding eager imports behind pytest's module cache.
    subprocess.run([sys.executable, '-c', """
import sys
from pathlib import Path
from rax.workspace import Setup, write_contract
from rax.operator.cli import main

root = Path(sys.argv[1])
write_contract(root, Setup(robot='evo-v4', local_vision=True))
assert 'vision_detect' in (root / 'MCP_CONTRACT.json').read_text()
assert main(['digest', str(root)]) == 0
forbidden = {'rax.robots.evo_v4.backend', 'rax.robots.evo_v4.lease', 'rax.robots.evo_v4.client',
             'rax.service.frontend', 'rax.harness.launcher', 'rax.vision.worker', 'rax.vision.client',
             'rax.vision.tensorrt', 'rax.vision.engine', 'tensorrt'}
assert not (loaded := forbidden.intersection(sys.modules)), sorted(loaded)
""", str(tmp_path)], cwd=ROOT, check=True)


def test_sdk_never_statically_imports_host_rax_or_tasks():
    violations = []
    for py_file in sorted((ROOT / 'sdk').rglob('*.py')):
        bad = _imported_top_modules(py_file) & {'rax', 'tasks', 'experiments', 'evals', 'services', 'harness', 'api'}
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
