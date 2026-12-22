"""One pipeline for every agent workspace: sources + recipe + setup -> files.

build() copies the recipe's template and skill layers, drops skills the setup does not
use, renders every markdown source against the setup, and writes the tool contract.
Callers add the session's extras (TASK.md, CLI entry files) around it.
"""
import hashlib
import json
from pathlib import Path
import shutil

from .contract_files import write_contract
from .recipe import PROJECT, SKILL_SOURCE
from .templates import parse_skill_frontmatter, render, strip_build_frontmatter

IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc')
# Templates may hold machine-local runtime/ state; never copy it.
TEMPLATE_IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc', 'runtime', 'robot-model')


def install_skills(skills, layers, source=None):
    """Copy each layer's skill directories in order; later layers add or replace files."""
    skills = Path(skills)
    source = SKILL_SOURCE if source is None else source
    for layer in layers:
        root = Path(source) / layer
        if not root.is_dir():
            continue  # A layer may have no skills.
        for skill in sorted(path for path in root.iterdir() if path.is_dir()):
            if skill.is_symlink():
                raise ValueError('Skill sources must not be symlinks')
            shutil.copytree(skill, skills / skill.name, dirs_exist_ok=True, ignore=IGNORE)


def _no_link(path, what):
    if Path(path).is_symlink():
        raise ValueError(f'Workspace templates must not contain symlinked {what}')


def apply_role(recipe, setup, workspace):
    skills = workspace / '.agents/skills'
    install_skills(skills, [layer.format(**setup.axes()) for layer in recipe.skill_layers])
    meta_by_skill = {}
    if skills.is_dir():
        for skill_dir in sorted(p for p in skills.iterdir() if p.is_dir()):
            skill_md = skill_dir / 'SKILL.md'
            if not skill_md.is_file():
                continue
            _no_link(skill_md, 'skills')
            meta, _ = parse_skill_frontmatter(skill_md.read_text(), label=f'{skill_dir.name}/SKILL.md')
            if any(not setup.satisfies(cap) for cap in meta.get('requires', ())):
                _no_link(skill_dir, 'skills')
                shutil.rmtree(skill_dir)
                continue
            meta_by_skill[skill_dir.name] = {
                'requires': list(meta.get('requires', ())),
                'uses': list(meta.get('uses', ())),
            }
    for rule in recipe.omit_skills:
        if rule.when(setup):
            path = skills / rule.skill
            if path.exists():
                _no_link(path, 'skills')
                shutil.rmtree(path)
            meta_by_skill.pop(rule.skill, None)
    mounted = set(meta_by_skill)
    for slug, info in sorted(meta_by_skill.items()):
        for dep in info['uses']:
            if dep == slug:
                raise ValueError(f'Skill {slug!r} cannot list itself in frontmatter `uses`')
            if dep not in mounted:
                raise ValueError(f'Skill {slug!r} declares `uses: [{dep}]`, which is not mounted for this setup')
    if not setup.gemini and (skills / 'gemini').is_dir():
        # Subscription inspection happens in the conversation. Only API sessions get these resources.
        for directory in ('scripts', 'references'):
            path = skills / 'gemini' / directory
            if path.exists():
                _no_link(path, 'skills')
                shutil.rmtree(path)
    for metadata in sorted(skills.glob('*/agents/openai.yaml')):  # Codex-only skill metadata.
        metadata.unlink()
        if not any(metadata.parent.iterdir()):
            metadata.parent.rmdir()
    return meta_by_skill


def render_sources(recipe, setup, workspace):
    """Render every markdown source in place; returns {relative path: block ids used}."""
    paths = list(workspace.glob('*.md'))
    for directory in recipe.render_dirs:
        if (workspace / directory).is_dir():
            paths.extend((workspace / directory).rglob('*.md'))
    blocks = {}
    for path in sorted(paths):
        _no_link(path, 'instructions')
        original = path.read_text()
        rel = path.relative_to(workspace)
        source = strip_build_frontmatter(original) if rel.parts[:2] == ('.agents', 'skills') and rel.name == 'SKILL.md' else original
        used = set()
        result = render(source, setup, vocab=recipe.vocab, used=used)
        if result != original:
            path.write_text(result)
        if used:
            blocks[rel.as_posix()] = sorted(used)
    return blocks


def manifest(recipe, setup, workspace, blocks, skills=None):
    """Provenance of a built workspace (operator side, never in the workspace)."""
    from .contract_files import manifest as contract
    files = {}
    for path in sorted(Path(workspace).rglob('*')):
        if path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts:
            relative = path.relative_to(workspace).as_posix()
            files[relative] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                               **({'blocks': blocks[relative]} if relative in blocks else {})}
    payload = {'schema': 'workspace_build_v2', 'recipe': recipe.name, 'contract': contract(setup), 'files': files}
    if skills:
        payload['skills'] = skills
    return payload


def _install_task_planner(bundle, workspace):
    """Copy only the task's declared planning helpers. Never import a policy on the host."""
    manifest = bundle / 'policy.json'
    if not manifest.is_file():
        return
    _no_link(bundle, 'task policy')
    _no_link(manifest, 'policy manifest')
    policy = json.loads(manifest.read_text())
    sources = policy.get('structure', {}).get('planning_sources', [])
    if not sources:
        return
    target = workspace / 'api' / 'task_planner'
    _no_link(target, 'task planner')
    target.mkdir()
    (target / '__init__.py').write_text('"""Task-specific planning helpers."""\n')
    for name in sources:
        if (Path(name).name != name or Path(name).suffix not in ('.py', '.json')
                or name == policy['entrypoint'].split(':')[0]):
            raise ValueError(f'Invalid task planner source {name!r}')
        source = bundle / name
        _no_link(source, 'task planner source')
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != policy['source_hashes'].get(name):
            raise ValueError(f'Unverified task planner source {name!r}')
        (target / name).write_bytes(data)
    (target / 'parameters.json').write_text(json.dumps(policy['parameters']))


def build(recipe, setup, workspace, *, copy_template=True):
    """Generate the workspace for `setup` into `workspace` (created if needed)."""
    workspace = Path(workspace)
    skills = workspace / '.agents/skills'
    if skills.is_symlink():
        raise ValueError('Workspace templates must not contain symlinked skills')
    if copy_template:
        workspace.mkdir(parents=True, exist_ok=True)
        if recipe.sdk is not None:
            for name in ('AGENTS.md', 'START_PROMPT.md'):
                src = recipe.template / name
                if src.is_file():
                    _no_link(src, name)
                    shutil.copy2(src, workspace / name)
            shutil.copytree(recipe.sdk, workspace / 'api', dirs_exist_ok=True, ignore=TEMPLATE_IGNORE)
        else:
            shutil.copytree(recipe.template, workspace, dirs_exist_ok=True, ignore=TEMPLATE_IGNORE)
        if setup.task:
            task = PROJECT / 'tasks' / setup.task
            if recipe.sdk is not None and task.parent == PROJECT / 'tasks':
                _no_link(task, 'task')
                _install_task_planner(task / 'policy', workspace)
            refs = task / 'references'
            if refs.is_dir() and not refs.is_symlink():
                shutil.copytree(refs, workspace / 'references', dirs_exist_ok=True, ignore=IGNORE)
    skill_meta = apply_role(recipe, setup, workspace)
    blocks = render_sources(recipe, setup, workspace)
    write_contract(workspace, setup)
    return manifest(recipe, setup, workspace, blocks, skills=skill_meta)
