"""Freeze the approved controller, calibrated bundle, and host inspection code."""
import hashlib
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ('scripts/tools/evo_trial_views.py',)
ENV_FILES = ('pyproject.toml', 'uv.lock', '.python-version')
SERVICE_FILES = (
    'rax/__init__.py', 'rax/service/__init__.py', 'rax/service/frontend.py', 'rax/service/dispatch.py',
    'rax/service/requests.py', 'rax/service/tools.py', 'rax/service/transport.py', 'rax/service/plugins.py',
)


def source_files(root):
    return [*(root/p for p in SERVICE_FILES),
            *(root/p for p in SCRIPTS),
            *sorted((root/'sdk').rglob('*.py')),
            *sorted((root/'tasks/fold_towel').glob('*.py'))]


def revision(bundle, root=ROOT, environment=None):
    digest = hashlib.sha256()
    for path in [bundle, *((environment or root)/name for name in ENV_FILES), *source_files(root)]:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def freeze(bundle, directory, environment=None):
    """Publish a complete snapshot atomically. Existing snapshots are verified on reuse."""
    ident = revision(bundle, environment=environment)
    target = directory/ident
    if not target.is_dir():
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            fresh = Path(staging)/'snapshot'
            fresh.mkdir(mode=0o700)
            shutil.copyfile(bundle, fresh/'policy.json')
            for name in ENV_FILES:
                shutil.copyfile((environment or ROOT)/name, fresh/name)
            for source in source_files(ROOT):
                out = fresh/source.relative_to(ROOT)
                out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                shutil.copyfile(source, out)
            if revision(fresh/'policy.json', fresh) != ident:
                raise ValueError('Controller changed while the revision was being frozen')
            try:
                fresh.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    if revision(target/'policy.json', target) != ident:
        raise ValueError('Frozen snapshot has changed')
    return ident, target
