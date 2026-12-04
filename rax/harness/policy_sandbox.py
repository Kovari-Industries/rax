"""Build the isolated process for a compiled policy. Only its receipts are writable on the host."""
import json
from pathlib import Path
from shutil import which

from rax.storage_root import PROJECT


def bundle_directory(bundle, root):
    directory = bundle if bundle.is_dir() else bundle.parent
    # The entire bundle is visible to policy code, including its data files.
    if any(path.is_relative_to(directory) for path in (Path.home(), PROJECT, root, Path('/run'))):
        raise ValueError('Use a dedicated policy bundle directory')
    if any(path.is_socket() for path in directory.rglob('*')):
        raise ValueError('A policy bundle cannot contain host sockets')
    return directory


def command(root, socket, bundle, output, episodes, execute):
    bwrap = which('bwrap')
    if not bwrap:
        raise RuntimeError('Compiled policies require Bubblewrap (bwrap)')
    workspace = root/'agent-workspace'
    manifest = json.loads((root/'workspace-manifest.json').read_text())
    if not manifest.get('python_base'):
        raise ValueError('Prepare a new session to record the trusted Python installation')
    base = Path(manifest['python_base'])
    directory = bundle_directory(bundle, root)
    entry = 'policy.json' if bundle.is_dir() else bundle.name
    args = [bwrap, '--unshare-all', '--unshare-user', '--disable-userns', '--die-with-parent', '--new-session',
            '--cap-drop', 'ALL', '--clearenv', '--proc', '/proc', '--dev', '/dev',
            '--tmpfs', '/tmp', '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin',
            '--setenv', 'RAX_MCP_SOCKET', '/run/robot.sock',
            '--setenv', 'PYTHONPATH', f'/runtime:{workspace}:/bundle',
            '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    for path in ('/usr', '/bin', '/lib', '/lib64', '/etc/ld.so.cache'):
        if Path(path).exists():
            args.extend(['--ro-bind', path, path])
    if not base.is_relative_to('/usr'):
        for path in (base/'bin', base/'lib'):
            args.extend(['--ro-bind', str(path), str(path)])
    for source, target in (
        (PROJECT/'sdk', '/runtime/sdk'),
        (PROJECT/'rax/json_io.py', '/runtime/rax/json_io.py'),
        (PROJECT/'rax/service/policy_runner.py', '/runtime/rax/service/policy_runner.py'),
        (workspace, workspace), (directory, '/bundle'), (socket, '/run/robot.sock'),
    ):
        args.extend(['--ro-bind', str(source), str(target)])
    output.mkdir(parents=True, exist_ok=False)
    args.extend(['--bind', str(output), str(output), '--chdir', str(workspace), '--',
                 str(workspace/'.venv/bin/python'), '-m', 'rax.service.policy_runner',
                 '--bundle', f'/bundle/{entry}', '--workspace', str(workspace),
                 '--output', str(output), '--episodes', str(episodes)])
    if execute:
        args.append('--execute')
    return args
