"""Build the isolated process for a compiled policy. Only its receipts are writable on the host."""
from pathlib import Path
from shutil import which

from rax.harness import bwrap
from rax.storage_root import PROJECT


def bundle_directory(bundle, root):
    directory = bundle if bundle.is_dir() else bundle.parent
    # The entire bundle is visible to policy code, including its data files.
    if any(path.is_relative_to(directory) for path in (Path.home(), PROJECT, root, Path('/run'))):
        raise ValueError('Use a dedicated policy bundle directory')
    if any(path.is_socket() for path in directory.rglob('*')):
        raise ValueError('A policy bundle cannot contain host sockets')
    return directory


def command(root, socket, bundle, output, episodes, execute, *, observe_only=False):
    base_args = bwrap.isolation(label='Compiled policies', which=which)
    workspace = root/'agent-workspace'
    directory = bundle_directory(bundle, root)
    entry = 'policy.json' if bundle.is_dir() else bundle.name
    args = [*base_args,
            '--tmpfs', '/tmp', '--setenv', 'HOME', '/tmp', '--setenv', 'PATH', '/usr/bin:/bin',
            '--setenv', 'RAX_MCP_SOCKET', '/run/robot.sock',
            '--setenv', 'PYTHONPATH', f'/runtime:{workspace}:/bundle',
            '--setenv', 'PYTHONDONTWRITEBYTECODE', '1']
    args.extend(bwrap.runtime_mounts(root))
    for source, target in (
        (PROJECT/'sdk', '/runtime/sdk'),
        (PROJECT/'rax/json_io.py', '/runtime/rax/json_io.py'),
        (PROJECT/'rax/harness/policy_runner.py', '/runtime/rax/harness/policy_runner.py'),
        (workspace, workspace), (directory, '/bundle'), (socket, '/run/robot.sock'),
    ):
        args.extend(['--ro-bind', str(source), str(target)])
    output.mkdir(parents=True, exist_ok=False)
    args.extend(['--bind', str(output), str(output), '--chdir', str(workspace), '--',
                 str(workspace/'.venv/bin/python'), '-m', 'rax.harness.policy_runner',
                 '--bundle', f'/bundle/{entry}', '--workspace', str(workspace),
                 '--output', str(output), '--episodes', str(episodes)])
    if observe_only:
        args.append('--observe-only')
    elif execute:
        args.append('--execute')
    return args
