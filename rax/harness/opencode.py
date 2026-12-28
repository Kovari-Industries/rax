"""Operator-side wiring for OpenCode v2. Only accepted browser connections enter the sandbox."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import re
import shutil
import socket
import socketserver
import subprocess
import tempfile
import threading

from rax.harness import bwrap, launcher, local_model
from rax.json_io import write_private_json
from rax.storage_root import PROJECT

BROWSER_HOST = '127.0.0.2'  # Separate cookie origin from the operator dashboard on 127.0.0.1.
MODEL_PORT = 17401  # Inside the private network namespace only.
MODEL_REF = 'rax/local'


def settings(config, model):
    inputs, outputs, vision = local_model.limits(config, model)
    return {
        'model': MODEL_REF, 'autoupdate': False, 'warming': False,
        'providers': {'rax': {'package': '@opencode/ai/providers/openai-compatible',
            'settings': {'baseURL': f'http://127.0.0.1:{MODEL_PORT}/v1', 'apiKey': 'session'},
            'models': {'local': {'modelID': model, 'name': model,
                'capabilities': {'tools': True, 'input': ['text', 'image'] if vision else ['text'], 'output': ['text']},
                'limit': {'input': inputs, 'context': inputs + outputs, 'output': outputs}}}}},
        'policies': [{'action': 'tool.use', 'resource': tool + ':*', 'effect': 'deny'}
                     for tool in ('browser', 'subagent', 'webfetch', 'websearch')],
        'default_agent': 'rax',
        'agents': {'rax': {'mode': 'primary',
            'system': 'Follow AGENTS.md and TASK.md. Use only RAX tools or workspace api for robot interaction.'}},
        'mcp': {'servers': {'robot': {'type': 'local', 'protocol': 'legacy',
            'command': ['/usr/bin/python3', '-I', '/runtime/mcp_bridge.py', '/run/robot.sock']}}},
    }


def command(config, binary, directory, prompt, session_id, port):
    workspace = config.root / launcher.WORKSPACE_NAME
    home = config.root/'opencode-home'
    home.mkdir(mode=0o700, exist_ok=True)
    if home.is_symlink() or workspace.is_symlink():
        raise ValueError('Invalid OpenCode workspace or home')
    args = [*bwrap.isolation(label='OpenCode'), '--tmpfs', '/tmp',
            '--setenv', 'HOME', '/home/agent', '--setenv', 'SHELL', '/bin/sh',
            '--setenv', 'PATH', f'{workspace}/.venv/bin:/usr/bin:/bin',
            '--setenv', 'RAX_MCP_SOCKET', '/run/robot.sock']
    args.extend(bwrap.runtime_mounts(config.root))
    mounts = [(binary, '/runtime/opencode'), (directory/'config.json', '/etc/opencode/opencode.json'),
              (directory/'model.sock', '/run/model.sock'), (launcher.socket_path(config.root), '/run/robot.sock'),
              (PROJECT/'rax/harness/opencode_agent.py', '/runtime/agent.py'),
              (PROJECT/'rax/harness/mcp_bridge.py', '/runtime/mcp_bridge.py')]
    for src, dst in mounts:
        args += ['--ro-bind', str(src), str(dst)]
    return [*args, '--bind', str(home), '/home/agent',
            '--bind', str(workspace), str(workspace), '--chdir', str(workspace),
            '--', '/usr/bin/python3', '-I', '/runtime/agent.py', str(port), str(MODEL_PORT), MODEL_REF, session_id, prompt]


@contextmanager
def browser(access_file):
    # The agent gets only connected sockets. It cannot bind, dial, or listen in the host network namespace.
    sender, receiver = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with sender, receiver:
        sender.setblocking(False)

        class Client(socketserver.BaseRequestHandler):
            def handle(self):
                try:
                    socket.send_fds(sender, [b'B'], [self.request.fileno()])
                except OSError:
                    pass

        class Listener(socketserver.TCPServer):
            def service_actions(self):
                if access_file.exists():
                    return
                try:
                    data = sender.recv(1024)
                except BlockingIOError:
                    return
                # The namespace may report a pairing code and password, never a path or URL.
                if not re.fullmatch(rb'[A-Za-z0-9_-]{1,256}\n[A-Za-z0-9_-]{32,128}', data):
                    return
                code, password = data.decode().splitlines()
                url = f'http://{BROWSER_HOST}:{self.server_address[1]}'
                with os.fdopen(os.open(access_file, os.O_CREAT|os.O_EXCL|os.O_WRONLY, 0o600), 'w') as out:
                    print(f'{url}/auth/connect/{code}\nServer: {url}\nUsername: opencode\nPassword: {password}', file=out)

            def shutdown_request(self, request):
                # The sandbox holds the other reference to this accepted socket.
                request.close()

        with Listener((BROWSER_HOST, 0), Client) as listener:
            thread = threading.Thread(target=listener.serve_forever, daemon=True)
            thread.start()
            try:
                yield listener.server_address[1], receiver
            finally:
                listener.shutdown()
                thread.join()


@contextmanager
def worker(config, runtime, prompt):
    managed = Path.home()/'.local/bin/rax-opencode'
    candidate = os.environ.get('RAX_OPENCODE_BIN') or (managed if managed.is_file() else shutil.which('opencode'))
    if not candidate:
        raise RuntimeError('Install OpenCode v2 with scripts/setup.sh --opencode')
    binary = Path(candidate).resolve()
    with binary.open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            raise ValueError('RAX_OPENCODE_BIN must be the native OpenCode v2 executable')
    if not shutil.which('socat', path='/usr/bin:/bin'):
        raise RuntimeError('Install socat with scripts/setup.sh')
    bwrap.preflight(label='OpenCode')
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix='rax-opencode-', dir='/tmp')))
        version = subprocess.run([str(binary), '--version'], cwd=directory, env={'HOME': str(directory), 'PATH': '/usr/bin:/bin'},
                                 capture_output=True, text=True, check=True, timeout=10)
        if not re.fullmatch(r'opencode v2\.\S+', version.stdout.strip()):
            raise RuntimeError('Unsupported OpenCode CLI. Run scripts/setup.sh --opencode')
        access_file = directory/'chat.key'
        write_private_json(directory/'config.json', settings(config, runtime['model']))
        stack.enter_context(local_model.relay(config, runtime['model'], directory/'model.sock'))
        port, stdin = stack.enter_context(browser(access_file)) if runtime['opencode_web'] else (0, None)
        if port:
            runtime['chat_access_file'] = str(access_file)
            print(f'OpenCode chat access: {access_file} (available when ready). '
                  f'For SSH use -L {BROWSER_HOST}:{port}:{BROWSER_HOST}:{port}. '
                  'Stop the launcher to end the session.', flush=True)
        yield command(config, binary, directory, prompt, runtime['opencode_session'], port), stdin
