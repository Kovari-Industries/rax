"""Runs only inside the managed OpenCode namespace. Contains no host inference credentials."""
import base64
from contextlib import ExitStack
import http.client
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time


def _socat_binary():
    binary = shutil.which('socat', path='/usr/bin:/bin')
    if not binary:
        raise RuntimeError('socat binary not found in /usr/bin:/bin')
    return binary


def _wait_listening(port, proc, *, timeout=5.0):
    deadline = time.monotonic() + timeout
    while True:
        if proc.poll() is not None:
            raise RuntimeError(f'Model bridge exited early (returncode {proc.returncode})')
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                return
        except OSError:
            if time.monotonic() >= deadline:
                raise RuntimeError(f'Model bridge did not start listening on 127.0.0.1:{port}')
            time.sleep(0.05)


def browser_clients(channel, port, socat):
    # Send only the bytes of an accepted connection to the sandbox's own loopback server.
    slots = threading.BoundedSemaphore(32)

    def forward(client):
        try:
            with client:
                subprocess.run([socat, '-', f'TCP4:127.0.0.1:{port}'], stdin=client, stdout=client)
        finally:
            slots.release()
    while True:
        data, fds, _, _ = socket.recv_fds(channel, 1, 1)
        if not data:
            return
        for fd in fds:
            client = socket.socket(fileno=fd)
            if not slots.acquire(blocking=False):
                client.close()
                continue
            threading.Thread(target=forward, args=(client,), daemon=True).start()


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def _pair_browser(web, port, password):
    auth = base64.b64encode(f'opencode:{password}'.encode()).decode()
    deadline = time.monotonic() + 30
    while web.poll() is None and time.monotonic() < deadline:
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
        try:
            conn.request('POST', '/api/pair', headers={'Authorization': 'Basic ' + auth})
            response = conn.getresponse()
            if response.status == 200:
                return json.loads(response.read())['code']
            if response.status != 503:
                raise RuntimeError(f'OpenCode pairing failed (HTTP {response.status})')
        except (ConnectionError, TimeoutError):
            pass
        finally:
            conn.close()
        time.sleep(.1)
    raise RuntimeError('OpenCode chat failed to start')


def run(port, model_port, model_ref, session_id, prompt):
    socat = _socat_binary()
    with ExitStack() as stack:
        def start(argv, **kwargs):
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, **kwargs)
            stack.callback(stop, proc)
            return proc
        model = start([socat, f'TCP4-LISTEN:{model_port},bind=127.0.0.1,reuseaddr,fork',
                       'UNIX-CONNECT:/run/model.sock'])
        _wait_listening(model_port, model)
        cli = '/runtime/opencode'
        args = ['--session', session_id, '--model', model_ref, '--agent', 'rax', '--auto', '--', prompt]
        if not port:
            return start([cli, 'run', '--standalone', *args]).wait()
        password = secrets.token_urlsafe(32)
        env = {**os.environ, 'OPENCODE_PASSWORD': password}
        url = f'http://127.0.0.1:{port}'
        web = start([cli, 'serve', '--hostname', '127.0.0.1', '--port', str(port)], env=env)
        code = _pair_browser(web, port, password)
        channel = stack.enter_context(socket.socket(fileno=os.dup(0)))
        channel.sendall(f'{code}\n{password}'.encode())
        threading.Thread(target=browser_clients, args=(channel, port, socat), daemon=True).start()
        first = start([cli, 'run', '--server', url, *args], env=env)
        while web.poll() is None and model.poll() is None:
            if first.poll() not in (None, 0):
                return first.returncode
            time.sleep(.25)
        return web.returncode or 1


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    raise SystemExit(run(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:]))
