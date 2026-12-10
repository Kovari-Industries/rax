"""Host-side Anthropic Messages relay for explicitly configured API keys. Native sign-in bypasses it."""
import gzip
from http.server import BaseHTTPRequestHandler
import http.client
import io
import json
import os
import re
import secrets
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from rax.service.config import Configuration
from rax.service.harnesses import CLAUDE_API_PROVIDERS, RELAY_DEFAULTS
from rax.harness.relay_common import CallCounter, LoopbackHTTPServer, UnixHTTPServer, retry_delay

MAX_BODY = 256*1024*1024
RETRY_STATUSES = frozenset({429, 502, 503, 504, 529})
STALLED_EVENT = (b'event: error\ndata: {"type": "error", "error": {"type": "overloaded_error", '
                 b'"message": "relay: the provider stream stalled; retry"}}\n\n')
MAX_OUTPUT_TOKENS = 128000
BUDGET_EXHAUSTED = b'Relay model-call budget exhausted; the operator must raise --max-model-calls.'
ANY_MODEL = '*'  # a session's models list containing this lets every well-formed model id through
ROUTES = {'/v1/messages': True, '/v1/messages/count_tokens': False}  # path -> counts against the cap
FORWARDED_HEADERS = ('anthropic-version', 'anthropic-beta')
MODEL_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._:/@-]{0,199}')


def _private_text(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'r') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError(f'{path} must be a private, owner-readable regular file')
        return stream.read(1 << 20)


class Credential:
    """Read the configured API key on each request so rotation needs no restart."""

    def __init__(self, provider, *, key_file=None):
        if provider not in CLAUDE_API_PROVIDERS:
            raise ValueError(f'Unknown provider {provider!r} for the API relay')
        self.provider, self.key_file = provider, key_file
        self.headers()

    def headers(self):
        spec = CLAUDE_API_PROVIDERS[self.provider]
        key = _private_text(self.key_file).strip() if self.key_file else os.environ.get(spec['key_env'], '')
        if not key or any(c.isspace() for c in key):
            raise ValueError(f"The {self.provider} provider needs a valid --key-file or {spec['key_env']}")
        return {spec['header']: spec.get('prefix', '') + key}


def _media_is_inline(value):
    """No URL or Files-API sources: the provider must never fetch on the agent's behalf."""
    if isinstance(value, list):
        return all(_media_is_inline(item) for item in value)
    if isinstance(value, dict):
        source = value.get('source')
        if isinstance(source, dict) and source.get('type') not in ('base64', 'text', 'content'):
            return False
        return all(_media_is_inline(item) for item in value.values())
    return True


def local_tools(tools):
    """Only client-executed tools; server tools (web search/fetch, code execution) are refused."""
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type') not in (None, 'custom'):
            return False
        if not isinstance(tool.get('name'), str):
            return False
    return True


def refusal(payload, allowed):
    """Why the relay refuses a request (a complete sentence for the client), or None to forward it.
    allowed: the session's model ids, or None for any well-formed id."""
    if not isinstance(payload, dict):
        return 'rax relay: the request body is not a JSON object.'
    model = payload.get('model')
    if not isinstance(model, str) or not MODEL_ID.fullmatch(model) or (allowed is not None and model not in allowed):
        enabled = 'any model' if allowed is None else ', '.join(sorted(allowed))
        return f'rax relay: model {str(model)[:80]!r} is not enabled for this session (enabled: {enabled}).'
    if any(key in payload for key in ('mcp_servers', 'container')):
        return 'rax relay: server-side MCP servers and containers are not allowed; use the local tools.'
    if not local_tools(payload.get('tools', [])):
        return 'rax relay: server-side tools are not allowed; only client tools are forwarded.'
    if not (_media_is_inline(payload.get('messages', [])) and _media_is_inline(payload.get('system', []))):
        return 'rax relay: images and documents must be inline (base64), not URLs or file ids.'
    return None


def acceptable(payload, allowed):
    return refusal(payload, allowed) is None


class UsageLog:
    """Parses usage from a Messages response (SSE or JSON) and appends one JSONL row."""

    def __init__(self, path):
        self.path, self.lock = (Path(path) if path else None), threading.Lock()

    def record(self, model, usage):
        if self.path is None or not usage:
            return
        row = {'time': time.time(), 'model': model}
        for key in ('input_tokens', 'output_tokens', 'cache_creation_input_tokens', 'cache_read_input_tokens'):
            if isinstance(usage.get(key), int):
                row[key] = usage[key]
        if isinstance(usage.get('cost'), (int, float)):
            row['cost_usd'] = usage['cost']
        self._write(row)

    def error(self, model, status, attempts, body):
        """One row per provider error passed to the client: status and error type, no prompt content."""
        if self.path is None:
            return
        row = {'time': time.time(), 'model': model, 'error_status': status, 'attempts': attempts}
        try:
            detail = json.loads(body).get('error') or {}
            row['error_type'] = str(detail.get('type', ''))[:100]
            row['error_message'] = str(detail.get('message', ''))[:300]
        except (ValueError, AttributeError):
            pass
        self._write(row)

    def stalled(self, model, phase, idle_s, attempts):
        """One row per upstream stream that went silent for idle_s and was given up."""
        if self.path is not None:
            self._write({'time': time.time(), 'model': model, 'error_status': 'stalled', 'phase': phase,
                         'idle_s': idle_s, 'attempts': attempts})

    def _write(self, row):
        with self.lock, open(self.path, 'a') as stream:
            stream.write(json.dumps(row) + '\n')


class StreamUsage:
    """Incremental SSE scan: message_start carries input usage, message_delta the output."""

    def __init__(self):
        self.buffer, self.usage = b'', {}

    def feed(self, block):
        self.buffer += block
        *lines, self.buffer = self.buffer.split(b'\n')
        for line in lines:
            if not line.startswith(b'data:') or b'usage' not in line:
                continue
            try:
                event = json.loads(line[5:])
            except ValueError:
                continue
            usage = (event.get('message') or {}).get('usage') if event.get('type') == 'message_start' \
                else event.get('usage')
            if isinstance(usage, dict):
                self.usage.update({k: v for k, v in usage.items() if v is not None})


class MessagesRelay:
    def __init__(self, path, credential, *, base_url, models, max_calls=Configuration.max_model_calls, client_write_timeout=RELAY_DEFAULTS['request_timeout'],
                 usage_log=None, calls_file=None):
        allowed = set()
        for model in models:
            if model == ANY_MODEL:
                allowed = None  # every well-formed model id (checked per request)
                break
            if not isinstance(model, str) or not MODEL_ID.fullmatch(model):
                raise ValueError('Invalid operator model identifier')
            allowed.add(model)
        url = urlsplit(base_url)
        if url.scheme not in {'https', 'http'} or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('Invalid operator model endpoint')
        if url.scheme == 'http' and url.hostname not in {'127.0.0.1', 'localhost', '::1'}:
            raise ValueError('Non-TLS endpoint is only allowed for local tests')
        self.url, self.credential, self.max_calls = url, credential, max_calls
        # A private Unix socket authenticates by filesystem permissions. TCP needs a per-launch secret.
        self.client_token = secrets.token_urlsafe(32) if isinstance(path, tuple) else None
        self.counter = CallCounter(calls_file)
        self.usage = UsageLog(usage_log)
        relay = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_):
                pass  # Never log headers, prompts, provider failures or credentials.

            def reject(self, status, body=b''):
                self.send_response(status)
                if body:
                    self.send_header('Content-Type', 'text/plain')
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Connection', 'close')
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def do_POST(self):
                upstream = None
                try:
                    self.connection.settimeout(RELAY_DEFAULTS['request_timeout'])
                    if relay.client_token and not secrets.compare_digest(
                            self.headers.get('Authorization', '').encode(), f'Bearer {relay.client_token}'.encode()):
                        self.reject(401)
                        return
                    parts = urlsplit(self.path)
                    if parts.path not in ROUTES or parts.query not in ('', 'beta=true') \
                            or self.headers.get('Transfer-Encoding'):
                        self.reject(403)
                        return
                    length = int(self.headers.get('Content-Length', '-1'))
                    if not 0 < length <= MAX_BODY:
                        self.reject(413)
                        return
                    body = self.rfile.read(length)
                    if self.headers.get('Content-Encoding') == 'gzip':
                        with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                            body = stream.read(MAX_BODY+1)
                    elif self.headers.get('Content-Encoding'):
                        self.reject(415)
                        return
                    if len(body) > MAX_BODY:
                        self.reject(413)
                        return
                    payload = json.loads(body)
                    reason = refusal(payload, allowed)
                    if reason:
                        self.reject(403, reason.encode())
                        return
                    counted = ROUTES[parts.path]
                    if counted:
                        maximum = payload.get('max_tokens')
                        if type(maximum) is not int or not 1 <= maximum <= MAX_OUTPUT_TOKENS:
                            self.reject(400)
                            return
                        if not relay.counter.admit(relay.max_calls):
                            self.reject(402, BUDGET_EXHAUSTED)
                            return
                    try:
                        auth = relay.credential.headers()
                    except (OSError, ValueError, RuntimeError):
                        self.reject(401, b'Relay provider credential unavailable')
                        return
                    headers = {**auth, 'Content-Type': 'application/json', 'Accept-Encoding': 'identity',
                               'Accept': self.headers.get('Accept', 'application/json')}
                    for name in FORWARDED_HEADERS:
                        if self.headers.get(name):
                            headers[name] = self.headers[name]
                    headers.setdefault('anthropic-version', '2023-06-01')
                    connection = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
                    target = url.path.rstrip('/') + parts.path + (f'?{parts.query}' if parts.query else '')
                    deadline, attempt = time.monotonic()+RELAY_DEFAULTS['api_retry_window'], 0
                    idle = RELAY_DEFAULTS['api_stream_idle'] if payload.get('stream') is True else RELAY_DEFAULTS['api_timeout']
                    while True:
                        upstream = connection(url.hostname, url.port, timeout=idle)
                        try:
                            upstream.request('POST', target, body, headers)
                            response = upstream.getresponse()
                        except TimeoutError:
                            relay.usage.stalled(payload.get('model'), 'before the response', idle, attempt + 1)
                            upstream.close()
                            if time.monotonic() >= deadline:
                                raise
                            attempt += 1
                            continue
                        if response.status not in RETRY_STATUSES:
                            break
                        delay = retry_delay(attempt, response.getheader('Retry-After'))
                        if time.monotonic()+delay >= deadline:
                            break
                        upstream.close()
                        time.sleep(delay)
                        attempt += 1
                    if response.status != 200:
                        # Claude Code needs the error type (e.g. context too long) to react;
                        # provider error bodies are small JSON and carry no credential.
                        error = response.read(65536)
                        relay.usage.error(payload.get('model'), response.status, attempt + 1, error)
                        self.send_response(response.status if 400 <= response.status <= 599 else 502)
                        self.send_header('Content-Type', 'application/json')
                        self.send_header('Content-Length', str(len(error)))
                        self.send_header('Connection', 'close')
                        self.end_headers()
                        self.wfile.write(error)
                        self.close_connection = True
                        return
                    # A slow client must not truncate a valid response.
                    self.connection.settimeout(client_write_timeout)
                    self.send_response(200)
                    self.send_header('Content-Type', response.getheader('Content-Type', 'text/event-stream'))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = True
                    streaming = 'text/event-stream' in (response.getheader('Content-Type') or '')
                    scan, whole, total = StreamUsage(), [], 0
                    while True:
                        try:
                            block = response.read1(65536)
                        except TimeoutError:
                            relay.usage.stalled(payload.get('model'), 'mid-stream', idle, attempt + 1)
                            # End with a retryable error, then reset (TCP): a cleanly ended stream could pass
                            # for a short answer.
                            if streaming:
                                self.wfile.write(STALLED_EVENT)
                                self.wfile.flush()
                            if self.connection.family != socket.AF_UNIX:
                                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                            raise
                        if not block:
                            break
                        total += len(block)
                        if total > MAX_BODY:
                            break
                        if streaming:
                            scan.feed(block)
                        elif total <= 1 << 20:
                            whole.append(block)
                        self.wfile.write(block)
                        self.wfile.flush()
                    if counted:
                        usage = scan.usage
                        if not streaming and whole:
                            try:
                                usage = json.loads(b''.join(whole)).get('usage') or {}
                            except ValueError:
                                usage = {}
                        relay.usage.record(payload.get('model'), usage)
                except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException):
                    self.close_connection = True
                finally:
                    if upstream:
                        upstream.close()

            def do_GET(self):
                self.reject(403)
            do_CONNECT = do_GET

        if isinstance(path, tuple):
            self.server = LoopbackHTTPServer(path, Handler)
        else:
            self.server = UnixHTTPServer(str(path), Handler)
            os.chmod(path, 0o600)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def address(self):
        """(host, port) for a loopback relay; the socket path otherwise."""
        return self.server.server_address

    @property
    def calls(self):
        return self.counter.value

    def start(self):
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
