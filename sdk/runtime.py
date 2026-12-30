"""Stdlib MCP client for robot and Gemini calls from your own Python.

`Context()` connects to the same MCP tools you call directly, through the session's
private socket (`RAX_MCP_SOCKET`). Calls are serialized with the agent's own
direct tool calls by the host robot service.

    from api.runtime import Context
    with Context() as ctx:
        state = ctx.call('status')
"""
import importlib.util
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import threading
from types import ModuleType

PROTOCOL_VERSION = '2025-06-18'
MAX_REQUEST_BYTES = 12 * 1024 * 1024
_MAX_CALLER_ARGV = 8
_MAX_CALLER_TEXT = 80
_MAX_CALLER_PATH = 160


def _compact_path(raw: str) -> str:
    """Return a workspace-relative POSIX path or basename without leaking host roots."""
    if not raw or raw.startswith('<'):
        return raw[:_MAX_CALLER_PATH]
    try:
        resolved = Path(raw).resolve()
        cwd = Path.cwd().resolve()
        if resolved.is_relative_to(cwd):
            return resolved.relative_to(cwd).as_posix()[:_MAX_CALLER_PATH]
        return resolved.name[:_MAX_CALLER_PATH]
    except OSError:
        return Path(raw).name[:_MAX_CALLER_PATH]


def _is_sdk_frame(filename: str) -> bool:
    norm = filename.replace('\\', '/')
    return '/sdk/' in norm or '/api/' in norm or norm.startswith(('sdk/', 'api/'))


def caller_metadata() -> dict | None:
    """Capture bounded caller provenance (script, function, SDK helper, argv) for audit logs."""
    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        helper: str | None = None
        caller_script: str | None = None
        caller_fn: str | None = None
        caller_line: int | None = None
        while cur is not None:
            code = cur.f_code
            fname = code.co_filename
            base = Path(fname).name
            if base == 'runtime.py' and _is_sdk_frame(fname):
                cur = cur.f_back
                continue
            if _is_sdk_frame(fname):
                if helper is None:
                    helper = f'{_compact_path(fname)}:{code.co_name}'[:_MAX_CALLER_PATH]
                cur = cur.f_back
                continue
            caller_script = _compact_path(fname)
            caller_fn = str(code.co_name)[:_MAX_CALLER_TEXT]
            caller_line = int(cur.f_lineno)
            break
        info: dict[str, object] = {}
        if caller_script:
            info['script'] = caller_script
        if caller_fn:
            info['function'] = caller_fn
        if caller_line is not None:
            info['line'] = caller_line
        if helper:
            info['helper'] = helper
        argv = []
        for idx, token in enumerate(sys.argv[:_MAX_CALLER_ARGV]):
            text = _compact_path(token) if idx == 0 else str(token)
            argv.append(text[:_MAX_CALLER_TEXT])
        if argv:
            info['argv'] = argv
        return info or None
    except Exception:
        return None
    finally:
        del frame


def load_module(path: str | Path, *, name: str | None = None) -> ModuleType:
    """Load a workspace Python helper or skill script by path without copying it."""
    target = Path(path).resolve()
    if not target.is_file():
        raise FileNotFoundError(target)
    mod_name = name or f'_rax_mod_{target.parent.name}_{target.stem}'.replace('-', '_')
    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot load Python module from {target}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_skill(slug: str, module: str = 'run', *, root: str | Path = 'skill-library/skills') -> ModuleType:
    """Load `skill-library/skills/<slug>/code/<module>.py` without importlib boilerplate."""
    path = Path(root) / slug / 'code' / f'{module}.py'
    return load_module(path, name=f'{slug.replace("-", "_")}_{module}')


class Context:
    def __init__(self, path=None):
        path = path or os.environ.get('RAX_MCP_SOCKET')
        if not path:
            raise RuntimeError('RAX_MCP_SOCKET is not set; run inside the agent session')
        self._lock = threading.RLock()
        self._sequence = 0
        self._socket = socket.socket(socket.AF_UNIX)
        try:
            self._socket.connect(path)
            self._reader, self._writer = self._socket.makefile('r'), self._socket.makefile('w')
            self.request('initialize', {'protocolVersion': PROTOCOL_VERSION, 'capabilities': {},
                                        'clientInfo': {'name': 'python-controller', 'version': '3'}})
        except BaseException:
            self._socket.close()
            raise

    def close(self):
        if self._socket:
            self._writer.close()
            self._reader.close()
            self._socket.close()
            self._socket = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def request(self, method, params):
        with self._lock:
            self._sequence += 1
            request = {'jsonrpc': '2.0', 'id': self._sequence, 'method': method, 'params': params}
            line = json.dumps(request, allow_nan=False, ensure_ascii=True) + '\n'
            if len(line) > MAX_REQUEST_BYTES:  # ASCII serialization, including the MCP envelope and newline.
                raise ValueError('Session request exceeds the 12 MiB wire limit')
            self._writer.write(line)
            self._writer.flush()
            line = self._reader.readline(64 * 1024 * 1024)
            if not line:
                raise ConnectionError('The robot service closed the connection')
            response = json.loads(line)
            if response.get('id') != self._sequence:
                raise RuntimeError('MCP request failed: identity mismatch')
            if 'error' in response:
                raise RuntimeError('MCP tool failed: ' + json.dumps({'error': response['error']}, allow_nan=False))
            return response['result']

    def list_tools(self, *, scope=None):
        """List session tools from the host service (`scope`: None/'mcp', 'all', or 'full')."""
        params = {'scope': scope} if scope is not None else {}
        return self.request('tools/list', params)['tools']

    def call(self, tool, **arguments):
        """Call one MCP tool; returns {'content': [...]} or raises on a tool error."""
        params = {'name': tool, 'arguments': arguments}
        caller = caller_metadata()
        if caller:
            params['_meta'] = {'caller': caller}
        result = self.request('tools/call', params)
        if result.get('isError'):
            text = next((b.get('text', '') for b in result.get('content', []) if b.get('type') == 'text'), '')
            raise RuntimeError('MCP tool failed: ' + text)
        return result

    def value(self, tool, **arguments):
        """Call a tool and decode its JSON text block."""
        result = self.call(tool, **arguments)
        text = next(b['text'] for b in result['content'] if b.get('type') == 'text')
        return json.loads(text)

    @staticmethod
    def images(result):
        """The image blocks of a tool result ({'mimeType', 'data'(base64)})."""
        return [b for b in result.get('content', []) if b.get('type') == 'image']
