"""Newline-delimited MCP JSON-RPC over stdio or bounded Unix socket connections."""
from __future__ import annotations

import json
import socket
import threading

from sdk.runtime import MAX_REQUEST_BYTES

from .errors import public_failure

PROTOCOL_VERSION = '2025-06-18'


class MCPTransport:
    def __init__(self, dispatcher):
        self.dispatcher = dispatcher

    def handle(self, request):
        if not isinstance(request, dict):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid request'}}
        ident = request.get('id')
        try:
            if request.get('jsonrpc') != '2.0':
                raise ValueError('Invalid JSON-RPC')
            method = request.get('method')
            if method == 'initialize':
                result = {
                    'protocolVersion': PROTOCOL_VERSION,
                    'capabilities': {'tools': {}},
                    'serverInfo': {'name': 'robot', 'version': '1.0'},
                }
            elif isinstance(method, str) and method.startswith('notifications/'):
                return None
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': self._list_tools(request.get('params'))}
            elif method == 'tools/call':
                params = request['params']
                meta = params.get('_meta') if isinstance(params, dict) else None
                result = self.dispatcher.call(params['name'], params.get('arguments', {}), meta=meta)
            else:
                raise PermissionError('Unsupported method')
            return {'jsonrpc': '2.0', 'id': ident, 'result': result}
        except Exception as exc:
            failure = public_failure(exc)
            return {'jsonrpc': '2.0', 'id': ident, 'error': {'code': -32000, 'message': failure['reason'], 'data': failure}}

    def _list_tools(self, params):
        if params is not None and not isinstance(params, dict):
            raise ValueError('tools/list params must be an object')
        scope = (params or {}).get('scope')
        if scope in (None, 'mcp'):
            return self.dispatcher.mcp_tools()
        if scope == 'all':
            return self.dispatcher.tools()
        if scope == 'full':
            return self.dispatcher.full_tools()
        raise ValueError(f'Unsupported tools/list scope: {scope!r}')

    @staticmethod
    def _decode(line):
        try:
            return json.loads(line), None
        except (ValueError, UnicodeError):
            return None, {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Invalid request'}}

    def _request_lane(self, request):
        if not isinstance(request, dict):
            return 'ordinary'
        method = request.get('method')
        if method in ('initialize', 'ping', 'tools/list'):
            return 'priority'
        if method == 'tools/call':
            params = request.get('params')
            name = params.get('name') if isinstance(params, dict) else None
            return self.dispatcher.tool_lane(name)
        return 'ordinary'

    def _admit_and_respond(self, line, slots):
        request, response = self._decode(line)
        admission = slots[self._request_lane(request)]
        if not admission.acquire(blocking=False):
            return None, {
                'jsonrpc': '2.0',
                'id': request.get('id') if isinstance(request, dict) else None,
                'error': {'code': -32000, 'message': 'Frontend workers busy'},
            }
        try:
            return admission, response if response is not None else self.handle(request)
        except BaseException:
            admission.release()
            raise

    def _serve_connection(self, client, slots, stopping, clients, clients_lock):
        pending = bytearray()
        try:
            while not stopping.is_set() and not self.dispatcher.closing.is_set():
                client.settimeout(0.2)
                try:
                    block = client.recv(65536)
                except socket.timeout:
                    continue
                if not block:
                    return
                pending.extend(block)
                if len(pending) > MAX_REQUEST_BYTES:
                    return
                while b'\n' in pending:
                    if stopping.is_set() or self.dispatcher.closing.is_set():
                        return
                    line, _, tail = pending.partition(b'\n')
                    pending[:] = tail
                    admission, response = self._admit_and_respond(line, slots)
                    try:
                        if response is not None:
                            encoded = json.dumps(response, allow_nan=False).encode() + b'\n'
                            client.settimeout(5)
                            client.sendall(encoded)
                    finally:
                        if admission is not None:
                            admission.release()
        except (ConnectionError, OSError):
            pass
        finally:
            with clients_lock:
                clients.pop(client, None)
            client.close()

    def serve_socket(self, listener, stop=None):
        """Bounded socket workers; stop tools bypass ordinary work and image writes."""
        listener.settimeout(0.1)
        stopping = threading.Event()
        clients = {}
        clients_lock = threading.Lock()
        # Retain admission through response transfer. Slow image readers cannot use
        # every connection slot. Each connection preserves its own request order.
        # An asynchronous action backend must not queue a new motion behind a
        # blocked observation: a stop could otherwise overtake and then precede it.
        slots = {
            name: threading.BoundedSemaphore(limit)
            for name, limit in (
                ('ordinary', self.dispatcher.ordinary_slots),
                ('priority', 4),
                ('wait', 2),
                ('stop', 4),
                ('cancel', 4),
            )
        }
        try:
            while not self.dispatcher.closing.is_set() and not (stop and stop.is_set()):
                try:
                    client, _ = listener.accept()
                except socket.timeout:
                    continue
                with clients_lock:
                    if len(clients) >= 32:
                        client.close()
                        continue
                    worker = threading.Thread(
                        target=self._serve_connection,
                        args=(client, slots, stopping, clients, clients_lock),
                        daemon=True,
                    )
                    clients[client] = worker
                worker.start()
        finally:
            stopping.set()
            self.dispatcher.closing.set()
            with clients_lock:
                active = list(clients)
            for client in active:
                try:
                    client.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def serve(self, reader, writer):
        while line := reader.readline(MAX_REQUEST_BYTES + 1):
            if len(line.encode('utf-8')) > MAX_REQUEST_BYTES:
                writer.write(json.dumps({
                    'jsonrpc': '2.0',
                    'id': None,
                    'error': {'code': -32600, 'message': 'Request exceeds wire limit'},
                }) + '\n')
                writer.flush()
                return  # Do not interpret the remaining fragment as another request.
            request, response = self._decode(line)
            if response is None:
                response = self.handle(request)
            if response is not None:
                writer.write(json.dumps(response, allow_nan=False) + '\n')
                writer.flush()
