"""Session-scoped Chat Completions relay to an operator's warm loopback server."""
import base64
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler
import io
import json
import os
import sys
import threading
import time

from rax.harness.relay_common import CallCounter, UnixHTTPServer
from rax.service.harnesses import LOCAL_DEFAULTS, LOCAL_MODEL_OPTIONS, RELAY_DEFAULTS

MAX_BODY = 32 << 20


def limits(config, model):
    inputs = config.agent_limits.get('local_input_tokens', LOCAL_DEFAULTS['input_tokens'])
    outputs = config.agent_limits.get('local_output_tokens', LOCAL_DEFAULTS['output_tokens'])
    vision = config.agent_limits.get('local_vision', LOCAL_MODEL_OPTIONS.get(model, {}).get('vision', False))
    if any(type(n) is not int or n < 1 for n in (inputs, outputs)) or type(vision) is not bool:
        raise ValueError('local_input_tokens/local_output_tokens must be positive integers and local_vision boolean')
    return inputs, outputs, vision


def inline_image(url):
    from PIL import Image
    header, _, encoded = url.partition(',')
    formats = {'data:image/png;base64': 'PNG', 'data:image/jpeg;base64': 'JPEG'}
    if header not in formats or len(encoded) > 7 << 20:
        raise ValueError('Expected an inline JPEG or PNG')
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)), formats=[formats[header]]) as img:
        if img.width * img.height > 12_000_000:
            raise ValueError('Image too large')
        img.verify()


def request_body(body, model, output_limit, vision):
    """Construct the upstream request from recognized fields. No remote media, paths or hosted tools."""
    if not isinstance(body, dict) or body.get('model') != model or not isinstance(body.get('messages'), list):
        raise ValueError('Expected the configured local model and a message list')
    messages = []
    for msg in body['messages']:
        role = msg['role']
        if role not in ('system', 'developer', 'user', 'assistant', 'tool'):
            raise ValueError('Unexpected message role')
        content = msg.get('content')
        if isinstance(content, list):
            parts = []
            for item in content:
                if item['type'] == 'text' and isinstance(item['text'], str):
                    parts.append({'type': 'text', 'text': item['text']})
                elif vision and item['type'] == 'image_url':
                    url = item['image_url']['url']
                    inline_image(url)
                    parts.append({'type': 'image_url', 'image_url': {'url': url}})
                else:
                    raise ValueError('Unsupported message content')
            content = parts
        elif not isinstance(content, str) and not (role == 'assistant' and content is None):
            raise ValueError('Invalid message content')
        entry = {'role': role, 'content': content}
        if role == 'assistant' and isinstance(msg.get('reasoning_content'), str):
            entry['reasoning_content'] = msg['reasoning_content']
        if role == 'assistant' and msg.get('tool_calls') is not None:
            if not isinstance(msg['tool_calls'], list):
                raise ValueError('Invalid tool_calls list')
            entry['tool_calls'] = []
            for call in msg['tool_calls']:
                fn = call['function']
                if call['type'] != 'function' or not all(isinstance(v, str) for v in
                                                          (call['id'], fn['name'], fn['arguments'])):
                    raise ValueError('Invalid function call')
                entry['tool_calls'].append({'type': 'function', 'id': call['id'],
                                            'function': {'name': fn['name'], 'arguments': fn['arguments']}})
        if role == 'tool':
            entry['tool_call_id'] = str(msg['tool_call_id'])
        messages.append(entry)
    cap = body.get('max_tokens')
    if cap is None:
        cap = body.get('max_completion_tokens')
    if cap is None:
        cap = output_limit
    if type(cap) is not int or cap < 1:
        raise ValueError('Invalid output token limit')
    result = {'model': model, 'messages': messages, 'max_tokens': min(cap, output_limit),
              'stream': body.get('stream') is True}
    if result['stream']:
        result['stream_options'] = {'include_usage': True}
    if template := LOCAL_MODEL_OPTIONS.get(model, {}).get('chat_template_kwargs'):
        result['chat_template_kwargs'] = template
    for key in ('temperature', 'top_p'):
        if isinstance(body.get(key), (int, float)):
            result[key] = body[key]
    if body.get('tools') is not None:
        functions = body['tools']
        if not isinstance(functions, list) or not all(t['type'] == 'function' and
                isinstance(t['function'].get('name'), str) for t in functions):
            raise ValueError('Only client-executed functions are supported')
        result['tools'] = [{'type': 'function', 'function': {k: t['function'][k] for k in
                            ('name', 'description', 'parameters') if k in t['function']}} for t in functions]
    if body.get('tool_choice') in ('auto', 'none', 'required'):
        result['tool_choice'] = body['tool_choice']
    return result


@contextmanager
def relay(config, model, path):
    _, output_limit, vision = limits(config, model)
    headers = {'Content-Type': 'application/json', 'Accept-Encoding': 'identity'}
    if key := os.environ.get('RAX_LOCAL_MODEL_API_KEY'):
        headers['Authorization'] = 'Bearer ' + key

    def connect(timeout):
        return http.client.HTTPConnection('127.0.0.1', config.local_model_port, timeout=timeout)

    upstream = connect(RELAY_DEFAULTS['local_readiness_timeout'])
    try:
        upstream.request('GET', '/v1/models', headers=headers)
        response = upstream.getresponse()
        if response.status != 200 or model not in [m['id'] for m in json.loads(response.read(1 << 20))['data']]:
            raise ValueError('Selected model is unavailable')
    except (OSError, ValueError, KeyError, http.client.HTTPException) as exc:
        raise RuntimeError(f'Check local model {model!r} at 127.0.0.1:{config.local_model_port}/v1/models: {exc}') from exc
    finally:
        upstream.close()
    counter = CallCounter(config.root/'model-calls.json')
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.connection.settimeout(RELAY_DEFAULTS['request_timeout'])
            if self.path != '/v1/chat/completions' or self.headers.get('Transfer-Encoding'):
                return self.send_error(403)
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                if not 0 < size <= MAX_BODY:
                    return self.send_error(413)
                payload = request_body(json.loads(self.rfile.read(size)), model, output_limit, vision)
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
                print(f'local_model: rejected request: {exc}', file=sys.stderr, flush=True)
                return self.send_error(400, 'Invalid local model request')
            if not counter.admit(config.max_model_calls):
                return self.send_error(402, 'RAX session model call budget exhausted')
            upstream = connect(RELAY_DEFAULTS['local_inference_timeout'])
            started = time.monotonic()
            row = dict(model=model, cost_usd=0, time=time.time())
            sent_headers = False
            try:
                upstream.request('POST', self.path, json.dumps(payload).encode(), headers)
                resp = upstream.getresponse()
                self.send_response(resp.status)
                self.send_header('Content-Type', resp.getheader('Content-Type') or 'application/json')
                self.end_headers()
                sent_headers = True
                if resp.status != 200:
                    row['error_status'] = resp.status
                if payload['stream'] and resp.status == 200:
                    while line := resp.readline(1 << 20):
                        self.wfile.write(line)
                        if line.startswith(b'data:') and b'"usage"' in line:
                            try:
                                parsed = json.loads(line[5:])
                                usage = parsed.get('usage') if isinstance(parsed, dict) else None
                                if isinstance(usage, dict):
                                    row.update(input_tokens=usage.get('prompt_tokens'),
                                               output_tokens=usage.get('completion_tokens'))
                            except (ValueError, TypeError, AttributeError):
                                pass
                else:
                    data = resp.read(MAX_BODY)
                    self.wfile.write(data)
                    if resp.status == 200:
                        try:
                            parsed = json.loads(data)
                            usage = parsed.get('usage') if isinstance(parsed, dict) else None
                            if isinstance(usage, dict):
                                row.update(input_tokens=usage.get('prompt_tokens'),
                                           output_tokens=usage.get('completion_tokens'))
                        except (ValueError, TypeError, AttributeError):
                            pass
            except (OSError, ValueError, http.client.HTTPException):
                row['error_status'] = 'incomplete'
                if not sent_headers:
                    self.send_error(502)
            finally:
                upstream.close()
                row['latency_ms'] = round(1000 * (time.monotonic() - started), 1)
                with lock, (config.root/'model-usage.jsonl').open('a') as log:
                    log.write(json.dumps(row) + '\n')

    with UnixHTTPServer(str(path), Handler) as server:
        os.chmod(path, 0o600)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            server.shutdown()
            thread.join()
