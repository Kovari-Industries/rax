"""API-shaped Gemini requests, stateless tool loops and bounded accounting."""
import base64
from copy import deepcopy
import json

import pytest

from rax.service.gemini.openrouter import GeminiRouter, MODEL
from rax.service.gemini.request import MAX_TEXT_BYTES
from test_gemini_images import picture

QUESTION = [{'role': 'user', 'content': 'Add 2 and 3.'}]
SCHEMA = {'type': 'object', 'properties': {'a': {'type': 'integer'}, 'b': {'type': 'integer'}},
          'required': ['a', 'b'], 'additionalProperties': False}
TOOLS = [{'type': 'function', 'function': {'name': 'add', 'parameters': SCHEMA}}]
ASSISTANT = {'role': 'assistant', 'content': None, 'refusal': None, 'reasoning': None,
    'reasoning_details': [{'type': 'reasoning.encrypted', 'data': 'opaque-signature', 'format': 'google-gemini-v1'}],
    'tool_calls': [{'id': 'call-1', 'type': 'function', 'function': {'name': 'add', 'arguments': '{"a":2,"b":3}'}}]}


def prepare(**arguments):
    return GeminiRouter('not-exposed').prepare({'messages': QUESTION, **arguments})


@pytest.mark.parametrize('choice', ['auto', 'required', 'none', {'type': 'function', 'function': {'name': 'add'}}])
def test_function_choices_and_reasoning_are_preserved(choice):
    options = {'tools': TOOLS, 'tool_choice': choice, 'reasoning': {'effort': 'low'}}
    payload, _ = prepare(**options)
    assert {key: payload[key] for key in options} == options
    assert payload['model'] == MODEL == 'google/gemini-4-neon'
    assert payload['provider']['require_parameters'] is True
    assert payload['provider']['allow_fallbacks'] is False
    assert payload['provider']['max_price'] == {'prompt': 3, 'completion': 15, 'request': 0, 'image': .000003}
    assert payload['stream'] is False


def test_full_assistant_and_tool_history_preserved_and_charged():
    messages = QUESTION + [ASSISTANT, {'role': 'tool', 'tool_call_id': 'call-1', 'content': '{"answer":5}'}]
    payload, reservation = prepare(messages=messages, tools=TOOLS)
    assert payload['messages'] == messages
    extra = deepcopy(messages)
    extra[1]['reasoning_details'][0]['data'] += 'x'*10000
    _, larger = prepare(messages=extra, tools=TOOLS)
    assert larger-reservation == 10000
    _, without_tools = prepare(messages=messages)
    assert reservation > without_tools
    extra[1]['reasoning_details'][0]['data'] += 'x'*MAX_TEXT_BYTES
    with pytest.raises(ValueError):
        prepare(messages=extra)


@pytest.mark.parametrize('fmt', [{'type': 'text'}, {'type': 'json_object'},
    {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': SCHEMA}},
    {'type': 'json_schema', 'json_schema': {'name': 'result', 'schema': {
        '$defs': {'value': {'type': 'integer'}}, '$ref': '#/$defs/value'}}}])
def test_response_format_pass_through(fmt):
    assert prepare(response_format=fmt)[0]['response_format'] == fmt


@pytest.mark.parametrize('options', [
    {'tools': [{'type': 'web_search'}]}, {'tools': [{'type': 'mcp', 'server_url': 'http://localhost'}]},
    {'tools': TOOLS*2}, {'tools': [{'type': 'function', 'function': {'name': 'bad name'}}]},
    {'tools': [{'type': 'function', 'function': {'name': 'x', 'strict': 'true'}}]},
    {'tools': [{'type': 'function', 'function': {'name': 'x', 'parameters': {'$ref': 'file:///etc/passwd'}}}]},
    {'tools': [{'type': 'function', 'function': {'name': 'x', 'parameters': {'description': 'x'*16385}}}]},
    {'tool_choice': 'required'}, {'tool_choice': 'auto'}, {'tool_choice': 'invalid'},
    {'tools': TOOLS, 'tool_choice': {'type': 'function', 'function': {'name': 'other'}}},
    {'response_format': {'type': 'json_schema'}}, {'response_format': {'type': 'json_object', 'schema': {}}},
    {'response_format': {'type': 'json_schema', 'json_schema': {'name': 'x', 'schema': {'$ref': 'https://example.com/schema'}}}},
    {'reasoning': {'effort': 'invalid'}}, {'reasoning': {'exclude': 'true'}},
    {'reasoning': {'max_tokens': 100000}}, {'reasoning': {'effort': 'low', 'max_tokens': 100}},
    {'reasoning': {'enabled': 1}}, {'reasoning': {'other': 'value'}},
    {'parallel_tool_calls': False}, {'stream': True}, {'plugins': [{'id': 'web'}]},
    {'provider': {'require_parameters': False}}, {'model': 'other'}, {'api_key': 'key'},
    {'temperature': float('nan')},
])
def test_unsupported_and_malformed_requests_fail_before_io(options):
    with pytest.raises(ValueError):
        prepare(**options)


@pytest.mark.parametrize('message', [
    {'role': 'tool', 'content': '5'}, {'role': 'tool', 'tool_call_id': 'x', 'content': {'answer': 5}},
    {'role': 'user', 'content': None}, {'role': 'user', 'content': 'x', 'tool_calls': []},
    {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'x', 'type': 'function',
         'function': {'name': 'add', 'arguments': {'a': 1}}}]},
    {'role': 'assistant', 'content': None, 'reasoning_details': 'not-array'},
])
def test_malformed_history_rejected(message):
    with pytest.raises(ValueError):
        prepare(messages=QUESTION+[message])


@pytest.mark.parametrize('url', ['https://example.com/a.png', 'file:///etc/passwd',
    'data:text/plain;base64,aGVsbG8=', 'data:image/png;base64,not base64'])
def test_image_url_never_fetches_external_resources(url):
    with pytest.raises(ValueError):
        prepare(messages=[{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url}}]}])


def test_mcp_image_and_openrouter_data_url_are_equivalent():
    data = base64.b64encode(picture()).decode()
    first = {'type': 'image', 'mimeType': 'image/png', 'data': data}
    second = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+data}}
    assert prepare(messages=[{'role': 'user', 'content': [first]}]) == prepare(messages=[{'role': 'user', 'content': [second]}])


def test_frontend_tool_roundtrip_returns_data_and_accounts_each_call(tmp_path):
    from conftest import frontend
    sent = []
    def send(payload):
        sent.append(deepcopy(payload))
        message = ASSISTANT if len(sent) == 1 else {'role': 'assistant', 'content': '{"answer":5}'}
        return {'model': MODEL, 'choices': [{'message': message, 'finish_reason': 'tool_calls' if len(sent) == 1 else 'stop'}],
                'usage': {'total_tokens': 10, 'cost': .001}}
    front = frontend(tmp_path, GeminiRouter('never-returned', send=send))
    position = front.backend.position
    try:
        def call(messages):
            reply = front.handle({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
                'params': {'name': 'gemini_generate', 'arguments': {'messages': messages, 'tools': TOOLS}}})
            return json.loads(reply['result']['content'][0]['text'])
        first = call(QUESTION)
        assert first['message'] == ASSISTANT and first['budget']['calls_used'] == 1
        history = QUESTION+[first['message'], {'role': 'tool', 'tool_call_id': 'call-1', 'content': '{"answer":5}'}]
        second = call(history)
        assert sent[1]['messages'] == history
        assert second['budget']['calls_used'] == 2 and second['budget']['tokens_reported'] == 20
        assert second['cost_usd'] == .001 and 'never-returned' not in json.dumps(second)
        assert front.backend.position == position  # Gemini tool calls never execute robot calls.
    finally:
        front.close()


def test_failed_provider_keeps_reservation_even_for_tool_calls(tmp_path):
    from conftest import frontend
    def send(_):
        raise TimeoutError('private provider diagnostic')
    front = frontend(tmp_path, GeminiRouter('secret', send=send))
    try:
        reply = front.call('gemini_generate', {'messages': QUESTION, 'tools': TOOLS})
        assert reply['isError'] and 'private' not in json.dumps(reply)
        assert front.s.budget()['session_cost_reserved_usd'] > 0
    finally:
        front.close()


def test_skill_python_examples_follow_the_contract():
    from pathlib import Path
    import re
    reference = Path(__file__).resolve().parents[2]/'prompts/skills/auto-research/gemini/references/api.md'
    seen = []
    class Context:
        def call(self, name, **arguments):
            assert name == 'gemini_generate'
            payload, _ = prepare(**arguments)
            seen.append(payload)
            if arguments.get('tool_choice') == 'required':
                message, reason = ASSISTANT, 'tool_calls'
            else:
                message = {'role': 'assistant', 'content': '{"label":"red block","visible":true}' if len(seen) == 1 else '5'}
                reason = 'stop'
            return {'content': [{'type': 'text', 'text': json.dumps({
                'message': message, 'finish_reason': reason, 'usage': {}, 'budget': {}})}]}
    scope = {'ctx': Context()}
    for snippet in re.findall(r'```python\n(.*?)```', reference.read_text(), flags=re.S):
        exec(compile(snippet, str(reference), 'exec'), scope)
    assert len(seen) == 3
    assert seen[-1]['messages'][1] == ASSISTANT


def test_workspace_client_counts_wire_envelope_before_writing(monkeypatch):
    import io
    import threading
    from sdk import runtime
    args = {'name': 'gemini_generate', 'arguments': {'messages': QUESTION}}
    rpc = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': args}
    wire = json.dumps(rpc) + '\n'
    client = object.__new__(runtime.Context)
    client._lock = threading.RLock()
    client._sequence = 0
    client._writer = io.StringIO()
    client._reader = io.StringIO('{"id":1,"result":{}}\n')
    monkeypatch.setattr(runtime, 'MAX_REQUEST_BYTES', len(wire) - 1)
    with pytest.raises(ValueError, match='wire limit'):
        client.request('tools/call', args)
    assert client._writer.getvalue() == ''
    client._sequence = 0
    monkeypatch.setattr(runtime, 'MAX_REQUEST_BYTES', len(wire))
    assert client.request('tools/call', args) == {}
    assert client._writer.getvalue() == wire
