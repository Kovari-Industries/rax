import pytest
from services.controller.gemini_google import GoogleGeminiRouter, MODEL


def test_google_wire_contract_and_missing_cost():
    response={'model':MODEL,'usage':{'total_tokens':12},'choices':[{'message':{'role':'assistant','content':'visible'},'finish_reason':'stop'}]}
    router=GoogleGeminiRouter('not-a-real-key',send=lambda _:response)
    payload,reserve=router.prepare({'messages':[{'role':'user','content':'Describe visible edges.'}],'max_tokens':128})
    assert payload['model']==MODEL=='gemini-4-neon' and 'provider' not in payload
    value,used=router.execute(payload,reserve)
    assert used==12 and value['cost_usd'] is None
    assert 'not-a-real-key' not in str(payload)+str(value)
    with pytest.raises(ValueError,match='reasoning'):
        router.prepare({'reasoning':{'effort':'low'}})


def test_google_rejects_other_model():
    router=GoogleGeminiRouter('not-a-real-key',send=lambda _: {'model':'unexpected'})
    with pytest.raises(ValueError,match='unexpected model'):router.execute({},100)


def test_explicit_gemini_key_is_hidden_from_agent(tmp_path):
    import json
    from types import SimpleNamespace
    from harness.claude_cli.launcher import protected_paths
    key=tmp_path/'outside-credentials'/'key'
    (tmp_path/'model-relay.json').write_text(json.dumps({'gemini_key_file':str(key)}))
    assert key.resolve() in protected_paths(SimpleNamespace(root=tmp_path))


def test_vlm_helper_drops_reasoning_for_google_transport():
    import importlib.util, json
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / 'agent_skills/auto-research/gemini/scripts/vlm.py'
    spec = importlib.util.spec_from_file_location('vlm_google_test', path)
    vlm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vlm)

    calls = []

    class GoogleCtx:
        def call(self, tool, **kwargs):
            calls.append(kwargs)
            if 'reasoning' in kwargs:
                raise RuntimeError('Google transport does not accept OpenRouter reasoning fields')
            return {'content': [{'type': 'text', 'text': json.dumps({
                'finish_reason': 'stop', 'cost_usd': None,
                'budget': {'session_cost_remaining_usd': 9.5},
                'message': {'content': json.dumps({'answer': 'yes', 'reason': 'visible'})},
            })}]}

    result = vlm.ask(GoogleCtx(), 'Is it visible?', [], {'type': 'object'})
    assert result['ok'] and result['answer']['answer'] == 'yes'
    assert len(calls) == 2 and 'reasoning' in calls[0] and 'reasoning' not in calls[1]
    # Subsequent calls remember Google transport and skip reasoning immediately.
    result2 = vlm.ask(GoogleCtx(), 'Still visible?', [], {'type': 'object'})
    assert result2['ok'] and len(calls) == 3 and 'reasoning' not in calls[2]
