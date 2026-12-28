import pytest
from rax.service.gemini.client import GOOGLE_MODEL as MODEL, GoogleGeminiRouter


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
    from rax.harness.launcher import protected_paths
    key=tmp_path/'outside-credentials'/'key'
    (tmp_path/'session-runtime.json').write_text(json.dumps({'gemini_key_file':str(key)}))
    assert key.resolve() in protected_paths(SimpleNamespace(root=tmp_path))


def test_google_retains_reservation_even_with_unverified_cost_field(tmp_path):
    from conftest import frontend
    from test_gemini_budget import call, response
    value = {**response(cost=0), 'model': MODEL}
    f = frontend(tmp_path, GoogleGeminiRouter('dummy', send=lambda _: value))
    try:
        assert not call(f).get('isError')
        budget = f.s.budget()
        assert budget['session_cost_reported_usd'] == 0 and budget['session_cost_reserved_usd'] > 0
    finally:
        f.close()
