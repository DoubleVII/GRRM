import importlib
import json

import httpx
import pytest

from tests.test_oss_search_post_edit import prepared_record, tool_call


@pytest.mark.parametrize('backend', ['inst', 'oss', 'fit'])
@pytest.mark.parametrize('failure', ['http', 'response', 'parameters', 'rounds', 'evidence_budget'])
def test_error_observation_can_finish_without_retry(monkeypatch, backend, failure):
    module = importlib.import_module('inference.run_search_post_edit' if backend == 'fit'
                                     else f'inference.run_{backend}_search_post_edit')
    call = tool_call(9 if failure == 'parameters' else 0)
    final = '{"translation":"done"}'
    if backend == 'inst':
        call['content'] = '# Analysis\nCheck.'
        final = '# Analysis\nSupported.\n# Final JSON\n```json\n' + final + '\n```'
    elif backend == 'fit':
        call['content'] = '<think>Check.</think>'
        final = '<think>Supported.</think>' + final
    requests, searches = [], []
    client_class = httpx.AsyncClient

    def reply(request):
        body = json.loads(request.content)
        if request.url.host == 'search':
            searches.append(body)
            if failure == 'http':
                return httpx.Response(503, text='unavailable')
            if failure == 'response':
                return httpx.Response(200, json={'bad': True})
            return httpx.Response(200, json={'results_by_span': [{'span_id': 0, 'results': [
                {'summary': 'x' * 1000, 'rerank_score': 0.9} for _ in range(10)
            ]}]})
        requests.append(body)
        message = call if len(requests) == 1 else {'role': 'assistant', 'content': final}
        return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}]})

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(**kw, transport=httpx.MockTransport(reply)))
    result = module.predict([prepared_record(rounds=0 if failure == 'rounds' else 2)], 'model',
        base_url='http://model/v1', search_service_url='http://search',
        max_tool_response_tokens=250 if failure == 'evidence_budget' else 8192)[0]
    assert result['status'] == 'ok' and result['translation'] == 'done'
    assert result['recovery_reason'] and len(requests) == 2
    assert len(searches) == int(failure in ('http', 'response', 'evidence_budget'))
    notice = json.loads(requests[-1]['messages'][-1]['content'])
    assert notice['search_rounds_remaining'] == 0 and notice['error']
    assert requests[-1]['messages'][-1]['tool_call_id'] == 'call_1'
    if failure != 'rounds':
        assert requests[-1]['tool_choice'] == 'none'


def test_tokenizer_loaded_once_for_multiple_records_and_override(monkeypatch):
    from inference import search_post_edit

    from tests.test_search_post_edit_evidence import ByteTokenizer

    paths = []
    monkeypatch.setattr(search_post_edit, 'load_evidence_tokenizer', lambda path: paths.append(path) or ByteTokenizer())
    client_class = httpx.AsyncClient
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(**kw, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={'choices': [{'message': {
            'role': 'assistant', 'content': '{"translation":"done"}'}, 'finish_reason': 'stop'}]})
    )))
    from inference.run_oss_search_post_edit import predict
    records = [prepared_record(), prepared_record()]
    records[1]['extra_info']['id'] = 'second'
    assert len(predict(records, 'model', base_url='http://model/v1', tokenizer_path='actor-tokenizer')) == 2
    assert paths == ['actor-tokenizer']


def test_cache_key_tracks_evidence_policy_and_tokenizer():
    from utils.search_post_edit_cache import generation_config, post_edit_task

    kwargs = dict(temperature=0.6, top_p=1.0, max_tokens=4096, retry=0, think_tag='think')
    baseline = generation_config('model', **kwargs)
    key = post_edit_task(prepared_record(), baseline)[0]
    for options in ({'field_token_limits': {'summary': 512}}, {'compress_url_and_score': False},
                    {'max_tool_response_tokens': 4096}, {'tokenizer_path': 'other'}):
        changed = generation_config('model', **kwargs, **options)
        assert post_edit_task(prepared_record(), changed)[0] != key
    with pytest.raises(ValueError, match='removed'):
        generation_config('model', **kwargs, max_response_chars=24000)
