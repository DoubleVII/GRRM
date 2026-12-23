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


@pytest.mark.parametrize('backend', ['inst', 'oss', 'fit'])
@pytest.mark.parametrize('repair_succeeds', [True, False])
@pytest.mark.parametrize('service_limit', [None, 128])
def test_query_length_repair_does_not_spend_search_round(monkeypatch, backend, repair_succeeds, service_limit):
    module = importlib.import_module('inference.run_search_post_edit' if backend == 'fit'
                                     else f'inference.run_{backend}_search_post_edit')
    final = '{"translation":"done"}'
    analysis = None
    if backend == 'inst':
        analysis = '# Analysis\nCheck.'
        final = '# Analysis\nSupported.\n# Final JSON\n```json\n' + final + '\n```'
    elif backend == 'fit':
        analysis = '<think>Check.</think>'
        final = '<think>Supported.</think>' + final
    requests, searches = [], []
    client_class = httpx.AsyncClient
    limit = 200 if service_limit else 12
    effective_limit = service_limit or limit
    valid_query = '字' * effective_limit

    def reply(request):
        body = json.loads(request.content)
        if request.url.host == 'search':
            searches.append(body)
            if service_limit and len(body['queries'][0]['query']) > service_limit:
                return httpx.Response(422, json={'detail': [
                    {'type': 'string_too_long', 'loc': ['body', 'queries', 0, 'query']},
                ]})
            return httpx.Response(200, json={'results_by_span': [{'span_id': 0, 'results': []}]})
        requests.append(body)
        if len(requests) <= 2:
            query = valid_query if len(requests) == 2 and repair_succeeds else valid_query + '词'
            message = tool_call()
            call = message['tool_calls'][0]
            call['id'] = f'call_{len(requests)}'
            call['function']['arguments'] = json.dumps({'queries': [{'span_id': 0, 'query': f' {query} '}]})
            message['content'] = analysis
        else:
            message = {'role': 'assistant', 'content': final}
        return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}]})

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(**kw, transport=httpx.MockTransport(reply)))
    result = module.predict([prepared_record(rounds=1)], 'model', base_url='http://model/v1',
                            search_service_url='http://search', max_query_chars=limit)[0]
    assert result['status'] == 'ok' and len(requests) == 3
    assert result['extra_info']['max_query_chars'] == limit
    assert result['search_rounds'] == result['search_calls'] == int(repair_succeeds)
    assert len(searches) == (1 if repair_succeeds else 0) + (0 if not service_limit else 2 - int(repair_succeeds))
    properties = requests[0]['tools'][0]['function']['parameters']['properties']
    assert properties['queries']['items']['properties']['query']['maxLength'] == limit
    assert f'1-{limit} Unicode characters' in requests[0]['messages'][0]['content']
    assert requests[1]['tool_choice'] == 'auto'
    repair = json.loads(requests[1]['messages'][-1]['content'])
    assert repair['error'] == 'invalid_query_length'
    assert repair['max_query_chars'] == effective_limit
    assert repair['overlong_queries'] == [{'query_index': 0, 'span_id': 0, 'query_chars': effective_limit + 1}]
    assert repair['search_rounds_remaining'] == 1
    if repair_succeeds:
        assert searches[-1]['queries'][0]['query'] == valid_query
        assert not result['recovery_reason']
    else:
        assert requests[2]['tool_choice'] == 'none'
        fallback = json.loads(requests[2]['messages'][-1]['content'])
        assert fallback['overlong_queries'] == repair['overlong_queries']
        assert fallback['search_rounds_remaining'] == 0
        assert result['recovery_error'] == 'invalid_query_length'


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
    natural = prepared_record()
    natural['extra_info']['query_style'] = 'natural'
    assert post_edit_task(natural, baseline)[0] != key
    with pytest.raises(ValueError, match='removed'):
        generation_config('model', **kwargs, max_response_chars=24000)
