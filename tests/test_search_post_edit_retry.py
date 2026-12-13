import importlib
import json

import httpx
import pytest

from tests.test_oss_search_post_edit import prepared_record, tool_call


@pytest.mark.parametrize('backend', ['inst', 'oss', 'fit'])
@pytest.mark.parametrize('failure', ['parse', 'model', 'search', 'length', 'budget'])
def test_retry_restarts_failed_rollout_and_retains_history(monkeypatch, backend, failure):
    module = importlib.import_module('inference.run_search_post_edit' if backend == 'fit' else f'inference.run_{backend}_search_post_edit')
    client_class = httpx.AsyncClient
    requests, searches = [], []
    final = '{"translation":"done"}'
    if backend == 'inst':
        final = '# Analysis\nSupported.\n# Final JSON\n```json\n' + final + '\n```'
    if backend == 'fit':
        final = '<think>Supported.</think>' + final
    call = tool_call()
    if backend == 'fit':
        call['content'] = '<think>Check the term.</think>'
    if backend == 'inst':
        call['content'] = '# Analysis\nCheck the term.'

    def reply(request):
        body = json.loads(request.content)
        if request.url.host == 'search':
            searches.append(body)
            if failure == 'search' and len(searches) == 1:
                return httpx.Response(503, text='search failed')
            return httpx.Response(200, json={'results_by_span': [{'span_id': 0, 'results': []}]})
        requests.append(body)
        number = len(requests)
        if failure == 'model' and number == 1:
            return httpx.Response(503, text='model failed')
        if failure == 'parse' and number == 1:
            message, finish = {'role': 'assistant', 'content': 'invalid'}, 'stop'
        elif failure == 'length' and number == 1:
            message, finish = {'role': 'assistant', 'content': final}, 'length'
        elif failure == 'search' and number <= 2:
            message, finish = call, 'tool_calls'
        elif failure == 'budget' and number <= 3:
            message, finish = call, 'tool_calls'
        else:
            message, finish = {'role': 'assistant', 'content': final}, 'stop'
        return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': finish}]})

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply),
    ))
    result = module.predict([prepared_record(rounds=1)], 'model', base_url='http://model/v1',
                            search_service_url='http://search', retry=1)[0]
    assert result['status'] == 'ok' and result['translation'] == 'done'
    assert len(result['attempts']) == 2
    assert result['attempts'][0]['status'] == 'failed'
    assert result['attempts'][1]['status'] == 'ok'
    restart_index = {'budget': 3, 'search': 2}.get(failure, 1)
    restart = requests[restart_index]
    assert len(restart['messages']) == 2
    assert json.loads(restart['messages'][1]['content'])['max_search_rounds'] == 1
    assert [r['temperature'] for r in requests[:restart_index]] == pytest.approx([0.6] * restart_index)
    assert [r['temperature'] for r in requests[restart_index:]] == pytest.approx([0.7] * (len(requests) - restart_index))
    if failure == 'search':
        assert result['total_search_calls'] == 1 and result['search_calls'] == 0
    if failure == 'budget':
        assert result['total_search_calls'] == 1 and result['search_calls'] == 0


@pytest.mark.parametrize('retry,valid_first,expected', [(0, False, 1), (2, False, 3), (2, True, 1)])
def test_retry_limit_and_success_is_not_retried(monkeypatch, retry, valid_first, expected):
    from inference.run_oss_search_post_edit import predict

    requests = []
    client_class = httpx.AsyncClient

    def reply(request):
        requests.append(request)
        return httpx.Response(200, json={'choices': [{'message': {
            'role': 'assistant', 'content': '{"translation":"done"}' if valid_first else 'bad',
        }, 'finish_reason': 'stop'}]})

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply),
    ))
    result = predict([prepared_record()], 'model', base_url='http://model/v1', retry=retry)[0]
    assert len(requests) == expected
    assert (result['status'] == 'ok') == valid_first
    if retry:
        assert len(result['attempts']) == expected
    else:
        assert 'attempts' not in result


@pytest.mark.parametrize('retry', [-1, True, 1.5, '2'])
@pytest.mark.parametrize('backend', ['inst', 'oss'])
def test_invalid_retry_rejected(backend, retry):
    module = importlib.import_module(f'inference.run_{backend}_search_post_edit')
    with pytest.raises(ValueError, match='nonnegative integer'):
        module.predict([], 'model', base_url='http://model/v1', retry=retry)


@pytest.mark.parametrize('options', [
    {'base_url': '210.28.135.91:8990'},
    {'base_url': 'http://model/v1', 'search_service_url': '114.212.190.34:8910'},
])
def test_invalid_service_url_fails_before_any_request(monkeypatch, options):
    from inference.run_oss_search_post_edit import predict

    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: pytest.fail('Unexpected request'))
    with pytest.raises(ValueError, match='http:// or https://'):
        predict([prepared_record()], 'model', retry=1, **options)


def test_progress_counts_completed_samples_and_retries(monkeypatch):
    import inference.search_post_edit as shared
    from inference.run_oss_search_post_edit import predict

    class Progress:
        def __init__(self, **kwargs):
            self.total = kwargs['total']
            self.completed = 0
            self.closed = False
            self.counts = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

        def set_postfix(self, counts, **kwargs):
            self.counts = dict(counts)

        def update(self, count):
            self.completed += count

    bars = []

    def progress(**kwargs):
        bars.append(Progress(**kwargs))
        return bars[-1]

    seen = {}

    async def run(record, *args, **kwargs):
        key = record['extra_info']['id']
        seen[key] = seen.get(key, 0) + 1
        ok = key == 'success' and seen[key] > 1
        return dict(status='ok' if ok else 'failed', translation='done' if ok else None,
                    termination_reason='finished' if ok else 'invalid_output', error='',
                    trace=[], search_rounds=0, search_calls=0, recovery_reason='', recovery_error='')

    monkeypatch.setattr(shared, 'tqdm', progress)
    monkeypatch.setattr(shared, 'post_edit_one', run)
    rows = [prepared_record(), prepared_record()]
    rows[0]['extra_info']['id'] = 'success'
    rows[1]['extra_info']['id'] = 'failure'
    results = predict(rows, 'model', base_url='http://model/v1', retry=1)
    assert [r['status'] for r in results] == ['ok', 'failed']
    assert bars[0].total == bars[0].completed == 2
    assert bars[0].counts == {'ok': 1, 'failed': 1, 'retries': 2}
    assert bars[0].closed


@pytest.mark.parametrize('timeout,expected', [(0, None), (600, 600)])
def test_http_timeout_zero_disables_all_request_timeouts(monkeypatch, timeout, expected):
    from inference.run_oss_search_post_edit import predict

    clients = []
    client_class = httpx.AsyncClient

    def client(**kwargs):
        clients.append(kwargs)
        return client_class(**kwargs, transport=httpx.MockTransport(lambda request: httpx.Response(
            200, json={'choices': [{'message': {'role': 'assistant', 'content': '{"translation":"done"}'},
                                   'finish_reason': 'stop'}]},
        )))

    monkeypatch.setattr(httpx, 'AsyncClient', client)
    result = predict([prepared_record()], 'model', base_url='http://model/v1', timeout=timeout)
    assert result[0]['status'] == 'ok'
    assert len(clients) == 2 and all(c['timeout'] == expected for c in clients)


def test_negative_request_timeout_rejected():
    from inference.run_oss_search_post_edit import predict

    with pytest.raises(ValueError, match='timeout must be nonnegative'):
        predict([], 'model', base_url='http://model/v1', timeout=-1)


@pytest.mark.parametrize('backend', ['inst', 'oss', 'fit'])
def test_retry_temperature_caps_at_one(monkeypatch, backend):
    module = importlib.import_module('inference.run_search_post_edit' if backend == 'fit'
                                     else f'inference.run_{backend}_search_post_edit')
    client_class = httpx.AsyncClient
    temperatures = []
    def reply(request):
        temperatures.append(json.loads(request.content)['temperature'])
        return httpx.Response(200, json={'choices': [{'message': {
            'role': 'assistant', 'content': 'invalid',
        }, 'finish_reason': 'stop'}]})
    monkeypatch.setattr(httpx, 'AsyncClient', lambda **kw: client_class(
        **kw, transport=httpx.MockTransport(reply)))
    module.predict([prepared_record()], 'model', base_url='http://model/v1',
                   temperature=0.8, retry=4)
    assert temperatures == pytest.approx([0.8, 0.9, 1.0, 1.0, 1.0])
