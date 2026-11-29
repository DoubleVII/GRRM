import asyncio
import json

import httpx
import pytest

from inference import run_oss_SQM as sqm
from data import run_oss_mt_eval as data_sqm
from tests.test_search_post_edit_eval_pipeline import candidate
from utils.jsonl import read_jsonl


def install_transport(monkeypatch, handler):
    original = httpx.AsyncClient
    clients = []
    def client(**kwargs):
        clients.append(kwargs)
        return original(**kwargs, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, 'AsyncClient', client)
    return clients


def completion(text='Score: 82', finish='stop', thinking='reason'):
    return httpx.Response(200, json=dict(choices=[dict(message=dict(role='assistant', content=text,
        reasoning=thinking), finish_reason=finish)], usage=dict(completion_tokens=10)))


def test_online_preserves_order_prompt_and_does_not_load_local(monkeypatch):
    requests = []
    async def handler(request):
        body = json.loads(request.content)
        requests.append((str(request.url), body, request.headers))
        return completion('Score: 82' if 'SOURCE_A' in body['messages'][1]['content'] else 'Score: 93')
    clients = install_transport(monkeypatch, handler)
    monkeypatch.setattr(sqm, 'init_oss_model', lambda *a, **k: pytest.fail('Local model loaded'))
    result = sqm.func_call(['SOURCE_A', 'SOURCE_B'], ['MT_A', 'MT_B'], 'en', 'zh',
        ref_list=['REF_A', 'REF_B'], comment_list=['NOTE_A', None],
        base_url='http://host:8990', model_path='served-model', retry=0, workers=2, api_key='test-key')
    assert result['scores'] == [82, 93]
    assert result['thinking'] == ['reason', 'reason']
    assert requests[0][0] == 'http://host:8990/v1/chat/completions'
    body = requests[0][1]
    assert body['model'] == 'served-model' and body['reasoning_effort'] == 'medium'
    prompt = body['messages'][1]['content']
    assert all(text in prompt for text in ('SOURCE_A', 'MT_A', 'REF_A', 'NOTE_A'))
    assert requests[0][2]['Authorization'] == 'Bearer test-key'
    assert clients[0]['trust_env'] is False
    assert result['attempts'][0][0]['finish_reason'] == 'stop'


def test_online_only_retries_failed_item(monkeypatch):
    counts = {'good': 0, 'retry': 0}
    async def handler(request):
        body = json.loads(request.content)
        key = 'retry' if 'RETRY_SOURCE' in body['messages'][1]['content'] else 'good'
        counts[key] += 1
        if key == 'retry' and counts[key] == 1:
            return completion('no score')
        return completion('90')
    install_transport(monkeypatch, handler)
    async def no_sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    result = sqm.func_call(['GOOD_SOURCE', 'RETRY_SOURCE'], ['a', 'b'], 'en', 'zh',
                          base_url='http://host/v1/', model_path='model', retry=1)
    assert result['scores'] == [90, 90]
    assert counts == {'good': 1, 'retry': 2}
    assert result['attempts'][1][0]['response'] == 'no score'
    assert result['attempts'][1][0]['error'] == 'invalid_score'


@pytest.mark.parametrize('kind', ['length', 'empty', 'http', 'bad_score', 'bad_json'])
def test_online_failures_keep_evidence(monkeypatch, kind):
    def handler(request):
        if kind == 'length':
            return completion('90', finish='length')
        if kind == 'empty':
            return completion(None)
        if kind == 'http':
            return httpx.Response(503, text='unavailable')
        if kind == 'bad_json':
            return httpx.Response(200, text='not-json')
        return completion('150')
    install_transport(monkeypatch, handler)
    result = sqm.func_call(['source'], ['mt'], 'en', 'zh', base_url='http://host', model_path='model', retry=0)
    assert result['scores'] == [None]
    assert result['attempts'][0][0]['error']
    if kind == 'length':
        assert result['response'] == ['90']  # Never accept a score from a truncated completion.


def test_online_validates_before_requests(monkeypatch):
    install_transport(monkeypatch, lambda r: pytest.fail('Unexpected HTTP request'))
    with pytest.raises(ValueError, match='same length'):
        sqm.func_call(['one'], [], 'en', 'zh', base_url='http://host', model_path='model')
    with pytest.raises(ValueError, match='mutually exclusive'):
        sqm.func_call([], [], 'en', 'zh', base_url='http://host', model=object())


def test_data_online_end_to_end(tmp_path, monkeypatch):
    import pandas as pd
    bodies = []
    def handler(request):
        bodies.append(json.loads(request.content))
        return completion('Score: 87')
    install_transport(monkeypatch, handler)
    monkeypatch.setattr(sqm, 'init_oss_model', lambda *a, **k: pytest.fail('Local model loaded'))
    source, target = tmp_path / 'input.parquet', tmp_path / 'scores.jsonl'
    pd.DataFrame([candidate()]).to_parquet(source)
    data_sqm.main(str(source), str(target), model_path='served-model', base_url='http://host:8990',
                  max_tokens=2048, reasoning_effort='low', retry=0, runs=1)
    row = read_jsonl(target)[0]
    assert row['score'] == 87 and row['attempts'][0]['score'] == 87
    assert row['config']['base_url'] == 'http://host:8990'
    assert row['config']['max_tokens'] == bodies[0]['max_tokens'] == 2048
    assert bodies[0]['reasoning_effort'] == 'low'
    assert 'expert note' in bodies[0]['messages'][1]['content']


@pytest.mark.parametrize('text,expected', [
    ('Analysis\n**Score (0‑100)**: **30**', 30),
    ('**Score**: 5 (on a 0‑100 scale, indicating “No meaning preserved”).', 5),
    ('**Score (0‑100):** 35.', 35),
    ('**Score:** 12\n\n(Scale: 0 = no meaning preserved, 100 = perfect meaning and grammar.)', 12),
    ('**Score (0‑100)**: 20\n\nThe translation keeps only a vague sense of expectation.', 20),
    ('**Score: fifty (50) out of 100**', 50),
    ('**Score**: 58 (out of 100) – most of the sentence is understandable.', 58),
    ('**Final score:** **68**.', 68),
    ('**Score:** 88 out of 100.', 88),
    ('**Score:** 94\u202f/\u202f100', 94),
    ('**Score**: 98 / 100 (Perfect meaning and grammar).', 98),
    ('Analysis\n**12**', 12),
    ('Analysis\n95/100', 95),
    ('Score: 87.5', 87.5),
    ('87.5/100', 87.5),
    ('0', 0), ('100', 100),
    ('(Scale: 0 = no meaning preserved, 100 = perfect meaning and grammar.)', None),
    ('The translation has 3 serious errors.', None),
    ('Score: -5', None), ('-5', None), ('Score: 150', None), ('150', None),
    ('Score: 80-90', None), ('Score: 80 or 90', None), ('Score: 85/90', None),
    ('Score: 80\nScore: 90', None), ('Score: 90\nFinal score: 90', 90),
    ('Score: NaN', None), ('Score: infinity', None), ('Score: 1e2', None),
    ('Score: 80.5.2', None), ('Score: 80,5', None),
    ('Score: 95/100.5', None), ('Score: 95abc', None),
    ('', None), (None, None),
])
def test_score_parser_regressions(text, expected):
    assert sqm.extract_score(text) == expected


def test_data_online_failure_keeps_raw_response(tmp_path, monkeypatch):
    import pandas as pd
    install_transport(monkeypatch, lambda request: completion('No valid score supplied.'))
    source, target = tmp_path / 'input.parquet', tmp_path / 'scores.jsonl'
    pd.DataFrame([candidate()]).to_parquet(source)
    with pytest.raises(RuntimeError, match='SQM failed'):
        data_sqm.main(str(source), str(target), model_path='served-model', base_url='http://host', retry=0, runs=1)
    row = read_jsonl(target)[0]
    assert row['status'] == 'failed'
    assert row['response'] == 'No valid score supplied.'
    assert row['attempts'][0]['error'] == 'invalid_score'
    assert row['config']['parser_version'] == sqm.SCORE_PARSER_VERSION


def test_online_transport_error_does_not_discard_previous_response(monkeypatch):
    count = 0
    def handler(request):
        nonlocal count
        count += 1
        return completion('no score') if count == 1 else httpx.Response(503)
    install_transport(monkeypatch, handler)
    async def no_sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    result = sqm.func_call(['src'], ['mt'], 'en', 'zh', base_url='http://host', retry=1)
    assert result['scores'] == [None]
    assert result['attempts'][0][0]['response'] == 'no score'
    assert result['attempts'][0][1]['error'].startswith('HTTPStatusError')


def test_retry_temperature_increases_by_point_one_and_caps_at_one(monkeypatch):
    temperatures = []
    def handler(request):
        temperatures.append(json.loads(request.content)['temperature'])
        return completion('no score')
    install_transport(monkeypatch, handler)
    async def no_sleep(delay):
        pass
    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    sqm.func_call(['source'], ['mt'], 'en', 'zh', base_url='http://host',
                  temperature=0.8, retry=4)
    assert temperatures == pytest.approx([0.8, 0.9, 1.0, 1.0, 1.0])
