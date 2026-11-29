import copy
import json
import multiprocessing
import time
from pathlib import Path

import pandas as pd
import pytest

from data import run_search_post_edit as editor
from data import run_oss_mt_eval as scorer
from inference import run_oss_SQM as sqm
from utils.jsonl import write_jsonl, read_jsonl
from utils.search_post_edit_cache import TaskCache, generation_config, post_edit_task, score_task, score_values
from utils.candidate_error_protocol import identity
from tests.test_search_post_edit_eval_pipeline import candidate, prediction
from tests.test_oss_search_post_edit import prepared_record


def mock_editor(monkeypatch, status='ok'):
    calls = []
    def run(records, *args, **kwargs):
        calls.append(records)
        rows = [dict(id=r['extra_info']['id'], extra_info=r['extra_info'], status=status,
            translation='edited' if status == 'ok' else None, search_calls=2, search_rounds=1,
            total_search_calls=3, total_search_rounds=2, trace=[]) for r in records]
        for i, row in enumerate(rows):
            kwargs['result_callback'](i, row)
        return rows
    monkeypatch.setattr(editor, 'predict', run)
    return calls


def editor_input(tmp_path):
    original = tmp_path / 'original.parquet'
    item = candidate()
    pd.DataFrame([item]).to_parquet(original)
    source = tmp_path / 'spans.jsonl'
    write_jsonl(source, [prediction(item)])
    return dict(input_file=str(source), candidate_data_path=str(original), model_path='physical-path',
                model_name='logical-name', base_url='http://model', cache_dir=str(tmp_path/'cache'))


def test_editor_reuses_across_thresholds_and_locations(tmp_path, monkeypatch):
    args = editor_input(tmp_path)
    calls = mock_editor(monkeypatch)
    first = editor.main(**args, output_path=str(tmp_path/'first.jsonl'), confidence_threshold=0.1)[0]
    args.update(model_path='other-path', base_url='http://other')
    second = editor.main(**args, output_path=str(tmp_path/'second.jsonl'), confidence_threshold=0.8,
                         search_service_url='http://another-search')[0]
    assert len(calls) == 1
    assert second['extra_info']['confidence_threshold'] == 0.8
    assert second['extra_info']['post_edit_model'] == 'other-path'
    assert second['cache']['hit'] is True
    assert second['search_calls'] == 2
    assert second['execution_cost']['new_search_calls'] == 0
    assert first['execution_cost']['new_search_calls'] == 3


def test_editor_no_server_when_all_cached(tmp_path, monkeypatch):
    args = editor_input(tmp_path)
    mock_editor(monkeypatch)
    editor.main(**args, output_path=str(tmp_path/'one.jsonl'))
    args['base_url'] = None
    monkeypatch.setattr(editor, 'local_model_server', lambda *a, **k: pytest.fail('Server started'))
    monkeypatch.setattr(editor, 'predict', lambda *a, **k: pytest.fail('Generation called'))
    editor.main(**args, output_path=str(tmp_path/'two.jsonl'))


def test_editor_different_spans_and_config_miss(tmp_path, monkeypatch):
    args = editor_input(tmp_path)
    calls = mock_editor(monkeypatch)
    source = Path(args['input_file'])
    rows = read_jsonl(source)
    rows[0]['result']['spans'].append(dict(source_span='beta', confidence=0.2))
    write_jsonl(source, rows)
    editor.main(**args, output_path=str(tmp_path/'a.jsonl'), confidence_threshold=0.1)
    editor.main(**args, output_path=str(tmp_path/'b.jsonl'), confidence_threshold=0.8)
    editor.main(**args, output_path=str(tmp_path/'c.jsonl'), confidence_threshold=0.8, temperature=0.9)
    args['model_name'] = 'other-name'
    editor.main(**args, output_path=str(tmp_path/'d.jsonl'), confidence_threshold=0.8)
    assert len(calls) == 4


def test_failed_editor_not_cached_and_plan_does_not_execute(tmp_path, monkeypatch):
    args = editor_input(tmp_path)
    calls = mock_editor(monkeypatch, 'failed')
    editor.main(**args, output_path=str(tmp_path/'a.jsonl'))
    editor.main(**args, output_path=str(tmp_path/'b.jsonl'))
    assert len(calls) == 2
    result = editor.main(**args, output_path=str(tmp_path/'plan.jsonl'), plan_only=True)
    assert result['new_unique_tasks'] == 1 and len(calls) == 2
    assert not (tmp_path/'plan.jsonl').exists()


def test_same_input_different_ids_is_deduplicated_and_restored(tmp_path, monkeypatch):
    args = editor_input(tmp_path)
    items = [candidate(i) for i in range(2)]
    pd.DataFrame(items).to_parquet(args['candidate_data_path'])
    write_jsonl(args['input_file'], [prediction(item) for item in items])
    calls = mock_editor(monkeypatch)
    rows = editor.main(**args, output_path=str(tmp_path/'out.jsonl'))
    assert len(calls[0]) == 1
    assert [r['id'] for r in rows] == [identity(item) for item in items]
    assert sum(r['execution_cost']['new_generation_tasks'] for r in rows) == 1
    assert sum(r['execution_cost']['new_search_calls'] for r in rows) == 3


def mock_judge(monkeypatch):
    calls = []
    monkeypatch.setattr(sqm, 'init_oss_model', lambda *a, **k: object())
    def run(src, mt, sl, tl, **kwargs):
        calls.append(list(mt))
        values = [40 + i*10 for i in range(len(src))]
        for i, score in enumerate(values):
            kwargs['result_callback'](i, dict(score=score, response=str(score), thinking='reason'))
        return dict(scores=values, response=list(map(str, values)), thinking=['reason']*len(src))
    monkeypatch.setattr(sqm, 'func_call', run)
    return calls


def score_input(tmp_path):
    raw = tmp_path/'raw.parquet'
    pd.DataFrame([candidate()]).to_parquet(raw)
    return dict(input_file=str(raw), model_path='judge-path', model_name='judge-name',
                cache_dir=str(tmp_path/'cache'))


def test_four_runs_default_and_extension(tmp_path, monkeypatch):
    args = score_input(tmp_path)
    calls = mock_judge(monkeypatch)
    row = scorer.main(**args, output_path=str(tmp_path/'one.jsonl'))[0]
    assert len(calls[0]) == 4 and len(row['score_runs']) == 4
    assert row['score'] == 55
    assert score_values(row) == [40, 50, 60, 70]
    args['model_path'] = 'moved-path'
    row = scorer.main(**args, output_path=str(tmp_path/'two.jsonl'), runs=6, base_url='http://new')[0]
    assert len(calls[-1]) == 2 and len(calls) == 2
    assert [r['score'] for r in row['score_runs'][:4]] == [40, 50, 60, 70]
    scorer.main(**args, output_path=str(tmp_path/'three.jsonl'), runs=2)
    assert len(calls) == 2


def test_independent_run_retry_and_partial_failure_cache(tmp_path, monkeypatch):
    args = score_input(tmp_path)
    calls = mock_judge(monkeypatch)
    original = sqm.func_call
    def fail(src, mt, sl, tl, **kwargs):
        kwargs['result_callback'](0, dict(score=75, response='75', thinking='reason'))
        raise RuntimeError('interrupted')
    monkeypatch.setattr(sqm, 'func_call', fail)
    with pytest.raises(RuntimeError, match='SQM failed'):
        scorer.main(**args, output_path=str(tmp_path/'partial.jsonl'))
    partial = read_jsonl(tmp_path/'partial.jsonl')[0]
    assert partial['score'] is None and partial['score_runs'][0]['score'] == 75
    monkeypatch.setattr(sqm, 'func_call', original)
    row = scorer.main(**args, output_path=str(tmp_path/'completed.jsonl'))[0]
    assert len(calls[0]) == 3
    assert row['score_runs'][0]['score'] == 75


def test_unchanged_post_edit_reuses_sqm_cache_without_baseline_file(tmp_path, monkeypatch):
    args = score_input(tmp_path)
    calls = mock_judge(monkeypatch)
    source_scores = tmp_path/'baseline.jsonl'
    baseline = scorer.main(**args, output_path=str(source_scores))[0]
    source_scores.unlink()
    item = candidate()
    post_edit = tmp_path/'post_edit.jsonl'
    write_jsonl(post_edit, [dict(id=identity(item), extra_info=item,
                               status='ok', translation=item['candidate'])])
    args['input_file'] = str(post_edit)
    monkeypatch.setattr(sqm, 'init_oss_model', lambda *a, **k: pytest.fail('Model started'))
    monkeypatch.setattr(sqm, 'func_call', lambda *a, **k: pytest.fail('Scoring called'))
    result = scorer.main(**args, text_key='translation', output_path=str(tmp_path/'reused.jsonl'))[0]
    assert len(calls) == 1
    assert score_values(result) == score_values(baseline)
    assert all(run['cache_source'] == str(source_scores) for run in result['score_runs'])


@pytest.mark.parametrize('runs', [0, -1, True, 1.5])
def test_bad_runs_rejected(tmp_path, runs):
    with pytest.raises(ValueError, match='positive integer'):
        scorer.main('missing', 'missing-output', runs=runs)


def test_score_means_and_config_normalization_in_eval(tmp_path, monkeypatch):
    from eval.run_search_post_edit_eval import evaluate
    args = score_input(tmp_path)
    mock_judge(monkeypatch)
    before = tmp_path/'before.jsonl'
    rows = scorer.main(**args, output_path=str(before))
    rows[0]['config'].update(model_path='different', base_url='http://other')
    for r in rows[0]['score_runs']:
        r['score'] += 4
    rows[0]['score'] += 4
    after = tmp_path/'after.jsonl'
    write_jsonl(after, rows)
    report = evaluate(str(before), str(after), str(tmp_path/'report'))
    assert report['overall']['mean_gain'] == 4
    assert report['scoring_config']['runs'] == 4
    rows[0]['score_runs'].pop()
    write_jsonl(after, rows)
    with pytest.raises(ValueError, match='score_runs'):
        evaluate(str(before), str(after), str(tmp_path/'bad'))


def test_cache_directory_layout_and_independent_roots(tmp_path):
    from utils.candidate_error_protocol import digest
    for kind in ('post_edit', 'sqm'):
        directory = tmp_path / (kind + '-cache')
        with TaskCache(directory, kind, 'experiment') as cache:
            assert cache.root == directory / digest('experiment')
            assert cache.path('abcdef') == directory / digest('experiment') / 'ab' / 'abcdef.json'
        assert not directory.exists()
    with TaskCache(tmp_path/'a', 'test') as first, TaskCache(tmp_path/'b', 'test') as second:
        first.reserve(['abc'])
        first.save('abc', {'value': 1}, 'test')
        assert second.get('abc') is None




def _cache_worker(directory, count_path):
    with TaskCache(directory, 'test') as cache:
        hits = cache.reserve(['abc'])
        if 'abc' not in hits:
            with open(count_path, 'a') as file:
                file.write('generated\n')
            time.sleep(0.05)
            cache.save('abc', {'value': 1}, 'test')


def test_cache_file_lock_and_early_save_survives_exception(tmp_path):
    processes = [multiprocessing.get_context('spawn').Process(target=_cache_worker, args=(str(tmp_path/'cache'), str(tmp_path/'count'))) for _ in range(2)]
    for p in processes:
        p.start()
    for p in processes:
        p.join(5)
        assert p.exitcode == 0
    assert (tmp_path/'count').read_text().splitlines() == ['generated']
    with pytest.raises(RuntimeError):
        with TaskCache(tmp_path/'cache', 'test') as cache:
            cache.reserve(['persist'])
            cache.save('persist', {'value': 2}, 'test')
            raise RuntimeError('interrupted')
    with TaskCache(tmp_path/'cache', 'test') as cache:
        assert cache.get('persist')['payload']['value'] == 2






def test_namespace_and_span_order_change_keys():
    record = prepared_record()
    cfg = generation_config('model', temperature=0.6, top_p=1, max_tokens=4096, retry=4,
                            think_tag='think', max_response_chars=24000)
    a, _ = post_edit_task(record, cfg)
    b, _ = post_edit_task(record, cfg, 'new')
    assert a != b
    extra = record['extra_info']
    spans = json.loads(extra['spans'])
    spans.append(dict(source_span='alpha', explanation='second'))
    extra.update(spans=json.dumps(spans), span_count=len(spans))
    c, _ = post_edit_task(record, cfg)
    extra['spans'] = json.dumps(list(reversed(spans)))
    d, _ = post_edit_task(record, cfg)
    assert c != d
