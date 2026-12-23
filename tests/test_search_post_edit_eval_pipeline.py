import copy
import importlib
import json
from pathlib import Path

import pandas as pd
import pytest

from utils.candidate_error_protocol import identity
from utils.jsonl import read_jsonl, write_jsonl
from data import run_oss_mt_eval as scoring
from eval.run_search_post_edit_eval import evaluate


def candidate(row_id=0, candidate_index=0, model='mt', data_id='tiny'):
    return dict(data_id=data_id, row_id=row_id, candidate_model=model, candidate_index=candidate_index,
                src_text='alpha beta', candidate=f'translation {candidate_index}', src_lang='en', trg_lang='zh',
                trg_text='reference', comment='expert note')


def prediction(item, **kwargs):
    return dict(id=identity(item), item={k: v for k, v in item.items() if k not in ('trg_text', 'comment')},
                status='ok', result=dict(spans=[dict(source_span='alpha', confidence=0.8)]),
                config=dict(model_path='span-model'), **kwargs)








def test_sqm_prompt_positions_and_comments():
    sqm = importlib.import_module('inference.run_oss_SQM')
    plain = sqm.get_prompt('en', 'zh', 'SOURCE_CONTENT', 'MT_CONTENT')
    assert 'Source:\n```\nSOURCE_CONTENT\n```' in plain
    assert 'Translation:\n```\nMT_CONTENT\n```' in plain
    ref = sqm.get_prompt('en', 'zh', 'SOURCE_CONTENT', 'MT_CONTENT', 'REF_CONTENT', 'EXPERT_NOTE')
    assert 'Reference:\n```\nREF_CONTENT\n```' in ref
    assert 'Source:\n```\nSOURCE_CONTENT\n```' in ref
    assert 'EXPERT_NOTE' in ref
    assert 'Expert comments' not in plain


def mock_sqm(monkeypatch, scores=None):
    sqm = importlib.import_module('inference.run_oss_SQM')
    calls = []
    monkeypatch.setattr(sqm, 'init_oss_model', lambda *a, **k: calls.append('init') or object())
    def run(src, mt, sl, tl, **kwargs):
        calls.append(dict(src=src, mt=mt, **kwargs))
        values = scores if scores is not None else [80] * len(src)
        return dict(scores=values, response=['80'] * len(src), thinking=['reason'] * len(src))
    monkeypatch.setattr(sqm, 'func_call', run)
    return calls


def test_scoring_candidate_and_nested_postedit(tmp_path, monkeypatch):
    calls = mock_sqm(monkeypatch)
    item = candidate()
    raw, before, after = tmp_path / 'tiny.parquet', tmp_path / 'before.jsonl', tmp_path / 'after.jsonl'
    pd.DataFrame([item]).to_parquet(raw)
    scoring.main(str(raw), str(before), runs=1)
    assert calls[1]['ref_list'] == ['reference']
    assert calls[1]['comment_list'] == ['expert note']
    extra = dict(item, ref_text='reference', id=identity(item), post_edit_model='editor', span_prediction_model='span')
    edited = tmp_path / 'edit.jsonl'
    write_jsonl(edited, [dict(id=identity(item), extra_info=extra, translation='better', status='ok', search_calls=2)])
    scoring.main(str(edited), str(after), text_key='translation', src_key='extra_info.src_text', runs=1)
    assert read_jsonl(after)[0]['translation'] == 'better'
    summary = evaluate(str(before), str(after), str(tmp_path / 'report'))
    assert summary['overall']['n'] == 1
    assert summary['overall']['search_calls'] == 2
    assert summary['model_sources']['span_prediction_models'] == ['span']


def test_scoring_failure_saved_then_raised(tmp_path, monkeypatch):
    mock_sqm(monkeypatch, scores=[None])
    raw, out = tmp_path / 'tiny.parquet', tmp_path / 'score.jsonl'
    pd.DataFrame([candidate()]).to_parquet(raw)
    with pytest.raises(RuntimeError, match='SQM failed'):
        scoring.main(str(raw), str(out), runs=1)
    assert read_jsonl(out)[0]['status'] == 'failed'


def test_failed_postedit_never_loads_model(tmp_path, monkeypatch):
    calls = mock_sqm(monkeypatch)
    item = candidate()
    source, output = tmp_path / 'edit.jsonl', tmp_path / 'score.jsonl'
    write_jsonl(source, [dict(id=identity(item), extra_info=dict(item, ref_text='reference'), status='failed', translation=None)])
    scoring.main(str(source), str(output), text_key='translation', runs=1)
    assert calls == []
    assert read_jsonl(output)[0]['status'] == 'upstream_failed'


@pytest.mark.parametrize('severity', ['all', 'major', 'minor'])
def test_extract_annotation_format(tmp_path, severity):
    from scripts.extract_search_post_edit_predictions import main as extract

    item = candidate(data_id='tiny')
    minor_only_item = candidate(row_id=1, data_id='tiny')
    selected = tmp_path / 'selected.parquet'
    pd.DataFrame([item, minor_only_item]).to_parquet(selected)
    annotations = tmp_path / 'annotations' / 'tiny' / 'final.jsonl'
    spans = [dict(source_span='alpha', source_start=0, source_end=5, severity='major',
                  error_type='meaning', external_info_need='unlikely', explanation='error'),
             dict(source_span='beta', source_start=6, source_end=10, severity='minor',
                  error_type='grammar', external_info_need='unlikely', explanation='minor error'),
             dict(source_span=None, severity='major', error_type='addition',
                  external_info_need='unlikely', explanation='unanchored addition')]
    annotation = dict(id=identity(item), item=item, status='ok',
                      independent_annotation={'spans': spans})
    minor_only = dict(id=identity(minor_only_item), item=minor_only_item, status='ok',
                      result={'spans': spans[1:2]})
    write_jsonl(annotations, [annotation, minor_only])
    output = tmp_path / 'extracted'

    audit = extract(str(selected), str(annotations.parents[1]), str(output),
                    input_format='annotation', severity=severity)

    extracted, extracted_minor_only = read_jsonl(output / 'tiny' / 'predictions.jsonl')
    assert audit['severity'] == severity and audit['selected_count'] == 2
    assert extracted['result']['spans'] == [
        s for s in spans if s['source_span'] is not None and severity in ('all', s['severity'])
    ]
    assert extracted['item'] == item
    assert extracted_minor_only['id'] == identity(minor_only_item)
    assert extracted_minor_only['result']['spans'] == ([] if severity == 'major' else spans[1:2])


def score_row(i, value):
    item = candidate(i)
    item.update(ref_text='reference')
    return dict(id=identity(item), item=item, config=dict(schema='oss-sqm-eval-v1', model_path='judge'),
                translation=item['candidate'], score=value, status='ok', upstream_status='ok')


def test_joint_metrics_and_empty_subset(tmp_path):
    before = [score_row(i, s) for i, s in enumerate([40, 60, 80, 100])]
    after = copy.deepcopy(before[:3])
    after[0].update(score=60, translation='better')
    after[1].update(score=50, translation='worse')
    after[2].update(status='upstream_failed', upstream_status='failed', score=None, translation=None)
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    write_jsonl(a, before); write_jsonl(b, after)
    summary = evaluate(str(a), str(b), str(tmp_path / 'out'))
    m = summary['overall']
    assert m['candidate_mean'] == 70
    assert m['system_mean'] == 72.5
    assert m['mean_gain'] == 2.5
    assert m['failed_fallbacks'] == 1
    assert m['improved'] == 0.25 and m['degraded'] == 0.25 and m['tied'] == 0.5
    assert m['successful_post_edit_subset']['mean_gain'] == 5
    write_jsonl(b, [])
    m = evaluate(str(a), str(b), str(tmp_path / 'empty'))['overall']
    assert m['mean_gain'] == 0 and m['successful_post_edit_subset']['n'] == 0


@pytest.mark.parametrize('bad', ['score', 'duplicate', 'unknown', 'text', 'reference', 'config'])
def test_joint_rejects_invalid_results(tmp_path, bad):
    before = [score_row(0, 70)]
    after = copy.deepcopy(before)
    if bad == 'score':
        after[0].update(score=None, status='failed')
    elif bad == 'duplicate':
        after *= 2
    elif bad == 'unknown':
        after = [score_row(1, 90)]
    elif bad == 'text':
        after[0]['item']['candidate'] = 'different'
    elif bad == 'reference':
        after[0]['item']['ref_text'] = 'different'
    elif bad == 'config':
        after[0]['config']['model_path'] = 'other'
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    write_jsonl(a, before); write_jsonl(b, after)
    with pytest.raises(ValueError):
        evaluate(str(a), str(b), str(tmp_path / 'out'))
    assert not (tmp_path / 'out' / 'summary.json').exists()


def test_fit_entry_filters_and_retries(tmp_path, monkeypatch):
    module = importlib.import_module('data.run_search_post_edit')
    items = [candidate(i) for i in range(2)]
    raw = tmp_path / 'tiny.parquet'
    pd.DataFrame(items).to_parquet(raw)
    source, output = tmp_path / 'predictions.jsonl', tmp_path / 'results.jsonl'
    predictions = [prediction(i) for i in items]
    predictions[0]['result']['spans'][0]['confidence'] = 0.2
    write_jsonl(source, predictions)
    captured = []
    def predict(records, *args, **kwargs):
        captured.extend(records)
        return [dict(id=r['extra_info']['id'], extra_info=r['extra_info'], status='failed', translation=None) for r in records]
    monkeypatch.setattr(module, 'predict', predict)
    module.main(str(source), str(output), 'editor', base_url='http://mock', candidate_data_path=str(raw),
                confidence_threshold=0.8, randomize_search_rounds=True, max_search_rounds=2)
    assert len(captured) == 1
    extra = captured[0]['extra_info']
    assert extra['row_id'] == 1 and extra['span_prediction_model'] == 'span-model'
    assert extra['prompt_type'] == 'fit' and extra['post_edit_model'] == 'editor'
    module.main(output_path=str(tmp_path / 'retry.jsonl'), model_path='editor', base_url='http://mock', retry_failed_from=str(output))
    assert captured[1]['extra_info']['max_search_rounds'] == extra['max_search_rounds']
    assert len(read_jsonl(tmp_path / 'retry.jsonl')[0]['previous_runs']) == 1


def test_directory_pipeline_reuses_servers_and_models(tmp_path, monkeypatch):
    from contextlib import contextmanager
    module = importlib.import_module('data.run_search_post_edit')
    sqm_calls = mock_sqm(monkeypatch)
    raw, spans = tmp_path / 'raw', tmp_path / 'spans'
    raw.mkdir()
    for dataset in ('first', 'second'):
        items = [dict(candidate(i, data_id=dataset), src_text=f'alpha beta {dataset} {i}') for i in range(2)]
        pd.DataFrame(items).to_parquet(raw / f'{dataset}.parquet')
        write_jsonl(spans / dataset / 'predictions.jsonl', [prediction(i) for i in items])
    selected, extracted, edits = raw, spans, tmp_path / 'edits'
    server_calls = []
    @contextmanager
    def server(*args, **kwargs):
        server_calls.append(args)
        yield 'http://mock'
    monkeypatch.setattr(module, 'local_model_server', server)
    def predict(records, *args, **kwargs):
        assert kwargs['base_url'] == 'http://mock'
        return [dict(id=r['extra_info']['id'], extra_info=r['extra_info'], status='ok', translation='edited') for r in records]
    monkeypatch.setattr(module, 'predict', predict)
    module.main(str(extracted), str(edits), 'editor', candidate_data_path=str(selected))
    assert len(server_calls) == 1
    a, b = tmp_path / 'before', tmp_path / 'after'
    scoring.main(str(selected), str(a), runs=1)
    scoring.main(str(edits), str(b), text_key='translation', runs=1)
    assert sqm_calls.count('init') == 2
    requests = [call for call in sqm_calls if isinstance(call, dict)]
    assert len(requests) == 2
    assert [len(call['src']) for call in requests] == [4, 4]
    summary = evaluate(str(a), str(b), str(tmp_path / 'report'))
    assert summary['overall']['n'] == 4
    assert set(summary['by_data_id']) == {'first', 'second'}


def test_model_initialization_failure_saved(tmp_path, monkeypatch):
    sqm = importlib.import_module('inference.run_oss_SQM')
    def fail(*args, **kwargs):
        raise RuntimeError('model unavailable')
    monkeypatch.setattr(sqm, 'init_oss_model', fail)
    source, output = tmp_path / 'input.parquet', tmp_path / 'scores.jsonl'
    pd.DataFrame([candidate()]).to_parquet(source)
    with pytest.raises(RuntimeError, match='SQM failed'):
        scoring.main(str(source), str(output), runs=1)
    assert 'model unavailable' in read_jsonl(output)[0]['error']


def test_reference_required_and_optional_comment(tmp_path, monkeypatch):
    calls = mock_sqm(monkeypatch)
    item = candidate()
    item.pop('trg_text')
    item.pop('comment')
    source, output = tmp_path / 'input.parquet', tmp_path / 'scores.jsonl'
    pd.DataFrame([item]).to_parquet(source)
    with pytest.raises(ValueError, match='text field'):
        scoring.main(str(source), str(output), runs=1)
    assert calls == []
    scoring.main(str(source), str(output), use_reference=False, runs=1)
    assert calls[1]['ref_list'] is None and calls[1]['comment_list'] == ['']


def test_report_edit_cohorts_and_retry_costs(tmp_path):
    before = [score_row(i, s) for i, s in enumerate([40, 60, 80, 100])]
    after = copy.deepcopy(before[:3])
    after[0].update(score=60, translation='better', search_calls=2, search_rounds=1,
                    total_search_calls=5, total_search_rounds=3, generation_attempts=3)
    after[1].update(score=60, search_calls=0, search_rounds=0, generation_attempts=1)
    after[2].update(status='upstream_failed', upstream_status='failed', score=None, translation=None,
                    search_calls=1, search_rounds=1, total_search_calls=4, total_search_rounds=2,
                    generation_attempts=2)
    a, b = tmp_path / 'a.jsonl', tmp_path / 'b.jsonl'
    write_jsonl(a, before)
    write_jsonl(b, after)
    m = evaluate(str(a), str(b), str(tmp_path / 'out'))['overall']
    attempted = m['attempted_post_edit_subset']
    assert attempted['n'] == 3 and attempted['mean_gain'] == pytest.approx(20/3)
    assert attempted['improved'] == pytest.approx(1/3) and attempted['tied'] == pytest.approx(2/3)
    assert m['successful_post_edit_subset']['mean_gain'] == 10
    assert m['modified_post_edit_subset']['n'] == 1
    assert m['modified_post_edit_subset']['mean_gain'] == 20
    cost = m['tool_cost']
    assert cost['query_count'] == 9 and cost['batch_call_count'] == 5
    assert cost['final_attempt_query_count'] == 3 and cost['final_attempt_round_count'] == 2
    assert cost['queries_per_attempted_sample'] == 3
    assert cost['searched_samples'] == 2 and cost['zero_search_samples'] == 1
    assert cost['retry_count'] == 3 and cost['generation_attempt_count'] == 6
    assert cost['final_round_distribution'] == {'0': 1, '1': 2}
    assert cost['total_round_distribution'] == {'0': 1, '2': 1, '3': 1}
    report = (tmp_path / 'out/report.md').read_text()
    assert '后编辑范围内质量' in report and '实际修改译文子集质量' in report
    assert '工具调用开销' in report and '66.7%' in report


def test_score_preserves_generation_attempt_count_separately(tmp_path, monkeypatch):
    mock_sqm(monkeypatch)
    item = candidate()
    source, output = tmp_path / 'edit.jsonl', tmp_path / 'scores.jsonl'
    write_jsonl(source, [dict(id=identity(item), extra_info=dict(item, ref_text='reference'),
        status='ok', translation='edited', attempts=[{'status': 'failed'}, {'status': 'ok'}],
        search_calls=1, search_rounds=1, total_search_calls=3, total_search_rounds=2)])
    scoring.main(str(source), str(output), runs=1)
    row = read_jsonl(output)[0]
    assert row['generation_attempts'] == 2
    assert row['total_search_calls'] == 3 and row['search_calls'] == 1
