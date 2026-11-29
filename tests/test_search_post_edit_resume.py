import copy
import importlib
import json

import pytest

from inference.inst_search_post_edit_records import records_from_failed_results, merge_retried_results
from tests.test_oss_search_post_edit import prepared_record
from utils.jsonl import write_jsonl, read_jsonl


def saved_rows():
    rows = []
    for index, status in enumerate(['failed', 'ok', 'failed']):
        extra = copy.deepcopy(prepared_record()['extra_info'])
        extra.update(id=f'tiny:{index}:inst:0', row_id=index, max_search_rounds=index + 1)
        rows.append(dict(id=extra['id'], status=status, extra_info=extra,
                         translation='saved' if status == 'ok' else None,
                         termination_reason='finished' if status == 'ok' else 'generation_failed',
                         error='' if status == 'ok' else 'ReadTimeout: ', trace=[],
                         search_rounds=0, search_calls=0))
    return rows


@pytest.mark.parametrize('backend', ['inst', 'oss'])
def test_resume_only_failures_preserves_order_budget_and_original_file(tmp_path, monkeypatch, backend):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    source, output = tmp_path / 'saved.jsonl', tmp_path / 'merged.jsonl'
    previous = saved_rows()
    write_jsonl(source, previous)
    original = source.read_bytes()
    received = []

    def predict(records, model_path, **options):
        received.extend(records)
        assert options['timeout'] == 600 and options['retry'] == 1
        replacements = []
        for record in reversed(records):
            extra = record['extra_info']
            replacements.append(dict(id=extra['id'], extra_info=extra, status='ok',
                translation='retried', termination_reason='finished', error='', trace=[],
                search_calls=0, search_rounds=0))
        return replacements

    monkeypatch.setattr(module, 'predict', predict)
    result = module.main(output_path=str(output), model_path='model', retry_failed_from=str(source),
                         base_url='http://external/v1', timeout=600, retry=1,
                         randomize_search_rounds=True, max_search_rounds=0,
                         confidence_threshold=0.99)
    assert [r['extra_info']['max_search_rounds'] for r in received] == [1, 3]
    assert [json.loads(r['prompt'][1]['content'])['max_search_rounds'] for r in received] == [1, 3]
    assert ('# Analysis' in received[0]['prompt'][0]['content']) == (backend == 'inst')
    assert [r['id'] for r in result] == [r['id'] for r in previous]
    assert result[1] == previous[1]
    assert result[0]['previous_runs'] == [previous[0]]
    assert source.read_bytes() == original
    assert read_jsonl(output) == result


@pytest.mark.parametrize('backend', ['inst', 'oss'])
def test_resume_successful_file_skips_server(tmp_path, monkeypatch, backend):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    import data.search_post_edit_server as server
    previous = [saved_rows()[1]]
    source = tmp_path / 'saved.jsonl'
    write_jsonl(source, previous)
    monkeypatch.setattr(server, 'local_model_server', lambda *a, **kw: pytest.fail('Unexpected server'))
    result = module.main(output_path=str(tmp_path / 'out.jsonl'), model_path='model',
                         retry_failed_from=str(source))
    assert result == previous


def test_resume_validation_and_multiple_run_history():
    previous = saved_rows()
    with pytest.raises(ValueError, match='unique'):
        records_from_failed_results(previous + [previous[0]])
    bad = copy.deepcopy(previous)
    bad[0]['extra_info']['id'] = 'mismatch'
    with pytest.raises(ValueError, match='identity mismatch'):
        records_from_failed_results(bad)
    with pytest.raises(ValueError, match='identities'):
        merge_retried_results(previous, [])
    first = merge_retried_results(previous, [previous[0], previous[2]])
    second = merge_retried_results(first, [first[0], first[2]])
    assert len(second[0]['previous_runs']) == 2
    assert 'previous_runs' not in second[0]['previous_runs'][1]


@pytest.mark.parametrize('backend', ['inst', 'oss'])
def test_resume_rejects_overwriting_source(tmp_path, backend):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    with pytest.raises(ValueError, match='must differ'):
        module.main(output_path=str(tmp_path / 'saved.jsonl'), model_path='model',
                    retry_failed_from=str(tmp_path / 'saved.jsonl'))
