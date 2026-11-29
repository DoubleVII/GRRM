import importlib
import json

import pandas as pd
import pytest

from tests.test_oss_search_post_edit import prepared_record


@pytest.mark.parametrize('backend', ['inst', 'oss'])
@pytest.mark.parametrize('keep_empty', [False, True])
def test_entry_filters_confidence_before_sample_limit(tmp_path, monkeypatch, backend, keep_empty):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    item = json.loads(prepared_record()['extra_info']['item_metadata'])
    annotations, originals = [], []
    for index, spans in enumerate([
        [{'source_span': 'beta', 'confidence': 0.7}],
        [{'source_span': 'alpha', 'confidence': 0.8}, {'source_span': 'beta', 'confidence': 0.9}],
    ]):
        current = dict(item, row_id=index)
        originals.append(current)
        annotations.append(dict(id=f'tiny:{index}:inst:0', item=current, status='ok',
                                result={'spans': spans}))
    source, raw = tmp_path / 'input.jsonl', tmp_path / 'raw.parquet'
    source.write_text(''.join(json.dumps(row) + '\n' for row in annotations))
    pd.DataFrame(originals).to_parquet(raw)
    calls = []
    monkeypatch.setattr(module, 'predict', lambda records, *args, **kwargs: calls.append(records) or [])
    module.main(str(source), str(tmp_path / 'out.jsonl'), 'model', base_url='http://external/v1',
                candidate_data_path=str(raw), confidence_threshold=0.8, max_samples=1,
                keep_empty_spans=keep_empty)
    assert len(calls[0]) == 1
    extra = calls[0][0]['extra_info']
    assert extra['row_id'] == (0 if keep_empty else 1)
    assert extra['span_count'] == (0 if keep_empty else 2)
    assert extra['confidence_threshold'] == 0.8
    assert len(json.loads(calls[0][0]['prompt'][1]['content'])['spans']) == extra['span_count']


@pytest.mark.parametrize('backend', ['inst', 'oss'])
def test_parquet_threshold_is_not_silently_ignored(tmp_path, backend):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    with pytest.raises(ValueError, match='applies to prediction JSONL'):
        module.main(str(tmp_path / 'input.parquet'), str(tmp_path / 'out'), 'model',
                    confidence_threshold=0.8)
