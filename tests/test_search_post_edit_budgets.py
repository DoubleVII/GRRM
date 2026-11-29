import copy
import importlib
import json
import random

import pandas as pd
import pytest

from inference.inst_search_post_edit_records import sample_search_budgets
from tests.test_oss_search_post_edit import prepared_record


def test_sampling_reproducibility_prompt_and_global_state():
    rows = [prepared_record() for _ in range(100)]
    original = copy.deepcopy(rows)
    state = random.getstate()
    sampled = sample_search_budgets(rows, 7, seed=42)
    assert random.getstate() == state and rows == original
    assert sampled == sample_search_budgets(rows, 7, seed=42)
    assert sampled != sample_search_budgets(rows, 7, seed=43)
    budgets = [r['extra_info']['max_search_rounds'] for r in sampled]
    assert min(budgets) == 1 and max(budgets) == 7
    for row, budget in zip(sampled, budgets):
        assert json.loads(row['prompt'][1]['content'])['max_search_rounds'] == budget
        assert row['extra_info']['max_search_rounds_upper_bound'] == 7
        assert row['extra_info']['search_budget_seed'] == 42
    assert all(r['extra_info']['max_search_rounds'] == 1 for r in sample_search_budgets(rows, 1))


@pytest.mark.parametrize('backend', ['inst', 'oss'])
@pytest.mark.parametrize('kind', ['jsonl', 'parquet'])
def test_file_entry_sampling_and_disabled_behavior(tmp_path, monkeypatch, backend, kind):
    module = importlib.import_module(f'data.run_{backend}_search_post_edit')
    record = prepared_record()
    source = tmp_path / f'input.{kind}'
    kwargs = {}
    if kind == 'parquet':
        pd.DataFrame([record] * 5).to_parquet(source)
    else:
        item = json.loads(record['extra_info']['item_metadata'])
        originals = []
        annotations = []
        for index in range(5):
            current = dict(item, row_id=index)
            originals.append(current)
            annotations.append(dict(id=f'tiny:{index}:inst:0', item=current, status='ok',
                                    result={'spans': [{'source_span': 'beta'}]}))
        source.write_text(''.join(json.dumps(row) + '\n' for row in annotations))
        raw = tmp_path / 'raw.parquet'
        pd.DataFrame(originals).to_parquet(raw)
        kwargs['candidate_data_path'] = str(raw)
    calls = []

    def predict(records, model_path, **options):
        calls.append(records)
        return []

    monkeypatch.setattr(module, 'predict', predict)
    common = dict(input_file=str(source), output_path=str(tmp_path / 'out.jsonl'),
                  model_path='model', base_url='http://external/v1', max_search_rounds=5, **kwargs)
    module.main(**common, randomize_search_rounds='True', seed=42)
    expected = random.Random(42)
    assert [r['extra_info']['max_search_rounds'] for r in calls[-1]] == [expected.randint(1, 5) for _ in range(5)]
    assert all(json.loads(r['prompt'][1]['content'])['max_search_rounds'] == r['extra_info']['max_search_rounds'] for r in calls[-1])
    module.main(**common, randomize_search_rounds='False')
    assert all(r['extra_info']['max_search_rounds'] == (2 if kind == 'parquet' else 5) for r in calls[-1])


@pytest.mark.parametrize('budget', [0, -1, True, 1.5])
def test_invalid_randomized_budget(budget):
    with pytest.raises(ValueError):
        sample_search_budgets([], budget)
