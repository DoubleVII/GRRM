"""Candidate-balanced nested threshold variants; no model/search calls."""
import copy
import json
import random
from collections import Counter

import pandas as pd
import pytest

from inference.inst_search_post_edit_records import build_records
from scripts.prepare_RL_search_post_edit_training_data import main
from tests.test_inst_search_post_edit import prediction


def row(index=0, scores=(.9, .6, .2)):
    return prediction(index, spans=[dict(source_span=quote, confidence=score)
                                   for quote, score in zip(('alpha', 'beta', 'gamma'), scores)])


def prepare(rows, **kwargs):
    originals = {r['id']: dict(r['item'], ref_text='REFERENCE') for r in rows}
    return build_records(rows, originals, **kwargs)


def thresholds(records):
    return [r['extra_info']['confidence_threshold'] for r in records]


@pytest.mark.parametrize('backend', ['inst', 'fit', 'oss'])
@pytest.mark.parametrize('m', [1, 2, 3, 7])
def test_threshold_combinations_and_balanced_repeats(backend, m):
    original = row()
    records, counts = prepare([original], samples_per_candidate=m, backend=backend)
    assert len(records) == counts['saved'] == m
    assert counts['saved_candidates'] == 1
    frequencies = Counter(thresholds(records))
    assert len(frequencies) == min(m, 3)
    if m >= 3:
        assert max(frequencies.values()) - min(frequencies.values()) <= 1
    ids = []
    for record in records:
        extra = record['extra_info']
        ids.append(extra['id'])
        assert extra['source_id'] == original['id']
        assert json.loads(extra['predicted_spans']) == original['result']['spans']
        expected = [s['source_span'] for s in original['result']['spans']
                    if s['confidence'] >= extra['confidence_threshold']]
        assert [s['source_span'] for s in json.loads(extra['spans'])] == expected
        payload = json.loads(record['prompt'][1]['content'])
        assert [s['source_span'] for s in payload['spans']] == expected
        assert [s['span_id'] for s in payload['spans']] == list(range(len(expected)))
        assert 'confidence' not in record['prompt'][1]['content']
    assert len(set(ids)) == m


def test_ties_singletons_empty_and_candidate_weights():
    rows = [row(0, (.9, .9, .2)), row(1, (.7,)), row(2, ())]
    records, counts = prepare(rows, samples_per_candidate=5, keep_empty_spans=True)
    assert len(records) == 15
    assert Counter(r['extra_info']['source_id'] for r in records) == {r['id']: 5 for r in rows}
    assert {r['extra_info']['span_count'] for r in records if r['extra_info']['row_id'] == 0} == {2, 3}
    assert {r['extra_info']['span_count'] for r in records if r['extra_info']['row_id'] == 1} == {1}
    assert {r['extra_info']['span_count'] for r in records if r['extra_info']['row_id'] == 2} == {0}
    assert len(prepare(rows, samples_per_candidate=5)[0]) == 10
    limited, _ = prepare(rows, samples_per_candidate=5, max_samples=1)
    assert len(limited) == 5
    assert {r['extra_info']['source_id'] for r in limited} == {rows[0]['id']}


def test_reproducible_order_independent_and_no_input_mutation():
    rows = [row(0), row(1)]
    before = copy.deepcopy(rows)
    state = random.getstate()
    a, _ = prepare(rows, samples_per_candidate=2, seed=42)
    b, _ = prepare(list(reversed(rows)), samples_per_candidate=2, seed=42)
    assert {r['extra_info']['id']: r for r in a} == {r['extra_info']['id']: r for r in b}
    assert a == prepare(rows, samples_per_candidate=2, seed=42)[0]
    assert rows == before and random.getstate() == state
    selected = {tuple(thresholds(prepare([rows[0]], samples_per_candidate=2, seed=i)[0])) for i in range(20)}
    assert len(selected) > 1
    with pytest.raises(ValueError, match='Duplicate'):
        prepare([rows[0], rows[0]], samples_per_candidate=2)


@pytest.mark.parametrize('m', [-1, True, 1.5])
def test_bad_m(m):
    with pytest.raises(ValueError, match='samples_per_candidate'):
        prepare([], samples_per_candidate=m)


def test_conflict_invalid_confidence_and_group_length_filter():
    with pytest.raises(ValueError, match='mutually exclusive'):
        prepare([], samples_per_candidate=2, confidence_threshold=.4)
    bad = row(scores=(float('nan'),))
    records, counts = prepare([bad], samples_per_candidate=2)
    assert not records and counts['invalid_spans'] == 1

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            count = len(json.loads(messages[1]['content'])['spans'])
            return list(range(count * 10))

    records, counts = prepare([row()], samples_per_candidate=3, tokenizer=Tokenizer(), max_prompt_length=25)
    assert not records and counts['dropped_overlong_candidates'] == 1
    records, _ = prepare([row()], samples_per_candidate=3, tokenizer=Tokenizer(), max_prompt_length=30,
                         randomize_search_rounds=True, max_search_rounds=3)
    assert len(records) == 3
    for r in records:
        extra = r['extra_info']
        assert 1 <= extra['max_search_rounds'] <= 3
        assert json.loads(r['prompt'][1]['content'])['max_search_rounds'] == extra['max_search_rounds']


def test_fit_cli_parquet_and_legacy_path(tmp_path):
    rows = [row(0), row(1, (.8,))]
    source, originals, output = tmp_path/'predictions.jsonl', tmp_path/'original.parquet', tmp_path/'out.parquet'
    source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    pd.DataFrame([dict(r['item'], ref_text='REFERENCE') for r in rows]).to_parquet(originals)
    common = dict(data_path=str(source), output_path=str(output), candidate_data_path=str(originals))
    main(**common, samples_per_candidate=4, max_samples=1)
    records = pd.read_parquet(output).to_dict('records')
    assert len(records) == 4
    assert len({r['extra_info']['id'] for r in records}) == 4
    first = [r['extra_info'] for r in records]
    main(**common, samples_per_candidate=4, max_samples=1)
    assert pd.read_parquet(output)['extra_info'].tolist() == first
    main(**common)
    records = pd.read_parquet(output).to_dict('records')
    assert len(records) == 2
    assert 'source_id' not in records[0]['extra_info']


@pytest.mark.parametrize('backend', ['fit', 'inst', 'oss'])
@pytest.mark.parametrize('m', [0, 3])
def test_confidence_visible_and_preserved_in_rebuilt_prompts(backend, m):
    from inference.inst_search_post_edit_records import records_from_failed_results
    from inference.run_search_post_edit import prepare_records
    from inference.run_oss_search_post_edit import prepare_records as prepare_oss

    original = row()
    records, _ = prepare([original], backend=backend, samples_per_candidate=m, include_confidence=True)
    assert len(records) == (m or 1)
    probabilities = {s['source_span']: s['confidence'] for s in original['result']['spans']}
    for record in records:
        extra = record['extra_info']
        assert extra['include_confidence'] is True
        visible = json.loads(record['prompt'][1]['content'])
        assert 'threshold' not in record['prompt'][1]['content']
        assert 'MAJOR' in record['prompt'][0]['content']
        for span in visible['spans']:
            assert span['confidence'] == probabilities[span['source_span']]
        saved = dict(id=extra['id'], status='failed', extra_info=extra)
        rebuilt = records_from_failed_results([saved], backend=backend)[0]
        assert rebuilt['prompt'] == record['prompt']
    if backend == 'fit':
        rebuilt = prepare_records(records)
    elif backend == 'oss':
        rebuilt = prepare_oss(records)
    else:
        return
    assert [r['prompt'] for r in rebuilt] == [r['prompt'] for r in records]


@pytest.mark.parametrize('value', [None, True, '0.8', -.1, 1.1, float('nan'), float('inf')])
def test_invalid_exposed_confidence(value):
    records, counts = prepare([row(scores=(value,))], include_confidence=True)
    assert records == [] and counts['invalid_spans'] == 1


def test_default_confidence_hidden_and_flag_validated():
    records, _ = prepare([row()])
    assert 'confidence' not in records[0]['prompt'][1]['content']
    assert records[0]['extra_info']['include_confidence'] is False
    # Legacy predictions without confidence remain usable when it is hidden.
    original = row()
    for span in original['result']['spans']:
        del span['confidence']
    assert len(prepare([original])[0]) == 1
    with pytest.raises(ValueError, match='include_confidence'):
        prepare([], include_confidence='false')


def test_training_entry_removes_fixed_threshold_and_exposes_confidence(tmp_path):
    import inspect
    from scripts.prepare_RL_inst_search_post_edit_training_data import main as inst_main
    assert 'confidence_threshold' not in inspect.signature(main).parameters
    assert 'confidence_threshold' not in inspect.signature(inst_main).parameters
    with pytest.raises(TypeError, match='confidence_threshold'):
        main('unused', 'unused', confidence_threshold=.4)
    original = row()
    source, raw, output = tmp_path/'predictions.jsonl', tmp_path/'original.parquet', tmp_path/'out.parquet'
    source.write_text(json.dumps(original)+'\n')
    pd.DataFrame([dict(original['item'], ref_text='REFERENCE')]).to_parquet(raw)
    main(str(source), str(output), candidate_data_path=str(raw), samples_per_candidate=3,
         include_confidence=True)
    records = pd.read_parquet(output).to_dict('records')
    assert len(records) == 3
    for record in records:
        visible = json.loads(record['prompt'][1]['content'])
        assert all('confidence' in span for span in visible['spans'])
        assert 'threshold' not in record['prompt'][1]['content']
