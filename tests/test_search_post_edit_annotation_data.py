"""Annotation labels, candidate joins and Fire entrypoints for RL preparation."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts import prepare_RL_inst_search_post_edit_training_data as inst
from scripts import prepare_RL_search_post_edit_training_data as fit


def annotation_row(index=0):
    item = dict(data_id='tiny', row_id=index, candidate_model='inst', candidate_index=0,
                src_text='alpha beta', candidate='阿尔法 贝塔', src_lang='en', trg_lang='zh',
                ref_text='REFERENCE_SENTINEL', comment='COMMENT_SENTINEL')
    spans = [dict(source_span='beta', severity='major', explanation='EXPLANATION_SENTINEL',
                  error_type='meaning', external_info_need='likely'),
             dict(source_span='alpha', severity='minor', explanation='minor defect',
                  error_type='meaning', external_info_need='unlikely'),
             dict(source_span=None, severity='major', explanation='unanchored addition',
                  error_type='addition', external_info_need='unclear')]
    return dict(id=f'tiny:{index}:inst:0', status='ok', item=item, result=dict(spans=spans))


def inputs(tmp_path):
    source = tmp_path / 'candidates.error_annotations.oss_legacy' / 'tiny'
    source.mkdir(parents=True)
    rows = [annotation_row(i) for i in range(4)]
    rows[1]['result']['spans'] = rows[1]['result']['spans'][1:]
    rows[2]['result']['spans'][0]['source_span'] = 'wrong quote'
    rows[3]['status'] = 'failed'
    path = source / 'final.jsonl'
    path.write_text('\n'.join(json.dumps(row) for row in rows))
    originals = tmp_path / 'candidates'
    originals.mkdir()
    pd.DataFrame([row['item'] for row in rows]).to_parquet(originals / 'tiny.parquet')
    return path


@pytest.mark.parametrize('module,backend', [(inst, 'inst'), (fit, 'fit')])
def test_annotation_directory_and_file(tmp_path, module, backend):
    source = inputs(tmp_path)
    target = tmp_path / 'output'
    module.annotation(str(source.parent.parent), str(target), keep_empty_spans=True,
                      max_search_rounds=3, randomize_search_rounds=True)
    records = pd.read_parquet(target / 'tiny.parquet').to_dict('records')
    assert len(records) == 2
    assert sorted(r['extra_info']['span_count'] for r in records) == [0, 1]
    for record in records:
        extra = record['extra_info']
        assert record['data_source'] == f'{backend}_search_post_edit'
        assert extra['annotation_path'] == str(source)
        assert 'prediction_path' not in extra and 'confidence_threshold' not in extra
        assert len(json.loads(extra['annotated_spans'])) in (2, 3)
        assert extra['include_explanation'] == False
        assert 1 <= extra['max_search_rounds'] <= 3
        prompt = json.dumps(list(record['prompt']))
        assert all(s not in prompt for s in ('EXPLANATION_SENTINEL', 'REFERENCE_SENTINEL', 'COMMENT_SENTINEL'))
        visible = json.loads(record['prompt'][1]['content'])['spans']
        assert visible in ([], [{'span_id': 0, 'source_span': 'beta'}])
        assert record['reward_model']['ground_truth'] == 'REFERENCE_SENTINEL'
    module.annotation(str(source), str(tmp_path / 'single.parquet'))
    assert len(pd.read_parquet(tmp_path / 'single.parquet')) == 1


@pytest.mark.parametrize('script', ['prepare_RL_inst_search_post_edit_training_data.py',
                                   'prepare_RL_search_post_edit_training_data.py'])
def test_fire_annotation(tmp_path, script):
    source = inputs(tmp_path)
    entry = Path(__file__).resolve().parents[1] / 'scripts' / script
    target = tmp_path / 'cli.parquet'
    subprocess.run([sys.executable, str(entry), 'annotation', '--data_path', str(source),
                    '--output_path', str(target), '--severity', 'all'],
                   check=True, capture_output=True, text=True)
    assert len(pd.read_parquet(target)) == 2
    assert pd.read_parquet(target).iloc[0]['extra_info']['severity'] == 'all'
    help_result = subprocess.run([sys.executable, str(entry), 'annotation', '--help'],
                                 check=True, capture_output=True, text=True)
    assert 'include_explanation' not in help_result.stdout + help_result.stderr
    assert 'confidence_threshold' not in help_result.stdout + help_result.stderr


@pytest.mark.parametrize('module', [inst, fit])
@pytest.mark.parametrize('severity,expected', [
    ('major', ['beta']), ('minor', ['alpha']), ('all', ['beta', 'alpha']),
])
def test_annotation_severity(tmp_path, module, severity, expected):
    source = inputs(tmp_path)
    target = tmp_path / 'severity.parquet'
    module.annotation(str(source), str(target), severity=severity, max_samples=1)
    extra = pd.read_parquet(target).iloc[0]['extra_info']
    assert extra['severity'] == severity
    assert [s['source_span'] for s in json.loads(extra['spans'])] == expected


@pytest.mark.parametrize('module', [inst, fit])
def test_annotation_invalid_severity(tmp_path, module):
    source = inputs(tmp_path)
    with pytest.raises(ValueError, match='severity must be'):
        module.annotation(str(source), str(tmp_path / 'invalid.parquet'), severity='invalid')
