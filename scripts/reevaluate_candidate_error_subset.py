"""Reuse saved span matching to evaluate an unchanged subset of annotations.

No inference or semantic matching is run. Accept a final.jsonl file or a directory
of */final.jsonl files. Matching input is a matching.jsonl file or its parent tree.
By default all retained rows are test and the prediction threshold is 0.5.
Supply calibration/test dataset lists to refit the prediction threshold on the
retained calibration set, or --calibration-file to reuse a frozen calibration.
The prediction threshold (0–1) is separate from the SQM filtering threshold (80).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.run_candidate_error_eval import evaluate, load_matching
from utils.candidate_error_protocol import digest, identity, write_json, write_jsonl
from utils.jsonl import iter_jsonl


def select_subset(matching_input, annotation_input, data_ids=None, annotation_index=None):
    """Reject changed/missing gold before producing any subset artifact."""
    rows, _ = load_matching(matching_input, data_ids)
    by_id = {r['id']: r for r in rows}
    source = Path(annotation_input)
    paths = [source] if source.is_file() else sorted(source.rglob('final.jsonl')) if source.is_dir() else []
    if not paths:
        raise ValueError(f'No annotation files: {source}')
    selected, annotation_signatures = set(), []
    names = set(data_ids.split(',') if isinstance(data_ids, str) else data_ids or [])
    records = annotation_index if annotation_index is not None else (
        row for path in paths for row in iter_jsonl(path, require_object=True))
    for row in records:
        if names and row.get('item', {}).get('data_id') not in names:
            continue
        key = row.get('id')
        if not isinstance(key, str) or not key:
            raise ValueError(f'{source}: missing annotation id')
        if key in selected:
            raise ValueError(f'Duplicate annotation id: {key}')
        if key not in by_id:
            raise ValueError(f'Annotation id absent from old matching: {key}')
        old = by_id[key]
        item = row.get('item')
        if not isinstance(item, dict) or identity(item) != key:
            raise ValueError(f'Invalid annotation identity: {key}')
        # Matching uses source/candidate, not references; legacy prediction
        # items intentionally omit ref_text even when gold contains it.
        for field in ('src_text', 'candidate', 'src_lang', 'trg_lang'):
            if item.get(field) != old['item'].get(field):
                raise ValueError(f'Changed {field} for {key}; cannot reuse matching')
        if row.get('status') != 'ok' or old['gold_status'] != 'ok':
            raise ValueError(f'Only successful gold annotations may be reused: {key}')
        result = row.get('result')
        if not isinstance(result, dict) or result.get('spans') != old['gold']:
            raise ValueError(f'Changed gold spans for {key}; cannot reuse matching')
        selected.add(key)
        annotation_signatures.append(dict(id=key, spans=result['spans']))
    if not selected:
        raise ValueError('Annotation subset is empty')
    subset = [r for r in rows if r['id'] in selected]
    audit = dict(old_matching_input=str(Path(matching_input).resolve()),
        annotation_input=str(source.resolve()), old_matching_n=len(rows), subset_n=len(subset),
        removed_n=len(rows)-len(subset), old_matching_digest=digest(rows),
        annotation_subset_digest=digest(annotation_signatures),
        by_data_id=dict(Counter(r['item']['data_id'] for r in subset)),
        verification='Exact candidate content and gold span array equality; original edges preserved')
    return subset, audit


def reevaluate(matching_input, annotation_input, output_dir, *, scoring='probability',
               threshold=None, calibration_data_ids=None, test_data_ids=None,
               split_file=None, calibration_file=None, n_bootstrap=2000, ignore_overlap=False,
               data_ids=None, annotation_index=None):
    root = Path(output_dir)
    for source in (Path(matching_input).resolve(), Path(annotation_input).resolve()):
        if root.resolve() == source or source in root.resolve().parents:
            raise ValueError('output_dir must be outside both input paths')
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError('Use a new or empty output_dir to preserve previous results')
    rows, audit = select_subset(matching_input, annotation_input, data_ids, annotation_index)
    if threshold is None and not calibration_file and not calibration_data_ids and not split_file:
        threshold = 0.5
    # Keep the reused matching artifact so report.json references a durable input.
    subset_path = root / 'reused_matching' / 'matching.jsonl'
    write_jsonl(subset_path, rows)
    write_json(root / 'subset_audit.json', audit)
    if split_file:
        manifest = json.loads(Path(split_file).read_text())
        if not isinstance(manifest, dict) or set(manifest) - {'calibration', 'test'}:
            raise ValueError('split_file must contain calibration/test lists')
        known = {r['id'] for r in rows}
        retained = {split: [key for key in keys if key in known] for split, keys in manifest.items()}
        split_file = root / 'subset_split.json'
        write_json(split_file, retained)
    evaluate(str(subset_path), str(root), scoring=scoring, threshold=threshold,
        calibration_data_ids=calibration_data_ids, test_data_ids=test_data_ids,
        split_file=split_file, calibration_file=calibration_file,
        n_bootstrap=n_bootstrap, ignore_overlap=ignore_overlap)
    report = json.loads((root / 'report.json').read_text())
    print(json.dumps(dict(subset=audit, threshold=report['threshold'],
        threshold_source=report['threshold_source'], report=str(root / 'report.json'),
        overall={k:v['overall'] for k,v in report['reports'].items()}), ensure_ascii=False, indent=2))
    return report


def report_options(report_file):
    """Inherit original partitions and threshold policy, refitting if calibrated."""
    report = json.loads(Path(report_file).read_text())
    config = report['split_config']
    source = report['threshold_source']
    if source not in ('calibration_major_f1', 'explicit_diagnostic', 'frozen_calibration'):
        raise ValueError(f'Unknown threshold_source: {source}')
    options = dict(scoring=report['scoring'], data_ids=config.get('data_ids'),
        calibration_data_ids=config.get('calibration_data_ids'), test_data_ids=config.get('test_data_ids'),
        split_file=config.get('split_file'), ignore_overlap=report['audit']['ignore_overlap'])
    if source == 'explicit_diagnostic':
        options['threshold'] = report['threshold']
    elif source == 'frozen_calibration':
        # The saved threshold/mapping already describe the frozen calibration.
        # Recreate a compatible calibration file in the output in the caller.
        raise ValueError('Frozen calibration: pass --calibration-file explicitly instead of --evaluation-report')
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--matching-input', required=True)
    parser.add_argument('--annotation-input', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--scoring', choices=['probability', 'severity', 'categorical'], default='probability')
    parser.add_argument('--threshold', type=float, help='Prediction confidence threshold, not SQM threshold')
    parser.add_argument('--calibration-data-ids', help='Comma-separated calibration dataset names')
    parser.add_argument('--test-data-ids', help='Comma-separated test dataset names')
    parser.add_argument('--split-file', help='Candidate-ID split manifest for the retained subset')
    parser.add_argument('--calibration-file', help='Frozen calibration.json from a prior evaluation')
    parser.add_argument('--n-bootstrap', type=int, default=2000, help='Set 0 to skip bootstrap CIs')
    parser.add_argument('--ignore-overlap', action='store_true')
    parser.add_argument('--data-ids')
    parser.add_argument('--evaluation-report', help='Inherit splits, scoring and threshold policy from original report.json')
    args = vars(parser.parse_args())
    report = args.pop('evaluation_report')
    if report:
        args.update(report_options(report))
    reevaluate(**args)


if __name__ == '__main__':
    main()
