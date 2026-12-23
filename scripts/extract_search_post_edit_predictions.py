"""Join frozen candidates to any independently produced span predictions."""
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.candidate_error_protocol import SOURCE_KEYS, identity, read_predictions, write_json, digest
from utils.jsonl import read_jsonl
from utils.jsonl import write_jsonl
from utils.search_post_edit_eval_io import candidate_rows, input_files


def main(candidate_data_path: str, prediction_path: str, output_path: str,
         input_format: str = 'prediction', severity: str = 'all'):
    """Select frozen candidate spans, keeping only source-anchored annotations."""
    if input_format not in ('prediction', 'annotation'):
        raise ValueError("input_format must be 'prediction' or 'annotation'")
    if severity not in ('all', 'major', 'minor'):
        raise ValueError("severity must be 'all', 'major', or 'minor'")
    if input_format == 'prediction' and severity != 'all':
        raise ValueError("severity filtering requires input_format=annotation")
    candidates = candidate_rows(candidate_data_path)
    source, target = Path(prediction_path), Path(output_path)
    if source.resolve() == target.resolve() or (source.is_dir() and source.resolve() in target.resolve().parents):
        raise ValueError('output_path must be outside prediction input')
    if source.is_dir() and target.suffix == '.jsonl':
        raise ValueError('Directory input requires directory output')
    predictions, seen = {}, set()
    pattern = '*/predictions.jsonl' if input_format == 'prediction' else '*/final.jsonl'
    for file in input_files(source, pattern):
        rows = read_predictions(file) if input_format == 'prediction' else read_jsonl(file)
        for row in rows:
            key = row.get('id')
            if not isinstance(key, str) or not key or key in seen:
                raise ValueError(f'Missing or duplicate prediction identity: {key}')
            seen.add(key)
            if input_format == 'annotation':
                item = row.get('item')
                if not isinstance(item, dict) or identity(item) != key:
                    raise ValueError(f'Annotation identity mismatch: {key}')
                if row.get('status') not in ('ok', 'failed'):
                    raise ValueError(f'Invalid annotation status: {key}')
                if row.get('status') == 'ok' and 'result' not in row:
                    spans = row.get('independent_annotation', {}).get('spans')
                    if not isinstance(spans, list):
                        raise ValueError(f'Missing annotation spans: {key}')
                    row = dict(row, result=dict(spans=spans))
                row = dict(row, item=item)
            if key in candidates:
                predictions[key] = row
    missing = set(candidates) - predictions.keys()
    if missing:
        raise ValueError(f'Missing predictions for {len(missing)} frozen candidates: {sorted(missing)[:10]}')
    groups = {}
    for key, original in candidates.items():
        row = predictions[key]
        if identity(row['item']) != key or any(row['item'].get(k) != original.get(k) for k in SOURCE_KEYS):
            raise ValueError(f'Original/prediction mismatch: {key}')
        if row.get('status') not in ('ok', 'failed'):
            raise ValueError(f'Invalid prediction status: {key}')
        if input_format == 'annotation' and row['status'] == 'ok':
            result = row.get('result')
            spans = result.get('spans') if isinstance(result, dict) else None
            if not isinstance(spans, list) or any(
                not isinstance(span, dict) or 'source_span' not in span
                or span.get('severity') not in ('major', 'minor') for span in spans
            ):
                raise ValueError(f'Invalid annotation spans: {key}')
            anchored = [span for span in spans if span['source_span'] is not None
                        and (severity == 'all' or span['severity'] == severity)]
            row = dict(row, result=dict(result, spans=anchored))
        groups.setdefault(original['data_id'], []).append(row)
    for name, rows in sorted(groups.items()):
        output = target if target.suffix == '.jsonl' else target / name / 'predictions.jsonl'
        if target.suffix == '.jsonl' and len(groups) != 1:
            raise ValueError('Multiple datasets require directory output')
        write_jsonl(output, rows)
    audit = dict(candidate_data_path=candidate_data_path, prediction_path=prediction_path,
                 input_format=input_format,
                 selected_count=len(candidates), selection_digest=digest(sorted(candidates)),
                 by_data_id={k: len(v) for k, v in groups.items()})
    if input_format == 'annotation':
        audit['severity'] = severity
        audit['source_anchored_only'] = True
    write_json(str(target) + '.manifest.json' if target.suffix == '.jsonl' else target / 'manifest.json', audit)
    return audit


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
