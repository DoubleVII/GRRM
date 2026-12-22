"""Freeze one candidate per source row and MT provider, independently of span predictions."""
import random
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.candidate_error_protocol import digest, identity, write_json
from utils.search_post_edit_eval_io import input_files, read_rows


def main(data_path: str, output_path: str, seed: int = 114514):
    import pandas as pd

    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    source, target = Path(data_path), Path(output_path)
    files = input_files(source, '*.parquet')
    if source.resolve() == target.resolve() or (source.is_dir() and source.resolve() in target.resolve().parents):
        raise ValueError('output_path must be outside input data')
    if source.is_dir() and target.suffix == '.parquet':
        raise ValueError('Directory input requires directory output')
    manifest = dict(schema='search-post-edit-selection-v1', seed=seed, datasets=[])
    seen = set()
    for file in files:
        rows = read_rows(file)
        groups = {}
        for row in rows:
            key = identity(row)
            if key in seen:
                raise ValueError(f'Duplicate candidate: {key}')
            seen.add(key)
            groups.setdefault((row['data_id'], row['row_id'], row['candidate_model']), []).append(row)
        selected = []
        for group, candidates in sorted(groups.items()):
            candidates.sort(key=lambda row: (row['candidate_index'], identity(row)))
            rng = random.Random(int(digest([seed, group]), 16))
            selected.append(candidates[rng.randrange(len(candidates))])
        output = target if target.suffix == '.parquet' else target / file.name
        output.parent.mkdir(parents=True, exist_ok=True)
        # Select original frame rows to preserve Parquet types and all metadata.
        frame = pd.read_parquet(file)
        positions = {identity(row): i for i, row in enumerate(rows)}
        frame.iloc[[positions[identity(row)] for row in selected]].to_parquet(output, index=False)
        manifest['datasets'].append(dict(input=str(file), output=str(output), input_digest=digest(rows),
            input_count=len(rows), selected_count=len(selected), selected_ids=[identity(row) for row in selected]))
    write_json(str(target) + '.manifest.json' if target.suffix == '.parquet' else target / 'manifest.json', manifest)
    return manifest


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
