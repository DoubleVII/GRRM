"""Small, model-free readers shared by the search post-edit evaluation pipeline."""
import math
from pathlib import Path

from utils.candidate_error_protocol import identity
from utils.jsonl import read_jsonl


def input_files(path, pattern):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f'Missing input: {path}')
    files = sorted(path.glob(pattern))
    if not files:
        raise ValueError(f'No {pattern} files in {path}')
    return files


def read_rows(path):
    path = Path(path)
    if path.suffix == '.parquet':
        import pandas as pd
        # Convert numpy arrays/scalars and missing values into JSON-compatible values.
        import json
        return json.loads(pd.read_parquet(path).to_json(orient='records', force_ascii=False, double_precision=15))
    return read_jsonl(path)


def unique_rows(rows):
    result = {}
    for row in rows:
        key = row.get('id')
        if not isinstance(key, str) or not key or key in result:
            raise ValueError(f'Missing or duplicate identity: {key}')
        result[key] = row
    return result


def candidate_rows(path):
    rows = []
    for file in input_files(path, '*.parquet'):
        for row in read_rows(file):
            key = identity(row)
            if row.get('id', key) != key:
                raise ValueError(f'Candidate identity mismatch: {key}')
            rows.append(dict(row, id=key))
    return unique_rows(rows)


def field(row, path, default=None):
    value = row
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def valid_score(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100
