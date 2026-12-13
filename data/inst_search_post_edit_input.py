"""File loading and candidate path resolution for search post-edit entry points."""

from pathlib import Path

import pandas as pd

from utils.candidate_error_protocol import identity


def load_originals(path):
    rows = pd.read_parquet(path).to_dict("records")
    originals = {}
    for row in rows:
        key = identity(row)
        if key in originals:
            raise ValueError(f"Duplicate original candidate: {key}")
        originals[key] = row
    return originals


def original_path(predictions, candidate_data_path=None):
    if candidate_data_path:
        path = Path(candidate_data_path)
        return path / f"{predictions.parent.name}.parquet" if path.is_dir() else path
    root = predictions.parent.parent
    for marker in (".error_predictions", ".error_annotations"):
        if marker in root.name:
            name = root.name.split(marker, 1)[0]
            return root.parent / name / f"{predictions.parent.name}.parquet"
    raise ValueError("Cannot infer original Parquet; pass --candidate_data_path explicitly")
