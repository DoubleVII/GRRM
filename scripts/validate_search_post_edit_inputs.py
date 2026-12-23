"""Validate candidate and span files and report the post-edit sample counts."""

import json
import re
from pathlib import Path

from data.inst_search_post_edit_input import load_originals
from inference.inst_search_post_edit_records import build_records
from utils.candidate_error_protocol import SOURCE_KEYS
from utils.hard_protocol import normalize_bool
from utils.jsonl import read_jsonl
from utils.search_post_edit_eval_io import unique_rows


def validate_span_options(path, rows, include_explanation, include_confidence, confidence_threshold):
    if not (include_explanation or include_confidence or confidence_threshold is not None):
        return
    sidecar = path.with_suffix(path.suffix + ".manifest.json")
    annotation = sidecar.is_file() and json.loads(sidecar.read_text(encoding="utf-8")).get(
        "input_format"
    ) == "annotation"
    if annotation or any("annotation_method" in row or "independent_annotation" in row for row in rows):
        raise ValueError(f"{path}: annotation spans require INCLUDE_EXPLANATION=false, "
                         "INCLUDE_CONFIDENCE=false, and no CONFIDENCE_THRESHOLD")


def main(
    *datasets: str,
    candidate_data_dir: str,
    span_data_dir: str,
    max_search_rounds: int = 2,
    include_explanation: bool = False,
    include_confidence: bool = False,
    confidence_threshold: float | None = None,
):
    if not datasets or len(datasets) != len(set(datasets)) or any(
        not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", "..") for name in datasets
    ):
        raise ValueError("Provide unique, valid dataset names")
    include_explanation = normalize_bool(include_explanation)
    include_confidence = normalize_bool(include_confidence)
    result = {}
    for name in datasets:
        candidate_file = Path(candidate_data_dir) / f"{name}.parquet"
        span_file = Path(span_data_dir) / f"{name}.jsonl"
        originals = load_originals(candidate_file)
        spans = unique_rows(read_jsonl(span_file))
        validate_span_options(span_file, spans.values(), include_explanation, include_confidence, confidence_threshold)
        if not originals or originals.keys() != spans.keys():
            raise ValueError(f"{name}: candidate and span IDs must match")
        for key, row in spans.items():
            if any(row["item"].get(field) != originals[key].get(field) for field in SOURCE_KEYS):
                raise ValueError(f"{key}: candidate and span text differ")
        _, counts = build_records(
            spans.values(), originals, backend="oss",
            max_search_rounds=max_search_rounds, include_explanation=include_explanation,
            include_confidence=include_confidence, confidence_threshold=confidence_threshold,
        )
        result[name] = dict(counts)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    import fire

    fire.Fire(main, serialize=lambda result: None)
