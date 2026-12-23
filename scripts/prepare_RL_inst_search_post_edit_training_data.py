# ruff: noqa: E402
"""Build per-dataset search post-edit RL Parquet from span prediction or annotation JSONL.

References/comments are joined from candidate Parquet and kept outside the prompt.
No model/API calls, splitting, merging, truncation or implicit span repair.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# Support both python -m and direct script execution from any working directory.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.inst_search_post_edit_input import load_originals, original_path
from utils.jsonl import iter_jsonl_objects
from inference.inst_search_post_edit_records import build_records, sample_search_budgets, valid_item
from utils.candidate_error_protocol import identity, validate
from utils.hard_protocol import normalize_bool
from utils.search_post_edit_protocol import resolve_format

DEFAULT_TOKENIZER_PATH = "/home/nfs06/yangs/LLM/Qwen/Qwen3-4B-Instruct-2507"


def _annotation_original_path(path, candidate_data_path):
    root = path.parent.parent
    if not candidate_data_path and ".error_annotations" in root.name:
        name = root.name.split(".error_annotations", 1)[0]
        return root.parent / name / f"{path.parent.name}.parquet"
    return original_path(path, candidate_data_path)


def _annotation_rows(rows, severity, seen_ids, raw_spans, counts):
    """Normalize annotation inputs before constructing common post-edit records."""
    for row in rows:
        item = row.get("item")
        key = row.get("id")
        result = row.get("result")
        if (not valid_item(item) or key != identity(item) or row.get("status") != "ok"
                or not isinstance(result, dict) or not isinstance(result.get("spans"), list)):
            yield row
            continue
        if key in seen_ids:
            raise ValueError(f"Duplicate candidate identity: {key}")
        parsed = validate(result, item, scoring="severity")
        if parsed is None:
            seen_ids.add(key)
            counts.update(("total", "invalid_annotation"))
            continue
        raw_spans[key] = result["spans"]
        spans = parsed["spans"]
        counts["minor_spans"] += sum(span["severity"] == "minor" for span in spans)
        counts["unanchored_spans"] += sum(span["source_span"] is None for span in spans)
        yield dict(row, result={"spans": [
            span for span in spans if span["source_span"] is not None
            and (severity == "all" or span["severity"] == severity)
        ]})


def _prepare(
    data_path: str,
    output_path: str,
    candidate_data_path: str = None,
    max_search_rounds: int = 2,
    include_explanation: bool = False,
    keep_empty_spans: bool = False,
    max_samples: int = 0,
    seed: int = 114514,
    max_prompt_length: int = 0,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
    prompt_type: str = 'inst',
    think_tag: str = 'think',
    randomize_search_rounds: bool = False,
    input_type: str = "prediction",
    severity: str = "major",
    samples_per_candidate: int = 0,
    include_confidence: bool = False,
):
    """Filter complete initial prompts (including tool schema); never truncate text."""
    if type(samples_per_candidate) is not int or samples_per_candidate < 0:
        raise ValueError("samples_per_candidate must be a nonnegative integer")
    if samples_per_candidate and input_type != "prediction":
        raise ValueError("samples_per_candidate requires prediction input")
    annotation_input = input_type == "annotation"
    include_confidence = normalize_bool(include_confidence)
    if annotation_input:
        if severity not in ("major", "minor", "all"):
            raise ValueError("severity must be major, minor or all")
        if include_confidence:
            raise ValueError("Annotation input does not support confidence inputs")
        include_explanation = False
    resolve_format(prompt_type=prompt_type, think_tag=think_tag)
    randomize_search_rounds = normalize_bool(randomize_search_rounds)
    if randomize_search_rounds:
        sample_search_budgets([], max_search_rounds, seed=seed)
    if type(max_prompt_length) is not int or max_prompt_length < 0:
        raise ValueError("max_prompt_length must be a nonnegative integer; 0 disables filtering")
    source, destination = Path(data_path), Path(output_path)
    if source.is_dir():
        filename = "final.jsonl" if annotation_input else "predictions.jsonl"
        files = sorted(source.glob(f"*/{filename}"))
        if not files:
            raise ValueError(f"No */{filename} files found")
        if destination.suffix == ".parquet" or (destination.exists() and not destination.is_dir()):
            raise ValueError("Directory input requires an output directory")
        if candidate_data_path and not Path(candidate_data_path).is_dir():
            raise ValueError("Directory input requires a candidate_data_path directory")
        pairs = [(path, destination / f"{path.parent.name}.parquet") for path in files]
    else:
        if destination.suffix != ".parquet":
            raise ValueError("File input requires a .parquet output_path")
        pairs = [(source, destination)]
    tokenizer = None
    if max_prompt_length:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    seen = set()
    for path, output in pairs:
        rows = iter_jsonl_objects(path)
        if annotation_input:
            original = _annotation_original_path(path, candidate_data_path)
            annotation_counts, raw_spans = Counter(), {}
            rows = _annotation_rows(rows, severity, seen, raw_spans, annotation_counts)
        else:
            original = original_path(path, candidate_data_path)
        records, counts = build_records(
            rows,
            load_originals(original),
            max_search_rounds=max_search_rounds,
            include_explanation=normalize_bool(include_explanation),
            keep_empty_spans=normalize_bool(keep_empty_spans),
            max_samples=max_samples,
            prediction_path=str(path),
            seen_ids=seen,
            max_prompt_length=max_prompt_length,
            tokenizer=tokenizer,
            backend=prompt_type,
            think_tag=think_tag,
            randomize_search_rounds=randomize_search_rounds,
            seed=seed,
            samples_per_candidate=samples_per_candidate,
            include_confidence=include_confidence,
            query_style="natural",  # The verl rollout tool currently rejects search operators.
        )
        if annotation_input:
            counts.update(annotation_counts)
            for record in records:
                extra = record["extra_info"]
                extra.pop("prediction_path")
                extra.pop("predicted_spans")
                extra.pop("confidence_threshold")
                extra.update(
                    annotation_path=str(path),
                    severity=severity,
                    annotated_spans=json.dumps(raw_spans[extra["id"]], ensure_ascii=False, allow_nan=False),
                )
        print(
            json.dumps(
                {"input": str(path), "originals": str(original), "counts": dict(counts)}, ensure_ascii=False
            )
        )
        if not records:
            raise ValueError(f"No valid search post-edit examples remain for {path}")
        frame = pd.DataFrame(records).sample(frac=1, random_state=seed).reset_index(drop=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(output, index=False)
        print(f"Saved {len(frame)} examples to {output}")


def main(
    data_path: str, output_path: str, candidate_data_path: str = None,
    max_search_rounds: int = 2, include_explanation: bool = False,
    keep_empty_spans: bool = False, max_samples: int = 0, seed: int = 114514,
    max_prompt_length: int = 0,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH, prompt_type: str = 'inst',
    think_tag: str = 'think', randomize_search_rounds: bool = False,
    samples_per_candidate: int = 0,
    include_confidence: bool = False,
):
    """Build RL data from predictions; filter complete prompts without truncation.

    samples_per_candidate=0 keeps all supplied spans in one record. Positive m emits
    exactly m nonempty nested confidence-threshold variants per retained candidate,
    cycling combinations when fewer than m exist. Tied confidences stay together.
    max_samples caps source candidates before expansion. If any selected prompt
    exceeds max_prompt_length, its entire candidate group is dropped. Empty inputs
    are repeated m times only when keep_empty_spans=True. include_confidence
    exposes original detector probabilities in the prompt, never the threshold.
    """
    return _prepare(**locals())


def annotation(
    data_path: str, output_path: str, candidate_data_path: str = None,
    max_search_rounds: int = 2, keep_empty_spans: bool = False,
    max_samples: int = 0, seed: int = 114514, max_prompt_length: int = 0,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH, prompt_type: str = 'inst',
    think_tag: str = 'think', randomize_search_rounds: bool = False,
    severity: str = 'major',
):
    """Build RL data from */final.jsonl using source-anchored annotations.

    Explanations remain outside prompts. Empty spans are handled after removing
    annotations outside severity (major, minor or all) and unanchored spans.
    Candidate Parquet paths can be inferred
    from a .error_annotations directory, or supplied with candidate_data_path.
    """
    return _prepare(**locals(), input_type="annotation")


def run_cli(prediction_entry=main, annotation_entry=annotation):
    """Expose Fire subcommands while preserving legacy flag/positional calls."""
    import fire

    entries = {"main": prediction_entry, "prediction": prediction_entry, "annotation": annotation_entry}
    fire.Fire(entries if len(sys.argv) > 1 and sys.argv[1] in entries else prediction_entry)


if __name__ == "__main__":
    run_cli()
