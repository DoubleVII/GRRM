"""Build prompt-only candidate-error RL Parquet from final annotation JSONL files.

Directory input writes one <dataset>.parquet per */final.jsonl; file input writes
one Parquet. No split creation, merging, truncation or annotation-model calls.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
from inference.candidate_error_prompts import build_prediction_prompt
from inference.inst_candidate_error_prompts import build_inst_prompt
from utils.candidate_error_protocol import SOURCE_KEYS, identity, validate
from utils.helpers import validate_think_tag
from utils.jsonl import iter_jsonl_objects as load_annotation_file


def build_records(
    rows,
    *,
    prompt_variant=None,
    prompt_type="sft",
    think_tag="think",
    drop_unanchored_spans=False,
    max_samples=0,
    annotation_path="",
    seen_ids=None,
):
    """Filter invalid labels; keep empty major references and candidate multiplicity."""
    validate_think_tag(think_tag)
    if prompt_type not in ("sft", "inst"):
        raise ValueError("prompt_type must be sft or inst")
    prompt_variant = (
        prompt_variant
        if prompt_variant is not None
        else ("critical_micro" if prompt_type == "inst" else "critical_micro_fit")
    )
    if prompt_type == "inst" and prompt_variant not in (
        "critical_combined_minor",
        "critical_trimmed",
        "critical_micro",
    ):
        raise ValueError("inst prompt_variant must be critical_combined_minor, critical_trimmed or critical_micro")
    builder = build_inst_prompt if prompt_type == "inst" else build_prediction_prompt
    if type(drop_unanchored_spans) is not bool:
        raise ValueError("drop_unanchored_spans must be a boolean")
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError("max_samples must be a nonnegative integer")
    builder(dict(src_text="check", candidate="check", src_lang="en", trg_lang="zh"), prompt_variant, scoring="score10")
    seen_ids = set() if seen_ids is None else seen_ids
    records, counts = [], Counter()
    for row in rows:
        counts["total"] += 1
        item = row.get("item")
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("candidate"), str)
            or any(not isinstance(item.get(k), str) or not item[k].strip() for k in SOURCE_KEYS if k != "candidate")
            or not isinstance(item.get("data_id"), str)
            or not item["data_id"].strip()
            or type(item.get("row_id")) is not int
            or item["row_id"] < 0
            or not isinstance(item.get("candidate_model"), str)
            or not item["candidate_model"].strip()
            or type(item.get("candidate_index")) is not int
            or item["candidate_index"] < 0
        ):
            counts["invalid_item"] += 1
            continue
        candidate_id = identity(item)
        if row.get("id") != candidate_id:
            counts["invalid_identity"] += 1
            continue
        if candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate identity: {candidate_id}")
        seen_ids.add(candidate_id)
        if row.get("status") != "ok":
            counts["not_ok"] += 1
            continue
        parsed = validate(row.get("result"), item, scoring="severity")
        if parsed is None:
            counts["invalid_annotation"] += 1
            continue
        unanchored = [span for span in parsed["spans"] if span["source_span"] is None]
        minor = [span for span in parsed["spans"] if span["severity"] == "minor"]
        counts["unanchored_spans"] += len(unanchored)
        counts["minor_spans"] += len(minor)
        if unanchored and drop_unanchored_spans:
            counts["dropped_unanchored_rows"] += 1
            continue
        gold = [span for span in parsed["spans"] if span["source_span"] is not None and span["severity"] == "major"]
        if max_samples and len(records) >= max_samples:
            counts["over_sample_limit"] += 1
            continue
        extra_info = {
            key: item[key] for key in (*SOURCE_KEYS, "data_id", "row_id", "candidate_model", "candidate_index")
        }
        # Serialize optional heterogeneous metadata to avoid null-only Arrow struct schemas.
        extra_info.update(
            id=candidate_id,
            task="candidate_error_prediction",
            prompt_variant=prompt_variant,
            prompt_type=prompt_type,
            response_format="candidate_relaxed",
            think_tag=think_tag,
            scoring="score10",
            annotation_path=str(annotation_path),
            drop_unanchored_spans=drop_unanchored_spans,
            minor_spans=json.dumps(minor, ensure_ascii=False, allow_nan=False),
            unanchored_spans=json.dumps(unanchored, ensure_ascii=False, allow_nan=False),
            minor_span_count=len(minor),
            unanchored_span_count=len(unanchored),
        )
        records.append(
            dict(
                data_source="candidate_error_prediction",
                ability="candidate_error_prediction",
                prompt=[dict(role="user", content=builder(item, prompt_variant, scoring="score10"))],
                reward_model=dict(
                    style="rule", ground_truth=json.dumps(dict(spans=gold), ensure_ascii=False, allow_nan=False)
                ),
                extra_info=extra_info,
            )
        )
        counts["saved"] += 1
        counts["nonempty_reference" if gold else "empty_reference"] += 1
    return records, counts


def main(
    data_path: str,
    output_path: str,
    prompt_variant: str = None,
    think_tag: str = "think",
    drop_unanchored_spans: bool = False,
    max_samples: int = 0,
    seed: int = 114514,
    prompt_type: str = "sft",
):
    """max_samples limits retained rows per dataset before deterministic shuffling."""
    source, destination = Path(data_path), Path(output_path)
    if source.is_dir():
        files = sorted(source.glob("*/final.jsonl"))
        if not files:
            raise ValueError("No */final.jsonl files found")
        if destination.suffix == ".parquet" or (destination.exists() and not destination.is_dir()):
            raise ValueError("Directory input requires an output directory")
        pairs = [(path, destination / (path.parent.name + ".parquet")) for path in files]
    else:
        if destination.suffix != ".parquet":
            raise ValueError("File input requires a .parquet output_path")
        pairs = [(source, destination)]
    seen_ids = set()
    for path, output in pairs:
        records, counts = build_records(
            load_annotation_file(path),
            prompt_variant=prompt_variant,
            prompt_type=prompt_type,
            think_tag=think_tag,
            drop_unanchored_spans=drop_unanchored_spans,
            max_samples=max_samples,
            annotation_path=str(path),
            seen_ids=seen_ids,
        )
        print(json.dumps(dict(input=str(path), counts=dict(counts)), ensure_ascii=False, sort_keys=True))
        if not records:
            raise ValueError(f"No valid RL examples remain for {path}")
        frame = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(output, index=False)
        print(f"Saved {len(frame)} candidate_error_prediction RL examples to {output}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
