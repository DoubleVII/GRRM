"""Build in-memory search post-edit records shared by training and inference.

This module has no file I/O and depends only on inference prompts and utils.
"""

import json
import math
import random
from collections import Counter
from copy import deepcopy

from inference.inst_search_post_edit_prompts import PROMPT_VERSION, build_messages
from utils.candidate_error_protocol import SOURCE_KEYS, identity, locate
from utils.search_post_edit_protocol import TOOL_SCHEMA, validate_budget, resolve_format


def prompt_token_count(tokenizer, messages, span_count, max_search_rounds, *, backend='inst'):
    schema = deepcopy(TOOL_SCHEMA)
    # Match TranslationSearchTool's Pydantic serialization used by the agent loop.
    schema["function"]["strict"] = False
    schema["function"]["parameters"]["properties"]["queries"]["maxItems"] = max(1, span_count)
    options = {}
    if backend == 'fit':
        from inference.run_search_post_edit import build_tools
        tools = build_tools(span_count, max_search_rounds)
        options['enable_thinking'] = True
    else:
        tools = [schema] if span_count and max_search_rounds else []
    return len(
        tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            **options,
        )
    )


def optional_text(value, field):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be text or null")
    return value


def build_records(
    rows,
    originals=None,
    *,
    max_search_rounds=2,
    include_explanation=True,
    keep_empty_spans=False,
    confidence_threshold=None,
    max_samples=0,
    prediction_path="",
    seen_ids=None,
    max_prompt_length=0,
    tokenizer=None,
    backend="inst",
    think_tag="think",
    randomize_search_rounds=False,
    seed=114514,
):
    if backend == "oss":
        from inference.oss_search_post_edit_prompts import PROMPT_VERSION as version, build_messages as builder
    elif backend == "inst":
        version, builder = PROMPT_VERSION, build_messages
    elif backend == 'fit':
        from inference.run_search_post_edit import PROMPT_VERSION as version, build_messages as builder
        resolve_format(prompt_type=backend, think_tag=think_tag)
    else:
        raise ValueError("Unknown backend")
    validate_budget(max_search_rounds)
    if type(randomize_search_rounds) is not bool:
        raise ValueError('randomize_search_rounds must be a boolean')
    if randomize_search_rounds:
        # Match inference budget validation and sampling without changing global RNG.
        sample_search_budgets([], max_search_rounds, seed=seed)
    budget_rng = random.Random(seed) if randomize_search_rounds else None
    if type(max_prompt_length) is not int or max_prompt_length < 0:
        raise ValueError("max_prompt_length must be a nonnegative integer; 0 disables filtering")
    if max_prompt_length and tokenizer is None:
        raise ValueError("tokenizer is required when max_prompt_length is enabled")
    if confidence_threshold is not None and (
        type(confidence_threshold) not in (int, float)
        or not math.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1.000001
    ):
        raise ValueError("confidence_threshold must be finite and within [0, 1.000001], or None")
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError("max_samples must be a nonnegative integer")
    if type(include_explanation) is not bool or type(keep_empty_spans) is not bool:
        raise ValueError("include_explanation and keep_empty_spans must be booleans")
    seen_ids = set() if seen_ids is None else seen_ids
    records, counts = [], Counter()
    for row in rows:
        counts["total"] += 1
        item = row.get("item")
        if (
            not isinstance(item, dict)
            or any(
                not isinstance(item.get(k), str) or not item[k].strip()
                for k in (*SOURCE_KEYS, "data_id", "candidate_model")
            )
            or any(type(item.get(k)) is not int or item[k] < 0 for k in ("row_id", "candidate_index"))
        ):
            counts["invalid_item"] += 1
            continue
        key = identity(item)
        if row.get("id") != key:
            counts["invalid_identity"] += 1
            continue
        if key in seen_ids:
            raise ValueError(f"Duplicate candidate identity: {key}")
        seen_ids.add(key)
        if row.get("status") != "ok":
            counts["not_ok"] += 1
            continue
        result = row.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("spans"), list):
            counts["invalid_result"] += 1
            continue
        spans = []
        try:
            for span in result["spans"]:
                if not isinstance(span, dict):
                    raise ValueError("invalid span")
                anchored = locate(span, "source", item["src_text"])
                if anchored["source_span"] is None:
                    raise ValueError("span must have a source anchor")
                explanation = optional_text(span.get("explanation"), "explanation")
                if confidence_threshold is not None:
                    confidence = span.get("confidence")
                    if (
                        type(confidence) not in (int, float)
                        or not math.isfinite(confidence)
                        or not 0 <= confidence <= 1
                    ):
                        raise ValueError(
                            "confidence filtering requires a probability in [0, 1] on every span"
                        )
                spans.append({**anchored, "explanation": explanation})
        except (ValueError, TypeError, KeyError):
            counts["invalid_spans"] += 1
            continue
        counts["spans_before_filter"] += len(spans)
        if confidence_threshold is not None:
            spans = [
                anchored
                for anchored, raw in zip(spans, result["spans"], strict=True)
                if raw["confidence"] >= confidence_threshold
            ]
        counts["spans_after_filter"] += len(spans)
        counts["spans_filtered_confidence"] += len(result["spans"]) - len(spans)
        if result["spans"] and not spans:
            counts["emptied_by_confidence"] += 1
        # Keep/drop empty examples AFTER confidence filtering.
        if not spans and not keep_empty_spans:
            counts["empty_spans"] += 1
            continue
        budget = budget_rng.randint(1, max_search_rounds) if budget_rng is not None else max_search_rounds
        messages = builder(
            item, spans, max_search_rounds=budget, include_explanation=include_explanation
        )
        token_count = None
        if max_prompt_length:
            token_count = prompt_token_count(tokenizer, messages, len(spans), budget, backend=backend)
            if token_count > max_prompt_length:
                counts["overlong_prompt"] += 1
                continue
        if max_samples and len(records) >= max_samples:
            counts["over_sample_limit"] += 1
            continue
        original = originals.get(key) if originals is not None else item
        if original is None:
            raise ValueError(f"Missing original candidate for {key}")
        if any(original.get(field) != item[field] for field in SOURCE_KEYS):
            raise ValueError(f"Original/prediction text mismatch for {key}")
        ref = original.get("ref_text", original.get("trg_text"))
        if not isinstance(ref, str) or not ref.strip():
            raise ValueError(f"Missing reference translation for {key}")
        comment = optional_text(original.get("comment"), "comment")
        extra = {
            field: item[field]
            for field in (*SOURCE_KEYS, "data_id", "row_id", "candidate_model", "candidate_index")
        }
        extra.update(
            id=key,
            task=f"{backend}_search_post_edit",
            prompt_version=version,
            ref_text=ref,
            comment=comment,
            prediction_path=str(prediction_path),
            spans=json.dumps(spans, ensure_ascii=False, allow_nan=False),
            predicted_spans=json.dumps(result["spans"], ensure_ascii=False, allow_nan=False),
            span_count=len(spans),
            confidence_threshold=confidence_threshold,
            span_count_before_filter=len(result["spans"]),
            max_search_rounds=budget,
            include_explanation=include_explanation,
            item_metadata=json.dumps(item, ensure_ascii=False, allow_nan=False),
        )
        if max_prompt_length:
            extra.update(
                prompt_token_count=token_count,
                max_prompt_length=max_prompt_length,
                tokenizer_path=str(getattr(tokenizer, "name_or_path", "")),
            )
        if backend == 'fit':
            extra.update(prompt_type='fit', think_tag=think_tag)
        if randomize_search_rounds:
            extra.update(max_search_rounds_upper_bound=max_search_rounds, search_budget_seed=seed)
        records.append(
            dict(
                data_source=f"{backend}_search_post_edit",
                ability="translation_post_edit",
                agent_name="search_post_edit_agent",
                prompt=messages,
                reward_model={"style": "rule", "ground_truth": ref},
                extra_info=extra,
            )
        )
        counts["saved"] += 1
        counts["saved_nonempty" if spans else "saved_empty"] += 1
    return records, counts


def sample_search_budgets(records, max_search_rounds, *, seed=114514):
    """Return copies with deterministic uniform budgets in [1, max_search_rounds].

    Sampling follows input order and leaves the global random state untouched.
    Only the budget field in the prepared user payload is changed.
    """
    validate_budget(max_search_rounds)
    if max_search_rounds < 1:
        raise ValueError("max_search_rounds must be positive when randomizing search budgets")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    sampled = deepcopy(records)
    for record in sampled:
        budget = rng.randint(1, max_search_rounds)
        extra = record["extra_info"]
        extra.update(max_search_rounds=budget, max_search_rounds_upper_bound=max_search_rounds,
                     search_budget_seed=seed)
        for message in record["prompt"]:
            if message.get("role") == "user":
                payload = json.loads(message["content"])
                payload["max_search_rounds"] = budget
                message["content"] = json.dumps(payload, ensure_ascii=False, allow_nan=False)
                break
        else:
            raise ValueError("Prepared search post-edit prompt must contain a user message")
    return sampled


def records_from_failed_results(results, *, backend="inst"):
    """Rebuild initial prompts from saved metadata, preserving filtered spans and budgets."""
    if backend == "oss":
        from inference.oss_search_post_edit_prompts import build_messages as builder
    elif backend == "fit":
        from inference.run_search_post_edit import build_messages as builder
    elif backend == "inst":
        builder = build_messages
    else:
        raise ValueError("Unknown backend")
    from utils.hard_protocol import normalize_bool

    records, seen = [], set()
    for result in results:
        key = result.get("id")
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Saved results must have unique nonempty IDs")
        seen.add(key)
        if result.get("status") not in ("ok", "failed"):
            raise ValueError(f"Invalid saved result status for {key}")
        if result["status"] == "ok":
            continue
        extra = deepcopy(result["extra_info"])
        if extra["id"] != key:
            raise ValueError(f"Saved result identity mismatch for {key}")
        spans = extra["spans"]
        if isinstance(spans, str):
            spans = json.loads(spans)
        if len(spans) != extra["span_count"]:
            raise ValueError(f"Saved span_count mismatch for {key}")
        messages = builder(extra, spans, max_search_rounds=extra["max_search_rounds"],
                           include_explanation=normalize_bool(extra.get("include_explanation", False)))
        records.append(dict(prompt=messages, extra_info=extra))
    return records


def merge_retried_results(previous, replacements):
    """Replace failed rows in order, preserving successful rows and prior run histories."""
    expected = {row["id"] for row in previous if row["status"] == "failed"}
    by_id = {row["id"]: row for row in replacements}
    if len(by_id) != len(replacements) or set(by_id) != expected:
        raise ValueError("Retried result identities do not match saved failed samples")
    merged = []
    for row in previous:
        if row["status"] == "ok":
            merged.append(row)
            continue
        updated = dict(by_id[row["id"]])
        updated["previous_runs"] = [*row.get("previous_runs", []),
                                    {k: v for k, v in row.items() if k != "previous_runs"}]
        merged.append(updated)
    return merged
