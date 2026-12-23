# ruff: noqa: E402
"""GPT-OSS search post-edit prediction over prepared Parquet or span JSONL."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.search_post_edit_cache import run_native_post_edit_job
from inference.run_oss_search_post_edit import predict


def main(
    input_file: str | None = None,
    output_path: str | None = None,
    model_path: str | None = None,
    base_url: str | list[str] | None = None,
    candidate_data_path: str = None,
    search_service_url: str = "http://127.0.0.1:8080",
    workers: int = 8,
    max_search_rounds: int = 2,
    include_explanation: bool = False,
    include_confidence: bool = False,
    keep_empty_spans: bool = False,
    max_samples: int = 0,
    max_tokens: int = 4096,
    temperature: float = 0.6,
    top_p: float = 1.0,
    reasoning_effort: str = "medium",
    trust_env: bool = False,
    timeout: float = 0,
    vllm_kwargs: dict | None = None,
    serve_port: int = 0,
    serve_startup_timeout: float = 600,
    serve_log_path: str | None = None,
    randomize_search_rounds: bool = False,
    seed: int = 114514,
    retry: int = 0,
    confidence_threshold: float | None = None,
    retry_failed_from: str | None = None,
    tokenizer_path: str | None = None,
    field_token_limits: dict | None = None,
    max_tool_response_tokens: int = 8192,
    compress_url_and_score: bool = True,
    max_response_chars: int | None = None,
    force_search: bool | None = None,
    max_query_chars: int | None = None,
    query_style: str | None = None,
    model_name: str | None = None,
    cache_dir: str | None = None,
    cache_namespace: str = "default",
    plan_only: bool = False,
):
    """Run HTTP inference; omitted base_url starts and stops a local vLLM server.

    retry_failed_from reruns saved failures and merges results, preserving sampled budgets.
    force_search enables the mandatory-search prompt for nonempty spans with a positive budget.
    Omit it to reuse saved settings or use optional search for new records.
    max_query_chars overrides the saved query limit (200 Unicode characters for new records).
    query_style selects google (default for new records) or natural.
    Span JSONL uses result.spans. Validate annotation input options before running inference.
    confidence_threshold filters JSONL spans before empty-span and sample limits.
    randomize_search_rounds samples each budget from [1, max_search_rounds] using seed.
    vllm_kwargs configures the managed server. serve_port=0 selects a free port.
    serve_startup_timeout limits startup; serve_log_path defaults to output_path + '.serve.log'.
    cache_dir reuses successful results within cache_namespace and requires model_name.
    plan_only writes the task manifest without running inference.
    """
    from data.inst_search_post_edit_input import (
        load_originals,
        original_path,
    )
    from inference.inst_search_post_edit_records import (
        build_records, sample_search_budgets, records_from_failed_results, merge_retried_results,
    )
    from data.search_post_edit_server import local_model_server
    from utils.jsonl import iter_jsonl_objects, write_jsonl
    from utils.hard_protocol import normalize_bool

    from utils.search_post_edit_protocol import evidence_config, validate_max_query_chars, validate_query_style

    if max_query_chars is not None:
        validate_max_query_chars(max_query_chars)
    if query_style is not None:
        validate_query_style(query_style)
    if force_search is not None:
        force_search = normalize_bool(force_search)
    if max_response_chars is not None:
        raise ValueError("max_response_chars was removed; use field_token_limits and max_tool_response_tokens")
    evidence_config(dict(field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        compress_url_and_score=normalize_bool(compress_url_and_score)))
    if not output_path or not model_path:
        raise ValueError("output_path and model_path must be provided")
    if not retry_failed_from and not input_file:
        raise ValueError("Provide input_file or retry_failed_from")
    if retry_failed_from and Path(retry_failed_from).resolve() == Path(output_path).resolve():
        raise ValueError("output_path must differ from retry_failed_from to preserve the original results")
    if type(retry) is not int or retry < 0:
        raise ValueError("retry must be a nonnegative integer")
    if max_samples < 0 or max_tokens < 1:
        raise ValueError("max_samples must be nonnegative and max_tokens must be positive")
    if cache_dir and not model_name:
        raise ValueError("cache_dir requires explicit model_name")
    plan_only = normalize_bool(plan_only)
    previous = None
    if retry_failed_from:
        from utils.jsonl import read_jsonl

        previous = read_jsonl(retry_failed_from)
        records = records_from_failed_results(previous, backend="oss")
        print(json.dumps({"saved_total": len(previous), "retry_failed": len(records)}, ensure_ascii=False))
    else:
        randomize_search_rounds = normalize_bool(randomize_search_rounds)
        if randomize_search_rounds:
            # Validate before reading files or starting a model server, even for empty input.
            sample_search_budgets([], max_search_rounds, seed=seed)
        path = Path(input_file)
        if path.suffix == ".parquet":
            if confidence_threshold is not None:
                raise ValueError(
                    "confidence_threshold applies to prediction JSONL; "
                    "filter spans when preparing Parquet, or use JSONL input"
                )
            records = pd.read_parquet(path).to_dict("records")
            for record in records:
                record["prompt"] = list(record["prompt"])
            if max_samples:
                records = records[:max_samples]
        else:
            records, counts = build_records(
                iter_jsonl_objects(path),
                load_originals(original_path(path, candidate_data_path)),
                max_search_rounds=max_search_rounds,
                include_explanation=normalize_bool(include_explanation),
                include_confidence=normalize_bool(include_confidence),
                keep_empty_spans=normalize_bool(keep_empty_spans),
                confidence_threshold=confidence_threshold,
                max_samples=max_samples,
                prediction_path=str(path),
                backend="oss",
            )
            print(json.dumps(dict(counts), ensure_ascii=False))
        if randomize_search_rounds:
            records = sample_search_budgets(records, max_search_rounds, seed=seed)
    if workers < 1 or timeout < 0:
        raise ValueError("workers must be positive and timeout must be nonnegative")
    options = dict(
        retry=retry,
        tokenizer_path=tokenizer_path, field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        compress_url_and_score=normalize_bool(compress_url_and_score),
        max_response_chars=max_response_chars,
        search_service_url=search_service_url,
        workers=workers,
        timeout=timeout,
        trust_env=normalize_bool(trust_env),
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        reasoning_effort=reasoning_effort,
        force_search=force_search,
        max_query_chars=max_query_chars,
        query_style=query_style,
    )

    def run(records, **callbacks):
        server = (
            nullcontext(base_url) if base_url is not None or not records else
            local_model_server(
                model_path, vllm_kwargs=vllm_kwargs, port=serve_port, backend="oss",
                startup_timeout=serve_startup_timeout,
                log_path=serve_log_path or str(output_path) + ".serve.log",
            )
        )
        with server as endpoint:
            return predict(records, model_path, base_url=endpoint, **options, **callbacks)

    if cache_dir or plan_only:
        result = run_native_post_edit_job(records, previous, backend="oss",
            target=output_path, model_path=model_path, model_name=model_name, cache_dir=cache_dir,
            cache_namespace=cache_namespace, plan_only=plan_only,
            confidence_threshold=confidence_threshold, options=options, run=run)
        if plan_only:
            return result
    else:
        result = run(records)
        if previous is not None:
            result = merge_retried_results(previous, result)
        write_jsonl(output_path, result)
    print(
        json.dumps(
            {
                "total": len(result),
                "ok": sum(r["status"] == "ok" for r in result),
                "search_calls": sum(r["search_calls"] for r in result),
            },
            ensure_ascii=False,
        )
    )

    return result


if __name__ == "__main__":
    import fire

    fire.Fire(main, serialize=lambda result: None)
