"""Run fitted search post-edit on frozen span predictions or prepared tasks."""
import json
import copy
from contextlib import ExitStack
import sys
from contextlib import nullcontext
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.run_search_post_edit import predict
from inference.inst_search_post_edit_records import (
    build_records, sample_search_budgets, records_from_failed_results, merge_retried_results,
)
from data.inst_search_post_edit_input import load_originals, original_path
from data.search_post_edit_server import local_model_server
from utils.hard_protocol import normalize_bool
from utils.helpers import validate_think_tag
from utils.jsonl import read_jsonl, write_jsonl
from utils.candidate_error_protocol import write_json
from utils.search_post_edit_cache import TaskCache, generation_config, post_edit_task
from utils.search_post_edit_eval_io import input_files


def main(input_file: str | None = None, output_path: str | None = None,
         model_path: str | None = None, base_url: str | list[str] | None = None,
         candidate_data_path: str | None = None, search_service_url: str = 'http://127.0.0.1:8080',
         workers: int = 8, max_search_rounds: int = 2, include_explanation: bool = False,
         keep_empty_spans: bool = False, max_samples: int = 0, max_tokens: int = 4096,
         temperature: float = 0.6, top_p: float = 1.0, think_tag: str = 'think',
         trust_env: bool = False, timeout: float = 0, vllm_kwargs: dict | None = None,
         serve_port: int = 0, serve_startup_timeout: float = 600,
         serve_log_path: str | None = None, randomize_search_rounds: bool = False,
         seed: int = 114514, retry: int = 0, confidence_threshold: float | None = None,
         retry_failed_from: str | None = None, max_response_chars: int | None = None,
         tokenizer_path: str | None = None, field_token_limits: dict | None = None,
         max_tool_response_tokens: int = 8192, compress_url_and_score: bool = True,
         model_name: str | None = None, cache_dir: str | None = None,
         cache_namespace: str = "default", plan_only: bool = False,
         include_confidence: bool = False, max_query_chars: int | None = None,
         query_style: str | None = None):
    """Run fitted post-editing. Query style defaults to Google for new inputs."""
    from utils.search_post_edit_protocol import (
        DEFAULT_MAX_QUERY_CHARS, DEFAULT_QUERY_STYLE, evidence_config, validate_max_query_chars, validate_query_style,
    )

    if max_query_chars is not None:
        validate_max_query_chars(max_query_chars)
    if query_style is not None:
        validate_query_style(query_style)
    if max_response_chars is not None:
        raise ValueError("max_response_chars was removed; use field_token_limits and max_tool_response_tokens")
    evidence_config(dict(field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        compress_url_and_score=normalize_bool(compress_url_and_score)))
    if not output_path or not model_path or not (input_file or retry_failed_from):
        raise ValueError('Provide output_path, model_path and input_file or retry_failed_from')
    if workers < 1 or timeout < 0 or max_samples < 0 or max_tokens < 1 or type(retry) is not int or retry < 0:
        raise ValueError('Invalid workers, timeout, sample/token limit or retry')
    if cache_dir and not model_name:
        raise ValueError("cache_dir requires explicit model_name")
    compress_url_and_score = normalize_bool(compress_url_and_score)
    config = generation_config(model_name or model_path, temperature=temperature, top_p=top_p,
        max_tokens=max_tokens, retry=retry, think_tag=think_tag, tokenizer_path=tokenizer_path or model_name or model_path,
        field_token_limits=field_token_limits, max_tool_response_tokens=max_tool_response_tokens,
        compress_url_and_score=compress_url_and_score)
    plan_only = normalize_bool(plan_only)
    validate_think_tag(think_tag)
    randomize_search_rounds = normalize_bool(randomize_search_rounds)
    base_url = base_url or None
    source, target = Path(retry_failed_from or input_file), Path(output_path)
    if source.resolve() == target.resolve() or (source.is_dir() and source.resolve() in target.resolve().parents):
        raise ValueError('output_path must be outside input')
    if source.is_dir() and target.suffix == '.jsonl':
        raise ValueError('Directory input requires directory output')
    files = input_files(source, '*/results.jsonl' if retry_failed_from else '*/predictions.jsonl')
    jobs = []
    for file in files:
        previous = None
        if retry_failed_from:
            previous = read_jsonl(file)
            records = records_from_failed_results(previous, backend='fit')
        elif file.suffix == '.parquet':
            import pandas as pd
            if confidence_threshold is not None:
                raise ValueError('confidence_threshold applies to prediction JSONL')
            records = pd.read_parquet(file).to_dict('records')
            for record in records:
                record['prompt'] = list(record['prompt'])
            if max_samples:
                records = records[:max_samples]
        else:
            predictions = read_jsonl(file)
            records, counts = build_records(predictions,
                load_originals(original_path(file, candidate_data_path)), backend='fit', think_tag=think_tag,
                max_search_rounds=max_search_rounds, include_explanation=normalize_bool(include_explanation),
                include_confidence=normalize_bool(include_confidence),
                keep_empty_spans=normalize_bool(keep_empty_spans), confidence_threshold=confidence_threshold,
                max_samples=max_samples, prediction_path=str(file))
            provenance = {row['id']: row.get('config', {}) for row in predictions}
            for record in records:
                extra = record['extra_info']
                extra['span_prediction_config'] = provenance[extra['id']]
                extra['span_prediction_model'] = provenance[extra['id']].get('model_path')
            print(json.dumps(dict(dataset=file.parent.name, **counts)))
        if randomize_search_rounds and previous is None:
            records = sample_search_budgets(records, max_search_rounds, seed=seed)
        for record in records:
            extra = record['extra_info']
            if previous is not None and extra.get('think_tag', think_tag) != think_tag:
                raise ValueError('Retry think_tag must match saved results')
            extra['post_edit_model'] = model_path
            extra['post_edit_model_name'] = model_name or model_path
            extra['generation_config'] = config
            if max_query_chars is not None:
                extra['max_query_chars'] = max_query_chars
            else:
                extra.setdefault('max_query_chars', DEFAULT_MAX_QUERY_CHARS)
            if query_style is not None:
                extra['query_style'] = query_style
            else:
                extra.setdefault('query_style', DEFAULT_QUERY_STYLE)
        output = target / file.parent.name / 'results.jsonl' if source.is_dir() else target
        jobs.append((records, previous, output))
    representatives, tasks = {}, {}
    manifests = []
    for records, _, _ in jobs:
        for record in records:
            key, task = post_edit_task(record, config, cache_namespace)
            record['extra_info']['task_key'] = key
            tasks[key] = task
            representatives.setdefault(key, record)
            manifests.append(dict(id=record['extra_info']['id'], task_key=key,
                spans=record['extra_info']['spans'], confidence_threshold=confidence_threshold))
    saved = []
    with ExitStack() as stack:
        cache = stack.enter_context(TaskCache(cache_dir, 'post_edit', cache_namespace)) if cache_dir else None
        hits = cache.get_many(tasks) if cache else {}
        missing = [key for key in tasks if key not in hits]
        audit = dict(tasks=len(manifests), unique_tasks=len(tasks), cached_unique_tasks=len(hits),
            new_unique_tasks=len(missing), within_run_duplicates=len(manifests)-len(tasks),
            namespace=cache_namespace, config=config, manifest=manifests)
        write_json(str(target) + '.manifest.json', audit)
        print(json.dumps({k: v for k, v in audit.items() if k not in ('manifest', 'config')}), flush=True)
        if plan_only:
            return audit
        cache_writes = {}
        if cache:
            # Flush once on normal completion or while unwinding an exception.
            stack.callback(cache.save_many, cache_writes, str(target))
        server = nullcontext(base_url) if base_url is not None or not missing else local_model_server(
            model_path, vllm_kwargs=vllm_kwargs, port=serve_port, startup_timeout=serve_startup_timeout,
            log_path=serve_log_path or str(target) + '.serve.log')
        resolved = {key: value['payload'] for key, value in hits.items()}
        def completed(index, result):
            key = missing[index]
            resolved[key] = result
            if cache and result['status'] == 'ok':
                cache_writes[key] = dict(result=result, task=tasks[key])
        with server as endpoint:
            fresh = predict([representatives[k] for k in missing], model_path, base_url=endpoint, workers=workers,
                search_service_url=search_service_url, timeout=timeout, trust_env=normalize_bool(trust_env),
                max_tokens=max_tokens, temperature=temperature, top_p=top_p, think_tag=think_tag,
                tokenizer_path=tokenizer_path, field_token_limits=field_token_limits,
                max_tool_response_tokens=max_tool_response_tokens, compress_url_and_score=compress_url_and_score,
                retry=retry, result_callback=completed) if missing else []
        # Callbacks collect successes; this pass also supports simple mock predictors.
        for index, result in enumerate(fresh):
            key = missing[index]
            if key not in resolved:
                completed(index, result)
        charged = set()
        for records, previous, output in jobs:
            result = []
            for record in records:
                key = record['extra_info']['task_key']
                entry = resolved[key]
                current = copy.deepcopy(entry['result'] if key in hits else entry)
                current.update(id=record['extra_info']['id'], extra_info=copy.deepcopy(record['extra_info']))
                is_new = key not in hits and key not in charged
                current['cache'] = dict(key=key, namespace=cache_namespace,
                    hit=key in hits, deduplicated=key in charged,
                    source=hits[key]['source'] if key in hits else str(target))
                current['execution_cost'] = dict(new_generation_tasks=int(is_new),
                    new_search_calls=current.get('total_search_calls', current.get('search_calls', 0)) if is_new else 0,
                    new_search_rounds=current.get('total_search_rounds', current.get('search_rounds', 0)) if is_new else 0)
                charged.add(key)
                result.append(current)
            if previous is not None:
                result = merge_retried_results(previous, result)
            write_jsonl(output, result)
            saved.extend(result)

    return saved


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
