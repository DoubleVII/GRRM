"""Plan and execute cached search post-edit jobs."""
import copy
import json
from contextlib import ExitStack

from inference.inst_search_post_edit_records import merge_retried_results
from inference.search_post_edit import prepare_prompt
from utils.candidate_error_protocol import write_json
from utils.jsonl import write_jsonl
from utils.search_post_edit_cache import TaskCache, generation_config, native_post_edit_task, post_edit_task


def run_native_post_edit_job(records, previous, *, backend, target, model_path, model_name,
                             cache_dir, cache_namespace, plan_only, confidence_threshold, options, run):
    if len({record['extra_info']['id'] for record in records}) != len(records):
        raise ValueError('Duplicate input identities')
    config = generation_config(model_name or model_path, think_tag=None,
        temperature=options['temperature'], top_p=options['top_p'], max_tokens=options['max_tokens'],
        retry=options['retry'], tokenizer_path=options['tokenizer_path'],
        field_token_limits=options['field_token_limits'], max_tool_response_tokens=options['max_tool_response_tokens'],
        compress_url_and_score=options['compress_url_and_score'])
    config['backend'] = backend
    query_options = dict(max_query_chars=options['max_query_chars'], query_style=options['query_style'])
    if backend == 'oss':
        from inference.run_oss_search_post_edit import prepare_records

        effort = options['reasoning_effort']
        if effort not in ('low', 'medium', 'high'):
            raise ValueError('reasoning_effort must be low, medium, or high')
        config['reasoning_effort'] = effort
        records = prepare_records(records, force_search=options['force_search'], **query_options)
    else:
        config['enable_thinking'] = options['enable_thinking']
    prepared = []
    for record in records:
        prompt, extra = prepare_prompt(record, backend=backend, **query_options)
        extra.update(post_edit_model=model_path, post_edit_model_name=model_name or model_path,
                     generation_config=config)
        prepared.append(dict(record, prompt=prompt, extra_info=extra))
    return run_post_edit_jobs([(prepared, previous, target)], target=target, config=config,
        cache_dir=cache_dir, cache_namespace=cache_namespace, plan_only=plan_only,
        confidence_threshold=confidence_threshold, run=run, identify=native_post_edit_task)


def run_post_edit_jobs(jobs, *, target, config, cache_dir, cache_namespace, plan_only,
                       confidence_threshold, run, identify=post_edit_task):
    representatives, tasks = {}, {}
    manifests = []
    for records, _, _ in jobs:
        for record in records:
            key, task = identify(record, config, cache_namespace)
            record['extra_info']['task_key'] = key
            tasks[key] = task
            representatives.setdefault(key, record)
            manifests.append(dict(id=record['extra_info']['id'], task_key=key,
                spans=record['extra_info'].get('spans'), confidence_threshold=confidence_threshold))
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
        resolved = {key: value['payload'] for key, value in hits.items()}

        def completed(index, result):
            key = missing[index]
            resolved[key] = result
            if cache and result['status'] == 'ok':
                cache_writes[key] = dict(result=result, task=tasks[key])

        fresh = run([representatives[k] for k in missing], result_callback=completed) if missing else []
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
