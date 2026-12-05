"""Score configurable candidate/post-edit fields with GPT-OSS; write JSONL only."""
import sys
import copy
import math
import statistics
from contextlib import ExitStack
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.candidate_error_protocol import identity
from utils.hard_protocol import normalize_bool
from utils.jsonl import write_jsonl
from utils.candidate_error_protocol import write_json
from utils.search_post_edit_cache import TaskCache, score_task
from utils.search_post_edit_eval_io import field, input_files, read_rows, unique_rows, valid_score


def text_value(row, key, *, optional=False):
    value = field(row, key)
    if value is None and '.' not in key:
        value = field(row, 'extra_info.' + key)
    if optional and (value is None or value == ''):
        return ''
    if not isinstance(value, str) or (not optional and not value.strip()):
        raise ValueError(f'Missing or invalid text field {key} for {row.get("id", "candidate")}')
    return value


def prepare_row(row, *, text_key, src_key, src_lang_key, trg_lang_key, ref_key, comment_key, use_reference, config):
    item = dict(row.get('extra_info', row))
    item.pop('prompt', None)
    key = identity(item)
    if row.get('id', key) != key:
        raise ValueError(f'Identity mismatch: {key}')
    item.update(src_text=text_value(row, src_key), src_lang=text_value(row, src_lang_key),
                trg_lang=text_value(row, trg_lang_key), candidate=text_value(row, 'candidate'))
    if use_reference:
        # The standard candidate Parquet calls the reference trg_text.
        effective_ref = ref_key
        if ref_key == 'ref_text' and field(row, ref_key) is None and field(row, 'extra_info.ref_text') is None:
            effective_ref = 'trg_text'
        item['ref_text'] = text_value(row, effective_ref)
    else:
        item['ref_text'] = None
    item['comment'] = text_value(row, comment_key, optional=True) if comment_key else ''
    upstream_status = row.get('status', 'ok')
    if upstream_status not in ('ok', 'failed'):
        raise ValueError(f'Unknown upstream status for {key}: {upstream_status}')
    output = dict(id=key, item=item, config=config.copy(), upstream_status=upstream_status,
                  status='upstream_failed' if upstream_status == 'failed' else 'pending',
                  translation=None, score=None, response=None, thinking=None)
    if 'extra_info' in row:
        output['generation_attempts'] = len(row.get('attempts') or [row])
        output['generation_termination_reason'] = row.get('termination_reason')
    for name in ('search_calls', 'search_rounds', 'total_search_calls', 'total_search_rounds', 'execution_cost', 'cache', 'error'):
        if name in row:
            output[name] = row[name]
    if upstream_status == 'ok':
        output['translation'] = text_value(row, text_key)
    return output


def main(input_file: str, output_path: str, model_path: str = 'gpt-oss-20b',
         text_key: str = 'candidate', src_key: str = 'src_text', src_lang_key: str = 'src_lang',
         trg_lang_key: str = 'trg_lang', ref_key: str = 'ref_text', comment_key: str = 'comment',
         use_reference: bool = True, temperature: float = 0.4, top_p: float = 0.7,
         retry: int = 6, vllm_kwargs: dict | None = None,
         base_url: str | None = None, workers: int = 16, timeout: float = 300,
         trust_env: bool = False, reasoning_effort: str = 'medium', max_tokens: int = 8192,
         model_name: str | None = None, runs: int = 4, cache_dir: str | None = None,
         cache_namespace: str = 'default',
         plan_only: bool = False):
    """Top-level default fields also resolve inside extra_info; explicit dotted paths are exact.

    Submit all pending samples once; online workers bounds concurrent requests.
    base_url selects online inference and never loads local model weights.
    Reuse scores only through cache_dir; missing runs are scored and cached.
    On any scoring failure, save JSONL with failed rows and raise. Upstream post-edit
    failures are preserved as upstream_failed and are not submitted to the scorer.
    """
    if type(runs) is not int or runs < 1:
        raise ValueError('runs must be a positive integer')
    if cache_dir and (not isinstance(model_name, str) or not model_name.strip()):
        raise ValueError('cache_dir requires explicit model_name')
    plan_only = normalize_bool(plan_only)
    base_url = base_url or None
    if type(retry) is not int or retry < 0:
        raise ValueError('retry must be nonnegative')
    if type(max_tokens) is not int or max_tokens < 1 or timeout < 0:
        raise ValueError('max_tokens must be positive and timeout nonnegative')
    if base_url is not None and (not base_url.strip() or type(workers) is not int or workers < 1):
        raise ValueError('Online inference requires nonempty base_url and positive workers')
    if base_url is not None and reasoning_effort not in ('low', 'medium', 'high'):
        raise ValueError('reasoning_effort must be low, medium or high')
    if base_url is not None and vllm_kwargs:
        raise ValueError('vllm_kwargs only applies to local inference')
    use_reference = normalize_bool(use_reference)
    source, target = Path(input_file), Path(output_path)
    if source.resolve() == target.resolve() or (source.is_dir() and source.resolve() in target.resolve().parents):
        raise ValueError('output_path must be outside input')
    if source.is_dir():
        files = sorted(source.glob('*.parquet'))
        if not files:
            files = input_files(source, '*/results.jsonl')
        if target.suffix == '.jsonl':
            raise ValueError('Directory input requires directory output')
    else:
        files = input_files(source, '*.parquet')
    from inference.run_oss_SQM import SCORE_PARSER_VERSION
    config = dict(retry_temperature_step=0.1, retry_temperature_cap=1.0, runs=runs, model_name=model_name or model_path, parser_version=SCORE_PARSER_VERSION, schema='oss-sqm-eval-v1', prompt_version='sqm-reference-comment-v1', model_path=model_path,
                  use_reference=use_reference, use_comment=bool(comment_key), temperature=temperature,
                  top_p=top_p, retry=retry, max_tokens=max_tokens, vllm_kwargs=vllm_kwargs or {})
    config['reasoning_effort'] = reasoning_effort
    if base_url is not None:
        config['base_url'] = base_url
    jobs, all_rows = [], []
    for file in files:
        rows = [prepare_row(row, text_key=text_key, src_key=src_key, src_lang_key=src_lang_key,
                trg_lang_key=trg_lang_key, ref_key=ref_key, comment_key=comment_key,
                use_reference=use_reference, config=config) for row in read_rows(file)]
        output = (target / (file.stem if file.suffix == '.parquet' else file.parent.name) / 'scores.jsonl'
                  if source.is_dir() else target)
        jobs.append((rows, output))
        all_rows.extend(rows)
    unique_rows(all_rows)
    pending = [row for row in all_rows if row['status'] == 'pending']
    tasks, owners = {}, {}
    for row in pending:
        row['score_runs'] = [None] * runs
        for run_index in range(runs):
            key, task = score_task(row, run_index, cache_namespace)
            tasks[key] = task
            owners.setdefault(key, []).append((row, run_index))
    with ExitStack() as stack:
        cache = stack.enter_context(TaskCache(cache_dir, 'sqm', cache_namespace)) if cache_dir else None
        hits = cache.get_many(tasks) if cache else {}
        missing = [key for key in tasks if key not in hits]
        audit = dict(samples=len(pending), runs=runs, required_runs=len(pending)*runs,
                     unique_runs=len(tasks), cached_runs=len(hits), pending_runs=len(missing))
        if plan_only:
            write_json(str(target) + '.manifest.json', audit)
            print(audit, flush=True)
            return audit
        cache_writes = {}
        if cache:
            # Flush once on normal completion or while unwinding an exception.
            stack.callback(cache.save_many, cache_writes, str(target))
        values = {key: dict(value['payload'], cache_source=value['source']) for key, value in hits.items()}
        if missing:
            print(f'OSS SQM: {len(pending)} samples × {runs} runs; {len(missing)} pending tasks', flush=True)
            representatives = [owners[key][0][0] for key in missing]
            def completed(index, result):
                key = missing[index]
                value = dict(result, run_index=owners[key][0][1],
                    status='ok' if valid_score(result.get('score')) else 'failed')
                if not valid_score(value.get('score')):
                    value['score'] = None
                values[key] = value
                if cache and value['status'] == 'ok':
                    cache_writes[key] = value
            try:
                from inference import run_oss_SQM as sqm
                model = None if base_url is not None else sqm.init_oss_model(model_path, **(vllm_kwargs or {}))
                online = dict(base_url=base_url, workers=workers, timeout=timeout,
                    trust_env=trust_env, reasoning_effort=reasoning_effort) if base_url is not None else {}
                result = sqm.func_call(
                    [r['item']['src_text'] for r in representatives], [r['translation'] for r in representatives],
                    [r['item']['src_lang'] for r in representatives], [r['item']['trg_lang'] for r in representatives],
                    ref_list=[r['item']['ref_text'] for r in representatives] if use_reference else None,
                    comment_list=[r['item']['comment'] for r in representatives], model=model, model_path=model_path,
                    temperature=temperature, top_p=top_p, retry=retry, max_tokens=max_tokens,
                    result_callback=completed, **online)
                if any(len(result[k]) != len(missing) for k in ('scores', 'response', 'thinking')):
                    raise ValueError('SQM result length mismatch')
                for index, key in enumerate(missing):
                    if key not in values:
                        entry = dict(score=result['scores'][index], response=result['response'][index], thinking=result['thinking'][index])
                        if 'attempts' in result:
                            entry['attempts'] = result['attempts'][index]
                        completed(index, entry)
            except Exception as exc:
                # Retain completed runs for the final cache flush if a request fails.
                for index, key in enumerate(missing):
                    if key not in values:
                        values[key] = dict(run_index=owners[key][0][1], status='failed', score=None,
                            response=None, thinking=None, error=f'{type(exc).__name__}: {exc}')
        for key, pairs in owners.items():
            for row, index in pairs:
                row['score_runs'][index] = copy.deepcopy(values[key])
        for row in pending:
            complete = all(r['status'] == 'ok' and valid_score(r['score']) for r in row['score_runs'])
            row['status'] = 'ok' if complete else 'failed'
            row['score'] = math.fsum(r['score'] for r in row['score_runs']) / runs if complete else None
            row['score_std'] = statistics.pstdev(r['score'] for r in row['score_runs']) if complete else None
            first = row['score_runs'][0]
            row.update(response=first.get('response'), thinking=first.get('thinking'))
            if first.get('attempts') is not None:
                row['attempts'] = first['attempts']
            if not complete:
                row['error'] = '; '.join(r.get('error') or 'SQM returned no valid score' for r in row['score_runs'] if r['status'] != 'ok')
    for rows, output in jobs:
        write_jsonl(output, rows)
        print(f'Saved {len(rows)} score records: {output}', flush=True)
    failed = [r['id'] for r in all_rows if r['status'] == 'failed']
    if failed:
        raise RuntimeError(f'SQM failed for {len(failed)} rows; saved failure records: {failed[:10]}')
    return all_rows


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
