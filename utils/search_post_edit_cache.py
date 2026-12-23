"""Successful task caches with lock-free reads and short, atomic result writes."""
import copy
import fcntl
import json
import math
from pathlib import Path

from utils.candidate_error_protocol import digest, write_json
from utils.search_post_edit_eval_io import valid_score


class TaskCache:
    def __init__(self, directory, kind, namespace='default'):
        self.root = Path(directory) / digest(namespace)
        self.namespace = namespace
        self.kind = kind

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def path(self, key):
        return self.root / key[:2] / (key + '.json')

    def get(self, key):
        path = self.path(key)
        if not path.exists():
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if value.get('key') != key or value.get('namespace') != self.namespace:
            raise ValueError(f'Invalid cache entry: {path}')
        payload = value.get('payload')
        if not isinstance(payload, dict):
            raise ValueError(f'Invalid cache payload: {path}')
        if self.kind == 'post_edit' and (payload.get('result', {}).get('status') != 'ok'
                or not isinstance(payload.get('result', {}).get('translation'), str)
                or not payload['result']['translation'].strip()):
            raise ValueError(f'Invalid successful generation cache: {path}')
        if self.kind == 'sqm' and (payload.get('status') != 'ok' or not valid_score(payload.get('score'))):
            raise ValueError(f'Invalid successful SQM cache: {path}')
        return value

    def get_many(self, keys):
        """Read a snapshot without locking or reserving missing tasks."""
        return {key: value for key in keys if (value := self.get(key)) is not None}

    def reserve(self, keys):
        """Compatibility alias; missing tasks are no longer reserved."""
        return self.get_many(keys)

    def save(self, key, payload, source):
        """Immediately save one entry, keeping the first success."""
        self.save_many({key: payload}, source)

    def save_many(self, entries, source):
        """Recheck and write a batch under one lock, keeping first successes.

        Lock the read and write together so concurrent completions cannot
        overwrite each other. Use a fresh descriptor per call, including when
        callbacks run concurrently in threads. Retain the existing lock path
        to coordinate with older processes using this cache.
        """
        if not entries:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / '.reservation.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                for key, payload in entries.items():
                    if self.get(key) is None:
                        write_json(self.path(key), dict(key=key, namespace=self.namespace, payload=payload, source=source))
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


def generation_config(model_name, *, temperature, top_p, max_tokens, retry,
                      think_tag, max_response_chars=None, tokenizer_path=None, field_token_limits=None,
                      max_tool_response_tokens=8192, compress_url_and_score=True,
                      retry_temperature_step=0.1, retry_temperature_cap=1.0):
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError('An explicit model_name is required for caching')
    from utils.search_post_edit_protocol import EVIDENCE_POLICY_VERSION, evidence_config

    if max_response_chars is not None:
        raise ValueError("max_response_chars was removed; use field_token_limits and max_tool_response_tokens")
    evidence = evidence_config(dict(field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens, compress_url_and_score=compress_url_and_score))
    return dict(model_name=model_name, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, retry=retry, think_tag=think_tag,
                evidence_policy_version=EVIDENCE_POLICY_VERSION, tokenizer_path=tokenizer_path or model_name,
                **evidence, retry_temperature_step=retry_temperature_step,
                retry_temperature_cap=retry_temperature_cap)



def post_edit_task(record, config, namespace='default'):
    from inference.run_search_post_edit import prepare_records, build_tools, PROMPT_VERSION
    prepared = prepare_records([record], think_tag=config['think_tag'])[0]
    extra = prepared['extra_info']
    task = dict(schema='post-edit-cache-v1', namespace=namespace, config=config,
        prompt=prepared['prompt'], tools=build_tools(extra['span_count'], extra['max_search_rounds'],
                                                    max_query_chars=extra['max_query_chars']),
        prompt_version=PROMPT_VERSION)
    return digest(task), task


def native_post_edit_task(record, config, namespace='default'):
    from inference.inst_search_post_edit_prompts import PROMPT_VERSION as inst_prompt_version
    from utils.search_post_edit_protocol import query_tool_schema

    extra = record['extra_info']
    span_count, budget = extra['span_count'], extra['max_search_rounds']
    limit = extra['max_query_chars']
    tools = [query_tool_schema(span_count, limit)] if span_count and budget else []
    version = extra['prompt_version'] if config['backend'] == 'oss' else inst_prompt_version
    task = dict(schema='post-edit-cache-v1', namespace=namespace, config=config,
        prompt=record['prompt'], tools=tools, prompt_version=version,
        max_search_rounds=budget, span_count=span_count, max_query_chars=limit, query_style=extra['query_style'])
    return digest(task), task


def scoring_config(config):
    """Judge identity excludes deployment paths/URLs; Model Name is authoritative."""
    value = copy.deepcopy(config)
    value['model_name'] = value.get('model_name') or value.get('model_path')
    for name in ('model_path', 'base_url', 'vllm_kwargs'):
        value.pop(name, None)
    value.setdefault('runs', 1)
    value.setdefault('retry_temperature_step', 0.1)
    value.setdefault('retry_temperature_cap', 1.0)
    return value


def score_task(row, run_index, namespace='default'):
    config = scoring_config(row['config'])
    config.pop('runs', None)
    item = row['item']
    from inference.run_oss_SQM import get_prompt
    prompt = get_prompt(item['src_lang'], item['trg_lang'], item['src_text'], row['translation'],
                        item.get('ref_text'), item.get('comment', ''))
    task = dict(prompt=prompt, schema='sqm-cache-v1', namespace=namespace, config=config,
        src_text=item['src_text'], translation=row['translation'], src_lang=item['src_lang'],
        trg_lang=item['trg_lang'], ref_text=item.get('ref_text'), comment=item.get('comment', ''),
        run_index=run_index)
    return digest(task), task


def score_values(row):
    """Validate all required runs; legacy single scores are exactly one run."""
    runs = row.get('config', {}).get('runs', 1)
    if type(runs) is not int or runs < 1:
        raise ValueError('Invalid SQM runs')
    values = row.get('score_runs')
    if values is None:
        if runs != 1 or not valid_score(row.get('score')):
            raise ValueError('Missing SQM score_runs')
        return [row['score']]
    if (not isinstance(values, list) or len(values) != runs
            or any(r.get('run_index') != i or r.get('status') != 'ok'
                   or not valid_score(r.get('score')) for i, r in enumerate(values))):
        raise ValueError('Incomplete or invalid SQM score_runs')
    scores = [r['score'] for r in values]
    if not valid_score(row.get('score')) or not math.isclose(math.fsum(scores) / runs, row['score'], abs_tol=1e-9):
        raise ValueError('SQM mean does not match score_runs')
    return scores
