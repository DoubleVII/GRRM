"""Successful task caches with process-safe reservations and atomic result writes."""
import copy
import fcntl
import json
import math
from contextlib import ExitStack
from pathlib import Path

from utils.candidate_error_protocol import digest, write_json
from utils.search_post_edit_eval_io import valid_score


class TaskCache:
    def __init__(self, directory, kind, namespace='default'):
        self.root = Path(directory) / digest(namespace)
        self.namespace = namespace
        self.kind = kind
        self.stack = ExitStack()
        self.locks = {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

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

    def reserve(self, keys):
        """Reserve missing tasks under one directory/namespace lock.

        A single lock avoids one open descriptor per run on large datasets.
        Cached reads are lock-free; concurrent writers recheck after acquisition.
        """
        keys = set(keys)
        hits = {key: value for key in keys if (value := self.get(key)) is not None}
        if len(hits) == len(keys):
            return hits
        self.root.mkdir(parents=True, exist_ok=True)
        self.reservation = self.stack.enter_context((self.root / '.reservation.lock').open('a'))
        fcntl.flock(self.reservation, fcntl.LOCK_EX)
        hits = {key: value for key in keys if (value := self.get(key)) is not None}
        self.locks = {key: True for key in keys if key not in hits}
        if not self.locks:
            fcntl.flock(self.reservation, fcntl.LOCK_UN)
        return hits

    def release(self, key):
        self.locks.pop(key, None)
        if not self.locks and hasattr(self, 'reservation'):
            fcntl.flock(self.reservation, fcntl.LOCK_UN)

    def save(self, key, payload, source):
        if key not in self.locks:
            raise ValueError('Cache writes require a reservation')
        try:
            if self.get(key) is None:
                write_json(self.path(key), dict(key=key, namespace=self.namespace, payload=payload, source=source))
        finally:
            self.release(key)


def generation_config(model_name, *, temperature, top_p, max_tokens, retry,
                      think_tag, max_response_chars, retry_temperature_step=0.1, retry_temperature_cap=1.0):
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError('An explicit model_name is required for caching')
    return dict(model_name=model_name, temperature=temperature, top_p=top_p,
                max_tokens=max_tokens, retry=retry, think_tag=think_tag,
                max_response_chars=max_response_chars, retry_temperature_step=retry_temperature_step,
                retry_temperature_cap=retry_temperature_cap)


def post_edit_task(record, config, namespace='default'):
    from inference.run_search_post_edit import prepare_records, build_tools, PROMPT_VERSION
    prepared = prepare_records([record], think_tag=config['think_tag'])[0]
    extra = prepared['extra_info']
    task = dict(schema='post-edit-cache-v1', namespace=namespace, config=config,
        prompt=prepared['prompt'], tools=build_tools(extra['span_count'], extra['max_search_rounds']),
        prompt_version=PROMPT_VERSION)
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
