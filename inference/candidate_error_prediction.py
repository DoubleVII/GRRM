"""Shared in-memory prediction and validation for candidate-error models."""
from inference.candidate_error_generation import check_items, run_requests
from inference.candidate_error_prompts import (
    build_json_prediction_prompt, build_prediction_prompt, check_prompt_variant,
)
from inference.inst_mt_prompts import JSON_PROMPT_THINKING
from utils.candidate_error_protocol import identity
from utils.candidate_error_response import fields, parse_fallback_response, validate_compact
from utils.helpers import split_thinking


def _scorable_result(value, item):
    raw_spans = value
    if isinstance(value, dict):
        try:
            raw_spans = fields(value).get('spans')
        except ValueError:
            raw_spans = None
    if isinstance(raw_spans, dict):
        raw_spans = [raw_spans]

    spans, normalizations = [], []
    if isinstance(raw_spans, list):
        for raw_span in raw_spans:
            valid = validate_compact({'spans': [raw_span]}, item, allow_minor=True, allow_unlocated=True)
            if valid is None:
                continue
            normalizations.extend(dict(change, span_index=len(spans))
                                  for change in valid['quote_normalizations'])
            spans.extend(valid['spans'])
    return dict(spans=spans, quote_normalizations=normalizations)


def _escape_trace_surrogates(value):
    """Preserve invalid code points as visible escapes in generation diagnostics."""
    if isinstance(value, str):
        try:
            value.encode('utf-8')
        except UnicodeEncodeError:
            return value.encode('utf-8', errors='backslashreplace').decode('utf-8')
    elif isinstance(value, dict):
        escaped = {_escape_trace_surrogates(key): _escape_trace_surrogates(entry)
                   for key, entry in value.items()}
        if escaped != value:
            return escaped
    elif isinstance(value, list):
        escaped = [_escape_trace_surrogates(entry) for entry in value]
        if escaped != value:
            return escaped
    return value


def _resolve_prediction(row, failure_mode, think_tag):
    generation = row['generation']
    trace = _escape_trace_surrogates(generation)
    if trace is not generation:
        row = dict(row, generation=trace)
    if row['status'] == 'ok':
        return dict(row, acceptance='strict', strict_valid=True)
    if failure_mode == 'strict':
        return dict(row, acceptance='failed', strict_valid=False)

    attempts = list(enumerate(generation.get('attempts', []))) or [(None, generation)]
    for index, attempt in reversed(attempts):
        response = attempt.get('response')
        if isinstance(response, dict):
            content = response['choices'][0]['message'].get('content')
            _, response = split_thinking(content, think_tag)
        parsed, value = parse_fallback_response(response)
        if parsed:
            return dict(row, status='ok', acceptance='relaxed', strict_valid=False,
                        result=_scorable_result(value, row['item']),
                        fallback=dict(reason='strict_retries_exhausted',
                                      selected_attempt=index, raw_result=value))
    return dict(row, status='ok', acceptance='empty', strict_valid=False,
                result=dict(spans=[], quote_normalizations=[]),
                fallback=dict(reason='no_parseable_json', selected_attempt=None))


def predict_candidates(items, model_path, *, backend, prompt_variant,
                       sampling_kwargs=None, retry=2, failure_mode='strict',
                       reasoning_effort='medium', think_tag='think',
                       model=None, vllm_kwargs=None, base_url=None, workers=8):
    if failure_mode not in ('strict', 'fallback'):
        raise ValueError('failure_mode must be strict or fallback')
    sampling = {'max_tokens': 8192}
    if sampling_kwargs is not None:
        sampling |= sampling_kwargs
    check_items(items)
    json_prompt = backend == 'inst' and prompt_variant in JSON_PROMPT_THINKING
    if not json_prompt:
        check_prompt_variant(prompt_variant)
    missing = [dict(id=identity(item), item=item, status='failed', result=None,
                    acceptance='failed', strict_valid=False,
                    error='Missing candidate translation')
               for item in items if not isinstance(item.get('candidate'), str)]
    valid_items = [item for item in items if isinstance(item.get('candidate'), str)]
    if json_prompt:
        prompts = [build_json_prediction_prompt(item) for item in valid_items]
    else:
        prompts = [build_prediction_prompt(item, prompt_variant) for item in valid_items]

    def validator(i):
        return lambda value: validate_compact(value, valid_items[i], allow_minor=True)

    result = run_requests(
        valid_items, prompts, model_path=model_path, backend=backend,
        sampling_kwargs=sampling, retry=retry,
        reasoning_effort=reasoning_effort, think_tag=think_tag,
        prompt_variant=prompt_variant if json_prompt else None,
        model=model, vllm_kwargs=vllm_kwargs, base_url=base_url, workers=workers,
        response_format='candidate_relaxed', validator_factory=validator)
    by_id = {row['id']: _resolve_prediction(row, failure_mode, think_tag) for row in result}
    by_id.update((row['id'], row) for row in missing)
    return [by_id[identity(item)] for item in items]
