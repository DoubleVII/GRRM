"""Fitted search post-edit over existing OpenAI-compatible HTTP servers."""

import asyncio
import copy
import json

from inference.inst_search_post_edit_prompts import EXPLANATION_GUIDANCE
from inference.search_post_edit import predict_async as _predict_async
from inference.search_post_edit_prompts import TASK_INSTRUCTIONS, CONFIDENCE_GUIDANCE, span_confidence, with_query_guidance
from utils.hard_protocol import normalize_bool
from utils.helpers import validate_think_tag
from utils.search_post_edit_protocol import DEFAULT_MAX_QUERY_CHARS, DEFAULT_QUERY_STYLE, VERSION, validate_budget
from utils.fit_search_post_edit_protocol import build_tools

PROMPT_VERSION = VERSION + '-fit-query-repair'


def build_messages(item, spans, *, max_search_rounds=2, include_explanation=True, include_confidence=False,
                   max_query_chars=DEFAULT_MAX_QUERY_CHARS,
                   query_style=DEFAULT_QUERY_STYLE):
    validate_budget(max_search_rounds)
    system = with_query_guidance(TASK_INSTRUCTIONS, max_query_chars, query_style)
    if include_explanation:
        system = system.replace('errors, not proven errors.',
                                'errors, not proven errors.' + EXPLANATION_GUIDANCE)
    if include_confidence:
        system += CONFIDENCE_GUIDANCE
    visible = []
    for index, span in enumerate(spans):
        entry = dict(span_id=index, source_span=span['source_span'])
        if include_explanation and span.get('explanation'):
            entry['explanation'] = span['explanation']
        if include_confidence:
            entry["confidence"] = span_confidence(span)
        visible.append(entry)
    data = {key: item[key] for key in ('src_text', 'candidate', 'src_lang', 'trg_lang')}
    data.update(spans=visible, max_search_rounds=max_search_rounds)
    return [dict(role='system', content=system),
            dict(role='user', content=json.dumps(data, ensure_ascii=False, allow_nan=False))]


def prepare_records(records, *, think_tag='think', max_query_chars=None, query_style=None):
    validate_think_tag(think_tag)
    prepared = []
    for record in records:
        row = copy.deepcopy(record)
        extra = row['extra_info']
        spans = extra['spans']
        if isinstance(spans, str):
            spans = json.loads(spans)
        if not isinstance(spans, list) or len(spans) != extra['span_count']:
            raise ValueError('span_count does not match spans')
        limit = extra.get('max_query_chars', DEFAULT_MAX_QUERY_CHARS) if max_query_chars is None else max_query_chars
        style = extra.get('query_style', DEFAULT_QUERY_STYLE) if query_style is None else query_style
        build_tools(extra['span_count'], extra['max_search_rounds'], max_query_chars=limit)
        row['prompt'] = build_messages(
            extra, spans, max_search_rounds=extra['max_search_rounds'],
            include_explanation=normalize_bool(extra.get('include_explanation', True)),
            include_confidence=normalize_bool(extra.get('include_confidence', False)), max_query_chars=limit, query_style=style)
        extra.update(prompt_version=PROMPT_VERSION, task='search_post_edit', think_tag=think_tag,
                     max_query_chars=limit, query_style=style)
        row['data_source'] = 'search_post_edit'
        prepared.append(row)
    return prepared


async def predict_async(records, model_path, *, base_url, think_tag='think', max_query_chars=None,
                        query_style=None, **options):
    validate_think_tag(think_tag)
    return await _predict_async(
        prepare_records(records, think_tag=think_tag, max_query_chars=max_query_chars, query_style=query_style),
        model_path, base_url=base_url,
        backend='fit', think_tag=think_tag, **options)


def predict(records: list[dict], model_path: str, *, base_url: str | list[str],
            workers: int = 8, temperature: float = 0.6, top_p: float = 1.0,
            max_tokens: int = 4096, think_tag: str = 'think',
            search_service_url: str = 'http://127.0.0.1:8080', timeout: float = 0,
            trust_env: bool = False, max_response_chars: int | None = None, retry: int = 0, result_callback=None,
            tokenizer_path: str | None = None, field_token_limits: dict | None = None,
            max_tool_response_tokens: int = 8192, compress_url_and_score: bool = True,
            max_query_chars: int | None = None, query_style: str | None = None):
    """Run ordered fitted-model rollouts; the server must preserve thinking tags in content."""
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    return asyncio.run(predict_async(
        records, model_path, base_url=base_url, think_tag=think_tag, workers=workers,
        temperature=temperature, top_p=top_p, max_tokens=max_tokens, retry=retry,
        search_service_url=search_service_url, timeout=timeout,
        trust_env=normalize_bool(trust_env), max_response_chars=max_response_chars,
        tokenizer_path=tokenizer_path, field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        max_query_chars=max_query_chars, query_style=query_style,
        compress_url_and_score=normalize_bool(compress_url_and_score),
        result_callback=result_callback))
