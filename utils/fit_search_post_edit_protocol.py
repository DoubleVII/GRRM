"""Tagged analysis followed by one Hermes call or final translation JSON."""

import copy
import json
import re

from utils.helpers import validate_think_tag
from utils.oss_search_post_edit_protocol import parse_turn as parse_native_turn
from utils.search_post_edit_protocol import (
    DEFAULT_MAX_QUERY_CHARS, ProtocolError, TOOL_NAME, loads, query_tool_schema,
    validate_budget, validate_max_query_chars,
)


def build_tools(span_count, max_search_rounds, *, max_query_chars=DEFAULT_MAX_QUERY_CHARS):
    validate_budget(max_search_rounds)
    validate_max_query_chars(max_query_chars)
    if type(span_count) is not int or span_count < 0:
        raise ValueError('span_count must be a nonnegative integer')
    if not span_count or not max_search_rounds:
        return []
    schema = query_tool_schema(span_count, max_query_chars)
    # Arrow sorts struct field names on write. Use that ordering before length
    # estimation and HTTP serving too, so rendered tool prompts stay identical.
    return [json.loads(json.dumps(schema, sort_keys=True))]


def wrap_thinking(thinking, answer='', *, think_tag='think'):
    validate_think_tag(think_tag)
    if not isinstance(thinking, str) or not isinstance(answer, str):
        raise ProtocolError('invalid_thinking')
    if f'<{think_tag}>' in thinking or f'</{think_tag}>' in thinking:
        raise ProtocolError('nested_thinking_tags')
    content = f'<{think_tag}>\n{thinking.strip()}\n</{think_tag}>'
    return content + ('\n' + answer.strip() if answer.strip() else '')


def normalize_turn(message, *, think_tag='think', call_id='fit_call'):
    """Return (action, value, thinking, canonical assistant message).

    Empty analysis is allowed for the SFT keep policy; a complete envelope is required.
    """
    validate_think_tag(think_tag)
    content = message.get('content')
    if not isinstance(content, str):
        raise ProtocolError('missing_thinking_tags')
    match = re.fullmatch(
        rf'\s*<{re.escape(think_tag)}>(.*?)</{re.escape(think_tag)}>\s*(.*)',
        content, re.S)
    if not match:
        raise ProtocolError('missing_thinking_tags')
    thinking, answer = match[1].strip(), match[2].strip()
    wrapped = wrap_thinking(thinking, think_tag=think_tag)
    if f'<{think_tag}>' in answer or f'</{think_tag}>' in answer:
        raise ProtocolError('duplicate_thinking_tags')
    calls = copy.deepcopy(message.get('tool_calls'))
    if calls and answer:
        raise ProtocolError('mixed_tool_call_and_content')
    if not calls and answer.startswith('<tool_call>'):
        tool_match = re.fullmatch(r'<tool_call>\s*(.*?)\s*</tool_call>', answer, re.S)
        if not tool_match:
            raise ProtocolError('invalid_tool_call_envelope')
        call = loads(tool_match[1])
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise ProtocolError('invalid_tool_call')
        calls = [dict(id=call_id, type='function', function=call)]
        answer = ''
    if calls:
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ProtocolError('expected_one_batch_call')
        function = calls[0].get('function')
        if not isinstance(function, dict) or function.get('name') != TOOL_NAME:
            raise ProtocolError('unknown_tool')
        arguments = function.get('arguments')
        if isinstance(arguments, str):
            arguments = loads(arguments)
        if not isinstance(arguments, dict):
            raise ProtocolError('invalid_batch_parameters')
        # Strings avoid ndarray values in nested arguments after pd.read_parquet,
        # and are accepted by both Qwen's template and the HTTP chat API.
        try:
            function['arguments'] = json.dumps(arguments, ensure_ascii=False, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ProtocolError('invalid_batch_parameters') from exc
        action, value = parse_native_turn(None, calls)
        calls[0]['id'] = calls[0].get('id') or call_id
        if not isinstance(calls[0]['id'], str):
            raise ProtocolError('invalid_tool_call_id')
        return action, value, thinking, dict(role='assistant', content=wrapped, tool_calls=calls)
    action, value = parse_native_turn(answer, calls)
    return action, value, thinking, dict(
        role='assistant', content=wrap_thinking(thinking, answer, think_tag=think_tag))
