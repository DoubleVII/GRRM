"""Convert OSS search post-edit predictions to ShareGPT Parquet for SFT."""

import copy
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from inference.run_search_post_edit import PROMPT_VERSION, build_tools, prepare_records
from scripts.prepare_SFT_candidate_error_prediction_training_data import load_prediction_file
from utils.helpers import validate_think_tag
from utils.oss_search_post_edit_protocol import parse_turn
from utils.search_post_edit_protocol import ProtocolError, loads, validate_queries
from utils.fit_search_post_edit_protocol import normalize_turn, wrap_thinking

POLICIES = ('drop', 'truncate', 'keep')


def to_sharegpt(record):
    """Inline Hermes calls for the unmodified LlamaFactory ShareGPT converter.

    Match its fixed OpenAI converter's system whitespace and Qwen function
    serialization, so both paths produce identical training tokens and labels.
    """
    row = copy.deepcopy(record)
    for message in row['messages']:
        calls = message.pop('tool_calls', None)
        message.pop('tool_call_id', None)
        if calls:
            for call in calls:
                function = dict(call['function'])
                if isinstance(function['arguments'], str):
                    function['arguments'] = loads(function['arguments'])
                payload = json.dumps(function, ensure_ascii=False, allow_nan=False)
                message['content'] += '\n<tool_call>\n' + payload + '\n</tool_call>'
    # OpenAIDatasetConverter adds these suffixes; SharegptDatasetConverter does
    # not. Materialize them here to preserve the existing training representation.
    system = row['messages'][0]
    if row['tools']:
        system['content'] += '\n'
    elif not any(text in system['content'] for text in ('detailed thinking on', 'detailed thinking off')):
        system['content'] += '\ndetailed thinking off'
    row['tools'] = json.dumps(row['tools'], ensure_ascii=False, allow_nan=False)
    row['output_format'] = 'sharegpt'
    return row


def validate_options(max_length, missing_analysis_policy, think_tag):
    validate_think_tag(think_tag)
    if type(max_length) is not int or max_length < 1:
        raise ValueError('max_length must be a positive integer')
    if missing_analysis_policy not in POLICIES:
        raise ValueError('missing_analysis_policy must be drop, truncate, or keep')


def convert_trace(row, *, think_tag):
    """Validate the entire teacher trajectory before any missing-analysis filtering."""
    extra = row['extra_info']
    if not isinstance(extra, dict):
        raise ProtocolError('invalid_metadata')
    for key in ('id', 'data_id', 'row_id', 'candidate_model', 'candidate_index'):
        if key not in extra:
            raise ProtocolError('missing_identity_metadata')
    if row['id'] != extra['id']:
        raise ProtocolError('inconsistent_identity')
    for key in ('src_text', 'src_lang', 'trg_lang'):
        if not isinstance(extra[key], str) or not extra[key].strip():
            raise ProtocolError('invalid_item')
    if not isinstance(extra['candidate'], str):
        raise ProtocolError('invalid_item')
    prepared = prepare_records([row], think_tag=think_tag, query_style=extra.get('query_style', 'natural'))[0]
    query_style = prepared['extra_info']['query_style']
    trace = row['trace']
    if not isinstance(trace, list) or not trace:
        raise ProtocolError('empty_trace')
    messages = prepared['prompt']
    rounds = calls = 0
    pending = None
    finished = False
    missing = []
    for turn in trace:
        if not isinstance(turn, dict):
            raise ProtocolError('invalid_trace_turn')
        if finished:
            raise ProtocolError('trailing_trace')
        if turn['role'] == 'assistant':
            if pending is not None:
                raise ProtocolError('missing_tool_response')
            message = turn['message']
            if not isinstance(message, dict):
                raise ProtocolError('invalid_assistant')
            if message.get('role') != 'assistant' or turn.get('finish_reason') == 'length':
                raise ProtocolError('invalid_assistant')
            thinking = message.get('reasoning_content') or message.get('reasoning') or ''
            if not isinstance(thinking, str):
                raise ProtocolError('invalid_thinking')
            # OSS teacher calls have null content and native tool calls; finals have JSON.
            action, value = parse_turn(message.get('content'), message.get('tool_calls'))
            if action == 'search' and (message.get('content') or '').strip():
                raise ProtocolError('mixed_tool_call_and_content')
            assistant = dict(role='assistant', content=wrap_thinking(
                thinking, message.get('content') or '', think_tag=think_tag))
            if message.get('tool_calls'):
                assistant['tool_calls'] = message['tool_calls']
            _, _, _, assistant = normalize_turn(
                assistant, think_tag=think_tag, call_id=f'fit_call_{rounds}')
            if not thinking.strip():
                missing.append(len(messages))
            messages.append(assistant)
            if action == 'finish':
                if value != row.get('translation'):
                    raise ProtocolError('inconsistent_translation')
                finished = True
            else:
                if rounds >= extra['max_search_rounds']:
                    raise ProtocolError('search_round_budget_exhausted')
                queries = validate_queries(value, extra['span_count'],
                                           max_query_chars=prepared['extra_info']['max_query_chars'],
                                           query_style=query_style)
                rounds += 1
                calls += len(queries['queries'])
                pending = (assistant['tool_calls'][0]['id'], queries)
        elif turn['role'] == 'tool':
            if pending is None:
                raise ProtocolError('unexpected_tool_response')
            content = turn['content']
            evidence = loads(content)
            if (not isinstance(evidence, dict)
                    or evidence.get('search_rounds_remaining') != extra['max_search_rounds'] - rounds
                    or not isinstance(evidence.get('results_by_span'), list)):
                raise ProtocolError('invalid_tool_response')
            expected = [q['span_id'] for q in pending[1]['queries']]
            if any(not isinstance(result, dict) or not isinstance(result.get('results'), list)
                   for result in evidence['results_by_span']):
                raise ProtocolError('invalid_tool_response')
            actual = [result['span_id'] for result in evidence['results_by_span']]
            if actual != expected:
                raise ProtocolError('inconsistent_tool_response')
            if 'queries' in turn and validate_queries(
                    {'queries': turn['queries']}, extra['span_count'],
                    max_query_chars=prepared['extra_info']['max_query_chars'], query_style=query_style) != pending[1]:
                raise ProtocolError('inconsistent_tool_queries')
            messages.append(dict(role='tool', tool_call_id=pending[0], content=content))
            pending = None
        else:
            raise ProtocolError('invalid_trace_role')
    if not finished or pending is not None:
        raise ProtocolError('missing_final_translation')
    if rounds != row['search_rounds'] or calls != row['search_calls']:
        raise ProtocolError('inconsistent_search_counts')
    return prepared, messages, missing


def build_records(rows, tokenizer, *, max_length=32768, think_tag='think',
                  missing_analysis_policy='drop'):
    validate_options(max_length, missing_analysis_policy, think_tag)
    records, counts = [], Counter()
    for row in rows:
        counts['total'] += 1
        if row.get('status') != 'ok':
            counts['not_ok'] += 1
            continue
        try:
            prepared, messages, missing = convert_trace(row, think_tag=think_tag)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            counts['invalid_trace'] += 1
            reason = str(exc) if isinstance(exc, ProtocolError) else type(exc).__name__
            counts['invalid_trace:' + reason] += 1
            continue
        truncated = False
        if missing:
            counts['missing_analysis'] += 1
            if missing_analysis_policy == 'drop':
                counts['dropped_missing_analysis'] += 1
                continue
            if missing_analysis_policy == 'truncate':
                messages = messages[:missing[0]]
                while messages and messages[-1]['role'] == 'tool':
                    messages.pop()
                if not messages or messages[-1]['role'] != 'assistant':
                    counts['empty_prefix'] += 1
                    continue
                truncated = True
                counts['truncated'] += 1
        extra = prepared['extra_info']
        tools = build_tools(extra['span_count'], extra['max_search_rounds'], max_query_chars=extra['max_query_chars'])
        length = len(tokenizer.apply_chat_template(
            messages, tools=tools or None, tokenize=True, add_generation_prompt=False,
            enable_thinking=True))
        if length > max_length:
            counts['too_long'] += 1
            continue
        assistant_rounds = sum(m['role'] == 'assistant' for m in messages)
        search_rounds = sum(bool(m.get('tool_calls')) for m in messages)
        search_calls = sum(len(loads(m['tool_calls'][0]['function']['arguments'])['queries'])
                           for m in messages if m.get('tool_calls'))
        record = {key: extra[key] for key in (
            'id', 'data_id', 'row_id', 'candidate_model', 'candidate_index', 'src_lang', 'trg_lang')}
        record.update(messages=messages, tools=tools, task='search_post_edit',
                      prompt_version=PROMPT_VERSION, think_tag=think_tag, enable_thinking=True,
                      missing_analysis_policy=missing_analysis_policy, truncated=truncated,
                      assistant_rounds=assistant_rounds, search_rounds=search_rounds,
                      search_calls=search_calls, sequence_length=length)
        records.append(record)
        counts['saved'] += 1
    return records, counts


def main(data_path: str, output_path: str,
         tokenizer_path: str = '/home/nfs06/yangs/LLM/Qwen/Qwen3-4B-Instruct-2507',
         max_length: int = 32768, max_samples: int = 0, seed: int = 114514,
         think_tag: str = 'think', missing_analysis_policy: str = 'drop'):
    """Write shuffled ShareGPT Parquet; max_samples limits nonblank input rows."""
    from transformers import AutoTokenizer

    validate_options(max_length, missing_analysis_policy, think_tag)
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError('max_samples must be a nonnegative integer')
    destination = Path(output_path)
    if destination.suffix != '.parquet':
        raise ValueError('output_path must end with .parquet (ShareGPT format)')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    records, counts = build_records(
        load_prediction_file(data_path, max_samples), tokenizer, max_length=max_length,
        think_tag=think_tag, missing_analysis_policy=missing_analysis_policy)
    print(json.dumps(dict(counts), ensure_ascii=False, sort_keys=True))
    if not records:
        raise ValueError('No valid SFT examples remain after filtering')
    frame = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([to_sharegpt(row) for row in frame.to_dict('records')]).to_parquet(
        destination, index=False)
    print(f'Saved {len(frame)} search_post_edit examples to {destination}')


if __name__ == '__main__':
    import fire
    fire.Fire(main)
