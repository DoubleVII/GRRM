"""Convert candidate-error predictions JSONL to SFT Parquet.

Run from the repository root::

    .venv/bin/python -m scripts.prepare_SFT_candidate_error_prediction_training_data \
        --data_path=/path/to/predictions.jsonl --output_path=/path/to/train.parquet \
        --tokenizer_path=/path/to/model --think_tag=thinking
"""
import json
from collections import Counter
from itertools import islice
from pathlib import Path

import pandas as pd

from inference.candidate_error_prompts import build_prediction_prompt
from utils.candidate_error_protocol import SOURCE_KEYS, identity
from utils.candidate_error_response import parse_response, validate_compact
from utils.helpers import split_thinking, validate_think_tag


def load_prediction_file(data_path, max_samples=0):
    """Yield teacher records from one JSONL file without loading attempt traces at once."""
    path = Path(data_path)
    if path.suffix != '.jsonl' or not path.is_file():
        raise ValueError('data_path must be a single existing JSONL file')
    with path.open(encoding='utf-8') as stream:
        lines = (line for line in stream if line.strip())
        if max_samples:
            lines = islice(lines, max_samples)
        for line in lines:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('Each prediction must be a JSON object')
            yield row


def build_records(rows, tokenizer, *, max_length=32768,
                  prompt_variant='critical_micro_fit', think_tag='think'):
    """Keep validated teacher thinking and answers; never truncate or relabel."""
    validate_think_tag(think_tag)
    if type(max_length) is not int or max_length < 1:
        raise ValueError('max_length must be a positive integer')
    # Reject invalid prompt options even if every teacher record is filtered out.
    build_prediction_prompt(dict(src_text='check', candidate='check', src_lang='en',
                                 trg_lang='zh'), prompt_variant, scoring='score10')
    records, counts = [], Counter()
    for row in rows:
        counts['total'] += 1
        if row.get('status') != 'ok':
            counts['not_ok'] += 1
            continue
        item = row.get('item')
        if not isinstance(item, dict) or not isinstance(item.get('candidate'), str) or any(
                not isinstance(item.get(key), str) or not item[key].strip()
                for key in SOURCE_KEYS if key != 'candidate'):
            counts['invalid_item'] += 1
            continue
        try:
            candidate_id = identity(item)
        except KeyError:
            counts['invalid_item'] += 1
            continue
        # Historical `probability` prompts also use score10; explicit probability01 does not.
        config = row.get('config') or {}
        if config.get('scoring') not in ('score10', 'probability'):
            counts['unsupported_scoring'] += 1
            continue
        generation = row.get('generation') or {}
        thinking, response = generation.get('thinking'), generation.get('response')
        if not isinstance(thinking, str) or not thinking.strip():
            counts['missing_thinking'] += 1
            continue
        if not isinstance(response, str) or not response.strip():
            counts['invalid_response'] += 1
            continue
        parsed = validate_compact(parse_response(response), item, scale=10, allow_minor=True)
        if parsed is None:
            counts['invalid_response'] += 1
            continue
        if parsed != row.get('result'):
            counts['inconsistent_response'] += 1
            continue
        assistant = f'<{think_tag}>\n{thinking.strip()}\n</{think_tag}>\n{response.strip()}'
        if split_thinking(assistant, think_tag) != (thinking.strip(), response.strip()):
            counts['invalid_thinking_tags'] += 1
            continue
        messages = [
            dict(role='user', content=build_prediction_prompt(
                item, prompt_variant, scoring='score10')),
            dict(role='assistant', content=assistant),
        ]
        length = len(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, enable_thinking=True))
        if length > max_length:
            counts['too_long'] += 1
            continue
        records.append(dict(messages=messages, task='candidate_error_prediction',
            id=candidate_id, data_id=item['data_id'], row_id=item['row_id'],
            candidate_model=item['candidate_model'], candidate_index=item['candidate_index'],
            src_lang=item['src_lang'], trg_lang=item['trg_lang'], sequence_length=length,
            prompt_variant=prompt_variant, think_tag=think_tag))
        counts['saved'] += 1
    return records, counts


def main(data_path: str, output_path: str,
         tokenizer_path: str = '/home/nfs06/yangs/LLM/Qwen/Qwen3-8B',
         max_length: int = 32768, max_samples: int = 0, seed: int = 114514,
         prompt_variant: str = 'critical_micro_fit', think_tag: str = 'think'):
    """Write one shuffled Parquet file; do not split or duplicate candidates."""
    from transformers import AutoTokenizer

    validate_think_tag(think_tag)
    if type(max_length) is not int or max_length < 1:
        raise ValueError('max_length must be a positive integer')
    if type(max_samples) is not int or max_samples < 0:
        raise ValueError('max_samples must be a nonnegative integer')
    destination = Path(output_path)
    if destination.suffix != '.parquet':
        raise ValueError('output_path must end with .parquet')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    records, counts = build_records(
        load_prediction_file(data_path, max_samples), tokenizer, max_length=max_length,
        prompt_variant=prompt_variant, think_tag=think_tag)
    print(json.dumps(dict(counts), ensure_ascii=False, sort_keys=True))
    if not records:
        raise ValueError('No valid SFT examples remain after filtering')
    frame = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
    print(f'Saved {len(frame)} candidate_error_prediction examples to {destination}')


if __name__ == '__main__':
    import fire
    fire.Fire(main)
