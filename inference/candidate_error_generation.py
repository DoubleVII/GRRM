"""Offline by default; bounded online experiment adapter shares prompts and validation."""
from concurrent.futures import ThreadPoolExecutor
import json
import time
import urllib.request

from inference.candidate_error_prompts import SPAN_JSON_SCHEMA
from inference.inst_mt_prompts import JSON_PROMPT_THINKING
from utils.candidate_error_protocol import VERSION, digest, identity, validate
from utils.difficulty_response import parse_prediction_response
from utils.helpers import split_thinking, validate_think_tag


def online_one(prompt, validator, *, base_url, model_path, backend, sampling_kwargs=None,
               retry=2, reasoning_effort='medium',
               format_feedback=False, response_format='json', prompt_variant=None,
               think_tag='think'):
    validate_think_tag(think_tag)
    if retry < 0:
        raise ValueError('retry must be nonnegative')
    sampling = dict(temperature=0.6, top_p=1.0, max_tokens=4096)
    if sampling_kwargs is not None:
        sampling |= sampling_kwargs
    overrides = sampling.keys() & {'model', 'messages', 'stream', 'chat_template_kwargs',
                                   'reasoning_effort', 'response_format', 'structured_outputs'}
    if overrides:
        raise ValueError(f'Not sampling parameters: {", ".join(sorted(overrides))}')
    attempts = []
    thinking = answer = raw_output = None
    for attempt in range(retry + 1):
        body = dict(sampling, model=model_path, messages=[{'role': 'user', 'content': prompt}],
                    temperature=min(1., sampling['temperature'] + .1 * attempt))
        if attempt and format_feedback:
            if prompt_variant in JSON_PROMPT_THINKING:
                body['messages'][0]['content'] += (
                    '\nThe previous output could not be parsed or grounded. Return only one JSON object. '
                    'Copy source quotes exactly and include more context if a quote repeats.\n')
            elif response_format == 'candidate_relaxed':
                body['messages'][0]['content'] += (
                    '\nThe previous output could not be parsed or grounded. Follow the requested schema. '
                    'Finish with valid JSON in a json code block. Copy source_span from the source; '
                    'include more context if the quote repeats. Use the requested score range.\n')
            else:
                body['messages'][0]['content'] += ('\nThe previous attempt failed strict validation. '+
                    ('Preserve # Step-by-step Analysis followed by # Final JSON and a single final json code fence; use valid JSON inside it. '
                     if response_format=='analysis_codeblock' else 'Return valid JSON; ')+
                    'apostrophes need no JSON escaping. Copy source quotes exactly. source_occurrence is ZERO based: '
                    'a quote appearing once always has source_occurrence:0. Do not invent, normalize or conjugate source text. '
                    '\n')
        if backend == 'oss':
            body['reasoning_effort'] = reasoning_effort
        else:
            body['chat_template_kwargs'] = {'enable_thinking': JSON_PROMPT_THINKING.get(prompt_variant, False)}
            if prompt_variant == 'guided_json_no_thinking':
                body['response_format'] = {
                    'type': 'json_schema',
                    'json_schema': {'name': 'candidate_error_spans', 'schema': SPAN_JSON_SCHEMA, 'strict': True},
                }
        started = time.monotonic()
        record = dict(request=body, valid=False)
        parsed = None
        try:
            req = urllib.request.Request(base_url.rstrip('/') + '/chat/completions',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=600) as response:
                raw = json.load(response)
            message = raw['choices'][0]['message']
            raw_output = message.get('content') or ''
            thinking, answer = split_thinking(raw_output, think_tag)
            thinking = message.get('reasoning_content') or message.get('reasoning') or thinking
            parsed = validator(parse_prediction_response(answer,response_format))
            record.update(response=raw, valid=parsed is not None)
        except Exception as error:
            record['error'] = f'{type(error).__name__}: {error}'
        record['seconds'] = time.monotonic() - started
        attempts.append(record)
        if parsed is not None:
            return dict(parsed=parsed, attempts=attempts, thinking=thinking,
                        response=answer, raw_output=raw_output, response_format=response_format)
    return dict(parsed=None, attempts=attempts, thinking=thinking,
                response=answer, raw_output=raw_output, response_format=response_format)


def check_items(items):
    """Check the in-memory input contract before filtering invalid candidates."""
    if not isinstance(items, list) or any(not isinstance(item, dict) for item in items):
        raise TypeError('items must be a list of dictionaries')
    keys = [identity(item) for item in items]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate candidate identities')


def run_requests(items, prompts, *, model_path, backend='inst',
                 base_url=None, workers=8, validator_factory=None, model=None,
                 sampling_kwargs=None,
                 retry=2, reasoning_effort='medium', vllm_kwargs=None,
                 format_feedback=False, response_format='json', prompt_variant=None,
                 think_tag='think'):
    """Generate all requests in memory; each offline attempt submits every pending request."""
    check_items(items)
    validate_think_tag(think_tag)
    if not isinstance(prompts, list) or len(items) != len(prompts):
        raise ValueError('Request lengths differ or prompts is not a list')
    if backend not in ('inst', 'oss'):
        raise ValueError('Unknown backend')
    if prompt_variant in JSON_PROMPT_THINKING and backend != 'inst':
        raise ValueError(f'{prompt_variant} requires the inst backend')
    enable_thinking = JSON_PROMPT_THINKING.get(prompt_variant, False)
    if retry < 0:
        raise ValueError('retry must be nonnegative')
    if reasoning_effort not in ('low', 'medium', 'high'):
        raise ValueError('reasoning_effort must be low, medium, or high')
    sampling = dict(temperature=0.6, top_p=1.0, max_tokens=4096)
    if sampling_kwargs is not None:
        sampling |= sampling_kwargs
    options = dict(sampling, retry=retry, reasoning_effort=reasoning_effort,
                   vllm_kwargs=vllm_kwargs or {}, format_feedback=format_feedback,
                   response_format=response_format, enable_thinking=enable_thinking,
                   think_tag=think_tag)
    if prompt_variant in JSON_PROMPT_THINKING:
        options['prompt_variant'] = prompt_variant
    config = dict(version=VERSION, model_path=model_path, backend=backend,
                  base_url=base_url, options=options)
    if not items:
        return []
    # Validate trace metadata before loading a model or spending generation tokens.
    request_hashes = [digest([config, item, prompt]) for item, prompt in zip(items, prompts)]

    def validator(i):
        if validator_factory is not None:
            return validator_factory(i)
        return lambda value: validate(value, items[i])

    if base_url:
        endpoints = base_url if isinstance(base_url, (list, tuple)) else [base_url]
        if not endpoints or not all(isinstance(url, str) and url for url in endpoints):
            raise ValueError('Empty online endpoint')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(
                online_one, prompt, validator(i), base_url=endpoints[i % len(endpoints)],
                model_path=model_path, backend=backend, sampling_kwargs=sampling, retry=retry,
                reasoning_effort=reasoning_effort, format_feedback=format_feedback,
                response_format=response_format, prompt_variant=prompt_variant,
                think_tag=think_tag) for i, prompt in enumerate(prompts)]
            generations = [future.result() for future in futures]
    else:
        from inference.hard_generation import generate
        if prompt_variant == 'guided_json_no_thinking':
            from vllm.sampling_params import StructuredOutputsParams
            sampling['structured_outputs'] = StructuredOutputsParams(json=SPAN_JSON_SCHEMA)
        generations = generate(
            prompts, [validator(i) for i in range(len(items))], backend=backend,
            model_path=model_path, model=model, sampling_kwargs=sampling,
            retry=retry, reasoning_effort=reasoning_effort,
            vllm_kwargs=vllm_kwargs or {}, response_format=response_format,
            enable_thinking=enable_thinking, think_tag=think_tag)
    if len(generations) != len(items):
        raise ValueError('Generation count mismatch')
    return [dict(id=identity(item), item=item, config=config, prompt=prompt,
                 request_hash=request_hash,
                 status='ok' if generation.get('parsed') is not None else 'failed',
                 result=generation.get('parsed'), generation=generation)
            for item, prompt, generation, request_hash in zip(items, prompts, generations, request_hashes)]
