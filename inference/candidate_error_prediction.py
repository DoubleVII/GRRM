"""Shared in-memory prediction and validation for candidate-error models."""
from inference.candidate_error_generation import check_items, run_requests
from inference.candidate_error_prompts import (
    build_json_prediction_prompt, build_prediction_prompt, check_prompt_variant,
)
from inference.inst_mt_prompts import JSON_PROMPT_THINKING
from utils.candidate_error_protocol import identity
from utils.candidate_error_response import validate_compact


def predict_candidates(items, model_path, *, backend, prompt_variant,
                       sampling_kwargs=None, retry=2,
                       reasoning_effort='medium', think_tag='think',
                       model=None, vllm_kwargs=None, base_url=None, workers=8,
                       format_feedback=False):
    sampling = {'max_tokens': 8192}
    if sampling_kwargs is not None:
        sampling |= sampling_kwargs
    check_items(items)
    json_prompt = backend == 'inst' and prompt_variant in JSON_PROMPT_THINKING
    if not json_prompt:
        check_prompt_variant(prompt_variant)
    missing = [dict(id=identity(item), item=item, status='failed', result=None,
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
        format_feedback=format_feedback, response_format='candidate_relaxed', validator_factory=validator)
    by_id = {row['id']: row for row in result + missing}
    return [by_id[identity(item)] for item in items]
