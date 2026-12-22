"""SFT candidate-error prediction over in-memory candidate dictionaries."""
from inference.candidate_error_prediction import predict_candidates
from inference.candidate_error_prompts import check_prompt_variant
from utils.helpers import validate_think_tag


def predict(items: list[dict], model_path: str, *,
            prompt_variant: str = 'critical_micro_fit',
            sampling_kwargs: dict | None = None,
            retry: int = 2, failure_mode: str = 'strict', think_tag: str = 'think',
            model=None, vllm_kwargs: dict | None = None,
            base_url: str | list[str] | None = None, workers: int = 8) -> list[dict]:
    """Predict with the SFT backend, returning one record per input in order.

    Args:
        items: Candidate dictionaries containing identity, source, translation and languages.
        model_path: Local weights path, or served model name when base_url is supplied.
        prompt_variant: Default: critical_micro_fit.
        sampling_kwargs: Generation options such as temperature, top_p, top_k, min_p,
            max_tokens, presence_penalty, and repetition_penalty. Temperature increases
            by 0.1 on validation retries, capped at 1. Defaults are 0.6 for temperature,
            1.0 for top_p, and 8192 for max_tokens.
        retry: Additional attempts for invalid responses.
        failure_mode: strict leaves exhausted predictions failed. fallback accepts
            the latest parseable JSON in fallback.raw_result, or returns empty spans
            if no attempt contains parseable JSON.
        think_tag: Bare tag name used to extract thinking from generated text.
        model: Existing local backend model instance; None loads model_path on demand.
        vllm_kwargs: Initialization arguments for the built-in local model loader;
            unused when model supplies the instance.
        base_url: OpenAI-compatible online endpoint or endpoints; None selects local vLLM.
        workers: Concurrent online requests; local inference submits all requests together.

    Parsing and validation are selected internally for the 0–10 output format.
    """
    validate_think_tag(think_tag)
    check_prompt_variant(prompt_variant)
    return predict_candidates(
        items, model_path, backend='inst', prompt_variant=prompt_variant,
        sampling_kwargs=sampling_kwargs, retry=retry, failure_mode=failure_mode,
        think_tag=think_tag, model=model,
        vllm_kwargs=vllm_kwargs, base_url=base_url, workers=workers)
