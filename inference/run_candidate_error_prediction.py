"""SFT candidate-error prediction over in-memory candidate dictionaries."""
from inference.candidate_error_prediction import predict_candidates
from utils.hard_protocol import normalize_bool
from utils.helpers import validate_think_tag


def predict(items: list[dict], model_path: str, *,
            prompt_variant: str = 'critical_micro_fit',
            sampling_kwargs: dict | None = None,
            retry: int = 2, enable_thinking: bool | str = False, think_tag: str = 'think',
            model=None, vllm_kwargs: dict | None = None,
            base_url: str | list[str] | None = None, workers: int = 8,
            format_feedback: bool = False) -> list[dict]:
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
        enable_thinking: Enable thinking in the Instruct chat template.
        think_tag: Bare tag name used to extract thinking from generated text.
        model: Existing local backend model instance; None loads model_path on demand.
        vllm_kwargs: Initialization arguments for the built-in local model loader;
            unused when model supplies the instance.
        base_url: OpenAI-compatible online endpoint or endpoints; None selects local vLLM.
        workers: Concurrent online requests; local inference submits all requests together.
        format_feedback: Add format guidance on online retries; unused for local generation.

    Parsing and validation are selected internally for the 0–10 output format.
    """
    validate_think_tag(think_tag)
    enable_thinking = normalize_bool(enable_thinking)
    return predict_candidates(
        items, model_path, backend='inst', prompt_variant=prompt_variant,
        sampling_kwargs=sampling_kwargs, retry=retry,
        enable_thinking=enable_thinking, think_tag=think_tag, model=model,
        vllm_kwargs=vllm_kwargs, base_url=base_url, workers=workers,
        format_feedback=format_feedback)
