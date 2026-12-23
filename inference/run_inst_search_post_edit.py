"""In-memory INST search post-edit over OpenAI-compatible HTTP servers."""

import asyncio

# Public helpers remain available for existing callers.
from inference.search_post_edit import post_edit_one, predict_async


def predict(records: list[dict], model_path: str, *,
            base_url: str | list[str], workers: int = 8,
            temperature: float = 0.6, top_p: float = 1.0, max_tokens: int = 4096,
            enable_thinking: bool = False,
            search_service_url: str = "http://127.0.0.1:8080", timeout: float = 0,
            trust_env: bool = False, max_response_chars: int | None = None, retry: int = 0,
            tokenizer_path: str | None = None, field_token_limits: dict | None = None,
            max_tool_response_tokens: int = 8192, compress_url_and_score: bool = True,
            max_query_chars: int | None = None, query_style: str | None = None,
            result_callback=None) -> list[dict]:
    """Predict in input order using a running model server, retrying failed rollouts when requested.

    Use data.run_inst_search_post_edit to manage a temporary local vLLM server.
    """
    from utils.hard_protocol import normalize_bool

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    return asyncio.run(predict_async(
        records, model_path, base_url=base_url, retry=retry,
        workers=workers, temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        enable_thinking=normalize_bool(enable_thinking),
        search_service_url=search_service_url, timeout=timeout,
        trust_env=normalize_bool(trust_env), max_response_chars=max_response_chars,
        tokenizer_path=tokenizer_path, field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        max_query_chars=max_query_chars, query_style=query_style,
        compress_url_and_score=normalize_bool(compress_url_and_score),
        result_callback=result_callback,
    ))
