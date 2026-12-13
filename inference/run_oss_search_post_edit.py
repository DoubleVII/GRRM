"""GPT-OSS search post-edit with native reasoning over HTTP."""

import asyncio
import copy
import json

from inference.oss_search_post_edit_prompts import PROMPT_VERSION, build_messages
from inference.search_post_edit import predict_async as _predict_async
from utils.hard_protocol import normalize_bool


def prepare_records(records):
    """Rebuild OSS messages from task metadata, including for INST-prepared Parquet."""
    prepared = []
    for record in records:
        row = copy.deepcopy(record)
        extra = row["extra_info"]
        spans = extra["spans"]
        if isinstance(spans, str):
            spans = json.loads(spans)
        if len(spans) != extra["span_count"]:
            raise ValueError("span_count does not match spans")
        row["prompt"] = build_messages(
            extra, spans, max_search_rounds=extra["max_search_rounds"],
            include_explanation=normalize_bool(extra.get("include_explanation", True)),
            include_confidence=normalize_bool(extra.get("include_confidence", False)),
        )
        extra.update(prompt_version=PROMPT_VERSION, task="oss_search_post_edit")
        row["data_source"] = "oss_search_post_edit"
        prepared.append(row)
    return prepared


async def predict_async(records, model_path, *, base_url, reasoning_effort="medium", **options):
    return await _predict_async(
        prepare_records(records), model_path, base_url=base_url,
        backend="oss", reasoning_effort=reasoning_effort, **options,
    )


def predict(records: list[dict], model_path: str, *, base_url: str | list[str],
            workers: int = 8, temperature: float = 0.6, top_p: float = 1.0,
            max_tokens: int = 4096, reasoning_effort: str = "medium",
            search_service_url: str = "http://127.0.0.1:8080", timeout: float = 0,
            trust_env: bool = False, max_response_chars: int | None = None, retry: int = 0,
            tokenizer_path: str | None = None, field_token_limits: dict | None = None,
            max_tool_response_tokens: int = 8192, compress_url_and_score: bool = True) -> list[dict]:
    """Run ordered native OSS rollouts. Reasoning is preserved in the trace.

    base_url names an existing server; use the data entry point for automatic serving.
    Prepared INST messages are replaced with the OSS prompt, using metadata only.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    return asyncio.run(predict_async(
        records, model_path, base_url=base_url, retry=retry, workers=workers,
        temperature=temperature, top_p=top_p, max_tokens=max_tokens,
        reasoning_effort=reasoning_effort, search_service_url=search_service_url,
        timeout=timeout, trust_env=normalize_bool(trust_env), max_response_chars=max_response_chars,
        tokenizer_path=tokenizer_path, field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens,
        compress_url_and_score=normalize_bool(compress_url_and_score),
    ))
