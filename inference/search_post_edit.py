"""Shared HTTP search post-edit rollout with backend-specific output parsing."""

import asyncio
import copy
import json
import os
from contextlib import AsyncExitStack

import httpx
from tqdm import tqdm

from utils.oss_search_post_edit_protocol import parse_turn as parse_oss_turn
from utils.fit_search_post_edit_protocol import (
    build_tools as build_fit_tools,
    normalize_turn as normalize_fit_turn,
)
from utils.search_post_edit_protocol import (
    TOOL_SCHEMA,
    ProtocolError,
    compact_evidence,
    parse_turn,
    validate_budget,
    validate_queries,
)


async def post_edit_one(
    record,
    model_client,
    search_client,
    *,
    model_path,
    max_tokens=4096,
    temperature=0.6,
    top_p=1.0,
    enable_thinking=False,
    max_response_chars=24000,
    backend="inst",
    reasoning_effort="medium",
    think_tag="think",
):
    extra = record["extra_info"]
    rounds = calls = 0
    trace = []
    messages = copy.deepcopy(list(record["prompt"]))
    max_rounds = extra["max_search_rounds"]
    validate_budget(max_rounds)
    span_count = extra["span_count"]
    schema = copy.deepcopy(TOOL_SCHEMA)
    schema["function"]["parameters"]["properties"]["queries"]["maxItems"] = max(1, span_count)
    if backend == "fit" and span_count and max_rounds:
        schema = build_fit_tools(span_count, max_rounds)[0]
    output = {
        "id": extra["id"],
        "status": "failed",
        "translation": None,
        "termination_reason": "invalid_output",
        "error": "",
        "trace": trace,
        "extra_info": extra,
    }
    try:
        while True:
            body = dict(
                model=model_path,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            if backend == "oss":
                body["reasoning_effort"] = reasoning_effort
            else:
                body["chat_template_kwargs"] = {
                    "enable_thinking": True if backend == "fit" else enable_thinking}
            if span_count and max_rounds:
                body.update(tools=[schema], tool_choice="auto")
            try:
                response = await model_client.post("chat/completions", json=body)
                response.raise_for_status()
                choice = response.json()["choices"][0]
                message = choice["message"]
                if not isinstance(message, dict) or message.get("role") != "assistant":
                    raise ValueError("Invalid assistant message")
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                output.update(termination_reason="generation_failed", error=_request_error(exc))
                break
            trace.append(
                {"role": "assistant", "message": message, "finish_reason": choice.get("finish_reason")}
            )
            messages.append(
                {
                    k: message[k]
                    for k in ("role", "content", "tool_calls", "reasoning_content", "reasoning")
                    if k in message
                }
            )
            if choice.get("finish_reason") == "length":
                output["termination_reason"] = "length_limit"
                break
            try:
                if backend == "fit":
                    action, value, thinking, canonical = normalize_fit_turn(
                        message, think_tag=think_tag, call_id=f"fit_call_{rounds}")
                    trace[-1]["thinking"] = thinking
                    messages[-1] = canonical
                    message = canonical
                else:
                    parser = parse_oss_turn if backend == "oss" else parse_turn
                    action, value = parser(message.get("content"), message.get("tool_calls"))
                if action == "finish":
                    output.update(status="ok", translation=value, termination_reason="finished")
                    break
                if rounds >= max_rounds:
                    raise ProtocolError("search_round_budget_exhausted")
                queries = validate_queries(value, span_count)
                native_calls = message.get("tool_calls")
                if not native_calls or not isinstance(native_calls[0].get("id"), str):
                    raise ProtocolError("missing_native_tool_call_id")
            except ProtocolError as exc:
                output.update(termination_reason="invalid_output", error=str(exc))
                break
            rounds += 1
            calls += len(queries["queries"])
            try:
                response = await search_client.post("/v1/search/batch", json=queries)
                response.raise_for_status()
                evidence, metadata = compact_evidence(
                    response.json(),
                    [q["span_id"] for q in queries["queries"]],
                    max_response_chars,
                )
            except (httpx.HTTPError, ValueError) as exc:
                output.update(termination_reason="search_failed", error=_request_error(exc))
                break
            evidence["search_rounds_remaining"] = max_rounds - rounds
            content = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
            trace.append(
                {"role": "tool", "content": content, "queries": queries["queries"], "metadata": metadata}
            )
            messages.append({
                "role": "tool",
                "tool_call_id": native_calls[0]["id"],
                "content": content,
            })
    finally:
        output.update(search_rounds=rounds, search_calls=calls)
    return output


async def predict_async(
    records,
    model_path,
    *,
    base_url,
    search_service_url="http://127.0.0.1:8080",
    workers=8,
    retry: int = 0,
    model_api_key_env="OPENAI_API_KEY",
    service_api_key_env="SEARCH_SERVICE_API_KEY",
    timeout=130,
    trust_env=True,
    result_callback=None,
    **options,
):
    if type(retry) is not int or retry < 0:
        raise ValueError("retry must be a nonnegative integer")
    if options.get("backend", "inst") not in ("inst", "oss", "fit"):
        raise ValueError("Unknown backend")
    if options.get("reasoning_effort", "medium") not in ("low", "medium", "high"):
        raise ValueError("reasoning_effort must be low, medium, or high")
    if workers < 1 or timeout < 0:
        raise ValueError("workers must be positive and timeout must be nonnegative")
    if len({r["extra_info"]["id"] for r in records}) != len(records):
        raise ValueError("Duplicate input identities")

    def headers(env):
        key = os.environ.get(env, "")
        return {"Authorization": "Bearer " + key} if key else {}

    if not records:
        return []
    endpoints = base_url if isinstance(base_url, (list, tuple)) else [base_url]
    if not endpoints or not all(isinstance(url, str) and url.strip() for url in endpoints):
        raise ValueError("base_url must contain at least one model server URL")

    for name, urls in (("base_url", endpoints), ("search_service_url", [search_service_url])):
        for url in urls:
            try:
                parsed = httpx.URL(url)
            except (httpx.InvalidURL, TypeError) as exc:
                raise ValueError(f"{name} must be a valid http:// or https:// URL") from exc
            if parsed.scheme not in ("http", "https") or not parsed.host:
                raise ValueError(f"{name} must include http:// or https:// and a hostname")

    semaphore = asyncio.Semaphore(workers)
    async with AsyncExitStack() as stack:
        models = []
        for url in endpoints:
            models.append(await stack.enter_async_context(httpx.AsyncClient(
                base_url=url.rstrip("/") + "/",
                timeout=None if timeout == 0 else timeout,
                trust_env=trust_env,
                headers=headers(model_api_key_env),
            )))
        search = await stack.enter_async_context(httpx.AsyncClient(
            base_url=search_service_url,
            timeout=None if timeout == 0 else timeout,
            trust_env=trust_env,
            headers=headers(service_api_key_env),
        ))

        progress = stack.enter_context(tqdm(
            total=len(records), desc="Search post-edit", unit="sample", dynamic_ncols=True,
        ))
        counts = {"ok": 0, "failed": 0, "retries": 0}
        progress.set_postfix(counts)

        async def one(index, record):
            async with semaphore:
                attempts = []
                for attempt in range(retry + 1):
                    if attempt:
                        counts["retries"] += 1
                        progress.set_postfix(counts)
                    attempt_options = dict(options)
                    initial_temperature = options.get("temperature", 0.6)
                    attempt_options["temperature"] = (
                        initial_temperature if attempt == 0 else min(1.0, initial_temperature + 0.1 * attempt)
                    )
                    result = await post_edit_one(
                        record, models[index % len(models)], search, model_path=model_path, **attempt_options
                    )
                    if retry:
                        attempts.append({key: result[key] for key in (
                            "status", "translation", "termination_reason", "error",
                            "trace", "search_rounds", "search_calls",
                        )})
                    if result["status"] == "ok":
                        break
                if retry:
                    result["attempts"] = attempts
                    result["total_search_rounds"] = sum(a["search_rounds"] for a in attempts)
                    result["total_search_calls"] = sum(a["search_calls"] for a in attempts)
                if result_callback is not None:
                    result_callback(index, result)
                counts["ok" if result["status"] == "ok" else "failed"] += 1
                progress.set_postfix(counts, refresh=False)
                progress.update(1)
                return result

        return await asyncio.gather(*(one(i, record) for i, record in enumerate(records)))


def _request_error(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        detail = exc.response.text[:1000]
        for env in ("OPENAI_API_KEY", "SEARCH_SERVICE_API_KEY"):
            key = os.environ.get(env)
            if key:
                detail = detail.replace(key, "[redacted]")
        return f"HTTP {exc.response.status_code}: {detail}"
    return f"{type(exc).__name__}: {exc}"
