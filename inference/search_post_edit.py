"""Shared HTTP search post-edit rollout with backend-specific output parsing."""

import asyncio
import copy
import json
import os
from contextlib import AsyncExitStack

import httpx
from tqdm import tqdm
from inference.search_post_edit_prompts import with_query_guidance
from utils.fit_search_post_edit_protocol import (
    build_tools as build_fit_tools,
)
from utils.fit_search_post_edit_protocol import (
    normalize_turn as normalize_fit_turn,
)
from utils.oss_search_post_edit_protocol import parse_turn as parse_oss_turn
from utils.search_post_edit_protocol import (
    DEFAULT_MAX_QUERY_CHARS,
    DEFAULT_QUERY_STYLE,
    EvidenceBudgetError,
    ProtocolError,
    QueryTooLong,
    compact_evidence,
    evidence_config,
    parse_turn,
    query_tool_schema,
    tool_error,
    validate_budget,
    validate_max_query_chars,
    validate_queries,
    validate_query_style,
)


def prepare_prompt(record, *, backend, max_query_chars=None, query_style=None):
    extra = dict(record["extra_info"])
    if max_query_chars is None:
        max_query_chars = extra.get("max_query_chars", DEFAULT_MAX_QUERY_CHARS)
    extra["max_query_chars"] = validate_max_query_chars(max_query_chars)
    if query_style is None:
        query_style = extra.get("query_style", DEFAULT_QUERY_STYLE)
    extra["query_style"] = validate_query_style(query_style)
    messages = copy.deepcopy(list(record["prompt"]))
    validate_budget(extra["max_search_rounds"])
    if backend == "inst":
        system = next((message for message in messages if message["role"] == "system"), None)
        if system is not None:
            system["content"] = with_query_guidance(system["content"], max_query_chars, query_style)
        elif extra["span_count"] and extra["max_search_rounds"]:
            messages.insert(0, {"role": "system", "content": with_query_guidance("", max_query_chars, query_style)})
    return messages, extra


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
    max_response_chars=None,
    tokenizer=None,
    tokenizer_path=None,
    field_token_limits=None,
    max_tool_response_tokens=8192,
    compress_url_and_score=True,
    backend="inst",
    reasoning_effort="medium",
    think_tag="think",
    max_query_chars=None,
    query_style=None,
):
    if max_response_chars is not None:
        raise ValueError("max_response_chars was removed; use field_token_limits and max_tool_response_tokens")
    compression = evidence_config(dict(field_token_limits=field_token_limits,
        max_tool_response_tokens=max_tool_response_tokens, compress_url_and_score=compress_url_and_score))
    if tokenizer is None:
        tokenizer = await asyncio.to_thread(load_evidence_tokenizer, tokenizer_path or model_path)
    messages, extra = prepare_prompt(
        record, backend=backend, max_query_chars=max_query_chars, query_style=query_style,
    )
    max_query_chars, query_style = extra["max_query_chars"], extra["query_style"]
    rounds = calls = 0
    tool_attempts = 0
    query_repair_used = False
    trace = []
    max_rounds = extra["max_search_rounds"]
    span_count = extra["span_count"]
    schema = query_tool_schema(span_count, max_query_chars)
    if backend == "fit" and span_count and max_rounds:
        schema = build_fit_tools(span_count, max_rounds, max_query_chars=max_query_chars)[0]
    output = {
        "id": extra["id"],
        "status": "failed",
        "translation": None,
        "termination_reason": "invalid_output",
        "error": "",
        "recovery_reason": "",
        "recovery_error": "",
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
                body.update(tools=[schema], tool_choice="none" if output["recovery_reason"] else "auto")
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
                        message, think_tag=think_tag, call_id=f"fit_call_{tool_attempts}")
                    trace[-1]["thinking"] = thinking
                    messages[-1] = canonical
                    message = canonical
                else:
                    parser = parse_oss_turn if backend == "oss" else parse_turn
                    action, value = parser(message.get("content"), message.get("tool_calls"))
                if action == "finish":
                    output.update(status="ok", translation=value, termination_reason="finished")
                    break
                native_calls = message.get("tool_calls")
                if not native_calls or not isinstance(native_calls[0].get("id"), str):
                    raise ProtocolError("missing_native_tool_call_id")
            except ProtocolError as exc:
                output.update(termination_reason="invalid_output", error=str(exc))
                break
            if output["recovery_reason"]:
                output.update(termination_reason=output["recovery_reason"], error=output["recovery_error"])
                break
            metadata = []
            queries = None
            tool_attempts += 1
            try:
                if rounds >= max_rounds:
                    raise ProtocolError("search_round_budget_exhausted")
                queries = validate_queries(value, span_count, max_query_chars=max_query_chars, query_style=query_style)
                payload, search_error = await _search_batch(search_client, queries)
            except QueryTooLong as exc:
                queries = None
                evidence = tool_error(str(exc))
                evidence.update(max_query_chars=exc.max_query_chars, overlong_queries=exc.violations)
                if query_repair_used:
                    output.update(recovery_reason="invalid_output", recovery_error=str(exc))
                else:
                    query_repair_used = True
                    evidence.update(
                        search_rounds_remaining=max_rounds - rounds,
                        instruction="The batch was rejected before search. Shorten the listed queries to the limit and "
                                    "resubmit the batch. This rejection did not use a search round.",
                    )
            except ProtocolError as exc:
                output.update(recovery_reason="invalid_output", recovery_error=str(exc))
                evidence = tool_error(str(exc))
            else:
                rounds += 1
                calls += len(queries["queries"])
                if search_error:
                    output.update(recovery_reason="search_failed", recovery_error=search_error)
                    evidence = tool_error(output["recovery_error"])
                else:
                    try:
                        evidence, metadata = await asyncio.to_thread(
                            compact_evidence, payload, [q["span_id"] for q in queries["queries"]],
                            tokenizer=tokenizer, max_tokens=compression["max_tool_response_tokens"],
                            field_token_limits=compression["field_token_limits"],
                            compress_url_and_score=compression["compress_url_and_score"],
                            search_rounds_remaining=max_rounds - rounds,
                        )
                    except EvidenceBudgetError as exc:
                        output.update(recovery_reason="context_limit", recovery_error=str(exc))
                        metadata = [{"raw_response": payload}]
                        evidence = tool_error(str(exc))
                    except ValueError as exc:
                        output.update(recovery_reason="search_failed", recovery_error=str(exc))
                        metadata = [{"raw_response": payload}]
                        evidence = tool_error(str(exc))
            content = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
            trace.append({"role": "tool", "content": content,
                          "queries": queries["queries"] if queries else [], "metadata": metadata,
                          "recovery_reason": output["recovery_reason"]})
            if len(tokenizer.encode(content, add_special_tokens=False)) > compression["max_tool_response_tokens"]:
                trace[-1]["delivered"] = False
                output.update(termination_reason="context_limit", error=output["recovery_error"])
                break
            trace[-1]["delivered"] = True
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
    if options.get("max_query_chars") is not None:
        validate_max_query_chars(options["max_query_chars"])
    if options.get("query_style") is not None:
        validate_query_style(options["query_style"])
    if workers < 1 or timeout < 0:
        raise ValueError("workers must be positive and timeout must be nonnegative")
    if len({r["extra_info"]["id"] for r in records}) != len(records):
        raise ValueError("Duplicate input identities")

    def headers(env):
        key = os.environ.get(env, "")
        return {"Authorization": "Bearer " + key} if key else {}

    if options.get("max_response_chars") is not None:
        raise ValueError("max_response_chars was removed; use field_token_limits and max_tool_response_tokens")
    options.update(evidence_config(dict(
        field_token_limits=options.get("field_token_limits"),
        max_tool_response_tokens=options.get("max_tool_response_tokens", 8192),
        compress_url_and_score=options.get("compress_url_and_score", True))))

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

    if options.get("tokenizer") is None:
        options["tokenizer"] = await asyncio.to_thread(
            load_evidence_tokenizer, options.get("tokenizer_path") or model_path
        )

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
                            "trace", "search_rounds", "search_calls", "recovery_reason", "recovery_error",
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


async def _search_batch(client, queries):
    try:
        response = await client.post("/v1/search/batch", json=queries)
        response.raise_for_status()
        return response.json(), ""
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 422:
            length_error = _service_query_length_error(exc.response, queries["queries"])
            if length_error is not None:
                raise length_error from exc
        return None, _request_error(exc)
    except (httpx.HTTPError, ValueError) as exc:
        return None, _request_error(exc)


def _service_query_length_error(response, queries):
    """Decode search-service validation errors without relying on the echoed query text."""
    try:
        body = response.json()
    except ValueError:
        return None
    details = body.get("detail") if isinstance(body, dict) else None
    if not isinstance(details, list) or not details:
        return None
    violations, limits = [], []
    for detail in details:
        if not isinstance(detail, dict) or detail.get("type") != "string_too_long":
            return None
        loc = detail.get("loc")
        if not isinstance(loc, list) or len(loc) != 4 or loc[:2] != ["body", "queries"] or loc[3] != "query":
            return None
        index = loc[2]
        if type(index) is not int or not 0 <= index < len(queries):
            return None
        query = queries[index]
        length = len(query["query"])
        context = detail.get("ctx")
        # The legacy service enforces 128 characters but omits ctx.max_length.
        limit = context.get("max_length") if isinstance(context, dict) else None
        if type(limit) is not int or not 0 < limit < length:
            limit = min(128, length - 1)
        if limit < 1:
            return None
        violations.append(dict(query_index=index, span_id=query["span_id"], query_chars=length))
        limits.append(limit)
    return QueryTooLong(violations, min(limits))


def _request_error(exc):
    if isinstance(exc, httpx.HTTPStatusError):
        detail = exc.response.text[:1000]
        for env in ("OPENAI_API_KEY", "SEARCH_SERVICE_API_KEY"):
            key = os.environ.get(env)
            if key:
                detail = detail.replace(key, "[redacted]")
        return f"HTTP {exc.response.status_code}: {detail}"
    return f"{type(exc).__name__}: {exc}"


def load_evidence_tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path)
