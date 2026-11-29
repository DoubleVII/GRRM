from typing import Union
import asyncio
import os
import re
from contextlib import AsyncExitStack

from tqdm import tqdm

import warnings
from openai_harmony import (
    HarmonyEncoding,
    HarmonyEncodingName,
    load_harmony_encoding,
    Conversation,
    Message,
    Role,
    SystemContent,
    HarmonyError,
)
from utils.config import LANG_MAP
from utils.helpers import get_auto_tp_size



GEMBA_SQM_template = """Score the following translation from {} to {} on a continuous scale from 0 to 100 that starts on "No meaning preserved", goes through "Some meaning preserved", then "Most meaning preserved and few grammar mistakes", up to "Perfect meaning and grammar".

{} Source:
```
{}
```

{} Translation:
```
{}
```

Output your analysis first and score (0-100) in the end line.
"""

GEMBA_SQM_REF_template = """Score the following machine translation from {} to {} with respect to the human reference on a continuous scale from 0 to 100 that starts with "No meaning preserved", goes through "Some meaning preserved", then "Most meaning preserved and few grammar mistakes", up to "Perfect meaning and grammar".

{} Source:
```
{}
```

{} Reference:
```
{}
```

{} Translation:
```
{}
```

Output your analysis first and score (0-100) in the end line.
"""

def get_prompt(src_lang: str, trg_lang: str, src_text: str, mt_text: str, ref_text = None, comment = None):
    if len(src_lang) == 2:
        src_lang = LANG_MAP.get(src_lang, src_lang)
    if len(trg_lang) == 2:
        trg_lang = LANG_MAP.get(trg_lang, trg_lang)
    if ref_text is None:
        prompt = GEMBA_SQM_template.format(src_lang, trg_lang, src_lang, src_text, trg_lang, mt_text)
    else:
        prompt = GEMBA_SQM_REF_template.format(src_lang, trg_lang, src_lang, src_text, trg_lang, ref_text, trg_lang, mt_text)
    if comment and comment.strip():
        prompt += "\nExpert comments for this source and reference (use these when judging the translation):\n```\n" + comment + "\n```\n"
    return prompt


SCORE_PARSER_VERSION = "sqm-score-v2"
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_SCORE_LABEL = re.compile(
    r"^(?:[-•]\s+)?(?:(?:final|overall|translation|sqm)\s+)?score"
    r"(?:\s*\(\s*0\s*-\s*100\s*\))?\s*[:=]\s*(.*)$", re.IGNORECASE)


def _labelled_score_value(text):
    # A spelled-out score followed by its numeric form, e.g. fifty (50).
    words = re.match(r"[A-Za-z]+(?:[ -][A-Za-z]+)*\s*\(\s*(" + _NUMBER + r")\s*\)(.*)$", text)
    match = words or re.match(r"(" + _NUMBER + r")(.*)$", text)
    if not match:
        return None
    value, tail = float(match[1]), match[2]
    tail = re.sub(r"^\s*(?:/\s*100\b|out\s+of\s+100\b|\(\s*out\s+of\s+100\s*\))", "", tail, flags=re.IGNORECASE)
    # Explicit scale explanations may follow a labelled score. Other numbers
    # are ambiguous (ranges, alternative scores, wrong denominators).
    tail = re.sub(r"(?<![0-9])0\s*-\s*100(?![0-9])", "", tail)
    if re.search(r"[0-9]", tail) or not 0 <= value <= 100:
        return None
    # Reject numeric continuations such as scientific notation or broken decimals.
    if tail and (tail[0].isalnum() or tail[0] in ".,"):
        if not re.fullmatch(r"[.,]\s*", tail):
            return None
    return int(value) if value.is_integer() else value


def extract_score(response: str):
    """Read an explicit score, never a number from analysis or scale descriptions.

    Recognize Markdown labels, optional 0-100 scale labels, /100 or out-of-100
    suffixes and decimal scores. A labelled score may precede trailing prose;
    conflicting/invalid labels are rejected. A bare score must be the final line.
    """
    if not isinstance(response, str) or not response.strip():
        return None
    normalized = response.translate(str.maketrans({c: "-" for c in "‐‑‒–—−"}))
    lines = [re.sub(r"[*`_]", "", line).strip().lstrip("# ")
             for line in normalized.strip().splitlines() if line.strip()]
    labelled = []
    for line in lines:
        match = _SCORE_LABEL.fullmatch(line)
        if match:
            value = _labelled_score_value(match[1])
            if value is None:
                return None
            labelled.append(value)
    if labelled:
        return labelled[0] if len(set(labelled)) == 1 else None
    if lines and re.fullmatch(_NUMBER + r"\s*(?:(?:/\s*100)|(?:out\s+of\s+100))?\s*[.!]?", lines[-1], re.IGNORECASE):
        return _labelled_score_value(lines[-1])
    return None


def init_oss_model(model: str, **vllm_kwargs):
    from vllm import LLM
    tp_size = vllm_kwargs.pop("tensor_parallel_size", None)
    if tp_size is None:
        tp_size = get_auto_tp_size()
    llm = LLM(model=model, trust_remote_code=True, tensor_parallel_size=tp_size, **vllm_kwargs)
    print(f"tensor_parallel_size={tp_size}")
    return llm

def load_encoding():
    encoding = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    return encoding

def prepare_vllm_inputs(src_list: list[str], mt_list: list[str], src_langs: list[str], trg_langs: list[str], encoding: HarmonyEncoding, ref_list: list[str] = None, comment_list: list[str] = None):
    if ref_list is None:
        ref_list = [None] * len(src_list)
    if comment_list is None:
        comment_list = [None] * len(src_list)
    inputs = []
    for src_text, mt_text, src_lang, trg_lang, ref_text, comment in zip(src_list, mt_list, src_langs, trg_langs, ref_list, comment_list, strict=True):
        prompt = get_prompt(src_lang, trg_lang, src_text, mt_text, ref_text, comment)
        convo = Conversation.from_messages([
            Message.from_role_and_content(Role.SYSTEM, SystemContent.new()),
            Message.from_role_and_content(Role.USER, prompt),
        ])
        prefill_ids = encoding.render_conversation_for_completion(convo, Role.ASSISTANT)
        inputs.append({"prompt_token_ids": prefill_ids})
    
    return inputs


def run_generate(llm, inputs: list[int], sampling_params, encoding: HarmonyEncoding) -> list[Union[dict, None]]:
    outs = llm.generate(inputs, sampling_params=sampling_params)
    results = []
    for o in outs:
        gen = o.outputs[0]
        toks = gen.token_ids
        try:
            entries = encoding.parse_messages_from_completion_tokens(toks, Role.ASSISTANT)
        except HarmonyError as e:
            warnings.warn(f"Ignore HarmonyError: {e}")
            results.append(None)
            continue

        think_text = None
        resp_text = None
        if len(entries) != 2:
            results.append(None)
            continue
        d0 = entries[0].to_dict()
        c0 = d0.get("content")
        if isinstance(c0, list) and len(c0) > 0 and isinstance(c0[0], dict):
            think_text = c0[0].get("text")
        d1 = entries[1].to_dict()
        c1 = d1.get("content")
        if isinstance(c1, list) and len(c1) > 0 and isinstance(c1[0], dict):
            resp_text = c1[0].get("text")
        if resp_text is None:
            results.append(None)
            continue
        score = extract_score(resp_text)
        if score is None:
            results.append(None)
            continue
        results.append({"score": score, "thinking": think_text, "response": resp_text})
    return results


def func_call(
    src_list: list,
    mt_list: list,
    src_langs: Union[str, list],
    trg_langs: Union[str, list],
    ref_list: list[str] = None,
    temperature: float = 0.4,
    top_p: float = 0.7,
    retry: int = 6,
    model = None,
    model_path: str = "gpt-oss-20b",
    comment_list: list[str] = None,
    base_url: str | None = None,
    workers: int = 16,
    timeout: float = 300,
    trust_env: bool = False,
    api_key: str | None = None,
    reasoning_effort: str = "medium",
    max_tokens: int = 8192,
    result_callback=None,
):
    """Score locally, or use an OpenAI-compatible server when base_url is provided.

    Online results additionally contain per-item attempts (raw final/reasoning,
    finish reason, usage and errors). Only failed requests/parses are retried.
    """
    if base_url is not None:
        if model is not None:
            raise ValueError("model and base_url are mutually exclusive")
        return asyncio.run(func_call_online_async(
            src_list, mt_list, src_langs, trg_langs, ref_list=ref_list,
            comment_list=comment_list, model_path=model_path, base_url=base_url,
            temperature=temperature, top_p=top_p, retry=retry, workers=workers,
            timeout=timeout, trust_env=trust_env, api_key=api_key,
            reasoning_effort=reasoning_effort, max_tokens=max_tokens, result_callback=result_callback))
    from vllm import SamplingParams

    if type(retry) is not int or retry < 0:
        raise ValueError("retry must be a nonnegative integer")
    assert len(src_list) == len(mt_list)
    if isinstance(src_langs, str):
        src_langs = [src_langs] * len(src_list)
    if isinstance(trg_langs, str):
        trg_langs = [trg_langs] * len(src_list)
    out_data = {}
    out_data["scores"] = []
    out_data["response"] = []
    out_data["thinking"] = []
    
    if model is None:
        llm = init_oss_model(model_path)
    else:
        llm = model
    encoding = load_encoding()
    stop_token_ids = encoding.stop_tokens_for_assistant_actions()

    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p, stop_token_ids=stop_token_ids)
    
    vllm_inputs = prepare_vllm_inputs(src_list, mt_list, src_langs, trg_langs, encoding, ref_list, comment_list)
    n = len(src_list)
    indices = list(range(n))
    eval_out = [None] * n
    batch_results = run_generate(llm, vllm_inputs, sampling_params, encoding)
    for idx, res in zip(indices, batch_results):
        eval_out[idx] = res
        if res is not None and result_callback is not None:
            result_callback(idx, res)
    while retry != 0:
        sampling_params.temperature = min(1.0, sampling_params.temperature + 0.1)
        remaining = [i for i in indices if eval_out[i] is None]
        if remaining:
            remaining_inputs = [vllm_inputs[i] for i in remaining]
            retry_results = run_generate(llm, remaining_inputs, sampling_params, encoding)
            for i, res in zip(remaining, retry_results):
                if res is not None:
                    eval_out[i] = res
                    if result_callback is not None:
                        result_callback(i, res)
            remaining = [i for i in remaining if eval_out[i] is None]
        retry -= 1

    for i in range(n):
        res = eval_out[i]
        if res is None:
            warnings.warn(f"Evaluation failed, src_text: {src_list[i]}, mt_text: {mt_list[i]}")
            res = {"score": None, "thinking": None, "response": None}
        out_data["scores"].append(res["score"])
        out_data["response"].append(res["response"])
        out_data["thinking"].append(res["thinking"])
    return out_data


async def func_call_online_async(
    src_list, mt_list, src_langs, trg_langs, *, base_url, model_path,
    ref_list=None, comment_list=None, temperature=0.4, top_p=0.7, retry=6,
    workers=16, timeout=300, trust_env=False, api_key=None,
    reasoning_effort="medium", max_tokens=8192, result_callback=None,
):
    """Ordered bounded HTTP inference; retain every attempt for parsing audits."""
    import httpx
    from utils.hard_protocol import normalize_bool

    if type(retry) is not int or retry < 0 or type(workers) is not int or workers < 1:
        raise ValueError("retry must be nonnegative and workers positive")
    if timeout < 0 or type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("timeout must be nonnegative and max_tokens positive")
    if reasoning_effort not in ("low", "medium", "high"):
        raise ValueError("reasoning_effort must be low, medium or high")
    n = len(src_list)
    src_langs = [src_langs] * n if isinstance(src_langs, str) else src_langs
    trg_langs = [trg_langs] * n if isinstance(trg_langs, str) else trg_langs
    ref_list = [None] * n if ref_list is None else ref_list
    comment_list = [None] * n if comment_list is None else comment_list
    if any(len(values) != n for values in (mt_list, src_langs, trg_langs, ref_list, comment_list)):
        raise ValueError("All input lists must have the same length")
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/v1"):
        endpoint += "/v1"
    key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    headers = {"Authorization": "Bearer " + key} if key else {}
    semaphore = asyncio.Semaphore(workers)
    async with httpx.AsyncClient(
        headers=headers, timeout=timeout or None, trust_env=normalize_bool(trust_env),
        limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
    ) as client, AsyncExitStack() as stack:
        progress = stack.enter_context(tqdm(
            total=n, desc="OSS SQM", unit="sample", dynamic_ncols=True,
        ))
        counts = {"ok": 0, "failed": 0, "retries": 0}
        progress.set_postfix(counts)

        async def score_one(index):
            history = []
            prompt = get_prompt(src_langs[index], trg_langs[index], src_list[index],
                                mt_list[index], ref_list[index], comment_list[index])
            async with semaphore:
                for attempt in range(retry + 1):
                    if attempt:
                        counts["retries"] += 1
                        progress.set_postfix(counts)
                    current = dict(attempt=attempt + 1, score=None, response=None, thinking=None,
                                   finish_reason=None, error=None)
                    body = dict(model=model_path, messages=[dict(role="system", content=""),
                        dict(role="user", content=prompt)], max_tokens=max_tokens,
                        temperature=min(1.0, temperature + 0.1 * attempt), top_p=top_p,
                        reasoning_effort=reasoning_effort)
                    try:
                        response = await client.post(endpoint + "/chat/completions", json=body)
                        response.raise_for_status()
                        payload = response.json()
                        choice = payload["choices"][0]
                        message = choice["message"]
                        text = message.get("content")
                        current.update(response=text,
                            thinking=message.get("reasoning_content") or message.get("reasoning"),
                            finish_reason=choice.get("finish_reason"), usage=payload.get("usage"))
                        if choice.get("finish_reason") != "stop":
                            current["error"] = "incomplete_completion"
                        elif not isinstance(text, str) or not text.strip():
                            current["error"] = "empty_final_response"
                        else:
                            score = extract_score(text)
                            if type(score) in (int, float) and 0 <= score <= 100:
                                current["score"] = score
                            else:
                                current["error"] = "invalid_score"
                    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                        current["error"] = f"{type(exc).__name__}: {exc}"
                    history.append(current)
                    if current["score"] is not None:
                        break
                    if attempt < retry:
                        await asyncio.sleep(min(2 ** attempt, 8))
            if result_callback is not None:
                result_callback(index, dict(score=current["score"], response=current["response"],
                    thinking=current["thinking"], attempts=history))
            counts["ok" if current["score"] is not None else "failed"] += 1
            progress.set_postfix(counts, refresh=False)
            progress.update(1)
            return dict(score=current["score"], response=current["response"],
                        thinking=current["thinking"], attempts=history)
        rows = await asyncio.gather(*(score_one(i) for i in range(n)))
    return dict(scores=[r["score"] for r in rows], response=[r["response"] for r in rows],
                thinking=[r["thinking"] for r in rows], attempts=[r["attempts"] for r in rows])
