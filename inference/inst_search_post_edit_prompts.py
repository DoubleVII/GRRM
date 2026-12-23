"""Prompts shared by data preparation and inference; references never enter prompts."""

import json

from utils.search_post_edit_protocol import DEFAULT_MAX_QUERY_CHARS, DEFAULT_QUERY_STYLE, VERSION, validate_budget

from inference.search_post_edit_prompts import TASK_INSTRUCTIONS, CONFIDENCE_GUIDANCE, span_confidence, with_query_guidance

SYSTEM_PROMPT = TASK_INSTRUCTIONS + (
    "You are an instruct model: explicitly analyze before acting. Every assistant turn MUST "
    "start with # Analysis followed by a detailed assessment. Before a native tool call, identify "
    "the uncertain meaning and what evidence is needed, then emit the actual "
    "translation_search_batch call. Stop and wait for its real response. After search, analyze "
    "the relevance of the evidence, whether it supports a correction, and the remaining search "
    "budget before acting again.\n"
    "When finishing, use exactly this envelope:\n"
    "# Analysis\n"
    "Brief assessment of the candidate and available evidence.\n"
    "# Final JSON\n"
    "```json\n{\"translation\":\"complete final translation\"}\n```\n"
    "The translation field contains only the entire target-language translation.\n"
)

EXPLANATION_GUIDANCE = (
    " Any span explanation is an unreliable hypothesis: verify against "
    "the source and search evidence, and prefer reliable search evidence over its claims."
)


def build_system_prompt(*, include_explanation=True, max_query_chars=DEFAULT_MAX_QUERY_CHARS,
                        query_style=DEFAULT_QUERY_STYLE):
    prompt = with_query_guidance(SYSTEM_PROMPT, max_query_chars, query_style)
    if include_explanation:
        return prompt.replace(
            "errors, not proven errors.", "errors, not proven errors." + EXPLANATION_GUIDANCE
        )
    return prompt


def build_messages(item, spans, *, max_search_rounds=2, include_explanation=True, include_confidence=False,
                   max_query_chars=DEFAULT_MAX_QUERY_CHARS,
                   query_style=DEFAULT_QUERY_STYLE):
    validate_budget(max_search_rounds)
    visible = []
    for index, span in enumerate(spans):
        entry = {"span_id": index, "source_span": span["source_span"]}
        if include_explanation and span.get("explanation"):
            entry["explanation"] = span["explanation"]
        if include_confidence:
            entry["confidence"] = span_confidence(span)
        visible.append(entry)
    data = {key: item[key] for key in ("src_text", "candidate", "src_lang", "trg_lang")}
    data.update(spans=visible, max_search_rounds=max_search_rounds)
    return [
        {"role": "system", "content": build_system_prompt(include_explanation=include_explanation, max_query_chars=max_query_chars,
                                                      query_style=query_style)
         + (CONFIDENCE_GUIDANCE if include_confidence else "")},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False, allow_nan=False)},
    ]


PROMPT_VERSION = VERSION + "-pilot-analysis-query-repair"
