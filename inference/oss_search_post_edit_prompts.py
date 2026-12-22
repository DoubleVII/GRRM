"""GPT-OSS post-edit prompts using native reasoning and native tool calls."""

import json

from inference.search_post_edit_prompts import TASK_INSTRUCTIONS, CONFIDENCE_GUIDANCE, span_confidence
from utils.search_post_edit_protocol import VERSION, validate_budget

PROMPT_VERSION = VERSION + "-oss-native"


def build_messages(item, spans, *, max_search_rounds=2, include_explanation=True, include_confidence=False):
    validate_budget(max_search_rounds)
    system = TASK_INSTRUCTIONS + (
        "Use your native reasoning to assess uncertain meanings, evidence relevance, and the remaining "
        "search budget. Before searching, decide what evidence is needed. Call the actual native tool "
        "and wait for its response. When finished, return only a JSON object:\n"
        "{\"translation\":\"complete final translation\"}\n"
        "The translation field contains the entire target-language translation, with no commentary.\n"
    )
    if include_explanation:
        system += ("Any span explanation is an unreliable hypothesis: verify it against the source "
                   "and search evidence, and prefer reliable search evidence over its claims.\n")
    if include_confidence:
        system += CONFIDENCE_GUIDANCE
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
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False, allow_nan=False)}]
