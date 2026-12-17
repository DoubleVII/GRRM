import json

from utils.config import LANG_MAP


JSON_PROMPT_THINKING = {
    "json_thinking": True,
    "json_no_thinking": False,
    "guided_json_no_thinking": False,
}


def _build_translation_prompt(
    source_lang: str,
    target_lang: str,
    source_text: str,
    *,
    prompt_version: str = "codeblock",
) -> str:
    source_lang = LANG_MAP.get(source_lang, source_lang)
    target_lang = LANG_MAP.get(target_lang, target_lang)
    if prompt_version in JSON_PROMPT_THINKING:
        return json.dumps({
            "instruction": (
                "Translate the complete source text from source_lang into target_lang. "
                "Produce one faithful, complete, natural, and internally consistent "
                "translation. Preserve relevant formatting and source information."
            ),
            "source_lang": source_lang,
            "target_lang": target_lang,
            "source_text": source_text,
            "output_format": (
                'Output only one JSON object of the form {"translation": "..."}. '
                "Use a JSON string for the complete translation. Escape quotes and "
                "newlines correctly."
            ),
        }, ensure_ascii=False, indent=2)
    if prompt_version == "legacy":
        return f"""Translate the complete source text from {source_lang} into {target_lang}.

First analyze the source in detail, including its meaning, context, tone, ambiguities, terminology, entities, numbers, logical relationships, and relevant formatting. Then produce one faithful, complete, natural, and internally consistent translation. Do not add unsupported content or omit source information.

Output exactly this Markdown structure:
# Step-by-step Analysis

[detailed step-by-step analysis]

# Final Translation

[one complete final translation in {target_lang}]

The final translation must be the last content in the response.

Source text:
<source>
{source_text}
</source>"""
    if prompt_version != "codeblock":
        supported = ", ".join(("legacy", "codeblock", *JSON_PROMPT_THINKING))
        raise ValueError(f"prompt_version must be one of {supported}")
    return f"""Translate the complete source text from {source_lang} into {target_lang}.

First analyze the source in detail, including its meaning, context, tone, ambiguities, terminology, entities, numbers, logical relationships, and relevant formatting. Then produce one faithful, complete, natural, and internally consistent translation. Do not add unsupported content or omit source information.

Output exactly this Markdown structure:
# Step-by-step Analysis

[detailed step-by-step analysis]

# Final Translation

```
[one complete final translation in {target_lang}]
```


The final translation must be the last content in the response and enclosed in code blocks.

Source text:

```
{source_text}
```"""


def build_translation_prompt(
    source_lang: str,
    target_lang: str,
    source_text: str,
    prompt_version: str = "codeblock",
) -> str:
    """Build an instruct MT prompt for the selected checkpoint protocol."""
    return _build_translation_prompt(
        source_lang, target_lang, source_text, prompt_version=prompt_version
    )
