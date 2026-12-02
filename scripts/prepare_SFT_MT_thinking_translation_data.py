"""Build SFT conversations from separately stored MT reasoning and translation."""

from __future__ import annotations

import fire
import pandas as pd

from inference.run_mt import get_prompt


DEFAULT_CONNECTOR = "---\n\n# Final Translation\n\n"


def format_response(
    thinking: str,
    translation: str,
    connector: str = DEFAULT_CONNECTOR,
    response: str = None,
) -> str:
    """Join reasoning and the final translation in the SFT response format."""
    if not isinstance(thinking, str) or not thinking.strip():
        raise ValueError("thinking must be a non-empty string")
    if not isinstance(translation, str) or not translation.strip():
        raise ValueError("translation must be a non-empty string")
    if not isinstance(connector, str):
        raise ValueError("connector must be a string")
    if response is not None and (
        not isinstance(response, str) or not response.strip()
    ):
        raise ValueError("response must be a non-empty string")

    if response is not None:
        return (
            f"{thinking.strip()}\n\n"
            + (f"---\n\n{response.strip()}\n")
        )
    else:
        return (
            f"{thinking.strip()}\n\n"
            + f"{connector}"
            f"```\n{translation.strip()}\n```"
        )


def main(
    data_path: str,
    output_path: str,
    thinking_key: str = "direct_mt_thinking",
    translation_key: str = "direct_mt_translation",
    connector: str = DEFAULT_CONNECTOR,
    seed: int = 114514,
    response_key: str = None,
):
    """Build shuffled chat-format SFT data from separate thinking/translation columns."""
    frame = pd.read_parquet(data_path)
    required = {"src_text", "src_lang", "trg_lang", thinking_key, translation_key}
    if response_key is not None:
        required.add(response_key)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    records = []
    for _, row in frame.iterrows():
        response = format_response(
            row[thinking_key],
            row[translation_key],
            connector=connector,
            response=row[response_key] if response_key is not None else None,
        )
        prompt = get_prompt(
            "codeblock-think", row["src_lang"], row["trg_lang"], row["src_text"]
        )
        records.append(
            {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response},
                ],
            }
        )

    output = pd.DataFrame(records).sample(frac=1.0, random_state=seed)
    output.to_parquet(output_path, index=False)
    print(f"Saved {len(output)} rows to {output_path}")


if __name__ == "__main__":
    fire.Fire(main)
