# ruff: noqa: E402
"""Build fit search post-edit RL Parquet with the same prompt as fitted inference."""

import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_RL_inst_search_post_edit_training_data import (
    main as _main, annotation as _annotation, run_cli, DEFAULT_TOKENIZER_PATH,
)


def main(data_path: str, output_path: str, candidate_data_path: str = None,
         max_search_rounds: int = 2, include_explanation: bool = False,
         keep_empty_spans: bool = False, max_samples: int = 0, seed: int = 114514,
         max_prompt_length: int = 0,
         tokenizer_path: str = DEFAULT_TOKENIZER_PATH, think_tag: str = 'thinking',
         randomize_search_rounds: bool = False, samples_per_candidate: int = 0,
         include_confidence: bool = False):
    """Fit prompts; samples_per_candidate=m emits m threshold variants per candidate.

    Zero retains all spans in one record. Positive m samples distinct
    nonempty confidence cuts without replacement, then repeats balanced cycles if
    fewer than m cuts exist. Equal-confidence spans are never split. max_samples
    counts retained source candidates, not expanded rows. See the INST entry point
    for filtering and metadata details.
    """
    return _main(
        data_path=data_path, output_path=output_path, candidate_data_path=candidate_data_path,
        max_search_rounds=max_search_rounds, include_explanation=include_explanation,
        keep_empty_spans=keep_empty_spans, max_samples=max_samples, seed=seed,
        max_prompt_length=max_prompt_length,
        tokenizer_path=tokenizer_path, prompt_type='fit', think_tag=think_tag,
        randomize_search_rounds=randomize_search_rounds,
        samples_per_candidate=samples_per_candidate, include_confidence=include_confidence)


def annotation(
    data_path: str, output_path: str, candidate_data_path: str = None,
    max_search_rounds: int = 2, keep_empty_spans: bool = False,
    max_samples: int = 0, seed: int = 114514, max_prompt_length: int = 0,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH, think_tag: str = 'thinking',
    randomize_search_rounds: bool = False, severity: str = 'major',
):
    """Build fit RL data from */final.jsonl; severity is major (default), minor or all."""
    return _annotation(**locals(), prompt_type='fit')


if __name__ == '__main__':
    run_cli(main, annotation)
