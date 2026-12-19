"""Run OSS silver annotation over recursive Parquet inputs in one review workflow."""
from data.candidate_error_workflow import run_directory
from inference.run_oss_candidate_error_annotation import annotate


def main(input_dir, output_dir, model_path, candidate_model='provided',
         prompt_variant='legacy', reasoning_effort='medium', temperature=0.6,
         max_tokens=8192, retry=2, vllm_kwargs=None):
    return run_directory(
        input_dir, output_dir, model_path, runner=annotate, annotation=True,
        candidate_model=candidate_model, prompt_variant=prompt_variant,
        reasoning_effort=reasoning_effort, temperature=temperature,
        max_tokens=max_tokens, retry=retry, vllm_kwargs=vllm_kwargs)


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
