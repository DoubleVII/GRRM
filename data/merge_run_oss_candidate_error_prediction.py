"""Predict candidate errors in recursive Parquet inputs with one OSS model call."""
from data.candidate_error_workflow import run_directory
from inference.run_oss_candidate_error_prediction import predict


def main(input_dir, output_dir, model_path, candidate_model='provided',
         prompt_variant='critical_combined_minor', reasoning_effort='medium',
         temperature=0.6, max_tokens=8192, retry=2, vllm_kwargs=None,
         *, sampling_kwargs=None, failure_mode='strict'):
    return run_directory(
        input_dir, output_dir, model_path, runner=predict, candidate_model=candidate_model,
        prompt_variant=prompt_variant, reasoning_effort=reasoning_effort,
        retry=retry, failure_mode=failure_mode, vllm_kwargs=vllm_kwargs,
        sampling_kwargs=(dict(temperature=temperature, max_tokens=max_tokens)
                         | ({} if sampling_kwargs is None else sampling_kwargs)))


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
