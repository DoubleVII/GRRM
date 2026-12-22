"""Merge recursive Parquet inputs into one SFT candidate-error prediction call."""
from data.candidate_error_workflow import run_directory
from inference.run_candidate_error_prediction import predict
from utils.helpers import validate_think_tag


def main(input_dir, output_dir, model_path, candidate_model='provided',
         base_url=None, workers=8, temperature=0.6, top_p=1.0,
         max_tokens=8192, retry=2, vllm_kwargs=None, prompt_variant='critical_micro_fit',
         think_tag='think', *, sampling_kwargs=None, failure_mode='strict'):
    validate_think_tag(think_tag)
    return run_directory(
        input_dir, output_dir, model_path, runner=predict,
        candidate_model=candidate_model, prompt_variant=prompt_variant,
        base_url=base_url, workers=workers, retry=retry,
        failure_mode=failure_mode, vllm_kwargs=vllm_kwargs,
        sampling_kwargs=(dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
                         | ({} if sampling_kwargs is None else sampling_kwargs)),
        think_tag=think_tag)


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
