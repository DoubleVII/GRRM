"""Merge recursive Parquet inputs into one INST candidate-error prediction call.

Pass extra sampling options with --sampling_kwargs='{"top_k":20,"min_p":0.0}'.
Dictionary values override the corresponding legacy flags.
Select json_thinking, json_no_thinking, or guided_json_no_thinking
with --prompt_variant. The guided variant supplies its schema automatically.
"""
from data.candidate_error_workflow import run_directory
from inference.run_inst_candidate_error_prediction import predict


def main(input_dir, output_dir, model_path, candidate_model='provided',
         base_url=None, workers=8, temperature=0.6,
         max_tokens=8192, retry=2, vllm_kwargs=None, prompt_variant='critical_micro',
         top_p=1.0, *, sampling_kwargs=None, failure_mode='strict'):
    return run_directory(
        input_dir, output_dir, model_path, runner=predict,
        candidate_model=candidate_model, prompt_variant=prompt_variant,
        base_url=base_url, workers=workers, retry=retry,
        failure_mode=failure_mode, vllm_kwargs=vllm_kwargs,
        sampling_kwargs=(dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens)
                         | ({} if sampling_kwargs is None else sampling_kwargs)))


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
