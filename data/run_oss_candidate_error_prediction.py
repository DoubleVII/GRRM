"""OSS candidate-error prediction over Parquet or JSONL."""
from data.candidate_error_input import load_items
from inference.run_oss_candidate_error_prediction import predict
from utils.jsonl import write_jsonl


def main(input_file, output_path, model_path, data_id=None, candidate_model='provided',
         src_lang=None, trg_lang=None, max_samples=0,
         base_url=None, workers=8, temperature=0.9, max_tokens=8192, retry=2,
         vllm_kwargs=None, prompt_variant='critical_combined_minor', reasoning_effort='medium',
         *, sampling_kwargs=None, failure_mode='strict'):
    items = load_items(input_file, data_id, candidate_model, False, src_lang, trg_lang, max_samples)
    rows = predict(items, model_path,
                   base_url=base_url, workers=workers, retry=retry,
                   failure_mode=failure_mode, vllm_kwargs=vllm_kwargs,
                   sampling_kwargs=(dict(temperature=temperature, max_tokens=max_tokens)
                                    | ({} if sampling_kwargs is None else sampling_kwargs)),
                   prompt_variant=prompt_variant, reasoning_effort=reasoning_effort)
    write_jsonl(output_path, rows)
    return rows


if __name__ == '__main__':
    import fire
    fire.Fire(main, serialize=lambda result: None)
