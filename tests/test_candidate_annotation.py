"""Legacy annotation evidence, review, failures and offline routing."""
import json
import unittest
from unittest.mock import patch

from inference.oss_candidate_error_prompts import build_annotation_prompt
from inference.run_oss_candidate_error_annotation import annotate
from utils.candidate_error_protocol import identity
from tests.test_candidate_error_pipeline import item


class AnnotationTests(unittest.TestCase):
    def test_context_excludes_predictions_and_stale_annotations(self):
        prompt = build_annotation_prompt(dict(item(), prediction='SECRET_PREDICTION'))
        context = json.loads(prompt.split('CONTEXT_JSON:\n')[1])
        self.assertIn('SECRET_REFERENCE', prompt)
        self.assertIn('SECRET_COMMENT', prompt)
        self.assertNotIn('SECRET_ANNOTATION', prompt)
        self.assertNotIn('SECRET_PREDICTION', prompt)
        self.assertNotIn('independent_annotation', context)
        self.assertNotIn('initial_annotation', context)

    def test_review_only_runs_for_two_successful_analyses(self):
        calls = []

        def fake(items, prompts, **options):
            calls.append(prompts)
            return [dict(id=identity(it), item=it, status='ok' if i == 0 else 'failed',
                         result={'spans': []} if i == 0 else None)
                    for i, it in enumerate(items)]

        with patch('inference.run_oss_candidate_error_annotation.run_requests', side_effect=fake):
            ok, failed = annotate([item(), dict(item(), row_id=20)], 'unused', model=object())
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(len(calls[2]), 1)
        context = json.loads(calls[2][0].split('CONTEXT_JSON:\n')[1])
        self.assertEqual(context['initial_annotation'], {'spans': []})
        self.assertEqual(context['independent_annotation'], {'spans': []})
        self.assertEqual(calls[3], [])
        self.assertEqual(ok['status'], 'ok')
        self.assertEqual(failed['status'], 'failed')
        self.assertIsNone(failed['result'])

    def test_offline_reuses_one_model_and_keeps_stages_in_memory(self):
        model = object()
        def fake_generate(prompts, validators, **options):
            self.assertIs(options['model'], model)
            return [dict(parsed=validator({'spans': []}), attempts=[]) for validator in validators]
        with patch('inference.run_oss_SQM.init_oss_model', return_value=model) as initialize, \
             patch('inference.hard_generation.generate', side_effect=fake_generate) as generate:
            result = annotate([item()], 'unused')
        self.assertEqual(result[0]['status'], 'ok')
        self.assertEqual(initialize.call_count, 1)
        self.assertEqual(generate.call_count, 3)
        self.assertEqual(list(result[0]['annotation_stages']), ['initial', 'independent', 'review'])

    def test_empty_missing_and_online_requests_do_not_load_local_model(self):
        with patch('inference.run_oss_SQM.init_oss_model') as initialize:
            self.assertEqual(annotate([], 'unused'), [])
            missing = annotate([dict(item(), candidate=None)], 'unused')
            self.assertEqual(missing[0]['status'], 'failed')
            with patch('inference.candidate_error_generation.online_one',
                       return_value=dict(parsed={'spans': []}, attempts=[])) as online:
                rows = annotate([item()], 'unused', base_url='http://test')
            self.assertEqual(rows[0]['status'], 'ok')
            self.assertEqual(online.call_count, 3)
            initialize.assert_not_called()

    def test_annotation_stages_preserve_sampling_except_independent_temperature(self):
        sampling = dict(temperature=0.2, top_k=20, presence_penalty=0.0, repetition_penalty=1.1)
        with patch('inference.candidate_error_generation.online_one',
                   return_value=dict(parsed={'spans': []}, attempts=[])) as online:
            rows = annotate([item()], 'unused', base_url='http://test/v1', sampling_kwargs=sampling)
        self.assertEqual(rows[0]['status'], 'ok')
        for call, temperature in zip(online.call_args_list, [0.2, 0.3, 0.2], strict=True):
            self.assertEqual(call.kwargs['sampling_kwargs'],
                             dict(sampling, temperature=temperature, top_p=1.0, max_tokens=4096))
        self.assertEqual(sampling['temperature'], 0.2)

    def test_bad_metadata_fails_before_loading_annotation_model(self):
        import numpy as np
        with patch('inference.run_oss_SQM.init_oss_model') as initialize:
            with self.assertRaises(TypeError):
                annotate([dict(item(), candidate_indices=[np.int64(0)])], 'unused')
            initialize.assert_not_called()

    def test_retired_options_fail_before_requests(self):
        with patch('inference.run_oss_candidate_error_annotation.run_requests') as requests:
            with self.assertRaises(ValueError):
                annotate([item()], 'unused', prompt_variant='critical')
            for options in (dict(workflow='synthesis'), dict(review=False), dict(samples=1)):
                with self.assertRaises(TypeError):
                    annotate([item()], 'unused', **options)
        requests.assert_not_called()

    def test_data_entry_forwards_new_offline_options(self):
        from data.run_oss_candidate_error_annotation import main
        with patch('data.run_oss_candidate_error_annotation.load_items', return_value=[item()]), \
             patch('data.run_oss_candidate_error_annotation.annotate') as call:
            main('input.parquet', 'out', 'unused', prompt_variant='legacy', max_tokens=8192)
        options = call.call_args.kwargs
        self.assertIsNone(options['base_url'])
        self.assertEqual(options['prompt_variant'], 'legacy')
        self.assertNotIn('workflow', options)
        self.assertEqual(options['sampling_kwargs']['max_tokens'], 8192)


if __name__ == '__main__':
    unittest.main()
