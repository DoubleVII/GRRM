"""Explicit prediction parameters and model-specific option boundaries."""
import inspect
import unittest
from unittest.mock import patch

from inference.run_candidate_error_prediction import predict as sft
from inference.run_inst_candidate_error_prediction import predict as inst
from inference.run_oss_candidate_error_prediction import predict as oss
from inference.candidate_error_prediction import predict_candidates
from tests.test_qwen_candidate_error import item


class PredictionInterfaceTests(unittest.TestCase):
    def test_signatures_are_explicit_and_backend_specific(self):
        for entry in (sft, inst, oss, predict_candidates):
            signature = inspect.signature(entry)
            self.assertFalse(any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()))
            for name in ('sampling_kwargs', 'retry', 'model',
                         'vllm_kwargs', 'base_url', 'workers'):
                self.assertIn(name, signature.parameters)
            for name in ('temperature', 'top_p', 'max_tokens', 'enable_thinking', 'json_schema',
                         'format_feedback', 'response_format'):
                self.assertNotIn(name, signature.parameters)
        for entry in (sft, inst):
            with self.assertRaises(TypeError):
                entry([], 'test', reasoning_effort='high')
        self.assertIn('think_tag', inspect.signature(sft).parameters)
        self.assertNotIn('think_tag', inspect.signature(inst).parameters)
        with self.assertRaises(TypeError):
            inst([], 'test', think_tag='thinking')
        for option in ('enable_thinking', 'think_tag', 'backend', 'validator_factory', 'response_format'):
            with self.assertRaises(TypeError):
                oss([], 'test', **{option: 'unsupported'})

    def test_options_reach_generation_and_parsing_stays_internal(self):
        for entry in (sft, inst, oss):
            specific = dict(reasoning_effort='high') if entry is oss else {}
            if entry is inst:
                specific['prompt_variant'] = 'json_thinking'
            if entry is sft:
                specific['think_tag'] = 'thinking'
            model = object()
            with patch('inference.hard_generation.generate', return_value=[dict(parsed={'spans': []})]) as call:
                sampling = dict(temperature=.3, top_p=.8, max_tokens=123, top_k=20,
                                min_p=0.0, presence_penalty=0.0, repetition_penalty=1.1)
                rows = entry([item()], 'test', sampling_kwargs=sampling,
                             retry=4, model=model, **specific)
            options = call.call_args.kwargs
            self.assertEqual(options['sampling_kwargs'], sampling)
            self.assertEqual(options['retry'], 4)
            self.assertIs(options['model'], model)
            self.assertEqual(options['response_format'], 'candidate_relaxed')
            self.assertEqual(options['backend'], 'oss' if entry is oss else 'inst')
            if entry is oss:
                self.assertEqual(options['reasoning_effort'], 'high')
            else:
                self.assertIs(options['enable_thinking'], entry is inst)
                self.assertEqual(options['think_tag'], 'thinking' if entry is sft else 'think')
            self.assertEqual(rows[0]['status'], 'ok')

    def test_json_variants_are_specific_to_inst_prediction(self):
        for predict in (sft, oss):
            for variant in ('json_thinking', 'json_no_thinking', 'guided_json_no_thinking'):
                with self.subTest(predict=predict.__module__, variant=variant):
                    with self.assertRaisesRegex(ValueError, 'prompt variant'):
                        predict([], 'test', prompt_variant=variant)


if __name__ == '__main__':
    unittest.main()
