"""Prediction uses one integer score scale and rejects retired options."""
import unittest
from unittest.mock import patch

from inference.candidate_error_prompts import PROMPT_VARIANTS
from inference.run_oss_candidate_error_prediction import predict
from tests.test_qwen_candidate_error import item, output


class ScoreScaleTests(unittest.TestCase):
    def test_all_variants_use_integer_scores_and_require_severity(self):
        def generate(prompts, validators, **options):
            self.assertEqual(options['backend'], 'oss')
            value = output(score=8)
            self.assertIsNone(validators[0](value))
            value['spans'][0]['severity'] = 'major'
            good = validators[0](value)
            for bad_score in (.85, 11, -1):
                value['spans'][0]['score'] = bad_score
                self.assertIsNone(validators[0](value))
            return [dict(parsed=good)]

        self.assertEqual(set(PROMPT_VARIANTS),
                         {'critical_micro', 'critical_combined_minor', 'critical_micro_fit'})
        for variant in PROMPT_VARIANTS:
            with self.subTest(variant=variant), patch('inference.hard_generation.generate',
                                                      side_effect=generate):
                row = predict([item()], 'test', prompt_variant=variant, model=object())[0]
            self.assertNotIn('scoring', row['config'])
            self.assertEqual(row['status'], 'ok')
            self.assertEqual(row['result']['spans'][0]['confidence'], .8)

    def test_retired_options_and_variants_fail_before_generation(self):
        with patch('inference.hard_generation.generate') as generate:
            for variant in ('auto', 'legacy', 'compact_probability', 'critical_trimmed'):
                with self.assertRaisesRegex(ValueError, 'prompt variant'):
                    predict([], 'test', prompt_variant=variant)
            with self.assertRaises(TypeError):
                predict([item()], 'test', scoring='score10')
        generate.assert_not_called()


if __name__ == '__main__':
    unittest.main()
