"""Explicit prediction parameters and model-specific option boundaries."""
import inspect
import json
import unittest
from unittest.mock import patch

from eval.candidate_error_core import count_item
from inference.run_candidate_error_prediction import predict as sft
from inference.run_inst_candidate_error_prediction import predict as inst
from inference.run_oss_candidate_error_matching import match
from inference.run_oss_candidate_error_prediction import predict as oss
from inference.candidate_error_prediction import predict_candidates
from tests.test_qwen_candidate_error import item


class PredictionInterfaceTests(unittest.TestCase):
    def test_signatures_are_explicit_and_backend_specific(self):
        for entry in (sft, inst, oss, predict_candidates):
            signature = inspect.signature(entry)
            self.assertFalse(any(p.kind == p.VAR_KEYWORD for p in signature.parameters.values()))
            for name in ('sampling_kwargs', 'retry', 'failure_mode', 'model',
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
            self.assertEqual(rows[0]['acceptance'], 'strict')

    def test_fallback_retains_unlocated_spans_in_latest_parseable_json(self):
        sample = dict(item(), src_text='Alpha and beta')
        latest = ('{"spans":[{"source_span":"absent","score":9,'
                  '"severity":"major","reason":"not grounded"}]}')
        generation = dict(parsed=None, attempts=[
            dict(response='{"spans":[{"source_span":"alpha","score":8,"severity":"major",'
                          '"reason":"omitted"}]}'),
            dict(response='{"spans":[{},{"source_span":"BETA","score":2,'
                          '"severity":"minor","reason":"nuance lost"}]}'),
            dict(response=latest),
            dict(response='malformed final answer'),
        ])
        for predict in (sft, inst, oss):
            with self.subTest(backend=predict.__module__), patch(
                'inference.hard_generation.generate', return_value=[generation]
            ) as generate:
                strict = predict([sample], 'test', retry=3)[0]
                relaxed = predict([sample], 'test', retry=3, failure_mode='fallback')[0]
                self.assertEqual(generate.call_args.kwargs['retry'], 3)
                self.assertEqual((strict['status'], strict['acceptance']), ('failed', 'failed'))
                self.assertIsNone(strict['result'])
                self.assertEqual((relaxed['status'], relaxed['acceptance']), ('ok', 'relaxed'))
                span, = relaxed['result']['spans']
                self.assertEqual((span['source_span'], span['source_start'], span['source_end']),
                                 ('absent', None, None))
                self.assertEqual(relaxed['fallback']['selected_attempt'], 2)
                self.assertEqual(relaxed['fallback']['raw_result'], {
                    'spans': [dict(source_span='absent', score=9, severity='major', reason='not grounded')]
                })
                self.assertFalse(relaxed['strict_valid'])
                self.assertIs(relaxed['generation'], generation)

    def test_semantic_matching_scores_unlocated_fallback_span(self):
        sample = dict(item(), src_text='The payment is due.')
        raw = dict(source_span='pay-ment', score=9, severity='major', reason='mistranslated')
        with patch('inference.hard_generation.generate', return_value=[
            dict(parsed=None, response=json.dumps(dict(spans=[raw])))
        ]):
            prediction, = sft([sample], 'test', failure_mode='fallback')
        gold_span = dict(source_span='payment', source_start=4, source_end=11,
                         severity='major', explanation='mistranslated')
        gold = dict(prediction, result=dict(spans=[gold_span]))
        mock_match = dict(status='ok', result=dict(pairs=[[0, 0]]))
        with patch('inference.run_oss_candidate_error_matching.run_requests',
                   return_value=[mock_match]) as generate:
            row, = match([prediction], [gold])
        context = json.loads(generate.call_args.args[1][0].split('\n', 1)[1])
        self.assertEqual(context['predicted'], [
            dict(source_span='pay-ment', source_start=None, source_end=None)
        ])
        metrics = count_item(row, 0.5, 'probability')
        self.assertEqual((metrics['tp'], metrics['covered_chars']), (1, 0))
        no_gold, = match([prediction], [dict(gold, result=dict(spans=[]))])
        self.assertEqual((no_gold['matching_status'], count_item(no_gold, 0.5, 'probability')['fp']),
                         ('skipped', 1))

    def test_fallback_accepts_json_without_candidate_error_fields(self):
        for answer, expected in (('{"note":"missing spans"}', {'note': 'missing spans'}),
                                 ('```json\nnull\n```', None)):
            with self.subTest(answer=answer), patch(
                'inference.hard_generation.generate', return_value=[dict(parsed=None, response=answer)]
            ):
                row = sft([item()], 'test', failure_mode='fallback')[0]
                self.assertEqual(row['acceptance'], 'relaxed')
                self.assertEqual(row['fallback']['raw_result'], expected)
                self.assertEqual(row['result']['spans'], [])

    def test_unparseable_fallback_is_empty_and_missing_candidate_remains_failed(self):
        missing = dict(item(), candidate_index=1, candidate=None)
        with patch('inference.hard_generation.generate',
                   return_value=[dict(parsed=None, response='malformed')]):
            unparseable, failed = sft([item(), missing], 'test', failure_mode='fallback')
        self.assertEqual((unparseable['status'], unparseable['acceptance']), ('ok', 'empty'))
        self.assertEqual(unparseable['result']['spans'], [])
        self.assertEqual(unparseable['fallback']['reason'], 'no_parseable_json')
        self.assertEqual((failed['status'], failed['acceptance']), ('failed', 'failed'))
        self.assertIsNone(failed['result'])
        with self.assertRaisesRegex(ValueError, 'failure_mode must be strict or fallback'):
            sft([], 'test', failure_mode='invalid')

    def test_json_variants_are_specific_to_inst_prediction(self):
        for predict in (sft, oss):
            for variant in ('json_thinking', 'json_no_thinking', 'guided_json_no_thinking'):
                with self.subTest(predict=predict.__module__, variant=variant):
                    with self.assertRaisesRegex(ValueError, 'prompt variant'):
                        predict([], 'test', prompt_variant=variant)


if __name__ == '__main__':
    unittest.main()
