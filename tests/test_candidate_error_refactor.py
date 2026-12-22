"""Memory APIs, whole-request vLLM submission, artifacts, and dependency boundaries."""
import ast
from importlib.util import find_spec
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data.candidate_error_workflow import annotate as save_annotations
from inference.candidate_error_generation import run_requests
from inference.run_inst_candidate_error_prediction import predict as predict_inst
from inference.run_oss_candidate_error_prediction import predict as predict_oss
from inference.run_oss_candidate_error_annotation import annotate
from tests.test_candidate_error_pipeline import item, span
from utils.candidate_error_protocol import identity, read_jsonl


ROOT = Path(__file__).resolve().parents[1]


class CandidateRefactorTests(unittest.TestCase):
    def test_retained_prompt_text_matches_frozen_hashes(self):
        import hashlib
        from inference.candidate_error_prompts import build_prediction_prompt
        from inference.oss_candidate_error_prompts import build_annotation_prompt
        fixture = {'src_text': 'The board did not approve.', 'candidate': '董事会批准了。', 'src_lang': 'en', 'trg_lang': 'zh', 'ref_text': '董事会没有批准。', 'comment': 'test'}
        expected = {
            'critical_combined_minor': '87a666cf1b9025d5b4b01aac9d8eeab4fd479768f5e6a50d667b324bb60db6d2',
            'critical_micro': '84f4dd2d331a9c1dcef8babd153da4d85d9f6cce026ce4bbe4836629d586ad2d',
            'critical_micro_fit': 'fd144eedd8320897a8af931053e1d5ff042f8a4b64b1218c4f61b4bd1a48988c',
        }
        for variant, checksum in expected.items():
            prompt = build_prediction_prompt(fixture, variant)
            self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(), checksum, variant)
        self.assertEqual(hashlib.sha256(build_annotation_prompt(fixture).encode()).hexdigest(),
                         'e3169a746a736ac8c71259bc2421e5ed77318277e596c4e274f14f52c994b529')

    def test_inference_has_no_reverse_imports_or_file_processing(self):
        paths = list((ROOT / 'inference').glob('*candidate*.py'))
        self.assertEqual(len(list((ROOT / 'inference').glob('*candidate*prompts.py'))), 2)
        for path in paths:
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or '').split('.')[0], ('data', 'eval', 'scripts', 'pathlib'), path)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, ('open', 'read_jsonl', 'write_json', 'write_jsonl'), path)
                if isinstance(node, ast.arg):
                    self.assertNotIn(node.arg, ('input_file', 'output_path', 'output_dir', 'batch_size',
                                               'dual', 'fixed', 'proposals', 'json_mode'), path)

    def test_memory_inputs_order_missing_and_empty(self):
        inputs = [dict(item(), candidate=None), dict(item(), row_id=1), dict(item(), row_id=2)]
        def generate(prompts, validators, **options):
            self.assertEqual(len(prompts), 2)
            return [dict(parsed=validator({'spans': []})) for validator in validators]
        for predict in (predict_inst, predict_oss):
            with patch('inference.hard_generation.generate', side_effect=generate), \
                 patch('builtins.open', side_effect=AssertionError('file IO in inference')):
                rows = predict(inputs, 'test', model=object())
                self.assertEqual(predict([], 'test'), [])
            self.assertEqual([r['id'] for r in rows], [identity(it) for it in inputs])
            self.assertEqual([r['status'] for r in rows], ['failed', 'ok', 'ok'])
            self.assertIsNone(rows[0]['result'])
            self.assertEqual(rows[1]['result']['spans'], [])

    def test_invalid_input_and_removed_options_fail_without_generation(self):
        for function in (predict_inst, predict_oss, annotate):
            for inputs in ('input.jsonl', {'candidate': 'text'}, [item(), item()]):
                with self.subTest(function=function, inputs=inputs), self.assertRaises((TypeError, ValueError)):
                    function(inputs, 'test')
            for option in ('dual', 'proposals', 'json_mode', 'batch_size', 'output_path'):
                with self.subTest(option=option), self.assertRaises(TypeError):
                    function([item()], 'test', **{option: True})

    def test_all_requests_reach_adapter_in_one_submission(self):
        inputs = [dict(item(), row_id=i) for i in range(97)]
        def generate(prompts, validators, **options):
            self.assertEqual(len(prompts), 97)
            return [dict(parsed=validator({'spans': []})) for validator in validators]
        for function in (predict_inst, predict_oss):
            with patch('inference.hard_generation.generate', side_effect=generate) as call:
                rows = function(inputs, 'test', model=object())
            self.assertEqual(len(rows), 97)
            self.assertEqual(call.call_count, 1)

    def test_actual_adapters_retry_all_and_only_failed_requests(self):
        from inference.hard_generation import generate
        from inference import run_oss_SQM, run_oss_diverse_mt, run_inst_mt
        prompts = [str(i) for i in range(65)]
        validators = [lambda value: value for _ in prompts]
        for backend in ('inst', 'oss'):
            calls = []
            def render_outputs(inputs, sampling_params):
                calls.append(list(inputs))
                # Two invalid first responses; only these must enter the second call.
                return [SimpleNamespace(outputs=[SimpleNamespace(
                    text='bad' if len(calls) == 1 and int(value) in (1, 64) else '{"spans":[]}',
                    token_ids='bad' if len(calls) == 1 and int(value) in (1, 64) else '{"spans":[]}',
                    finish_reason='stop')]) for value in inputs]
            model = SimpleNamespace(generate=render_outputs)
            if backend == 'inst':
                model = SimpleNamespace(model=model)
            encoding = SimpleNamespace(stop_tokens_for_assistant_actions=lambda: [])
            with self.subTest(backend=backend), \
                 patch.dict(sys.modules, vllm=SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw))), \
                 patch('inference.run_inst_mt._render_prompt', side_effect=lambda engine, prompt, thinking: prompt), \
                 patch('inference.run_oss_SQM.load_encoding', return_value=encoding), \
                 patch('inference.run_oss_diverse_mt._prepare_inputs', side_effect=lambda prompts, *args: prompts), \
                 patch('inference.run_oss_diverse_mt._response_text', side_effect=lambda tokens, enc: (None, tokens)):
                rows = generate(prompts, validators, backend=backend, model_path='test', model=model, retry=1)
            self.assertEqual(calls, [prompts, ['1', '64']])
            self.assertTrue(all(r['parsed'] == {'spans': []} for r in rows))
            self.assertEqual([len(rows[i]['attempts']) for i in (0, 1, 64)], [1, 2, 2])

    def test_review_adjudication_preserves_stages_and_failures(self):
        calls = []
        def generate(prompts, validators, **options):
            stage = ['initial', 'independent', 'review', 'adjudication'][len(calls)]
            calls.append(stage)
            value = {'spans': [span()]} if stage == 'initial' else {'spans': []}
            return [dict(parsed=None if stage == 'adjudication' else validate(value), attempts=[])
                    for validate in validators]
        with patch('inference.hard_generation.generate', side_effect=generate):
            row = annotate([item()], 'test', model=object())[0]
        self.assertEqual(calls, ['initial', 'independent', 'review', 'adjudication'])
        self.assertTrue(row['disputed'])
        self.assertEqual(row['status'], 'failed')
        self.assertIsNone(row['result'])
        self.assertEqual(list(row['annotation_stages']), calls)

    def test_only_final_annotation_artifacts_are_saved(self):
        def generate(prompts, validators, **options):
            return [dict(parsed=validate({'spans': []}), attempts=[]) for validate in validators]
        with tempfile.TemporaryDirectory() as tmp, patch('inference.hard_generation.generate', side_effect=generate):
            root = Path(tmp)
            save_annotations([item()], root / 'silver', 'test', model=object())
            self.assertEqual({p.name for p in (root / 'silver').iterdir()}, {'final.jsonl', 'summary.json'})
            stages = read_jsonl(root / 'silver' / 'final.jsonl')[0]['annotation_stages']
            self.assertEqual(stages['initial']['result'], {'spans': []})
            self.assertNotIn('adjudication', stages)
            save_annotations([], root / 'empty', 'test')
            self.assertEqual(read_jsonl(root / 'empty' / 'final.jsonl'), [])

    @unittest.skipUnless(find_spec('scripts.audit_candidate_error_pilot'), 'Historical audit script unavailable')
    def test_historical_annotation_stage_reader(self):
        from scripts.audit_candidate_error_pilot import read_annotation_stage

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'final.jsonl').write_text('{"id":"x"}\n')
            (root / 'initial.jsonl').write_text('{"id":"x","status":"failed"}\n')
            self.assertEqual(read_annotation_stage(root, 'initial'), [{'id': 'x', 'status': 'failed'}])

    def test_generation_count_mismatch_is_rejected(self):
        with patch('inference.hard_generation.generate', return_value=[]), self.assertRaisesRegex(ValueError, 'count'):
            run_requests([item()], ['prompt'], model_path='test', model=object())


if __name__ == '__main__':
    unittest.main()
