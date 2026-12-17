"""Trailing JSON parsing and the parquet sampling entry point."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from data.run_inst_mt_sampling import main
from inference.inst_mt_prompts import build_translation_prompt
from inference.run_inst_mt import InstructEngine, run_translation_stage
from utils.helpers import extract_json_translation_response


class JsonTranslationTests(unittest.TestCase):
    def test_final_json_after_analysis_with_earlier_objects(self):
        translation = '引用 "{词}"\n正文 ``` 含反斜线 \\ 和 emoji 🙂'
        analysis = 'Earlier example {"translation": "example"}.\nAnalyze {ambiguity}.'
        for fence in (None, '', 'json', 'JSON'):
            with self.subTest(fence=fence):
                result = json.dumps({'translation': translation}, ensure_ascii=False)
                if fence is not None:
                    result = f'```{fence}\n{result}\n```'
                response = f'  {analysis}\n\n{result}\n '
                self.assertEqual(extract_json_translation_response(response), {
                    'analysis': analysis, 'translation': translation,
                })

    def test_invalid_or_incomplete_json_response(self):
        for response in (
            None, '', '{"translation": "result"}',
            'Analysis\n{"translation": "result"}\ntrailing commentary',
            'Analysis\n{"translation": "truncated',
            'Analysis\n{"translation": null}',
            'Analysis\n{"translation": ["result"]}',
            'Analysis\n{"translation": "  "}',
            'Analysis\n{"nested": {"translation": "result"}}',
            'Analysis\n{"translation": "result"}\n```',
        ):
            with self.subTest(response=response):
                self.assertIsNone(extract_json_translation_response(response))

    def test_json_source_roundtrip(self):
        source = 'Line 1\n"quotes", {braces}, ``` and </source>'
        for version in ('json_thinking', 'json_no_thinking', 'guided_json_no_thinking'):
            with self.subTest(version=version):
                prompt = build_translation_prompt('en', 'zh', source, version)
                instructions, payload = prompt.split('\n\nInput JSON:\n', 1)
                self.assertEqual(json.loads(payload), {
                    'source_lang': 'English', 'target_lang': 'Chinese', 'source_text': source,
                })
                self.assertIn('Translate the complete source text', instructions)
                self.assertIn('Output only one JSON object', instructions)
                self.assertNotIn('analyze', instructions)

    def test_json_thinking_translation_stage_extracts_only_final_answer(self):
        def render(messages, **kwargs):
            prompt = json.loads(messages[0]['content'].split('\n\nInput JSON:\n', 1)[1])
            self.assertEqual(prompt['source_text'], 'Hello')
            self.assertTrue(kwargs['enable_thinking'])
            return messages[0]['content']

        completions = [
            '<think>Greeting.</think>\n{"translation": "你好"}',
            'Polite greeting.</think>\n```json\n{"translation": "您好"}\n```',
            '<think>Draft.\n{"translation": "草稿"}',
            'Greeting.</think>\nExtra prose.\n{"translation": "你好"}',
        ]

        def generate(prompts, params):
            self.assertNotIn('structured_outputs', params)
            return [SimpleNamespace(outputs=[SimpleNamespace(text=text)]) for text in completions]

        engine = InstructEngine(SimpleNamespace(generate=generate), SimpleNamespace(apply_chat_template=render))
        with patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)}):
            result = run_translation_stage(
                ['Hello'] * len(completions), 'en', 'zh', model=engine,
                prompt_version='json_thinking', retry=0,
            )
        self.assertEqual(result['translations'], ['你好', '您好', None, None])
        self.assertEqual(result['thinking'][:2], ['Greeting.', 'Polite greeting.'])
        self.assertTrue(all(not analysis for analysis in result['analyses']))

    def test_json_no_thinking_accepts_direct_answer(self):
        def render(messages, **kwargs):
            self.assertFalse(kwargs['enable_thinking'])
            return messages[0]['content']

        def generate(prompts, params):
            return [SimpleNamespace(outputs=[SimpleNamespace(text='{"translation": "你好"}')])]

        engine = InstructEngine(SimpleNamespace(generate=generate), SimpleNamespace(apply_chat_template=render))
        with patch.dict(sys.modules, {'vllm': SimpleNamespace(SamplingParams=lambda **kwargs: kwargs)}):
            result = run_translation_stage(
                ['Hello'], 'en', 'zh', model=engine, prompt_version='json_no_thinking', retry=0,
            )
        self.assertEqual(result['translations'], ['你好'])
        self.assertEqual(result['thinking'], [None])

    def test_guided_json_sampling_entry_point_retries_and_saves_candidates(self):
        calls = []

        def generate(prompts, params):
            calls.append((prompts, params))
            values = ['{"translation": "你好"}', 'incomplete'] if len(calls) == 1 else [
                '{"translation": "您好"}'
            ]
            return [SimpleNamespace(outputs=[SimpleNamespace(text=value, token_ids=[1])]) for value in values]

        def render(messages, **kwargs):
            prompt = json.loads(messages[0]['content'].split('\n\nInput JSON:\n', 1)[1])
            self.assertEqual(prompt['source_text'], 'Hello')
            self.assertFalse(kwargs['enable_thinking'])
            return messages[0]['content']

        engine = InstructEngine(SimpleNamespace(generate=generate), SimpleNamespace(apply_chat_template=render))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.parquet'
            output = Path(directory) / 'output.parquet'
            pd.DataFrame([dict(src_text='Hello', src_lang='en', trg_lang='zh')]).to_parquet(source)
            with patch('data.run_inst_mt_sampling.init_inst_model', return_value=engine), patch.dict(
                sys.modules, {
                    'vllm': SimpleNamespace(SamplingParams=lambda **kwargs: kwargs),
                    'vllm.sampling_params': SimpleNamespace(StructuredOutputsParams=lambda **kwargs: kwargs),
                }
            ):
                main(str(source), str(output), 'fake-model', sampling_n=2, deduplicate=False,
                     prompt_version='guided_json_no_thinking', min_p=0.0, retry=1)
            self.assertEqual(pd.read_parquet(output).mt_sampling_text.iloc[0].tolist(), ['你好', '您好'])
        self.assertEqual(len(calls[0][0]), 2)
        self.assertEqual(len(calls[1][0]), 1)
        for _, params in calls:
            self.assertEqual(params['min_p'], 0.0)
            self.assertEqual(params['structured_outputs']['json'], {
                'type': 'object',
                'properties': {'translation': {'type': 'string', 'minLength': 1}},
                'required': ['translation'],
                'additionalProperties': False,
            })


if __name__ == '__main__':
    unittest.main()
