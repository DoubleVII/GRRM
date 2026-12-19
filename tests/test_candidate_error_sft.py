"""SFT teacher round trips and dedicated inference contracts, without a GPU."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from data.run_candidate_error_prediction import main as predict_file
from inference.candidate_error_generation import online_one
from inference.candidate_error_prompts import build_prediction_prompt
from inference.run_candidate_error_prediction import predict
from scripts.prepare_SFT_candidate_error_prediction_training_data import (
    build_records, load_prediction_file, main as prepare,
)
from tests.test_qwen_candidate_error import item, output
from utils.candidate_error_response import validate_compact
from utils.helpers import split_thinking


def answer(empty=False):
    value = {'spans': []} if empty else output(score=2)
    if not empty:
        value['spans'][0]['severity'] = 'minor'
    return value


def teacher(empty=False):
    value = answer(empty)
    return dict(item=item(), status='ok', config={'scoring': 'score10'},
                result=validate_compact(value, item(), allow_minor=True),
                generation=dict(thinking='Compare the quantity.', response=json.dumps(value)))


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=False, enable_thinking=True)
        return list(range(100))


class CandidateErrorSftTests(unittest.TestCase):
    def test_prompt_semantics_and_no_format_directions(self):
        prompt = build_prediction_prompt(item(), 'critical_micro_fit')
        body, context = prompt.split('\nNow check this translation:\n')
        for removed in ('```', '# Analysis', '# Final', 'JSON', '"spans"', 'severity:'):
            self.assertNotIn(removed, body)
        for retained in ('MAJOR', '0-10', 'EXACT source_span', 'omissions', 'minor'):
            self.assertIn(retained, body)
        self.assertEqual(set(json.loads(context)), {'src_text', 'candidate', 'src_lang', 'trg_lang'})
        self.assertNotIn('SECRET', prompt)

    def test_offline_defaults_and_custom_configuration(self):
        def generate(prompts, validators, **kwargs):
            self.assertEqual(prompts, [build_prediction_prompt(item(), 'critical_micro_fit')])
            self.assertEqual(kwargs['enable_thinking'], self.enabled)
            self.assertEqual(kwargs['think_tag'], self.tag)
            return [dict(parsed=validators[0](answer(self.empty)))]
        for self.enabled, self.tag, self.empty in ((False, 'think', False), (True, 'thinking', True)):
            with patch('inference.hard_generation.generate', side_effect=generate):
                options = {} if not self.enabled else dict(enable_thinking='true', think_tag=self.tag)
                rows = predict([item()], 'model', **options)
            self.assertEqual(rows[0]['status'], 'ok')
            if not self.empty:
                self.assertEqual(rows[0]['result']['spans'][0]['confidence'], .2)
        with self.assertRaises(ValueError):
            predict([], 'model', think_tag='<think>')

    def test_online_tagged_and_separate_reasoning(self):
        for enabled, message in (
            (False, dict(content='<thinking>Compare.</thinking>' + json.dumps(answer()))),
            (True, dict(content=json.dumps(answer()), reasoning_content='Compare.')),
        ):
            raw = io.BytesIO(json.dumps({'choices': [{'message': message}]}).encode())
            with patch('inference.candidate_error_generation.urllib.request.urlopen', return_value=raw) as call:
                rows = predict([item()], 'model', base_url='http://test/v1',
                               enable_thinking=enabled, think_tag='thinking')
            request = json.loads(call.call_args.args[0].data)
            self.assertEqual(request['chat_template_kwargs'], {'enable_thinking': enabled})
            self.assertEqual(rows[0]['generation']['thinking'], 'Compare.')
            self.assertEqual(rows[0]['status'], 'ok')
        raw = io.BytesIO(json.dumps({'choices': [{'message': {'content': 'invalid'}}]}).encode())
        with patch('inference.candidate_error_generation.urllib.request.urlopen', return_value=raw):
            result = online_one('prompt', lambda x: x, base_url='http://test/v1',
                                model_path='model', backend='inst', retry=0)
        self.assertIsNone(result['parsed'])

    def test_file_entrypoint_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / 'input.jsonl', Path(tmp) / 'predictions.jsonl'
            source.write_text(json.dumps(item()) + '\n')
            with patch('inference.hard_generation.generate', return_value=[dict(parsed={'spans': []})]) as call:
                rows = predict_file(str(source), str(destination), 'model', think_tag='thinking')
            self.assertFalse(call.call_args.kwargs['enable_thinking'])
            self.assertEqual(call.call_args.kwargs['think_tag'], 'thinking')
            self.assertEqual(json.loads(destination.read_text()), rows[0])

    def test_teacher_roundtrip_and_filters(self):
        rows = [teacher(), teacher(True)]
        for change in ('failed', 'thinking', 'response', 'inconsistent', 'tags', 'scoring', 'item'):
            row = copy.deepcopy(teacher())
            if change == 'failed':
                row['status'] = 'failed'
            elif change in ('thinking', 'response'):
                row['generation'][change] = ''
            elif change == 'inconsistent':
                row['result'] = {'spans': []}
            elif change == 'tags':
                row['generation']['thinking'] = 'bad </thinking> content'
            elif change == 'scoring':
                row['config']['scoring'] = 'probability01'
            else:
                row['item'] = None
            rows.append(row)
        records, counts = build_records(rows, Tokenizer(), think_tag='thinking')
        self.assertEqual(counts['saved'], 2)
        self.assertEqual(counts['total'], 9)
        for reason in ('not_ok', 'missing_thinking', 'invalid_response', 'inconsistent_response',
                       'invalid_thinking_tags', 'unsupported_scoring', 'invalid_item'):
            self.assertEqual(counts[reason], 1)
        thinking, response = split_thinking(records[0]['messages'][1]['content'], 'thinking')
        self.assertEqual(thinking, teacher()['generation']['thinking'])
        self.assertEqual(response, teacher()['generation']['response'])
        records, counts = build_records([teacher()], Tokenizer(), max_length=99)
        self.assertEqual(records, [])
        self.assertEqual(counts['too_long'], 1)

    def test_parquet_roundtrip_limits_and_empty_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, destination = Path(tmp) / 'teacher.jsonl', Path(tmp) / 'train.parquet'
            source.write_text('\n'.join(json.dumps(teacher(empty)) for empty in (False, True)))
            self.assertEqual(len(list(load_prediction_file(source, max_samples=1))), 1)
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=Tokenizer()):
                prepare(str(source), str(destination), think_tag='thinking')
            frame = pd.read_parquet(destination)
            self.assertEqual(len(frame), 2)
            self.assertEqual(set(frame.think_tag), {'thinking'})
            self.assertEqual(set(frame.sequence_length), {100})
            with patch('transformers.AutoTokenizer.from_pretrained', return_value=Tokenizer()):
                with self.assertRaisesRegex(ValueError, 'No valid SFT'):
                    prepare(str(source), str(destination), max_length=99)


if __name__ == '__main__':
    unittest.main()
