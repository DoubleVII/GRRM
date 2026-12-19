"""RL annotation conversion without model or tokenizer dependencies."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from inference.candidate_error_prompts import build_prediction_prompt
from scripts.prepare_RL_candidate_error_prediction_training_data import build_records, main
from utils.candidate_error_protocol import identity


def sample(index=0, severity="major", unanchored=False):
    item = dict(
        data_id="tiny",
        row_id=index,
        candidate_model="inst",
        candidate_index=0,
        src_text="one two three",
        candidate="translation",
        src_lang="en",
        trg_lang="zh",
        ref_text="SECRET",
        comment="SECRET",
    )
    span = dict(
        source_span=None if unanchored else "one",
        severity=severity,
        explanation="mismatch",
        error_type="addition" if unanchored else "meaning",
        external_info_need="unclear",
    )
    return dict(id=identity(item), item=item, status="ok", result=dict(spans=[span]))


class CandidateErrorRLTests(unittest.TestCase):
    def test_switch_both_severities_and_empty_reference(self):
        for severity in ("major", "minor"):
            row = sample(severity=severity, unanchored=True)
            records, counts = build_records([row])
            self.assertEqual(len(records), 1)
            self.assertEqual(json.loads(records[0]["reward_model"]["ground_truth"]), {"spans": []})
            self.assertEqual(records[0]["extra_info"]["unanchored_span_count"], 1)
            self.assertEqual(counts["empty_reference"], 1)
            records, counts = build_records([row], drop_unanchored_spans=True)
            self.assertEqual(records, [])
            self.assertEqual(counts["dropped_unanchored_rows"], 1)
        mixed = sample()
        mixed["result"]["spans"].extend(sample(unanchored=True)["result"]["spans"])
        records, _ = build_records([mixed])
        self.assertEqual(len(json.loads(records[0]["reward_model"]["ground_truth"])["spans"]), 1)
        self.assertEqual(build_records([mixed], drop_unanchored_spans=True)[0], [])

    def test_prompt_and_major_only(self):
        row = sample()
        row["result"]["spans"] += sample(severity="minor")["result"]["spans"]
        record = build_records([row], think_tag="thinking")[0][0]
        prompt = record["prompt"][0]["content"]
        self.assertEqual(prompt, build_prediction_prompt(row["item"], "critical_micro_fit"))
        self.assertNotIn("SECRET", prompt)
        self.assertEqual(record["extra_info"]["think_tag"], "thinking")
        self.assertEqual(len(json.loads(record["reward_model"]["ground_truth"])["spans"]), 1)
        self.assertEqual(len(json.loads(record["extra_info"]["minor_spans"])), 1)
        self.assertEqual(set(record), {"data_source", "prompt", "ability", "reward_model", "extra_info"})

    def test_inst_variants_and_defaults(self):
        row = sample()
        for variant in ("critical_combined_minor", "critical_micro_fit", "critical_micro"):
            with self.subTest(variant=variant):
                record = build_records([row], prompt_type="inst", prompt_variant=variant)[0][0]
                self.assertEqual(
                    record["prompt"][0]["content"], build_prediction_prompt(row["item"], variant)
                )
                self.assertNotIn("SECRET", record["prompt"][0]["content"])
                self.assertEqual(record["extra_info"]["prompt_type"], "inst")
                self.assertEqual(record["extra_info"]["prompt_variant"], variant)
                self.assertEqual(record["extra_info"]["response_format"], "candidate_relaxed")
                # Direct --prompt_variant calls remain supported without prompt_type.
                self.assertEqual(record["prompt"], build_records([row], prompt_variant=variant)[0][0]["prompt"])
        self.assertEqual(
            build_records([row], prompt_type="inst")[0][0]["extra_info"]["prompt_variant"], "critical_micro"
        )
        for kwargs in (dict(prompt_type="bad"), dict(prompt_type="inst", prompt_variant="unknown")):
            with self.assertRaises(ValueError):
                build_records([], **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "final.jsonl"
            source.write_text(json.dumps(row))
            for variant in ("critical_combined_minor", "critical_micro_fit", "critical_micro"):
                destination = Path(tmp) / (variant + ".parquet")
                main(str(source), str(destination), prompt_type="inst", prompt_variant=variant)
                record = pd.read_parquet(destination).iloc[0]
                self.assertEqual(record.extra_info["prompt_variant"], variant)
                self.assertEqual(
                    record.prompt[0]["content"], build_prediction_prompt(row["item"], variant)
                )

    def test_filters_duplicates_limits(self):
        invalid = sample(1)
        invalid["result"]["spans"][0]["source_span"] = "absent"
        failed = sample(2)
        failed["status"] = "failed"
        bad_id = sample(3)
        bad_id["id"] = "wrong"
        records, counts = build_records([invalid, failed, bad_id, sample(4), sample(5)], max_samples=1)
        self.assertEqual(len(records), 1)
        for key in ("invalid_annotation", "not_ok", "invalid_identity", "over_sample_limit"):
            self.assertEqual(counts[key], 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_records([sample(), sample()])
        for kwargs in (dict(drop_unanchored_spans="false"), dict(max_samples=-1), dict(think_tag="<think>")):
            with self.assertRaises(ValueError):
                build_records([], **kwargs)

    def test_parquet_file_directory_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input/a/final.jsonl"
            source.parent.mkdir(parents=True)
            rows = [sample(i) for i in range(8)]
            source.write_text("\n".join(json.dumps(row) for row in rows))
            destination = root / "single.parquet"
            main(str(source), str(destination))
            first = pd.read_parquet(destination)
            main(str(source), str(destination))
            self.assertEqual(first.extra_info.tolist(), pd.read_parquet(destination).extra_info.tolist())
            self.assertEqual(len(first), 8)
            main(str(root / "input"), str(root / "output"))
            self.assertTrue((root / "output/a.parquet").is_file())
            bad = copy.deepcopy(rows[0])
            bad["result"]["spans"] = sample(unanchored=True)["result"]["spans"]
            source.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "No valid RL"):
                main(str(source), str(destination), drop_unanchored_spans=True)


if __name__ == "__main__":
    unittest.main()
