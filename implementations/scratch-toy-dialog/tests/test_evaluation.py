import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.artifacts import load_checkpoint, sha256_file
from toy_slm.config import ModelConfig, TrainConfig
from toy_slm.data import pretrain_batch, read_jsonl, split_documents
from toy_slm.evaluation import _safe_perplexity, evaluate
from toy_slm.model import ToySLM
from toy_slm.training import train_pretrain
from toy_slm.tokenizer import ByteTokenizer


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data"
REQUIRED_REPORT_FIELDS = {
    "schema_version",
    "artifact_kind",
    "checkpoint_sha256",
    "data_sha256",
    "tokenizer_fingerprint",
    "model_config",
    "seed",
    "parameter_count",
    "metrics",
    "generations",
    "elapsed_seconds",
    "environment",
    "peak_memory_bytes",
}


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / "pretrain.jsonl"
        rows = read_jsonl(FIXTURE_DIR / "pretrain.jsonl", "pretrain")[:8]
        self.data.write_text(
            "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
            encoding="utf-8",
        )
        self.config = ModelConfig(
            vocab_size=260,
            hidden_size=16,
            num_layers=1,
            num_heads=2,
            max_seq_len=48,
        )
        self.checkpoint = train_pretrain(
            self.config,
            TrainConfig(seed=13, batch_size=2, max_steps=1, validation_fraction=0.5),
            self.data,
            self.root / "run",
        )

    def test_held_out_loss_and_perplexity_match_independent_computation(self):
        output = self.root / "evaluation.json"
        report = evaluate(self.checkpoint, self.data, "pretrain", output)
        _, held_out = split_documents(read_jsonl(self.data, "pretrain"), 0.5)
        loaded = load_checkpoint(self.checkpoint)
        model = ToySLM(self.config)
        model.load_state_dict(loaded["model_state"], strict=True)
        model.eval()
        total_loss = 0.0
        token_count = 0
        with torch.no_grad():
            for index in range(len(held_out)):
                batch = pretrain_batch(held_out, ByteTokenizer(), 48, [index])
                logits = model(batch["input_ids"])
                total_loss += float(F.cross_entropy(
                    logits.reshape(-1, 260),
                    batch["labels"].reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                ))
                token_count += int((batch["labels"] != -100).sum())
        expected_loss = total_loss / token_count
        self.assertEqual(report, json.loads(output.read_text(encoding="utf-8")))
        self.assertEqual(report["metrics"]["document_count"], len(held_out))
        self.assertEqual(report["metrics"]["token_count"], token_count)
        self.assertAlmostEqual(report["metrics"]["loss"], expected_loss, places=6)
        self.assertAlmostEqual(
            report["metrics"]["perplexity"], math.exp(expected_loss),
            delta=math.exp(expected_loss) * 1e-6,
        )
        self.assertFalse(report["metrics"]["perplexity_overflow"])

    def test_report_contains_required_lineage_environment_and_generation_records(self):
        report = evaluate(self.checkpoint, self.data, "pretrain", self.root / "report.json")
        self.assertEqual(set(report), REQUIRED_REPORT_FIELDS)
        self.assertEqual(report["schema_version"], 1)
        self.assertEqual(report["artifact_kind"], "evaluation")
        self.assertEqual(report["checkpoint_sha256"], sha256_file(self.checkpoint))
        self.assertEqual(report["data_sha256"], {"pretrain": sha256_file(self.data)})
        self.assertEqual(report["model_config"], load_checkpoint(self.checkpoint)["metadata"]["model_config"])
        self.assertEqual(report["seed"], 13)
        self.assertEqual(report["parameter_count"], ToySLM(self.config).parameter_count())
        self.assertIsInstance(report["elapsed_seconds"], float)
        self.assertGreaterEqual(report["elapsed_seconds"], 0.0)
        self.assertIn("python", report["environment"])
        self.assertIn("torch", report["environment"])
        self.assertIn("platform", report["environment"])
        self.assertTrue(report["peak_memory_bytes"] is None or type(report["peak_memory_bytes"]) is int)
        self.assertTrue(report["generations"])
        for generation in report["generations"]:
            self.assertEqual(set(generation), {"prompt", "settings", "token_ids", "text"})
            self.assertEqual(generation["settings"], {"max_new_tokens": 8, "strategy": "greedy"})
            self.assertIsInstance(generation["prompt"], str)
            self.assertTrue(all(type(token) is int for token in generation["token_ids"]))

    def test_cuda_availability_does_not_change_cpu_model_device_or_memory_reporting(self):
        with (
            mock.patch("toy_slm.evaluation.torch.cuda.is_available", return_value=True),
            mock.patch("toy_slm.evaluation.torch.cuda.max_memory_allocated", return_value=999) as cuda_memory,
        ):
            report = evaluate(self.checkpoint, self.data, "pretrain", self.root / "cpu-report.json")
        self.assertEqual(next(ToySLM(self.config).parameters()).device.type, "cpu")
        self.assertEqual(report["environment"]["device"], "cpu")
        cuda_memory.assert_not_called()
        self.assertTrue(report["peak_memory_bytes"] is None or type(report["peak_memory_bytes"]) is int)

    def test_repeated_evaluation_generates_identical_token_ids(self):
        first = evaluate(self.checkpoint, self.data, "pretrain", self.root / "first.json")
        second = evaluate(self.checkpoint, self.data, "pretrain", self.root / "second.json")
        self.assertEqual(first["generations"], second["generations"])

    def test_perplexity_overflow_is_json_safe_and_nonfinite_loss_is_rejected(self):
        self.assertEqual(_safe_perplexity(0.0), 1.0)
        self.assertIsNone(_safe_perplexity(10000.0))
        for loss in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(loss=loss), self.assertRaisesRegex(ValueError, "finite"):
                _safe_perplexity(loss)

    def test_stage_mismatch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "stage"):
            evaluate(self.checkpoint, FIXTURE_DIR / "sft.jsonl", "sft", self.root / "invalid.json")
        self.assertFalse((self.root / "invalid.json").exists())

    def test_empty_held_out_split_is_rejected(self):
        checkpoint = train_pretrain(
            self.config,
            TrainConfig(seed=13, batch_size=2, max_steps=1, validation_fraction=0.0),
            self.data,
            self.root / "no-validation",
        )
        with self.assertRaisesRegex(ValueError, "held-out"):
            evaluate(checkpoint, self.data, "pretrain", self.root / "empty.json")


if __name__ == "__main__":
    unittest.main()
