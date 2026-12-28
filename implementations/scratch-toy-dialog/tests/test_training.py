import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
import unittest
from unittest import mock
import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Failed to initialize NumPy.*")
    import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.artifacts import load_checkpoint, sha256_file
from toy_slm.config import ModelConfig, TrainConfig
from toy_slm.data import read_jsonl
from toy_slm.training import train_pretrain, train_sft


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data"


def write_four_documents(directory):
    path = Path(directory) / "four.jsonl"
    rows = read_jsonl(FIXTURE_DIR / "pretrain.jsonl", "pretrain")[:4]
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    return path


def model_config(sequence=32, hidden=32):
    return ModelConfig(
        vocab_size=260,
        hidden_size=hidden,
        num_layers=2,
        num_heads=2,
        max_seq_len=sequence,
    )


def metrics(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_nested_exact(testcase, expected, actual):
    if isinstance(expected, torch.Tensor):
        testcase.assertIsInstance(actual, torch.Tensor)
        testcase.assertTrue(torch.equal(expected, actual))
    elif isinstance(expected, dict):
        testcase.assertEqual(set(expected), set(actual))
        for key in expected:
            assert_nested_exact(testcase, expected[key], actual[key])
    elif isinstance(expected, (list, tuple)):
        testcase.assertIsInstance(actual, type(expected))
        testcase.assertEqual(len(expected), len(actual))
        for left, right in zip(expected, actual):
            assert_nested_exact(testcase, left, right)
    else:
        testcase.assertEqual(expected, actual)


class PretrainingTests(unittest.TestCase):
    def test_fixed_cpu_overfit_criterion(self):
        started = time.monotonic()
        with tempfile.TemporaryDirectory() as directory:
            data = write_four_documents(directory)
            checkpoint = train_pretrain(
                model_config(),
                TrainConfig(seed=13, batch_size=2, max_steps=30, validation_fraction=0.0),
                data,
                Path(directory) / "run",
            )
            records = metrics(checkpoint.parent / "metrics.jsonl")
            self.assertEqual(len(records), 30)
            first = statistics.mean(record["loss"] for record in records[:10])
            last = statistics.mean(record["loss"] for record in records[-10:])
            self.assertLess(last, first * 0.95, (first, last))
            loaded = load_checkpoint(checkpoint)
            self.assertEqual(loaded["metadata"]["parent_sha256"], None)
            self.assertEqual(loaded["metadata"]["data_sha256"], {"pretrain": sha256_file(data)})
            self.assertEqual(loaded["training_state"]["global_step"], 30)
        self.assertLess(time.monotonic() - started, 120)

    def test_uninterrupted_and_resumed_final_states_are_exactly_equal(self):
        with tempfile.TemporaryDirectory() as directory:
            data = write_four_documents(directory)
            root = Path(directory)
            uninterrupted_config = TrainConfig(seed=13, batch_size=2, max_steps=6, gradient_accumulation=2, validation_fraction=0.0)
            uninterrupted_path = train_pretrain(model_config(16, 16), uninterrupted_config, data, root / "full")
            uninterrupted = load_checkpoint(uninterrupted_path)
            partial = uninterrupted_path.parent / "steps" / "pretrain-00000003.pt"
            resumed = load_checkpoint(train_pretrain(model_config(16, 16), uninterrupted_config, data, root / "resumed", resume_from=partial))
            assert_nested_exact(self, uninterrupted["model_state"], resumed["model_state"])
            assert_nested_exact(self, uninterrupted["optimizer_state"], resumed["optimizer_state"])
            self.assertEqual(uninterrupted["training_state"]["global_step"], 6)
            self.assertEqual(resumed["training_state"]["global_step"], 6)
            for key in (
                "epoch",
                "next_document_cursor",
                "microbatch_cursor",
                "accumulation_count",
                "data_order_sha256",
                "scheduler_last_step",
                "python_rng_state",
                "torch_rng_state",
                "cuda_rng_states",
            ):
                assert_nested_exact(self, uninterrupted["training_state"][key], resumed["training_state"][key])
            assert_nested_exact(self, uninterrupted["scheduler_state"], resumed["scheduler_state"])
            self.assertEqual(resumed["metadata"]["parent_sha256"], sha256_file(partial))

    def test_resume_rejects_changed_total_step_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            data = write_four_documents(directory)
            root = Path(directory)
            config = model_config(16, 16)
            original = train_pretrain(config, TrainConfig(max_steps=3, validation_fraction=0.0), data, root / "original")
            boundary = original.parent / "steps" / "pretrain-00000002.pt"
            with self.assertRaisesRegex(ValueError, "configuration"):
                train_pretrain(config, TrainConfig(max_steps=4, validation_fraction=0.0), data, root / "changed", resume_from=boundary)

    def test_cosine_schedule_accumulation_and_gradient_clipping(self):
        with tempfile.TemporaryDirectory() as directory:
            data = write_four_documents(directory)
            config = TrainConfig(seed=13, batch_size=2, max_steps=4, learning_rate=0.01, gradient_accumulation=2, grad_clip=0.5, validation_fraction=0.0)
            original_clip = torch.nn.utils.clip_grad_norm_
            calls = []

            def recording_clip(parameters, max_norm, *args, **kwargs):
                calls.append(max_norm)
                return original_clip(parameters, max_norm, *args, **kwargs)

            torch.nn.utils.clip_grad_norm_ = recording_clip
            try:
                checkpoint = train_pretrain(model_config(16, 16), config, data, Path(directory) / "run")
            finally:
                torch.nn.utils.clip_grad_norm_ = original_clip
            self.assertEqual(calls, [0.5] * 4)
            records = metrics(checkpoint.parent / "metrics.jsonl")
            expected_lrs = [0.01 * 0.5 * (1.0 + math.cos(math.pi * step / 4)) for step in range(1, 5)]
            for record, expected in zip(records, expected_lrs):
                self.assertAlmostEqual(record["learning_rate"], expected, places=12)
            loaded = load_checkpoint(checkpoint)
            self.assertEqual(loaded["training_state"]["microbatch_cursor"], 0)
            self.assertEqual(loaded["training_state"]["accumulation_count"], 0)
            self.assertEqual(loaded["training_state"]["scheduler_last_step"], 4)

    def test_resume_rejects_changed_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            data = write_four_documents(directory)
            config = TrainConfig(max_steps=2, validation_fraction=0.0)
            partial = train_pretrain(model_config(16, 16), config, data, Path(directory) / "partial")
            data.write_text(data.read_text(encoding="utf-8") + '{"text":"Changed"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "data"):
                train_pretrain(model_config(16, 16), config, data, Path(directory) / "resumed", resume_from=partial)


class SftTests(unittest.TestCase):
    def test_resume_rejects_changed_parent_before_metrics_or_optimizer_construction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pretrain_data = write_four_documents(directory)
            config = model_config(72, 16)
            original_train = TrainConfig(seed=13, max_steps=2, validation_fraction=0.0)
            parent_a = train_pretrain(
                config, TrainConfig(seed=13, max_steps=1, validation_fraction=0.0),
                pretrain_data, root / "parent-a",
            )
            original = train_sft(
                config, original_train, FIXTURE_DIR / "sft.jsonl", parent_a, root / "original-sft",
            )
            resume = original.parent / "steps" / "sft-00000001.pt"
            parent_b = train_pretrain(
                config, TrainConfig(seed=14, max_steps=1, validation_fraction=0.0),
                pretrain_data, root / "parent-b",
            )
            self.assertNotEqual(sha256_file(parent_a), sha256_file(parent_b))
            resumed_output = root / "resumed-sft"
            with mock.patch(
                "toy_slm.training.torch.optim.AdamW",
                side_effect=AssertionError("optimizer must not be constructed"),
            ):
                with self.assertRaisesRegex(ValueError, "parent lineage"):
                    train_sft(
                        config, original_train, FIXTURE_DIR / "sft.jsonl", parent_b,
                        resumed_output, resume_from=resume,
                    )
            self.assertFalse((resumed_output / "metrics.jsonl").exists())
            self.assertFalse(resumed_output.exists())

    def test_sft_requires_compatible_parent_and_emits_linked_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pretrain_data = write_four_documents(directory)
            config = model_config(72, 16)
            train = TrainConfig(max_steps=1, validation_fraction=0.0)
            pretrained = train_pretrain(config, train, pretrain_data, root / "pretrain")
            checkpoint = train_sft(config, train, FIXTURE_DIR / "sft.jsonl", pretrained, root / "sft")
            loaded = load_checkpoint(checkpoint)
            self.assertEqual(loaded["metadata"]["stage"], "sft")
            self.assertEqual(loaded["metadata"]["parent_sha256"], sha256_file(pretrained))
            self.assertEqual(loaded["metadata"]["data_sha256"], {"sft": sha256_file(FIXTURE_DIR / "sft.jsonl")})
            incompatible = ModelConfig(vocab_size=260, hidden_size=32, num_layers=2, num_heads=2, max_seq_len=72)
            with self.assertRaisesRegex(ValueError, "model"):
                train_sft(incompatible, train, FIXTURE_DIR / "sft.jsonl", pretrained, root / "invalid")
            self.assertFalse((root / "invalid" / "metrics.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
