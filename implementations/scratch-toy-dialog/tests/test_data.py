import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Failed to initialize NumPy.*")
    import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.data import pretrain_batch, read_jsonl, sft_batch, split_documents
from toy_slm.template import ChatTemplate
from toy_slm.tokenizer import ByteTokenizer


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "data"


class JsonlReaderTests(unittest.TestCase):
    def write(self, directory, content):
        path = Path(directory) / "records.jsonl"
        path.write_text(content, encoding="utf-8")
        return path

    def test_reads_valid_pretrain_and_sft_records(self):
        with tempfile.TemporaryDirectory() as directory:
            pretrain = self.write(directory, '{"text":"Blue is a color."}\n')
            self.assertEqual(read_jsonl(pretrain, "pretrain"), [{"text": "Blue is a color."}])
            conversation = {"conversations": [{"role": "user", "content": "One?"}, {"role": "assistant", "content": "One."}]}
            sft = self.write(directory, json.dumps(conversation) + "\n")
            self.assertEqual(read_jsonl(sft, "sft"), [conversation])

    def test_malformed_json_includes_file_and_line_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, '{"text":"valid"}\n{"text": broken}\n')
            with self.assertRaises(ValueError) as caught:
                read_jsonl(path, "pretrain")
            message = str(caught.exception)
            self.assertIn(str(path), message)
            self.assertIn(":2", message)
            self.assertNotIn("valid", message)

    def test_array_and_object_roles_raise_value_error_with_context(self):
        for role in ([], {}):
            with self.subTest(role=role):
                with tempfile.TemporaryDirectory() as directory:
                    record = {"conversations": [{"role": "user", "content": "Q"}, {"role": role, "content": "A"}]}
                    path = self.write(directory, json.dumps(record) + "\n")
                    with self.assertRaises(ValueError) as caught:
                        read_jsonl(path, "sft")
                    message = str(caught.exception)
                    self.assertIn(str(path), message)
                    self.assertIn(":1", message)

    def test_nonstandard_numeric_constants_are_rejected_with_golden_context(self):
        for constant in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(constant=constant):
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write(directory, '{"text":"valid"}\n{"text":' + constant + '}\n')
                    with self.assertRaises(ValueError) as caught:
                        read_jsonl(path, "pretrain")
                    message = str(caught.exception)
                    self.assertIn(str(path), message)
                    self.assertIn(":2", message)
                    self.assertIn(constant, message)

    def test_invalid_records_include_file_and_line_context(self):
        invalid_records = [
            ("pretrain", {"text": ""}),
            ("pretrain", {"text": 3}),
            ("sft", {"conversations": [{"role": "user", "content": "Q"}, {"role": "wizard", "content": "A"}]}),
            ("sft", {"conversations": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": ""}]}),
            ("sft", {"conversations": [{"role": "user", "content": "Q1"}, {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A"}]}),
        ]
        for kind, record in invalid_records:
            with self.subTest(kind=kind, record=record):
                with tempfile.TemporaryDirectory() as directory:
                    path = self.write(directory, json.dumps(record) + "\n")
                    with self.assertRaises(ValueError) as caught:
                        read_jsonl(path, kind)
                    self.assertIn(str(path), str(caught.exception))
                    self.assertIn(":1", str(caught.exception))

    def test_rejects_unknown_kind_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, '{"text":"A"}\n\n')
            with self.assertRaises(ValueError):
                read_jsonl(path, "unknown")
            with self.assertRaisesRegex(ValueError, ":2"):
                read_jsonl(path, "pretrain")


class SplitTests(unittest.TestCase):
    def test_sha256_partition_is_stable_and_order_independent(self):
        rows = [{"text": f"Document {index}"} for index in range(12)]

        def expected_bucket(row):
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
            digest = hashlib.sha256(canonical).digest()
            return int.from_bytes(digest, "big") / (1 << 256)

        expected_train = [row for row in rows if expected_bucket(row) >= 0.25]
        expected_validation = [row for row in rows if expected_bucket(row) < 0.25]
        self.assertEqual(split_documents(rows, 0.25), (expected_train, expected_validation))
        self.assertEqual(split_documents(rows, 0.25), split_documents(rows, 0.25))
        shuffled = list(reversed(rows))
        train, validation = split_documents(shuffled, 0.25)
        self.assertEqual({row["text"] for row in train}, {row["text"] for row in expected_train})
        self.assertEqual({row["text"] for row in validation}, {row["text"] for row in expected_validation})

    def test_fraction_boundaries_and_validation(self):
        rows = [{"text": "A"}, {"text": "B"}]
        self.assertEqual(split_documents(rows, 0.0), (rows, []))
        self.assertEqual(split_documents(rows, 1.0), ([], rows))
        for fraction in (-0.01, 1.01, float("nan")):
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    split_documents(rows, fraction)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()
        self.template = ChatTemplate()

    def test_pretrain_batch_shapes_padding_labels_and_attention(self):
        result = pretrain_batch([{"text": "A"}], self.tokenizer, max_seq_len=4, indices=[0])
        self.assertEqual(set(result), {"input_ids", "labels", "attention_mask"})
        self.assertEqual(result["input_ids"].dtype, torch.long)
        self.assertEqual(result["labels"].dtype, torch.long)
        self.assertEqual(result["attention_mask"].dtype, torch.long)
        self.assertEqual(result["input_ids"].tolist(), [[258, 65, 259, 257]])
        self.assertEqual(result["labels"].tolist(), [[65, 259, -100, -100]])
        self.assertEqual(result["attention_mask"].tolist(), [[1, 1, 1, 0]])

    def test_pretrain_batch_truncates_to_model_sequence_length(self):
        result = pretrain_batch([{"text": "ABCDE"}], self.tokenizer, max_seq_len=4, indices=[0])
        self.assertEqual(result["input_ids"].shape, (1, 4))
        self.assertEqual(result["input_ids"].tolist(), [[258, 65, 66, 67]])
        self.assertEqual(result["labels"].tolist(), [[65, 66, 67, 68]])
        self.assertEqual(result["attention_mask"].tolist(), [[1, 1, 1, 1]])

    def test_sft_batch_uses_template_mask_and_pads_without_loss(self):
        row = {"conversations": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]}
        ids, labels = self.template.encode(row["conversations"], self.tokenizer)
        result = sft_batch([row], self.tokenizer, self.template, max_seq_len=len(ids) + 2, indices=[0])
        self.assertEqual(result["input_ids"].shape, (1, len(ids) + 2))
        self.assertEqual(result["input_ids"][0, : len(ids)].tolist(), ids)
        self.assertEqual(result["labels"][0, : len(ids) - 1].tolist(), labels[:-1])
        self.assertTrue(torch.all(result["labels"][0, len(ids) - 1 :] == -100))
        self.assertEqual(result["attention_mask"][0, : len(ids)].tolist(), [1] * len(ids))
        self.assertTrue(torch.all(result["attention_mask"][0, len(ids) :] == 0))

    def test_batches_validate_indices_and_lengths(self):
        for function, rows in ((pretrain_batch, [{"text": "A"}]),):
            with self.assertRaises(ValueError):
                function(rows, self.tokenizer, max_seq_len=0, indices=[0])
            with self.assertRaises(IndexError):
                function(rows, self.tokenizer, max_seq_len=4, indices=[1])
            with self.assertRaises(ValueError):
                function(rows, self.tokenizer, max_seq_len=4, indices=[])


class BundledFixtureTests(unittest.TestCase):
    def test_original_fixture_counts_and_provenance(self):
        pretrain = read_jsonl(FIXTURE_DIR / "pretrain.jsonl", "pretrain")
        sft = read_jsonl(FIXTURE_DIR / "sft.jsonl", "sft")
        self.assertGreaterEqual(len(pretrain), 32)
        self.assertGreaterEqual(len(sft), 16)
        provenance = (FIXTURE_DIR / "PROVENANCE.md").read_text(encoding="utf-8")
        self.assertIn("CC0", provenance)
        self.assertIn("original", provenance.lower())
        self.assertIn("repository-generated", provenance)


if __name__ == "__main__":
    unittest.main()
