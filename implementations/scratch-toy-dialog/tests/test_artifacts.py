from dataclasses import asdict
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import warnings

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Failed to initialize NumPy.*")
    import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.artifacts import (
    assert_compatible,
    canonical_json_bytes,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
)
from toy_slm.config import ModelConfig
from toy_slm.model import ToySLM
from toy_slm.tokenizer import ByteTokenizer, SpecialTokens


CONFIG = ModelConfig(vocab_size=260, hidden_size=16, num_layers=1, num_heads=2, max_seq_len=16)
REQUIRED_METADATA = {
    "schema_version",
    "artifact_kind",
    "stage",
    "model_config",
    "tokenizer_fingerprint",
    "template_version",
    "parent_sha256",
    "data_sha256",
    "seed",
    "created_at",
}


def make_metadata(**changes):
    metadata = {
        "schema_version": 1,
        "artifact_kind": "checkpoint",
        "stage": "pretrain",
        "model_config": asdict(CONFIG),
        "tokenizer_fingerprint": ByteTokenizer().fingerprint(),
        "template_version": "toy-chat-v1",
        "parent_sha256": None,
        "data_sha256": {"pretrain": "a" * 64},
        "seed": 13,
        "created_at": "2026-12-28T00:00:00+00:00",
    }
    metadata.update(changes)
    return metadata


def make_training_state():
    return {
        "global_step": 0,
        "epoch": 0,
        "next_document_cursor": 0,
        "microbatch_cursor": 0,
        "accumulation_count": 0,
        "data_order_sha256": "b" * 64,
        "scheduler_last_step": 0,
        "python_rng_state": (1, (2, 3), None),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": [],
    }


class CanonicalArtifactTests(unittest.TestCase):
    def test_canonical_json_and_object_digest_vectors(self):
        value = {"b": 1, "a": [True, None, "é"]}
        expected = '{"a":[true,null,"é"],"b":1}'.encode("utf-8")
        self.assertEqual(canonical_json_bytes(value), expected)
        self.assertEqual(hashlib.sha256(canonical_json_bytes(value)).hexdigest(), hashlib.sha256(expected).hexdigest())
        with self.assertRaises(ValueError):
            canonical_json_bytes({"bad": float("nan")})

    def test_file_digest_covers_exact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bytes.bin"
            path.write_bytes(b"\x00exact\nbytes\xff")
            self.assertEqual(sha256_file(path), hashlib.sha256(b"\x00exact\nbytes\xff").hexdigest())


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.model = ToySLM(CONFIG)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: 1.0)

    def save(self, path, metadata=None):
        save_checkpoint(
            path,
            self.model,
            self.optimizer,
            self.scheduler,
            make_training_state(),
            make_metadata() if metadata is None else metadata,
        )

    def test_round_trip_preserves_tensors_and_complete_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            self.save(path)
            loaded = load_checkpoint(path)
            self.assertEqual(set(loaded), {"model_state", "optimizer_state", "scheduler_state", "training_state", "metadata"})
            self.assertEqual(set(loaded["metadata"]), REQUIRED_METADATA)
            for name, tensor in self.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, loaded["model_state"][name]))
            self.assertEqual(loaded["training_state"]["global_step"], 0)
            self.assertTrue(torch.equal(torch.get_rng_state(), loaded["training_state"]["torch_rng_state"]))

    def test_every_required_metadata_field_is_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            for field in REQUIRED_METADATA:
                with self.subTest(field=field):
                    metadata = make_metadata()
                    del metadata[field]
                    with self.assertRaises(ValueError):
                        self.save(Path(directory) / f"{field}.pt", metadata)

    def test_unknown_metadata_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for field in ("unexpected", "strict"):
                with self.subTest(field=field):
                    with self.assertRaises(ValueError):
                        self.save(Path(directory) / f"{field}.pt", make_metadata(**{field: True}))

    def test_null_parent_is_allowed_only_for_initial_pretraining(self):
        with tempfile.TemporaryDirectory() as directory:
            self.save(Path(directory) / "initial.pt")
            metadata = make_metadata(stage="sft", parent_sha256=None)
            with self.assertRaisesRegex(ValueError, "parent"):
                self.save(Path(directory) / "invalid.pt", metadata)
            with self.assertRaisesRegex(ValueError, "parent"):
                self.save(Path(directory) / "bad-parent.pt", make_metadata(parent_sha256="not-a-digest"))
            with self.assertRaisesRegex(ValueError, "parent"):
                self.save(Path(directory) / "uppercase.pt", make_metadata(stage="sft", parent_sha256="A" * 64))

    def test_atomic_replacement_and_failed_write_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            self.save(path)
            original_bytes = path.read_bytes()
            with torch.no_grad():
                for parameter in self.model.parameters():
                    parameter.add_(1.0)
            self.save(path)
            self.assertNotEqual(path.read_bytes(), original_bytes)
            replaced = load_checkpoint(path)
            for name, tensor in self.model.state_dict().items():
                self.assertTrue(torch.equal(tensor, replaced["model_state"][name]))
            self.assertEqual(list(Path(directory).iterdir()), [path])
            original_bytes = path.read_bytes()
            with self.assertRaises(ValueError):
                self.save(path, make_metadata(stage="sft"))
            self.assertEqual(path.read_bytes(), original_bytes)
            load_checkpoint(path)

    def test_injected_io_failures_preserve_old_bytes_and_clean_temporary_files(self):
        failure_targets = (
            "toy_slm.artifacts.torch.save",
            "toy_slm.artifacts.os.fsync",
            "toy_slm.artifacts.os.replace",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "checkpoint.pt"
            self.save(path)
            original_bytes = path.read_bytes()
            for target in failure_targets:
                with self.subTest(target=target):
                    with mock.patch(target, side_effect=OSError("injected I/O failure")):
                        with self.assertRaisesRegex(OSError, "injected I/O failure"):
                            self.save(path)
                    self.assertEqual(path.read_bytes(), original_bytes)
                    self.assertEqual(list(root.iterdir()), [path])
                    load_checkpoint(path)

    def test_corrupt_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "corrupt.pt"
            path.write_bytes(b"not a torch checkpoint")
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_extra_top_level_checkpoint_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            self.save(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["unexpected"] = {}
            torch.save(payload, path)
            with self.assertRaisesRegex(ValueError, "keys"):
                load_checkpoint(path)


class CompatibilityTests(unittest.TestCase):
    def parent(self, directory, **changes):
        model = ToySLM(CONFIG)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        path = Path(directory) / "parent.pt"
        save_checkpoint(path, model, optimizer, scheduler, make_training_state(), make_metadata(**changes))
        return load_checkpoint(path)

    def test_compatible_parent_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            assert_compatible(self.parent(directory), CONFIG, ByteTokenizer(), "toy-chat-v1")

    def test_model_tokenizer_template_and_stage_mismatches_are_rejected(self):
        other_config = ModelConfig(vocab_size=260, hidden_size=32, num_layers=1, num_heads=2, max_seq_len=16)
        other_tokenizer = ByteTokenizer(SpecialTokens(unk="<different>"))
        with tempfile.TemporaryDirectory() as directory:
            parent = self.parent(directory)
            cases = (
                (other_config, ByteTokenizer(), "toy-chat-v1", "model"),
                (CONFIG, other_tokenizer, "toy-chat-v1", "tokenizer"),
                (CONFIG, ByteTokenizer(), "other-template", "template"),
            )
            for config, tokenizer, template, message in cases:
                with self.subTest(message=message):
                    with self.assertRaisesRegex(ValueError, message):
                        assert_compatible(parent, config, tokenizer, template)
            sft_parent = self.parent(directory, stage="sft", parent_sha256="c" * 64)
            with self.assertRaisesRegex(ValueError, "pretrain"):
                assert_compatible(sft_parent, CONFIG, ByteTokenizer(), "toy-chat-v1")


if __name__ == "__main__":
    unittest.main()
