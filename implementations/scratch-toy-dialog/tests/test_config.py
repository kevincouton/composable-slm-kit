import dataclasses
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.config import ModelConfig, TrainConfig


class ModelConfigTests(unittest.TestCase):
    def test_defaults_and_frozen_dataclass(self):
        config = ModelConfig(vocab_size=260)
        self.assertEqual(config.hidden_size, 32)
        self.assertEqual(config.num_layers, 2)
        self.assertEqual(config.num_heads, 2)
        self.assertEqual(config.max_seq_len, 64)
        self.assertEqual(config.rope_theta, 10000.0)
        self.assertEqual(config.rms_norm_eps, 1e-5)
        self.assertIsNone(config.validate())
        self.assertTrue(dataclasses.is_dataclass(config))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            config.hidden_size = 64

    def test_rejects_invalid_model_dimensions(self):
        invalid_configs = [
            ModelConfig(vocab_size=0),
            ModelConfig(vocab_size=260, hidden_size=0),
            ModelConfig(vocab_size=260, hidden_size=31, num_heads=2),
            ModelConfig(vocab_size=260, num_layers=0),
            ModelConfig(vocab_size=260, num_heads=0),
            ModelConfig(vocab_size=260, max_seq_len=0),
            ModelConfig(vocab_size=260, rope_theta=0.0),
            ModelConfig(vocab_size=260, rms_norm_eps=0.0),
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    config.validate()

    def test_rejects_float_and_bool_integer_fields(self):
        invalid_configs = [
            ModelConfig(vocab_size=260.0),
            ModelConfig(vocab_size=True),
            ModelConfig(vocab_size=260, hidden_size=32.0),
            ModelConfig(vocab_size=260, hidden_size=True, num_heads=1),
            ModelConfig(vocab_size=260, num_layers=2.0),
            ModelConfig(vocab_size=260, num_layers=True),
            ModelConfig(vocab_size=260, num_heads=2.0),
            ModelConfig(vocab_size=260, num_heads=True),
            ModelConfig(vocab_size=260, max_seq_len=64.0),
            ModelConfig(vocab_size=260, max_seq_len=True),
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "integer"):
                    config.validate()


class TrainConfigTests(unittest.TestCase):
    def test_defaults_and_validation(self):
        config = TrainConfig()
        self.assertEqual(config.seed, 13)
        self.assertEqual(config.batch_size, 2)
        self.assertEqual(config.learning_rate, 3e-3)
        self.assertEqual(config.max_steps, 30)
        self.assertEqual(config.gradient_accumulation, 1)
        self.assertEqual(config.grad_clip, 1.0)
        self.assertEqual(config.validation_fraction, 0.25)
        self.assertIsNone(config.validate())

    def test_rejects_invalid_training_values(self):
        invalid_configs = [
            TrainConfig(batch_size=0),
            TrainConfig(learning_rate=0.0),
            TrainConfig(max_steps=0),
            TrainConfig(gradient_accumulation=0),
            TrainConfig(grad_clip=0.0),
            TrainConfig(validation_fraction=-0.1),
            TrainConfig(validation_fraction=1.0),
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    config.validate()

    def test_rejects_float_and_bool_integer_fields(self):
        invalid_configs = [
            TrainConfig(seed=13.0),
            TrainConfig(seed=True),
            TrainConfig(batch_size=2.0),
            TrainConfig(batch_size=True),
            TrainConfig(max_steps=30.0),
            TrainConfig(max_steps=True),
            TrainConfig(gradient_accumulation=1.0),
            TrainConfig(gradient_accumulation=True),
        ]
        for config in invalid_configs:
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "integer"):
                    config.validate()


if __name__ == "__main__":
    unittest.main()
