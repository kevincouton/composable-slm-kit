from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.config import ModelConfig
from toy_slm.model import ToySLM, greedy_generate
from toy_slm.tokenizer import ByteTokenizer


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=260,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        max_seq_len=32,
    )


class FixedTokenModel(torch.nn.Module):
    """Return deterministic logits to exercise generation control flow."""

    def __init__(self, token_id: int):
        super().__init__()
        self.config = tiny_config()
        self.token_id = token_id
        self.calls = 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        logits = torch.zeros(
            input_ids.shape[0],
            input_ids.shape[1],
            self.config.vocab_size,
            dtype=torch.float32,
        )
        logits[..., self.token_id] = 1.0
        return logits


class ToySLMTests(unittest.TestCase):
    def test_rejects_hidden_size_not_divisible_by_heads(self):
        config = ModelConfig(vocab_size=260, hidden_size=30, num_heads=4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            ToySLM(config)

    def test_rejects_odd_attention_head_dimension(self):
        config = ModelConfig(vocab_size=260, hidden_size=30, num_heads=2)
        with self.assertRaisesRegex(ValueError, "even"):
            ToySLM(config)

    def test_output_has_batch_sequence_and_vocabulary_dimensions(self):
        torch.manual_seed(7)
        model = ToySLM(tiny_config())
        input_ids = torch.randint(0, 260, (2, 5), dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids)
        self.assertEqual(logits.shape, (2, 5, 260))

    def test_output_embedding_is_tied_to_input_embedding(self):
        model = ToySLM(tiny_config())
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)

    def test_parameter_count_is_positive_and_counts_each_parameter_once(self):
        model = ToySLM(tiny_config())
        expected = sum(parameter.numel() for parameter in model.parameters())
        self.assertGreater(model.parameter_count(), 0)
        self.assertEqual(model.parameter_count(), expected)

    def test_future_tokens_do_not_change_earlier_logits(self):
        torch.manual_seed(7)
        model = ToySLM(tiny_config()).eval()
        input_ids = torch.tensor([[258, 10, 20, 30, 40, 50]], dtype=torch.long)
        changed = input_ids.clone()
        changed[0, 3:] = torch.tensor([200, 201, 202])
        with torch.no_grad():
            original_logits = model(input_ids)
            changed_logits = model(changed)
        self.assertTrue(
            torch.allclose(
                original_logits[:, :3],
                changed_logits[:, :3],
                atol=1e-6,
                rtol=0.0,
            )
        )
        self.assertFalse(
            torch.allclose(
                original_logits[:, 3:],
                changed_logits[:, 3:],
                atol=1e-6,
                rtol=0.0,
            )
        )


class GreedyGenerationTests(unittest.TestCase):
    def test_overlength_prompt_is_rejected_before_model_call(self):
        tokenizer = ByteTokenizer()
        model = FixedTokenModel(token_id=65)
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            greedy_generate(model, tokenizer, "x" * model.config.max_seq_len, max_new_tokens=1)
        self.assertEqual(model.calls, 0)

    def test_generation_restores_prior_training_mode_after_success(self):
        tokenizer = ByteTokenizer()
        for training in (True, False):
            with self.subTest(training=training):
                model = FixedTokenModel(token_id=65)
                model.train(training)
                greedy_generate(model, tokenizer, "hello", max_new_tokens=1)
                self.assertIs(model.training, training)

    def test_generation_restores_training_mode_after_overlength_error(self):
        tokenizer = ByteTokenizer()
        model = FixedTokenModel(token_id=65)
        model.train()
        with self.assertRaisesRegex(ValueError, "max_seq_len"):
            greedy_generate(model, tokenizer, "x" * model.config.max_seq_len, max_new_tokens=1)
        self.assertTrue(model.training)

    def test_max_new_tokens_excludes_prompt_tokens(self):
        tokenizer = ByteTokenizer()
        model = FixedTokenModel(token_id=65)
        for prompt in ("", "A", "A longer prompt"):
            with self.subTest(prompt=prompt):
                generated = greedy_generate(model, tokenizer, prompt, max_new_tokens=4)
                self.assertEqual(generated, [65, 65, 65, 65])
        self.assertEqual(model.calls, 12)

    def test_generation_stops_after_eos(self):
        tokenizer = ByteTokenizer()
        model = FixedTokenModel(token_id=tokenizer.special_tokens.eos_id)
        generated = greedy_generate(model, tokenizer, "hello", max_new_tokens=8)
        self.assertEqual(generated, [tokenizer.special_tokens.eos_id])
        self.assertEqual(model.calls, 1)

    def test_repeated_generation_is_deterministic(self):
        torch.manual_seed(7)
        model = ToySLM(tiny_config())
        tokenizer = ByteTokenizer()
        first = greedy_generate(model, tokenizer, "hello", max_new_tokens=4)
        second = greedy_generate(model, tokenizer, "hello", max_new_tokens=4)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)


if __name__ == "__main__":
    unittest.main()
