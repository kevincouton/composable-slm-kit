from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.template import ChatTemplate
from toy_slm.tokenizer import ByteTokenizer


class ChatTemplateTests(unittest.TestCase):
    def setUp(self):
        self.template = ChatTemplate()
        self.tokenizer = ByteTokenizer()

    def expected_labels(self, ids, supervised_positions):
        labels = []
        for index in range(len(ids)):
            next_position = index + 1
            labels.append(ids[next_position] if next_position in supervised_positions and next_position < len(ids) else -100)
        return labels

    def test_versioned_renderer_and_exact_assistant_mask(self):
        conversation = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Yo"},
        ]
        ids, labels = self.template.encode(conversation, self.tokenizer)
        self.assertEqual(self.template.version, "toy-chat-v1")
        self.assertEqual(self.tokenizer.decode(ids, skip_special=False), "<bos>user\nHi\nassistant\nYo\n<eos>")

        prefix = [self.tokenizer.special_tokens.bos_id] + self.tokenizer.encode("user\nHi\nassistant\n")
        supervised = set(range(len(prefix), len(prefix) + 2))
        supervised.add(len(ids) - 1)
        self.assertEqual(labels, self.expected_labels(ids, supervised))
        for index in range(len(ids) - 1):
            if index + 1 not in supervised:
                self.assertEqual(labels[index], -100)
        self.assertEqual(labels[-1], -100)

    def test_system_and_multiple_pairs_mask_only_assistant_content_and_final_eos(self):
        conversation = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "One?"},
            {"role": "assistant", "content": "1"},
            {"role": "user", "content": "Two?"},
            {"role": "assistant", "content": "2"},
        ]
        ids, labels = self.template.encode(conversation, self.tokenizer)
        rendered = "system\nBe brief.\nuser\nOne?\nassistant\n1\nuser\nTwo?\nassistant\n2\n"
        expected_ids = [self.tokenizer.special_tokens.bos_id] + self.tokenizer.encode(rendered) + [self.tokenizer.special_tokens.eos_id]
        self.assertEqual(ids, expected_ids)

        supervised = set()
        cursor = 1
        for turn in conversation:
            prefix = self.tokenizer.encode(turn["role"] + "\n")
            content = self.tokenizer.encode(turn["content"])
            cursor += len(prefix)
            if turn["role"] == "assistant":
                supervised.update(range(cursor, cursor + len(content)))
            cursor += len(content) + 1
        supervised.add(len(ids) - 1)
        self.assertEqual(labels, self.expected_labels(ids, supervised))
        self.assertNotIn(self.tokenizer.encode("assistant\n")[0], [label for label in labels if label != -100])

    def test_rejects_invalid_roles_content_and_turn_sequences(self):
        invalid_conversations = [
            [],
            [{"role": "user", "content": "Missing answer"}],
            [{"role": "assistant", "content": "No question"}],
            [{"role": "system", "content": "Rules"}, {"role": "system", "content": "Again"}, {"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}],
            [{"role": "user", "content": "Q1"}, {"role": "user", "content": "Q2"}, {"role": "assistant", "content": "A"}],
            [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}, {"role": "assistant", "content": "Again"}],
            [{"role": "user", "content": "Q"}, {"role": "narrator", "content": "A"}],
            [{"role": "user", "content": ""}, {"role": "assistant", "content": "A"}],
            [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "   "}],
        ]
        for conversation in invalid_conversations:
            with self.subTest(conversation=conversation):
                with self.assertRaises(ValueError):
                    self.template.encode(conversation, self.tokenizer)

    def test_deterministic_encoding(self):
        conversation = [{"role": "user", "content": "Color?"}, {"role": "assistant", "content": "Blue."}]
        self.assertEqual(self.template.encode(conversation, self.tokenizer), self.template.encode(conversation, self.tokenizer))


if __name__ == "__main__":
    unittest.main()
