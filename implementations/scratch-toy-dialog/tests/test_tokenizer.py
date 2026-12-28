import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.tokenizer import ByteTokenizer, SpecialTokens


class ByteTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_all_256_byte_values_use_their_numeric_token_ids(self):
        for value in range(256):
            with self.subTest(value=value):
                char = chr(value)
                self.assertEqual(self.tokenizer.encode(char), list(char.encode("utf-8")))
        self.assertEqual(self.tokenizer.encode("ABC"), [65, 66, 67])

    def test_unicode_round_trip(self):
        text = "Hello, 世界! 👋🏽\n café Ελληνικά"
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)

    def test_special_token_ids_and_bos_eos_options(self):
        special = SpecialTokens()
        self.assertEqual((special.unk_id, special.pad_id, special.bos_id, special.eos_id), (256, 257, 258, 259))
        self.assertEqual(self.tokenizer.vocab_size, 260)
        self.assertEqual(self.tokenizer.encode("A", add_bos=True, add_eos=True), [258, 65, 259])

    def test_decode_special_and_arbitrary_id_behavior(self):
        ids = [258, 65, 256, 259]
        self.assertEqual(self.tokenizer.decode(ids), "A")
        self.assertEqual(self.tokenizer.decode(ids, skip_special=False), "<bos>A<unk><eos>")
        self.assertEqual(self.tokenizer.decode([0xFF, 0xFE]), "\ufffd\ufffd")
        self.assertEqual(self.tokenizer.decode([-1, 260, 999]), "\ufffd\ufffd\ufffd")

    def test_fingerprint_is_stable_and_covers_canonical_definitions(self):
        definitions = {
            "schema_version": 1,
            "byte_tokens": [{"id": value, "value": value} for value in range(256)],
            "special_tokens": [
                {"id": 256, "token": "<unk>"},
                {"id": 257, "token": "<pad>"},
                {"id": 258, "token": "<bos>"},
                {"id": 259, "token": "<eos>"},
            ],
        }
        canonical = json.dumps(definitions, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.assertEqual(self.tokenizer.fingerprint(), hashlib.sha256(canonical).hexdigest())
        self.assertEqual(self.tokenizer.fingerprint(), ByteTokenizer().fingerprint())
        self.assertNotEqual(self.tokenizer.fingerprint(), ByteTokenizer(SpecialTokens(unk="<unknown>")).fingerprint())

    def test_save_load_equivalence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            self.tokenizer.save(path)
            loaded = ByteTokenizer.load(path)
            self.assertEqual(loaded.fingerprint(), self.tokenizer.fingerprint())
            self.assertEqual(loaded.encode("Colors 🎨", add_bos=True, add_eos=True), self.tokenizer.encode("Colors 🎨", add_bos=True, add_eos=True))
            self.assertEqual(path.read_bytes(), path.read_text(encoding="utf-8").encode("utf-8"))

    def test_load_rejects_noncanonical_or_unknown_special_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            self.tokenizer.save(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["special_tokens"][0]["id"] = 999
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "special"):
                ByteTokenizer.load(path)


if __name__ == "__main__":
    unittest.main()
