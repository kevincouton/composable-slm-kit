import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.tokenizer import ByteTokenizer, SpecialTokens


# A deterministic corpus covering every byte that well-formed UTF-8 can emit.
# UTF-8 cannot emit C0, C1, or F5-FF; those are covered by the all-ID decode test.
UTF8_COVERAGE_CORPUS = (
    "".join(chr(codepoint) for codepoint in range(0x800) if not 0xD800 <= codepoint <= 0xDFFF)
    + "".join(chr(0x800 + ((lead - 0xE0) << 12) - (0x800 if lead == 0xED else 0)) for lead in range(0xE0, 0xF0))
    + "".join(chr(max(0x10000, (lead - 0xF0) << 18)) for lead in range(0xF0, 0xF5))
)
UTF8_BYTE_VALUES = set(range(256)) - {0xC0, 0xC1} - set(range(0xF5, 0x100))


class ByteTokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ByteTokenizer()

    def test_fixed_unicode_corpus_encoding_and_byte_coverage(self):
        expected = list(UTF8_COVERAGE_CORPUS.encode("utf-8"))
        encoded = self.tokenizer.encode(UTF8_COVERAGE_CORPUS)
        self.assertEqual(encoded, expected)
        self.assertEqual(set(encoded), UTF8_BYTE_VALUES)
        self.assertEqual(len(UTF8_BYTE_VALUES), 243)

    def test_all_256_byte_ids_match_utf8_replacement_decoding(self):
        ids = list(range(256))
        expected = bytes(ids).decode("utf-8", errors="replace")
        self.assertEqual(self.tokenizer.decode(ids), expected)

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
