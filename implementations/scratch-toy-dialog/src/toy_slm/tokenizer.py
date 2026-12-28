"""Auditable UTF-8 byte tokenization with four explicit special tokens."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class SpecialTokens:
    unk: str = "<unk>"
    pad: str = "<pad>"
    bos: str = "<bos>"
    eos: str = "<eos>"

    @property
    def unk_id(self) -> int:
        return 256

    @property
    def pad_id(self) -> int:
        return 257

    @property
    def bos_id(self) -> int:
        return 258

    @property
    def eos_id(self) -> int:
        return 259

    def ordered(self) -> tuple[tuple[int, str], ...]:
        return (
            (self.unk_id, self.unk),
            (self.pad_id, self.pad),
            (self.bos_id, self.bos),
            (self.eos_id, self.eos),
        )


class ByteTokenizer:
    """Map each UTF-8 byte to its value; arbitrary IDs decode as U+FFFD."""

    def __init__(self, special_tokens: SpecialTokens | None = None):
        self.special_tokens = special_tokens or SpecialTokens()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = list(text.encode("utf-8"))
        if add_bos:
            ids.insert(0, self.special_tokens.bos_id)
        if add_eos:
            ids.append(self.special_tokens.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        special_by_id = dict(self.special_tokens.ordered())
        output = bytearray()
        for token_id in ids:
            if 0 <= token_id < 256:
                output.append(token_id)
            elif token_id in special_by_id:
                if not skip_special:
                    output.extend(special_by_id[token_id].encode("utf-8"))
            else:
                output.extend("\ufffd".encode("utf-8"))
        return output.decode("utf-8", errors="replace")

    def _definitions(self) -> dict:
        return {
            "schema_version": 1,
            "byte_tokens": [{"id": value, "value": value} for value in range(256)],
            "special_tokens": [
                {"id": token_id, "token": token}
                for token_id, token in self.special_tokens.ordered()
            ],
        }

    @staticmethod
    def _canonical_bytes(definitions: dict) -> bytes:
        return json.dumps(
            definitions,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")

    def fingerprint(self) -> str:
        return hashlib.sha256(self._canonical_bytes(self._definitions())).hexdigest()

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self._canonical_bytes(self._definitions()))

    @classmethod
    def load(cls, path: Path) -> "ByteTokenizer":
        try:
            definitions = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid tokenizer artifact: {path}") from exc
        expected_bytes = [{"id": value, "value": value} for value in range(256)]
        if not isinstance(definitions, dict) or definitions.get("schema_version") != 1:
            raise ValueError("unsupported tokenizer schema version")
        if definitions.get("byte_tokens") != expected_bytes:
            raise ValueError("tokenizer byte token definitions are invalid")
        special = definitions.get("special_tokens")
        if not isinstance(special, list) or len(special) != 4:
            raise ValueError("special token definitions are invalid")
        names = []
        for expected_id, record in zip(range(256, 260), special):
            if not isinstance(record, dict) or record.get("id") != expected_id or not isinstance(record.get("token"), str) or not record["token"]:
                raise ValueError("special token IDs and strings are invalid")
            names.append(record["token"])
        if len(set(names)) != 4:
            raise ValueError("special token strings must be unique")
        return cls(SpecialTokens(*names))

    @property
    def vocab_size(self) -> int:
        return 260
