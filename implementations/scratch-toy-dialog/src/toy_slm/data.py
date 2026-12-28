"""Strict JSONL fixtures, deterministic splits, and padded causal batches."""

import hashlib
import json
import math
from pathlib import Path
from typing import Literal

import torch

from toy_slm.template import ChatTemplate, validate_conversation
from toy_slm.tokenizer import ByteTokenizer


def _reject_json_constant(constant: str) -> None:
    raise ValueError(f"invalid JSON numeric constant: {constant}")


def read_jsonl(path: Path, kind: Literal["pretrain", "sft"]) -> list[dict]:
    path = Path(path)
    if kind not in ("pretrain", "sft"):
        raise ValueError(f"unknown JSONL kind: {kind!r}")
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            try:
                row = json.loads(line, parse_constant=_reject_json_constant)
                if not isinstance(row, dict):
                    raise ValueError("record must be a JSON object")
                if kind == "pretrain":
                    if not isinstance(row.get("text"), str) or not row["text"].strip():
                        raise ValueError("pretrain text must be a non-empty string")
                else:
                    validate_conversation(row.get("conversations"))
            except (json.JSONDecodeError, ValueError) as exc:
                detail = "malformed JSON" if isinstance(exc, json.JSONDecodeError) else str(exc)
                raise ValueError(f"{path}:{line_number}: {detail}") from exc
            rows.append(row)
    return rows


def _canonical_row(row: dict) -> bytes:
    return json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def split_documents(rows: list[dict], validation_fraction: float) -> tuple[list[dict], list[dict]]:
    if not math.isfinite(validation_fraction) or not 0 <= validation_fraction <= 1:
        raise ValueError("validation_fraction must be in [0, 1]")
    train = []
    validation = []
    for row in rows:
        digest = hashlib.sha256(_canonical_row(row)).digest()
        fraction = int.from_bytes(digest, "big") / (1 << 256)
        if fraction < validation_fraction:
            validation.append(row)
        else:
            train.append(row)
    return train, validation


def _validate_batch_arguments(rows: list[dict], max_seq_len: int, indices: list[int]) -> None:
    if not isinstance(max_seq_len, int) or max_seq_len <= 0:
        raise ValueError("max_seq_len must be a positive integer")
    if not indices:
        raise ValueError("indices must not be empty")
    for index in indices:
        if not isinstance(index, int) or index < 0 or index >= len(rows):
            raise IndexError(f"batch index out of range: {index}")


def _batch_tensors(encoded: list[tuple[list[int], list[int]]], pad_id: int, max_seq_len: int) -> dict[str, torch.Tensor]:
    """Drop each final ID/label and emit fixed-width model-ready tensors."""
    input_batch = []
    label_batch = []
    mask_batch = []
    for ids, labels in encoded:
        ids = ids[: max_seq_len + 1]
        labels = labels[: max_seq_len + 1]
        real_input_length = min(len(ids), max_seq_len)
        padding = max_seq_len + 1 - len(ids)
        ids = ids + [pad_id] * padding
        labels = labels + [-100] * padding
        input_batch.append(ids[:-1])
        label_batch.append(labels[:-1])
        mask_batch.append([1] * real_input_length + [0] * (max_seq_len - real_input_length))
    return {
        "input_ids": torch.tensor(input_batch, dtype=torch.long),
        "labels": torch.tensor(label_batch, dtype=torch.long),
        "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
    }


def pretrain_batch(rows: list[dict], tokenizer: ByteTokenizer, max_seq_len: int, indices: list[int]) -> dict[str, torch.Tensor]:
    _validate_batch_arguments(rows, max_seq_len, indices)
    encoded = []
    for index in indices:
        ids = tokenizer.encode(rows[index]["text"], add_bos=True, add_eos=True)
        labels = ids[1:] + [-100]
        encoded.append((ids, labels))
    return _batch_tensors(encoded, tokenizer.special_tokens.pad_id, max_seq_len)


def sft_batch(rows: list[dict], tokenizer: ByteTokenizer, template: ChatTemplate, max_seq_len: int, indices: list[int]) -> dict[str, torch.Tensor]:
    _validate_batch_arguments(rows, max_seq_len, indices)
    encoded = [template.encode(rows[index]["conversations"], tokenizer) for index in indices]
    return _batch_tensors(encoded, tokenizer.special_tokens.pad_id, max_seq_len)
