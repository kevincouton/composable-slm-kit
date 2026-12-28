"""Held-out evaluation, deterministic samples, and machine-readable proof records."""

from dataclasses import asdict
import math
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Literal

import torch
from torch.nn import functional as F

from .artifacts import canonical_json_bytes, load_checkpoint, sha256_file
from .config import ModelConfig
from .data import pretrain_batch, read_jsonl, sft_batch, split_documents
from .model import ToySLM, greedy_generate
from .template import ChatTemplate
from .tokenizer import ByteTokenizer


_FIXED_PROMPTS = {
    "pretrain": ("The sky is", "Fresh leaves are"),
    "sft": (
        "user\nWhat color is the sky?\nassistant\n",
        "user\nWhat color are fresh leaves?\nassistant\n",
    ),
}
_GENERATION_SETTINGS = {"strategy": "greedy", "max_new_tokens": 8}


def _safe_perplexity(loss: float) -> float | None:
    """Return finite perplexity, or null when finite loss overflows exp()."""
    if not math.isfinite(loss):
        raise ValueError("held-out loss must be finite")
    try:
        value = math.exp(loss)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _peak_memory_bytes(device: torch.device) -> int | None:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device=device))
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(usage * 1024 if sys.platform.startswith("linux") else usage)
    except (ImportError, OSError, ValueError):
        return None


def _environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": str(device),
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def evaluate(
    checkpoint: Path,
    data_path: Path,
    stage: Literal["pretrain", "sft"],
    output: Path,
) -> dict:
    """Evaluate only the deterministic held-out document split and write a report."""
    started = time.perf_counter()
    checkpoint = Path(checkpoint)
    data_path = Path(data_path)
    output = Path(output)
    if stage not in ("pretrain", "sft"):
        raise ValueError("evaluation stage must be pretrain or sft")
    loaded = load_checkpoint(checkpoint)
    metadata = loaded["metadata"]
    if metadata["stage"] != stage:
        raise ValueError(f"checkpoint stage does not match evaluation stage {stage}")

    tokenizer = ByteTokenizer()
    template = ChatTemplate()
    if metadata["tokenizer_fingerprint"] != tokenizer.fingerprint():
        raise ValueError("tokenizer fingerprint mismatch with checkpoint")
    if metadata["template_version"] != template.version:
        raise ValueError("template version mismatch with checkpoint")
    config = ModelConfig(**metadata["model_config"])
    config.validate()
    model = ToySLM(config)
    model.load_state_dict(loaded["model_state"], strict=True)
    model.eval()
    device = next(model.parameters()).device

    train_config = loaded["training_state"].get("train_config")
    if not isinstance(train_config, dict):
        raise ValueError("checkpoint training configuration is missing")
    validation_fraction = train_config.get("validation_fraction")
    if type(validation_fraction) not in (int, float):
        raise ValueError("checkpoint validation fraction is missing")
    rows = read_jsonl(data_path, stage)
    _, held_out = split_documents(rows, validation_fraction)
    if not held_out:
        raise ValueError("held-out evaluation split is empty")

    batch_size = train_config.get("batch_size", 1)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("checkpoint batch size is invalid")
    total_loss = 0.0
    token_count = 0
    with torch.no_grad():
        for start in range(0, len(held_out), batch_size):
            indices = list(range(start, min(start + batch_size, len(held_out))))
            if stage == "pretrain":
                batch = pretrain_batch(held_out, tokenizer, config.max_seq_len, indices)
            else:
                batch = sft_batch(held_out, tokenizer, template, config.max_seq_len, indices)
            target_count = int((batch["labels"] != -100).sum())
            if target_count == 0:
                raise ValueError("held-out batch contains no supervised target tokens")
            logits = model(batch["input_ids"])
            batch_loss = float(F.cross_entropy(
                logits.reshape(-1, config.vocab_size),
                batch["labels"].reshape(-1),
                ignore_index=-100,
                reduction="sum",
            ))
            if not math.isfinite(batch_loss):
                raise ValueError("held-out loss must be finite")
            total_loss += batch_loss
            token_count += target_count
    loss = total_loss / token_count
    perplexity = _safe_perplexity(loss)

    generations = []
    for prompt in _FIXED_PROMPTS[stage]:
        token_ids = greedy_generate(model, tokenizer, prompt, _GENERATION_SETTINGS["max_new_tokens"])
        generations.append({
            "prompt": prompt,
            "settings": dict(_GENERATION_SETTINGS),
            "token_ids": token_ids,
            "text": tokenizer.decode(token_ids),
        })

    report = {
        "schema_version": 1,
        "artifact_kind": "evaluation",
        "checkpoint_sha256": sha256_file(checkpoint),
        "data_sha256": {stage: sha256_file(data_path)},
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "model_config": asdict(config),
        "seed": metadata["seed"],
        "parameter_count": model.parameter_count(),
        "metrics": {
            "stage": stage,
            "split": "held-out",
            "document_count": len(held_out),
            "token_count": token_count,
            "loss": loss,
            "perplexity": perplexity,
            "perplexity_overflow": perplexity is None,
        },
        "generations": generations,
        "elapsed_seconds": float(time.perf_counter() - started),
        "environment": _environment(device),
        "peak_memory_bytes": _peak_memory_bytes(device),
    }
    _write_json(output, report)
    return report
