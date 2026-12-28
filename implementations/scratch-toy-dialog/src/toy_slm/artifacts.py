"""Canonical metadata and safe, atomic, strictly validated checkpoints."""

from dataclasses import asdict, fields
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

import torch

from .config import ModelConfig
from .model import ToySLM
from .tokenizer import ByteTokenizer


_CHECKPOINT_KEYS = {
    "model_state",
    "optimizer_state",
    "scheduler_state",
    "training_state",
    "metadata",
}
_REQUIRED_METADATA = {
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
_OPTIONAL_METADATA = {"run_id", "notes", "environment"}
_REQUIRED_TRAINING_STATE = {
    "global_step",
    "epoch",
    "next_document_cursor",
    "microbatch_cursor",
    "accumulation_count",
    "data_order_sha256",
    "scheduler_last_step",
    "python_rng_state",
    "torch_rng_state",
    "cuda_rng_states",
}
_OPTIONAL_TRAINING_STATE = {"train_config"}
_DIGEST = re.compile(r"^[0-9a-f]{64}$")
_MODEL_FIELDS = {field.name for field in fields(ModelConfig)}


def canonical_json_bytes(value: Any) -> bytes:
    """Return the sole JSON representation covered by object digests."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_digest(value: Any, name: str) -> None:
    if not isinstance(value, str) or _DIGEST.fullmatch(value) is None:
        raise ValueError(f"{name} must be 64 lowercase hexadecimal characters")


def _validate_model_config(value: Any) -> None:
    if not isinstance(value, dict) or set(value) != _MODEL_FIELDS:
        raise ValueError("model configuration keys are invalid")
    try:
        ModelConfig(**value).validate()
    except (TypeError, ValueError) as exc:
        raise ValueError("model configuration is invalid") from exc


def _validate_created_at(value: Any) -> None:
    if not isinstance(value, str):
        raise ValueError("created_at must be a UTC ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("created_at must be a UTC ISO-8601 string") from exc
    if parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise ValueError("created_at must be a UTC ISO-8601 string")


def _validate_metadata(metadata: Any) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata must be an object")
    keys = set(metadata)
    if not _REQUIRED_METADATA <= keys or not keys <= (_REQUIRED_METADATA | _OPTIONAL_METADATA):
        raise ValueError("checkpoint metadata keys are invalid")
    if type(metadata["schema_version"]) is not int or metadata["schema_version"] != 1:
        raise ValueError("checkpoint schema_version must be integer 1")
    if metadata["artifact_kind"] != "checkpoint":
        raise ValueError("artifact_kind must be checkpoint")
    if metadata["stage"] not in ("pretrain", "sft"):
        raise ValueError("checkpoint stage must be pretrain or sft")
    _validate_model_config(metadata["model_config"])
    _require_digest(metadata["tokenizer_fingerprint"], "tokenizer fingerprint")
    if not isinstance(metadata["template_version"], str) or not metadata["template_version"]:
        raise ValueError("template_version must be a non-empty string")
    parent = metadata["parent_sha256"]
    if parent is None:
        if metadata["stage"] != "pretrain":
            raise ValueError("parent_sha256 is required for SFT")
    else:
        _require_digest(parent, "parent_sha256")
    data_sha256 = metadata["data_sha256"]
    if not isinstance(data_sha256, dict) or not data_sha256:
        raise ValueError("data_sha256 must be a non-empty object")
    for name, digest in data_sha256.items():
        if not isinstance(name, str) or not name:
            raise ValueError("data_sha256 logical names must be non-empty strings")
        _require_digest(digest, f"data digest for {name}")
    if type(metadata["seed"]) is not int:
        raise ValueError("seed must be an integer")
    _validate_created_at(metadata["created_at"])


def _validate_training_state(state: Any) -> None:
    if not isinstance(state, dict):
        raise ValueError("training_state must be an object")
    keys = set(state)
    if not _REQUIRED_TRAINING_STATE <= keys or not keys <= (_REQUIRED_TRAINING_STATE | _OPTIONAL_TRAINING_STATE):
        raise ValueError("training_state keys are invalid")
    for name in ("global_step", "epoch", "next_document_cursor", "microbatch_cursor", "accumulation_count", "scheduler_last_step"):
        if type(state[name]) is not int or state[name] < 0:
            raise ValueError(f"training state {name} must be a non-negative integer")
    if state["microbatch_cursor"] != 0 or state["accumulation_count"] != 0:
        raise ValueError("checkpoints are valid only at optimizer boundaries")
    if state["scheduler_last_step"] != state["global_step"]:
        raise ValueError("scheduler last step must equal global optimizer step")
    _require_digest(state["data_order_sha256"], "data_order_sha256")
    if not isinstance(state["python_rng_state"], (tuple, list)):
        raise ValueError("python_rng_state must be a sequence")
    if not isinstance(state["torch_rng_state"], torch.Tensor):
        raise ValueError("torch_rng_state must be a tensor")
    if not isinstance(state["cuda_rng_states"], (tuple, list)) or not all(
        isinstance(item, torch.Tensor) for item in state["cuda_rng_states"]
    ):
        raise ValueError("cuda_rng_states must contain only tensors")
    if "train_config" in state and not isinstance(state["train_config"], dict):
        raise ValueError("train_config must be an object")


def _validate_payload(payload: Any) -> None:
    if not isinstance(payload, dict) or set(payload) != _CHECKPOINT_KEYS:
        raise ValueError("checkpoint top-level keys are invalid")
    for name in ("model_state", "optimizer_state", "scheduler_state"):
        if not isinstance(payload[name], dict):
            raise ValueError(f"{name} must be an object")
    if not payload["model_state"] or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in payload["model_state"].items()
    ):
        raise ValueError("model_state must contain named tensors")
    _validate_training_state(payload["training_state"])
    _validate_metadata(payload["metadata"])


def _validate_safe_values(value: Any, location: str = "checkpoint") -> None:
    """Allow only tensors and simple containers/primitives after safe loading."""
    if value is None or type(value) in (bool, int, float, str):
        return
    if isinstance(value, torch.Tensor):
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_safe_values(item, f"{location}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if type(key) not in (str, int):
                raise ValueError(f"{location} contains a non-primitive key")
            _validate_safe_values(item, f"{location}[{key!r}]")
        return
    raise ValueError(f"{location} contains unsupported type {type(value).__name__}")


def save_checkpoint(
    path: Path,
    model: ToySLM,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    training_state: dict,
    metadata: dict,
) -> None:
    """Serialize a complete optimizer-boundary checkpoint with atomic replacement."""
    path = Path(path)
    _validate_metadata(metadata)
    if metadata["model_config"] != asdict(model.config):
        raise ValueError("metadata model configuration does not match model")
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "training_state": training_state,
        "metadata": metadata,
    }
    _validate_training_state(training_state)
    _validate_safe_values(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            directory_descriptor = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except OSError:
            # The file replacement itself is already atomic on filesystems without directory fsync.
            pass
    except Exception:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(path: Path, map_location: str = "cpu") -> dict:
    """Load without pickle object execution and reject malformed checkpoint data."""
    path = Path(path)
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ValueError(f"invalid or corrupt checkpoint: {path}") from exc
    _validate_safe_values(payload)
    _validate_payload(payload)
    return payload


def assert_compatible(
    parent: dict,
    config: ModelConfig,
    tokenizer: ByteTokenizer,
    template_version: str,
) -> None:
    """Require an SFT parent from the exact pretraining compatibility seam."""
    if not isinstance(parent, dict) or not isinstance(parent.get("metadata"), dict):
        raise ValueError("parent checkpoint metadata is missing")
    metadata = parent["metadata"]
    _validate_metadata(metadata)
    if metadata["stage"] != "pretrain":
        raise ValueError("SFT parent must be a pretrain checkpoint")
    if metadata["model_config"] != asdict(config):
        raise ValueError("model configuration mismatch with parent checkpoint")
    if metadata["tokenizer_fingerprint"] != tokenizer.fingerprint():
        raise ValueError("tokenizer fingerprint mismatch with parent checkpoint")
    if metadata["template_version"] != template_version:
        raise ValueError("template version mismatch with parent checkpoint")
