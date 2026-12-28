"""Deterministic single-device pretraining and SFT with exact resume."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Literal

import torch
from torch.nn import functional as F

from .artifacts import (
    assert_compatible,
    canonical_json_bytes,
    load_checkpoint,
    save_checkpoint,
    sha256_file,
)
from .config import ModelConfig, TrainConfig
from .data import pretrain_batch, read_jsonl, sft_batch, split_documents
from .model import ToySLM
from .template import ChatTemplate
from .tokenizer import ByteTokenizer


def _seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def _data_order(rows: list[dict], seed: int, dataset_digest: str) -> tuple[list[int], str]:
    material = canonical_json_bytes({"data_sha256": dataset_digest, "seed": seed})
    generator = random.Random(int.from_bytes(hashlib.sha256(material).digest(), "big"))
    order = list(range(len(rows)))
    generator.shuffle(order)
    return order, hashlib.sha256(canonical_json_bytes(order)).hexdigest()


def _cosine_scheduler(optimizer: torch.optim.Optimizer, max_steps: int):
    def factor(step: int) -> float:
        return 0.5 * (1.0 + math.cos(math.pi * step / max_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _new_training_state(seed: int, data_order_sha256: str, train: TrainConfig) -> dict:
    _seed_all(seed)
    return {
        "global_step": 0,
        "epoch": 0,
        "next_document_cursor": 0,
        "microbatch_cursor": 0,
        "accumulation_count": 0,
        "data_order_sha256": data_order_sha256,
        "scheduler_last_step": 0,
        "python_rng_state": random.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": [],
        "train_config": asdict(train),
    }


def _metadata(
    stage: Literal["pretrain", "sft"],
    config: ModelConfig,
    tokenizer: ByteTokenizer,
    template: ChatTemplate,
    parent_sha256: str | None,
    dataset_digest: str,
    seed: int,
) -> dict:
    return {
        "schema_version": 1,
        "artifact_kind": "checkpoint",
        "stage": stage,
        "model_config": asdict(config),
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "template_version": template.version,
        "parent_sha256": parent_sha256,
        "data_sha256": {stage: dataset_digest},
        "seed": seed,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def _check_resume(
    checkpoint: dict,
    stage: Literal["pretrain", "sft"],
    config: ModelConfig,
    train: TrainConfig,
    tokenizer: ByteTokenizer,
    template: ChatTemplate,
    dataset_digest: str,
    order_digest: str,
    parent_sha256: str | None,
) -> None:
    metadata = checkpoint["metadata"]
    if metadata["stage"] != stage:
        raise ValueError(f"resume checkpoint stage must be {stage}")
    if metadata["model_config"] != asdict(config):
        raise ValueError("resume model configuration mismatch")
    if metadata["tokenizer_fingerprint"] != tokenizer.fingerprint():
        raise ValueError("resume tokenizer mismatch")
    if metadata["template_version"] != template.version:
        raise ValueError("resume template mismatch")
    if metadata["data_sha256"] != {stage: dataset_digest}:
        raise ValueError("resume data digest mismatch")
    if metadata["seed"] != train.seed:
        raise ValueError("resume seed mismatch")
    if stage == "sft" and metadata["parent_sha256"] != parent_sha256:
        raise ValueError("resume parent lineage mismatch")
    state = checkpoint["training_state"]
    if state["data_order_sha256"] != order_digest:
        raise ValueError("resume data order mismatch")
    recorded_train = state.get("train_config")
    if not isinstance(recorded_train, dict):
        raise ValueError("resume training configuration is missing")
    if recorded_train != asdict(train):
        raise ValueError("resume training configuration mismatch")
    if state["global_step"] >= train.max_steps:
        raise ValueError("resume max_steps must exceed the checkpoint global step")


def _restore_rng(state: dict) -> None:
    python_state = state["python_rng_state"]
    random.setstate(tuple(python_state) if isinstance(python_state, list) else python_state)
    torch.set_rng_state(state["torch_rng_state"].to(device="cpu", dtype=torch.uint8))
    if state["cuda_rng_states"]:
        if not torch.cuda.is_available():
            raise ValueError("checkpoint requires CUDA RNG states but CUDA is unavailable")
        torch.cuda.set_rng_state_all(state["cuda_rng_states"])


def _capture_rng(state: dict) -> None:
    state["python_rng_state"] = random.getstate()
    state["torch_rng_state"] = torch.get_rng_state()
    state["cuda_rng_states"] = []


def _append_record(handle, record: dict) -> None:
    handle.write(canonical_json_bytes(record).decode("utf-8") + "\n")
    handle.flush()


def _run_training(
    stage: Literal["pretrain", "sft"],
    config: ModelConfig,
    train: TrainConfig,
    data_path: Path,
    output_dir: Path,
    pretrained: Path | None,
    resume_from: Path | None,
) -> Path:
    config.validate()
    train.validate()
    data_path = Path(data_path)
    output_dir = Path(output_dir)
    tokenizer = ByteTokenizer()
    template = ChatTemplate()
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("model vocabulary does not match tokenizer")

    pretrained_checkpoint = None
    pretrained_sha256 = None
    if stage == "sft":
        if pretrained is None:
            raise ValueError("SFT requires a pretrained parent checkpoint")
        pretrained_checkpoint = load_checkpoint(pretrained)
        assert_compatible(pretrained_checkpoint, config, tokenizer, template.version)
        pretrained_sha256 = sha256_file(pretrained)

    dataset_digest = sha256_file(data_path)
    rows = read_jsonl(data_path, stage)
    rows, _ = split_documents(rows, train.validation_fraction)
    if not rows:
        raise ValueError("training split is empty")
    order, order_digest = _data_order(rows, train.seed, dataset_digest)

    resumed_checkpoint = load_checkpoint(resume_from) if resume_from is not None else None
    resume_parent = pretrained_sha256 if stage == "sft" else (sha256_file(resume_from) if resume_from is not None else None)
    if resumed_checkpoint is not None:
        _check_resume(
            resumed_checkpoint,
            stage,
            config,
            train,
            tokenizer,
            template,
            dataset_digest,
            order_digest,
            resume_parent,
        )

    _seed_all(train.seed)
    model = ToySLM(config)
    if pretrained_checkpoint is not None:
        model.load_state_dict(pretrained_checkpoint["model_state"], strict=True)
    if resumed_checkpoint is not None:
        model.load_state_dict(resumed_checkpoint["model_state"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train.learning_rate)
    scheduler = _cosine_scheduler(optimizer, train.max_steps)

    if resumed_checkpoint is None:
        state = _new_training_state(train.seed, order_digest, train)
    else:
        optimizer.load_state_dict(resumed_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resumed_checkpoint["scheduler_state"])
        state = dict(resumed_checkpoint["training_state"])
        state["train_config"] = asdict(train)
        _restore_rng(state)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"{stage}.pt"
    metrics_path = output_dir / "metrics.jsonl"
    model.train()
    with metrics_path.open("a", encoding="utf-8") as metrics_handle:
        while state["global_step"] < train.max_steps:
            optimizer.zero_grad(set_to_none=True)
            microbatch_losses = []
            for _ in range(train.gradient_accumulation):
                indices = []
                for _ in range(train.batch_size):
                    if state["next_document_cursor"] == len(order):
                        state["next_document_cursor"] = 0
                        state["epoch"] += 1
                    indices.append(order[state["next_document_cursor"]])
                    state["next_document_cursor"] += 1
                if stage == "pretrain":
                    batch = pretrain_batch(rows, tokenizer, config.max_seq_len, indices)
                else:
                    batch = sft_batch(rows, tokenizer, template, config.max_seq_len, indices)
                logits = model(batch["input_ids"])
                if not (batch["labels"] != -100).any():
                    raise ValueError("microbatch contains no supervised target tokens")
                loss = F.cross_entropy(
                    logits.reshape(-1, config.vocab_size),
                    batch["labels"].reshape(-1),
                    ignore_index=-100,
                )
                if not math.isfinite(float(loss.detach())):
                    raise ValueError("non-finite training loss")
                (loss / train.gradient_accumulation).backward()
                microbatch_losses.append(float(loss.detach()))
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train.grad_clip)
            if not math.isfinite(float(gradient_norm)):
                raise ValueError("non-finite gradient norm")
            optimizer.step()
            scheduler.step()
            state["global_step"] += 1
            state["scheduler_last_step"] = scheduler.last_epoch
            state["microbatch_cursor"] = 0
            state["accumulation_count"] = 0
            if state["next_document_cursor"] == len(order):
                state["next_document_cursor"] = 0
                state["epoch"] += 1
            _capture_rng(state)
            _append_record(
                metrics_handle,
                {
                    "stage": stage,
                    "global_step": state["global_step"],
                    "epoch": state["epoch"],
                    "next_document_cursor": state["next_document_cursor"],
                    "loss": sum(microbatch_losses) / len(microbatch_losses),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                },
            )
            metadata = _metadata(
                stage,
                config,
                tokenizer,
                template,
                resume_parent,
                dataset_digest,
                train.seed,
            )
            save_checkpoint(
                output_dir / "steps" / f"{stage}-{state['global_step']:08d}.pt",
                model,
                optimizer,
                scheduler,
                state,
                metadata,
            )
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                scheduler,
                state,
                metadata,
            )
    return checkpoint_path


def train_pretrain(
    config: ModelConfig,
    train: TrainConfig,
    data_path: Path,
    output_dir: Path,
    resume_from: Path | None = None,
) -> Path:
    return _run_training("pretrain", config, train, data_path, output_dir, None, resume_from)


def train_sft(
    config: ModelConfig,
    train: TrainConfig,
    data_path: Path,
    pretrained: Path,
    output_dir: Path,
    resume_from: Path | None = None,
) -> Path:
    return _run_training("sft", config, train, data_path, output_dir, pretrained, resume_from)
