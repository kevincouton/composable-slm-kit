"""Argparse workflow for pretraining, SFT, evaluation, and greedy generation."""

import argparse
import json
from pathlib import Path
import sys

from .artifacts import load_checkpoint
from .config import ModelConfig, TrainConfig
from .evaluation import evaluate
from .model import ToySLM, greedy_generate
from .tokenizer import ByteTokenizer
from .training import train_pretrain, train_sft


def _emit(value: dict) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def _add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--num-heads", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=64)
    parser.add_argument("--rope-theta", type=float, default=10000.0)
    parser.add_argument("--rms-norm-eps", type=float, default=1e-5)


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.25)


def _model_config(args: argparse.Namespace) -> ModelConfig:
    return ModelConfig(
        vocab_size=ByteTokenizer().vocab_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
        rope_theta=args.rope_theta,
        rms_norm_eps=args.rms_norm_eps,
    )


def _train_config(args: argparse.Namespace) -> TrainConfig:
    return TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        gradient_accumulation=args.gradient_accumulation,
        grad_clip=args.grad_clip,
        validation_fraction=args.validation_fraction,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="toy-slm", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    pretrain = subparsers.add_parser("pretrain", help="Train a new byte-token language model")
    pretrain.add_argument("--data", type=Path, required=True)
    pretrain.add_argument("--output-dir", type=Path, required=True)
    pretrain.add_argument("--resume-from", type=Path)
    _add_model_arguments(pretrain)
    _add_train_arguments(pretrain)

    sft = subparsers.add_parser("sft", help="Fine-tune a compatible pretrained checkpoint")
    sft.add_argument("--data", type=Path, required=True)
    sft.add_argument("--pretrained", type=Path, required=True)
    sft.add_argument("--output-dir", type=Path, required=True)
    sft.add_argument("--resume-from", type=Path)
    _add_model_arguments(sft)
    _add_train_arguments(sft)

    evaluation = subparsers.add_parser("evaluate", help="Evaluate a checkpoint on held-out records")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--data", type=Path, required=True)
    evaluation.add_argument("--stage", choices=("pretrain", "sft"), required=True)
    evaluation.add_argument("--output", type=Path, required=True)

    generation = subparsers.add_parser("generate", help="Generate deterministic greedy token IDs")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--max-new-tokens", type=int, default=8)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "pretrain":
            checkpoint = train_pretrain(
                _model_config(args), _train_config(args), args.data, args.output_dir, args.resume_from
            )
            _emit({"checkpoint": str(checkpoint), "stage": "pretrain"})
            return 0
        if args.command == "sft":
            checkpoint = train_sft(
                _model_config(args), _train_config(args), args.data, args.pretrained,
                args.output_dir, args.resume_from,
            )
            _emit({"checkpoint": str(checkpoint), "stage": "sft"})
            return 0
        if args.command == "evaluate":
            _emit(evaluate(args.checkpoint, args.data, args.stage, args.output))
            return 0
        if args.command == "generate":
            if args.max_new_tokens <= 0:
                raise ValueError("max-new-tokens must be positive")
            loaded = load_checkpoint(args.checkpoint)
            metadata = loaded["metadata"]
            tokenizer = ByteTokenizer()
            if metadata["tokenizer_fingerprint"] != tokenizer.fingerprint():
                raise ValueError("tokenizer fingerprint mismatch with checkpoint")
            config = ModelConfig(**metadata["model_config"])
            model = ToySLM(config)
            model.load_state_dict(loaded["model_state"], strict=True)
            token_ids = greedy_generate(model, tokenizer, args.prompt, args.max_new_tokens)
            _emit({
                "prompt": args.prompt,
                "settings": {"strategy": "greedy", "max_new_tokens": args.max_new_tokens},
                "token_ids": token_ids,
                "text": tokenizer.decode(token_ids),
            })
            return 0
        raise ValueError(f"unknown command: {args.command}")
    except (OSError, ValueError) as error:
        print(f"toy-slm: error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
