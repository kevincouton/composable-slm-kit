"""Validated configuration records for the reference implementation."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int = 32
    num_layers: int = 2
    num_heads: int = 2
    max_seq_len: int = 64
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    def validate(self) -> None:
        for name in ("vocab_size", "hidden_size", "num_layers", "num_heads", "max_seq_len"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0:
            raise ValueError("rope_theta must be finite and positive")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 13
    batch_size: int = 2
    learning_rate: float = 3e-3
    max_steps: int = 30
    gradient_accumulation: int = 1
    grad_clip: float = 1.0
    validation_fraction: float = 0.25

    def validate(self) -> None:
        for name in ("seed", "batch_size", "max_steps", "gradient_accumulation"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        for name in ("batch_size", "max_steps", "gradient_accumulation"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("learning_rate", "grad_clip"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.validation_fraction) or not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
