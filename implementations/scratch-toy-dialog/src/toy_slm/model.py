"""Original dense decoder-only language model and deterministic generation."""

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .tokenizer import ByteTokenizer


class RMSNorm(nn.Module):
    """Root-mean-square normalization without mean centering."""

    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class RotaryEmbedding(nn.Module):
    """Interleaved rotary position embeddings for attention heads."""

    def __init__(self, head_size: int, max_seq_len: int, theta: float):
        super().__init__()
        if head_size % 2 != 0:
            raise ValueError("attention head dimension must be even for RoPE")
        inverse_frequency = theta ** (
            -torch.arange(0, head_size, 2, dtype=torch.float32) / head_size
        )
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse_frequency)
        self.register_buffer(
            "cosine",
            frequencies.cos().repeat_interleave(2, dim=-1),
            persistent=False,
        )
        self.register_buffer(
            "sine",
            frequencies.sin().repeat_interleave(2, dim=-1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence_length = x.shape[-2]
        cosine = self.cosine[:sequence_length].to(dtype=x.dtype)
        sine = self.sine[:sequence_length].to(dtype=x.dtype)
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rotated = torch.stack((-odd, even), dim=-1).flatten(start_dim=-2)
        return x * cosine + rotated * sine


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_size = config.hidden_size // config.num_heads
        self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=False)
        self.output = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.rotary = RotaryEmbedding(
            self.head_size,
            config.max_seq_len,
            config.rope_theta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_size = x.shape
        qkv = self.qkv(x).view(
            batch_size,
            sequence_length,
            3,
            self.num_heads,
            self.head_size,
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        query = self.rotary(query)
        key = self.rotary(key)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).contiguous().view(
            batch_size,
            sequence_length,
            hidden_size,
        )
        return self.output(attended)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        intermediate_size = 4 * hidden_size
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = CausalSelfAttention(config)
        self.feed_forward_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class ToySLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            DecoderBlock(config) for _ in range(config.num_layers)
        )
        self.final_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


@torch.no_grad()
def greedy_generate(
    model: ToySLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    max_new_tokens: int,
) -> list[int]:
    """Generate only new token IDs, stopping after EOS when it is selected."""
    was_training = model.training
    model.eval()
    try:
        context = tokenizer.encode(prompt, add_bos=True)
        generated: list[int] = []
        for _ in range(max_new_tokens):
            if len(context) > model.config.max_seq_len:
                raise ValueError(
                    f"sequence length {len(context)} exceeds model max_seq_len {model.config.max_seq_len}"
                )
            input_ids = torch.tensor([context], dtype=torch.long)
            logits = model(input_ids)
            next_token = int(logits[0, -1].argmax().item())
            generated.append(next_token)
            context.append(next_token)
            if next_token == tokenizer.special_tokens.eos_id:
                break
        return generated
    finally:
        model.train(was_training)
