# Implementations

Only implementations listed as implemented/proven have executable code and observed
release evidence. Planned rows are decision recipes with no implementation directory.

| Blueprint | Blueprint status | Manifest status |
|---|---|---|
| `scratch-toy-dialog` | implemented | proven |
| `sft-existing-slm` | planned | planned |
| `domain-lora` | planned | planned |
| `preference-dpo` | planned | planned |
| `logit-distillation` | planned | planned |
| `jepa-encoder` | planned | planned |

## Proven reference

`scratch-toy-dialog` demonstrates original byte tokenization, strict JSONL parsing,
assistant-only masks, a tiny dense Rust + Candle decoder, pretraining, SFT, exact CPU
resume, SafeTensors checkpoint lineage, token-weighted held-out evaluation, and cached
greedy generation. One `toy-slm` binary runs entirely on local synthetic fixtures and
does not invoke Python, download a model, or fetch a corpus.

Use the [native reference README](scratch-toy-dialog/README.md) for stable-Rust setup
and exact commands. Its [measured evidence](scratch-toy-dialog/docs/PERF.md) covers
correctness, runtimes, memory, sizes, dependencies, and the archived Python baseline.
Smoke numbers demonstrate execution mechanics, not general model quality.

## Planned recipes

- `sft-existing-slm`: supervised conversation adaptation of an identified compatible
  pretrained base.
- `domain-lora`: parameter-efficient domain adaptation with held-out base/adapter
  comparison and relevant regression checks.
- `preference-dpo`: offline chosen/rejected optimization after SFT; not reinforcement
  learning.
- `logit-distillation`: training from teacher logits aligned to student tokens; not
  sequence-level distillation from teacher text alone.
- `jepa-encoder`: decision-only latent representation learning with explicit text
  spans/views, a stop-gradient EMA target encoder, collapse diagnostics, and downstream
  frozen-encoder evaluation; not a generator or a replacement for the native flagship.

Do not scaffold a planned blueprint as a training promise. Its `verify --smoke`
command intentionally exits 4 with `implementation not available`.

A new implementation must follow [QUALITY.md](QUALITY.md), preserve the documented
seams, and supply independent observed evidence before any status transition.
