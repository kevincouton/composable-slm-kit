# Implementations

Only implementations listed as implemented/proven have executable code and observed
release evidence. Two references are proven; planned rows are decision recipes with no
implementation directory.

| Blueprint | Blueprint status | Manifest status |
|---|---|---|
| `scratch-toy-dialog` | implemented | proven |
| `sft-existing-slm` | planned | planned |
| `domain-lora` | planned | planned |
| `preference-dpo` | planned | planned |
| `logit-distillation` | planned | planned |
| `jepa-encoder` | implemented | proven |

## Proven references

`scratch-toy-dialog` demonstrates original byte tokenization, strict JSONL parsing,
assistant-only masks, a tiny dense Rust + Candle decoder, pretraining, SFT, exact CPU
resume, SafeTensors checkpoint lineage, token-weighted held-out evaluation, and cached
greedy generation. One `toy-slm` binary runs entirely on local synthetic fixtures and
does not invoke Python, download a model, or fetch a corpus.

Use the [native reference README](scratch-toy-dialog/README.md) for stable-Rust setup
and exact commands. Its [measured evidence](scratch-toy-dialog/docs/PERF.md) covers
correctness, runtimes, memory, sizes, dependencies, and the archived Python baseline.
Smoke numbers demonstrate execution mechanics, not general model quality.

`jepa-encoder` demonstrates raw UTF-8 byte spans, an eight-dimensional context encoder,
conditioned per-target MSE, stop-gradient target embeddings, post-step EMA target updates,
strict checkpoints, collapse diagnostics, and frozen support/query retrieval. It learns
representations; it is not a generator and has no generation or resume command. Use the
[JEPA native README](jepa-encoder/README.md) for setup and the exercised 32-step run and
encode commands. Its [observed PERF record](jepa-encoder/docs/PERF.md) contains five
applicable metrics: 0.28 s canonical median, 5.640625 MiB worst RSS, a 4,619,328-byte binary,
five direct runtime crates, and 2,106 non-test Rust LOC. The first four budgets pass; the
1,500-line LOC budget is an explicit **miss**. Trained, random, and chance retrieval are
all 0.5, which is equality, not improvement. All results are limited to the bundled toy
fixtures and fixed protocol.

## Planned recipes

- `sft-existing-slm`: supervised conversation adaptation of an identified compatible
  pretrained base.
- `domain-lora`: parameter-efficient domain adaptation with held-out base/adapter
  comparison and relevant regression checks.
- `preference-dpo`: offline chosen/rejected optimization after SFT; not reinforcement
  learning.
- `logit-distillation`: training from teacher logits aligned to student tokens; not
  sequence-level distillation from teacher text alone.

Do not scaffold a planned blueprint as a training promise. Its `verify --smoke`
command intentionally exits 4 with `implementation not available`.

A new implementation must follow [QUALITY.md](QUALITY.md), preserve the documented
seams, and supply independent observed evidence before any status transition.
