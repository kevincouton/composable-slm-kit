# Tiny native JEPA encoder design

Date: 2026-12-29
Status: approved design; implementation and observed evidence not yet present

## Purpose and boundaries

Add `implementations/jepa-encoder` as the kit's second proven implementation. It is
an original, minimal Joint-Embedding Predictive Architecture experiment for text
spans, written in stable Rust with Candle Core 0.11.1. It learns representations;
it is not an autoregressive generator and does not replace `scratch-toy-dialog`.

The implementation must prove the actual context-encoder, predictor,
stop-gradient, and EMA-target mechanics. It must not claim general representation
quality, sample efficiency, safety, production readiness, or superiority to an
existing encoder. All downstream results apply only to the bundled original toy
fixture and fixed evaluation protocol.

## Selected approach and rejected alternatives

Use a native span-level JEPA with held-out nearest-neighbor retrieval evaluation.
This avoids a second classifier optimizer while still evaluating frozen embeddings
against explicit baselines.

A frozen linear probe was not selected because it adds optimizer and classifier
surface. Reusing the toy autoregressive transformer was not selected because its
attention, RoPE, cache, and generation machinery would make this variant larger and
slower without proving more JEPA mechanics. Python/PyTorch was not selected because
the approved direction is a minimal native Rust runtime.

## Crate and command surface

Create an independent crate with binary name `jepa-encoder` and only the five
already-pinned direct runtime dependencies used by the flagship: `candle-core`,
`safetensors`, `serde`, `serde_json`, and `sha2`. Commit `Cargo.lock`; use CPU/f32,
stable Rust, `--locked`, and offline execution after dependency fetching.

Expose exactly two subcommands:

```sh
jepa-encoder run [--output DIR] [--steps N]
jepa-encoder encode CHECKPOINT --text TEXT --start N --end N
```

`run` defaults to `out` and 32 optimizer steps. It trains, evaluates, reloads the
saved context encoder, verifies a known embedding, and writes the artifacts below.
`encode` strictly reloads a checkpoint and prints one compact JSON object with
`dimension` and `embedding` for the requested half-open byte span. Unknown
arguments, missing values, zero steps, invalid integers, empty text, invalid spans,
and extra positional arguments are concise errors. There is no generation or resume
command.

## Data contracts

All fixtures are original repository content. Record file SHA-256 digests and the
versioned byte-tokenizer fingerprint in checkpoint metadata.

### `data/jepa.jsonl`

Each JSON object has exactly these fields:

- `text`: nonempty UTF-8 text no longer than 96 bytes.
- `context_spans`: nonempty array of nonempty half-open `[start, end)` byte spans.
- `target_spans`: nonempty array of nonempty half-open `[start, end)` byte spans.
- `split`: exactly `train` or `holdout`.

Offsets address raw UTF-8 bytes without added BOS/EOS markers and must lie on UTF-8
codepoint boundaries. Every span must be ordered and in bounds. Every target span must be disjoint from every context span.
Train and holdout partitions must both be nonempty. Only `train` records contribute
to optimization. Multiple context spans are mean-pooled into one context
representation by averaging the per-span context embeddings; every target span
produces one conditioned prediction.

Malformed records fail with file and line number but never echo the full record.

### `data/retrieval.jsonl`

Each object has exactly `text`, `span`, `label`, and `split`. `span` is one valid
half-open byte span; `label` is a nonempty string; `split` is exactly `support` or
`query`. Support and query sets are nonempty, contain at least two labels, and use
only labels present in support. Query records are held out from both JEPA training
and the retrieval support set. The fixture documentation states this partition and
the two-label toy task before training.

## Model and objective

Use these canonical design targets:

| Setting | Value |
| --- | ---: |
| Vocabulary | 260 byte IDs |
| Maximum text length | 96 bytes |
| Hidden/embedding dimension | 8 |
| Batch size | 4 records |
| Optimizer steps | 32 |
| Seed | 13 |
| Learning rate | 0.003 |
| EMA coefficient | 0.99 |
| Gradient clip | 1.0 |

Each encoder contains a `260 × 8` token embedding, a `96 × 8` position embedding,
and an 8-to-8 biased linear projection followed by `tanh`. For a span, sum the
token and absolute-position vectors, mean-pool them, then apply the projection.
The context and target encoders have identical architecture and initial values.

The predictor receives the 8-dimensional context embedding plus four values scaled
by 96: target start, target end, target length, and context length. It is a biased
12-to-8 linear layer with `tanh`, followed by a biased 8-to-8 linear output. Thus
target position and target identity affect every prediction.

Combined parameters are exactly 6,016: 2,920 per encoder and 176 in the predictor.
Only the 3,096 context-encoder and predictor parameters receive gradients.

For each target span, compute the mean squared error between the prediction and
the corresponding target embedding. Target embeddings are detached before loss
construction. Target parameters are plain tensors, not trainable variables, and
are updated only after each optimizer step:

```text
target = 0.99 × previous_target + 0.01 × updated_context
```

Use deterministic data order, owned seeded initialization, AdamW, and gradient
clipping. Persist no optimizer state because resume is intentionally unsupported.
Any non-finite loss, gradient, parameter, or embedding is an error.

## Artifacts and safety

`run` refuses an existing nonempty output directory and never deletes its contents.
Write files atomically in the destination directory:

- `jepa.safetensors`: context, predictor, and target tensors plus strict JSON
  metadata containing schema version, artifact kind, canonical configuration,
  tokenizer fingerprint, fixture digests, seed, EMA, optimizer step, implementation
  identity, and a null `parent_sha256` because this experiment has no parent.
- `evaluation.json`: deterministic, compact, sorted-key JSON with loss records,
  collapse diagnostics, retrieval results, parameter counts, and protocol identity.
- `summary.json`: canonical configuration, exact artifact digests, environment,
  thread setting, measured wall time, peak RSS when available, and the digests of
  `jepa.safetensors` and `evaluation.json` (not a self-digest).

The checkpoint loader rejects unknown fields, wrong tensor names/shapes/dtypes,
wrong schema/artifact kind, invalid configuration, invalid digests, and tokenizer
or fixture incompatibility. The `run` reload check compares the reloaded context
embedding to the in-memory embedding at tight f32 tolerance. Generated outputs stay
outside version control.

## Fixed evaluation protocol

### Collapse diagnostics

Evaluate context, detached target, and predicted embeddings on every holdout JEPA
target span. Report for each family:

- variance per embedding dimension;
- mean and minimum per-dimension variance;
- mean and minimum L2 norm;
- finite-value status;
- unique embedding count after rounding values to six decimal places.

Predeclared non-collapse gates are: all values finite; mean per-dimension variance
greater than `1e-6`; mean L2 norm greater than `1e-3`; and at least two unique
embeddings in each family. Latent loss alone never satisfies this evaluation.

### Frozen-encoder retrieval

Mean-pool each retrieval record's explicit span with the frozen context encoder.
For every held-out query, select the support record with highest cosine similarity,
breaking ties by support file order, and compare labels. Report query count,
correct count, and top-1 accuracy.

Run the identical protocol with the same encoder at seed 13 before any JEPA step.
Report trained accuracy, random-initialization accuracy, and chance accuracy of
`1 / distinct_support_labels`. The toy acceptance gate is trained accuracy greater
than or equal to both baselines. Equality is reported as equality, not improvement.
No natural-language quality claim is inferred.

## Testing and failure behavior

Write behavioral tests first and observe their expected failures. Cover at least:

1. Known-answer MSE and a real gradient step that decreases the objective.
2. No target gradients; EMA 1.0 leaves target unchanged and EMA 0.0 copies context
   exactly after the context optimizer step.
3. Changing target position or context changes the predictor output.
4. Span parsing, UTF-8 boundary rejection, overlap/out-of-bounds/empty-span errors,
   unknown JSON fields, and file/line diagnostics.
5. Collapse fixtures: finite nonzero embeddings pass; constant, zero-norm, and
   non-finite embeddings fail their corresponding gates.
6. Known-answer cosine retrieval, deterministic tie-breaking, random baseline,
   chance calculation, and held-out partition rejection.
7. Exact save/reload state, strict metadata and tensor rejection, `encode` output,
   and tokenizer/fixture mismatch rejection.
8. Two canonical runs produce byte-identical `evaluation.json` and equal model
   tensors; wall-time fields are excluded from determinism comparisons.
9. CLI usage/errors, nonempty-output refusal without data modification, and a real
   subprocess workflow in a fresh network namespace.

Run repository tests with Python sockets disabled. Run native tests with
`cargo test --locked --offline -- --test-threads=1`; run both native smoke suites in
fresh `unshare -n` namespaces and fail explicitly if namespace isolation is
unavailable. Also run rustfmt, strict Clippy with `-D warnings`, the repository
quality gate, deterministic site generation, and `git diff --check`.

## Performance and evidence

After correctness is established, build the release binary from a clean exact
commit. Record its SHA-256 and execute one warmup plus ten measured canonical runs
under `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, fresh output directories, GNU time,
and network isolation. Report every wall time and maximum RSS, median and range,
parameter counts, fixture digests, loss/evaluation values, binary size, direct
crate count, and non-test Rust LOC.

Design budgets are canonical median no greater than 5 seconds, worst RSS no greater
than 64 MiB, release binary no greater than 32 MiB, no more than eight direct
runtime crates, and no more than 1,500 non-test Rust LOC. Report each pass or miss;
never remove correctness or tests to chase size. These are toy mechanics results,
not model-quality evidence.

Only after these gates pass, change the JEPA blueprint and manifest from planned to
implemented/proven. Update both README matrices, quality/evidence documentation,
CI, and the catalog/site. Generalize site evidence parsing and rendering so the
JEPA record has its own applicable metrics and never inherits an inapplicable
four-token generation measurement. Keep planned blueprints at null evidence and
regenerate `docs/data.json` deterministically.

## Delivery

Use an isolated feature worktree and independent implementation, test, and review
agents where their work is separable. The controller inspects and reruns all merged
results. Publish only after hosted tests and Pages succeed and the live site shows
JEPA as proven with exact-commit evidence. Remove merged temporary worktrees and
leave `/root/composable-slm-kit` clean on `main`.
