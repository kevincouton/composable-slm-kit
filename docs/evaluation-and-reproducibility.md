# Evaluation and reproducibility

The two native references prove software mechanics on original toy fixtures. They do not
establish general language or representation quality, safety, benchmark standing, sample
efficiency, production fitness, or superiority to existing models.

## Scratch-toy-dialog evaluation

Held-out token loss is summed cross-entropy divided by the exact number of supervised
target tokens, so batches are token-weighted. Perplexity is derived from that loss.
Overflow is represented as JSON `null` with `perplexity_overflow: true`; non-finite losses
and nonstandard JSON NaN/Infinity values are rejected.

SFT evaluation uses assistant-only targets and the same `toy-chat-v1` template as training.
Pretraining evaluation uses causal text targets. Both use the stable held-out document
split, never the training split.

Each evaluation report records:

- schema and artifact kind;
- checkpoint and input-data SHA-256 digests;
- tokenizer fingerprint and complete model configuration;
- seed, parameter count, held-out document/token counts, loss, and perplexity state;
- exact fixed prompts, greedy settings, generated token IDs, and decoded text;
- elapsed seconds, runtime/platform/device details, and peak memory when available.

Repeated greedy generation is compared by token IDs in the recorded environment. No
bitwise cross-version, cross-library, or cross-hardware promise is made. Scratch evidence
retains six metrics, including its applicable four-token generation timing.

## JEPA representation evaluation

The implemented/proven `jepa-encoder` reference learns representations; it is not an
autoregressive generator and does not replace `scratch-toy-dialog`. Its per-target latent
objective is mean squared error (MSE), averaged over eight dimensions and then over every
target span in the batch. Target embeddings are detached before loss construction through
a stop-gradient. Only the 3,096 context-encoder and predictor parameters receive gradients;
the 2,920 target parameters use post-step EMA only:

```text
target = 0.99 × previous_target + 0.01 × updated_context
```

The combined parameter count is 6,016. Any non-finite loss, gradient, parameter, or
embedding is an error. There is no generation or resume command and no generation metric.

### Exact collapse thresholds

Context, target, and predicted embeddings are evaluated on every holdout JEPA target span.
For each family, the protocol records per-dimension population variance, mean/minimum
variance, mean/minimum L2 norm, finite status, and unique count after six-decimal rounding.
Every family must have:

- all values finite;
- mean per-dimension population variance greater than `1e-6`;
- mean L2 norm greater than `1e-3`;
- at least two unique embeddings.

Latent loss alone never satisfies evaluation. A falling loss does not override a failed
collapse gate.

### Frozen support/query retrieval

Each retrieval record supplies text, one raw UTF-8 byte span, a label, and a `support` or
`query` split. The two-label fixture has nonempty support and query partitions. Query texts
and exact `(text, span)` identities are held out from JEPA training and retrieval support.
The frozen context encoder mean-pools each span; nearest support selection uses highest
cosine similarity and retains the first support record on ties.

The identical protocol runs before any optimizer step at seed 13 for the random baseline.
Chance is `1 / distinct_support_labels`, which is 0.5 for the bundled two labels. Toy
acceptance requires trained accuracy to be greater than or equal to both the
random-initialization and chance baselines. Equality is reported as equality, not
improvement. The observed trained = random = chance result is 0.5 = 0.5 = 0.5, with 2/4
correct for trained and random. It is not a quality improvement or natural-language claim.

### Deterministic evaluation versus timed summary

`evaluation.json` is deterministic, compact, sorted-key JSON containing the protocol,
configuration, fixture/checkpoint identities, all 32 loss/gradient records, collapse
diagnostics, retrieval results, and parameter counts. Repeated canonical runs must produce
byte-identical `evaluation.json` and equal checkpoint tensors.

`summary.json` is the timed execution record: it includes artifact identities plus observed
wall time, process peak RSS, host/environment, and thread settings. Timing and RSS fields
are excluded from deterministic model-artifact comparisons. Benchmark medians and ranges
come from one warmup plus ten fresh measured runs, never from the deterministic evaluation
content itself.

## Observed JEPA evidence and limits

The frozen benchmark source commit is
`5f70455a5de60ea9e8c96563b2c98c5577b4179e`; the observed PERF-only commit is
`297e8fe784985ffc281373b052d4a5903da586b6`. The release binary SHA-256 is
`7b13d59d9e2a0ee702e1f56f29da9f810ec37e9efec40fb8abe06768bb0af7d6`.
The [JEPA PERF record](../implementations/jepa-encoder/docs/PERF.md) records a 0.28 s
canonical median (0.26–0.29 s), 5.640625 MiB worst RSS, a 4,619,328-byte binary, exactly
five direct runtime crates, and 2,106 non-test Rust LOC. The first four outcomes pass.
The LOC result is an explicit **miss** against 1,500; following the flagship precedent,
that disclosed non-test-LOC-only miss does not block promotion. Any other performance-budget
miss blocks promotion. JEPA has exactly five evidence metrics and no generation row.

All downstream values apply only to the bundled original toy fixture and fixed protocol.
They demonstrate toy mechanics, not general representation quality, sample efficiency,
safety, production readiness, speed, or superiority to an existing encoder.

## Reproducibility rules

1. Pin the kit commit and all smoke dependencies. Generated projects carry a full
   40-character `kit_commit`; verification rejects a different checkout.
2. Keep original input bytes and record their SHA-256 digests. Never silently replace a
   corpus, tokenizer, template, parent, span fixture, or model configuration.
3. For scratch resume, record seed, deterministic document order digest,
   optimizer/scheduler state, RNG state, and next unconsumed document, and resume only from
   a valid optimizer boundary. JEPA intentionally persists no optimizer state and cannot
   resume.
4. Treat checkpoint lineage and strict metadata as compatibility contracts. Scratch SFT
   requires its exact compatible pretrained parent. JEPA rejects unknown fields, wrong
   tensors, invalid configuration or digests, and tokenizer/fixture incompatibility.
5. Keep evaluation prompts, spans, splits, and settings fixed. Report environment and
   runtime with measured values rather than estimated performance.
6. Install dependencies before disabling network access. Tests and smoke perform no
   downloads, hub calls, remote-code execution, or URL-reachability checks.
7. Record benchmark evidence against a clean exact source commit and actual Cargo-selected
   binary. Do not move measurements to a later promotion commit or a mutable branch.
8. Review data, base-model, third-party component, and generated-output terms independently.
   Catalog components and pairings are decision guidance, not native crate dependencies;
   each crate's manifest and lockfile define its actual dependencies.

## Offline execution

The recorded myserver gate uses Linux network namespaces and already-fetched locked crates:

```sh
python3 scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 JEPA_ENCODER_UNSHARE_SUDO=1 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v
(cd implementations/scratch-toy-dialog && cargo fmt --check)
(cd implementations/scratch-toy-dialog && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo clippy --locked --offline -- -D warnings)
(cd implementations/scratch-toy-dialog && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
(cd implementations/jepa-encoder && cargo fmt --check)
(cd implementations/jepa-encoder && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo clippy --locked --offline -- -D warnings)
(cd implementations/jepa-encoder && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
bash implementations/scratch-toy-dialog/scripts/smoke.sh
bash implementations/jepa-encoder/scripts/smoke.sh
```

Run from the repository root with dependencies already installed. Every native smoke and
native subprocess workflow test must establish a fresh network namespace. Direct
`unshare -n` is the default. When direct creation is denied, use non-interactive sudo
explicitly:

```sh
TOY_SLM_UNSHARE_SUDO=1 bash implementations/scratch-toy-dialog/scripts/smoke.sh
JEPA_ENCODER_UNSHARE_SUDO=1 bash implementations/jepa-encoder/scripts/smoke.sh
```

The same implementation-specific variable enables the sudo fallback in that native crate's
workflow tests. A run fails explicitly when a fresh namespace cannot be established; it
never falls back to unisolated execution. Each smoke validates the changed namespace
identity and a denied-connection probe before its locked offline build.

Scratch smoke checks final artifacts and byte sizes, verifies the evaluation's
`checkpoint_sha256` against the actual SFT checkpoint, checks summary/evaluation metrics
and environment fields, compares repeated four-token generation, and rejects leftover
temporary artifacts. JEPA smoke checks 32 steps, 6,016/3,096 parameters, finite losses,
all collapse gates, retrieval acceptance, artifact digests, and eight-dimensional encoding.
Both remove their temporary outputs.

GitHub Actions puts `tests/` on `PYTHONPATH`, so `sitecustomize.py` actively denies socket
connection, datagram sending, and name resolution in Python test processes. That Python
guard does not replace native isolation. The native matrix installs stable Rust, fetches
each crate's exact locked dependencies separately, then runs offline tests and native smoke.

## Evidence and release discipline

The observed environment, exact commands, runtimes, test counts, and toy metrics are in the
scratch [PERF record](../implementations/scratch-toy-dialog/docs/PERF.md) and
[JEPA PERF record](../implementations/jepa-encoder/docs/PERF.md). Those numbers apply only
to the recorded environments and bundled-fixture protocols.

A blueprint becomes implemented/proven only with its implementation directory, manifest
entry, passing tests, nonempty observed `PERF.md`, and a verified smoke script. The four
other planned blueprints retain null evidence. `tools/generate_site.py` must regenerate
`docs/data.json` deterministically from source metadata and exact PERF records, preserving
scratch's six metrics, JEPA's five metrics, and every explicit pass/miss outcome. Release
review compares prose and exercised commands with observed behavior; JSON consistency alone
cannot prove editorial accuracy or model quality.
