# jepa-encoder native reference

An original, minimal Joint-Embedding Predictive Architecture experiment for text spans,
implemented in stable Rust with Candle Core 0.11.1 on CPU/f32. It learns latent
representations from bundled original toy fixtures. It is not an autoregressive text
generator and does not replace `scratch-toy-dialog`.

## Setup

Install stable Rust. From this directory, fetch the exact locked crates while network
access is available, then build without network access:

```sh
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
```

The binary is `target/release/jepa-encoder`. Its only direct runtime crates are
`candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`.

## Run

```sh
OMP_NUM_THREADS=2 target/release/jepa-encoder run --output out --steps 32
```

`run` defaults to `out` and 32 optimizer steps, so `target/release/jepa-encoder run`
is the canonical default invocation. `--output DIR` selects a missing or empty output
directory and `--steps N` requires a positive integer. An existing nonempty directory is
refused without deleting or modifying its contents. The command prints the same canonical
JSON object that it writes to `summary.json`.

## Encode a span

```sh
OMP_NUM_THREADS=2 target/release/jepa-encoder encode \
  out/jepa.safetensors --text "The berry is red." --start 4 --end 9
```

`encode CHECKPOINT --text TEXT --start N --end N` strictly reloads the checkpoint and
prints canonical JSON containing `dimension` and the eight finite `embedding` values.
Offsets are zero-based UTF-8 byte offsets with an exclusive end. Text must contain 1–96
UTF-8 bytes; spans must be nonempty, ordered, in bounds, and on codepoint boundaries.

These are the only two subcommands. There is no generation command and no resume command;
optimizer state is intentionally not persisted.

## Strict errors

Unknown or duplicate arguments, missing or option-like option values, invalid integers,
empty text, invalid spans, and operational failures exit 2 with one concise stderr line
and empty stdout. Checkpoint loading rejects unknown fields, wrong tensor names, shapes or
dtypes, wrong schema or artifact kind, invalid configuration or digests, and tokenizer or
fixture incompatibility. Any non-finite loss, gradient, parameter, or embedding is an
error.

## Offline tests and network-isolated smoke

After `cargo fetch --locked`, the native test and build commands are offline:

```sh
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1
bash scripts/smoke.sh
```

Network namespace isolation is mandatory for the smoke and native subprocess workflow
tests. They use direct `unshare -n` by default. If direct creation is denied, use
non-interactive sudo explicitly:

```sh
JEPA_ENCODER_UNSHARE_SUDO=1 bash scripts/smoke.sh
JEPA_ENCODER_UNSHARE_SUDO=1 CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 \
  cargo test --locked --offline -- --test-threads=1
```

When neither direct nor sudo namespace creation is available, these tests fail explicitly
rather than executing without isolation. The smoke also checks the changed namespace
identity and a denied outbound connection before its locked offline build.

## Reproducible benchmark harness

After correctness is established, run the harness at a clean exact commit:

```sh
python3 scripts/benchmark.py
```

The harness requires GNU time and refuses a dirty or changed HEAD. After the initial clean-HEAD
check, it performs `CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline`
with a controlled `CARGO_TARGET_DIR`. It selects the actual `jepa-encoder` executable from
Cargo JSON artifact messages rather than trusting a conventional output path, preserves rendered
compiler diagnostics on failure, and rejects arbitrary supplied binaries. It prints the exact
commit and selected release-binary SHA-256/size before timing, then probes direct `unshare -n` once and one
`sudo -n unshare -n true` fallback if needed, and aborts before timing if neither works.
It executes one warmup plus ten measured fresh 32-step runs with `OMP_NUM_THREADS=2` and
`CARGO_BUILD_JOBS=2`. Raw evidence is retained under
`/var/tmp/composable-slm-jepa-<commit>/performance.json`; the report is rendered entirely
from those observations as `docs/PERF.md`. An existing raw evidence directory is refused
rather than mixed with a new run.

The raw record contains every exit code, wall time, maximum RSS, and stdout/stderr digest;
measured-only aggregates; environment and isolation probes; direct crates; physical
non-test Rust LOC; fixture/tokenizer identities; the complete generated evaluation; and
artifact sizes. Only the five applicable budgets are rendered: canonical median time,
worst RSS, binary size, direct-crate count, and non-test LOC. There is no generation row.

## Artifacts

A successful `run` writes exactly three root artifacts atomically:

- `jepa.safetensors`: strict CPU/f32 context, target, and predictor tensors plus versioned
  metadata, canonical configuration, seed/EMA/step identity, tokenizer fingerprint, and
  SHA-256 digests for both fixtures.
- `evaluation.json`: protocol `jepa-holdout-retrieval-v1`, configuration, fixture and
  checkpoint identities, every optimizer-step loss/gradient record, context/target/
  predicted collapse diagnostics, retrieval results and baselines, and parameter counts.
- `summary.json`: status, steps, configuration, checkpoint/evaluation paths, byte sizes and
  SHA-256 digests, observed elapsed time, CPU environment, and process peak RSS.

Generated outputs stay outside version control. A checkpoint has no parent lineage and
cannot be resumed.

## Toy fixtures and fixed protocol

The original CC0 toy texts and their provenance are in `data/`; see
[data/PROVENANCE.md](data/PROVENANCE.md). `jepa.jsonl` records contain `text`,
`context_spans`, `target_spans`, and `split` (`train` or `holdout`). Every target span is
disjoint from every context span. `retrieval.jsonl` records contain `text`, `span`, `label`,
and `split` (`support` or `query`). Retrieval is a fixed two-label warm/cool task; each
query's exact `(text, span)` identity and query text are held out from JEPA training and
retrieval support.

The canonical configuration uses 260 byte IDs (0–255 are identity mappings and 256–259 are
reserved), at most 96 text bytes, embedding dimension 8, batch size 4, seed 13, learning
rate 0.003, EMA coefficient 0.99, and gradient clip 1.0. Combined parameters total 6,016;
only the 3,096 context-encoder and predictor parameters receive gradients. Target
embeddings are detached, and target tensors update only after an optimizer step as
`0.99 × previous_target + 0.01 × updated_context`.

Non-collapse requires finite values, mean per-dimension population variance greater than
`1e-6`, mean L2 norm greater than `1e-3`, and at least two unique embeddings in each of the
context, target, and predicted holdout families. Retrieval acceptance requires trained
accuracy to be greater than or equal to both the random-initialization and 0.5 chance
baselines. Equality is reported as equality, not improvement. Latent loss alone never
satisfies evaluation.

## Interpretation limits

All downstream results apply only to the bundled toy fixture and fixed protocol. A falling
loss, passed collapse gate, retrieval acceptance, or repeated embedding demonstrates toy
mechanics only. No general representation quality, sample efficiency, natural-language
quality, safety, production readiness, or superiority to an existing encoder is claimed.
Determinism and timings are limited to the recorded binary, dependencies, thread count,
and host.
