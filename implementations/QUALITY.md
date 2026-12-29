# Implementation quality rules

These rules are release gates, not aspirations. The zero-dependency decision layer
and each native implementation remain separately testable.

## Required rules

1. **Original, scoped work.** Keep repository code/text under MIT and fixture
   dedications explicit. Do not copy upstream source, weights, corpora, templates,
   images, or brand assets. Review third-party terms independently.
2. **Honest status.** A blueprint is `implemented` only when its manifest entry is
   `proven`, the expected directory and smoke script exist, tests pass, and a
   readable nonempty `docs/PERF.md` records observed evidence. Otherwise it remains
   planned in both places and in both README matrices.
3. **Test first.** Add failing behavioral contracts before implementation. Cover
   success, malformed input, mismatch rejection, and boundary behavior with real
   artifacts rather than claims about mocks.
4. **No test network.** Install dependencies first. Actively deny sockets in every
   Python test process. Python `sitecustomize` socket denial does not isolate native
   processes in CI: native workflow tests and smoke require a fresh network namespace
   through direct or sudo `unshare -n` and fail explicitly when it is unavailable.
   Never require URL reachability, hub downloads, or remote code.
5. **Pinned native environment.** Keep `Cargo.lock` committed, use stable Rust and
   `cargo test --locked --offline`, and record Rust, Candle, OS, CPU, thread setting,
   commands, runtimes, memory, and results. The archived Python baseline has its own
   pinned environment record.
6. **Strict input validation.** Validate JSONL schema, roles, turn order, nonempty
   content, configuration dimensions, and generation limits with concise errors.
   Dataset errors include file and line, not full record contents.
7. **Stable data semantics.** Split at document level using the specified stable
   SHA-256 partition. Preserve exact input bytes and SHA-256 digests. Apply one
   versioned conversation template with assistant-only SFT targets.
8. **Canonical artifacts.** Use sorted, compact UTF-8 JSON without NaN for
   digest-covered objects. Use SHA-256 for exact file bytes and canonical object
   bytes. Write checkpoints and JSON summaries atomically in the destination
   directory and load checkpoints strictly.
9. **Explicit compatibility.** Require tokenizer fingerprint, template version,
   model configuration, stage, and parent lineage to match. SFT must reject a
   missing, null, or changed parent before optimization.
10. **Exact scratch resume.** Checkpoint only at synchronized optimizer boundaries.
    Persist model, optimizer, scheduler, cursors, data-order digest, accumulation state,
    and owned RNG state/position. Prove uninterrupted and resumed CPU final states equal.
    JEPA intentionally persists no optimizer state and has no resume command.
11. **Honest evaluation.** Use held-out documents, exact supervised-token weighting,
    overflow-safe perplexity, fixed prompts/settings, raw token IDs, and environment
    records. Toy results are smoke evidence only.
12. **Bounded claims.** Document only commands actually exercised and performance
    actually measured. Do not claim cross-version/hardware bitwise equality, general
    quality, safety, external benchmark results, or unimplemented execution paths.
13. **Thin scaffolding.** Generated projects pin the full kit commit, contain no
    secrets or absolute server paths, refuse non-empty destinations, and never clone
    or download during verification.
14. **Local links and commands.** Keep release files nonempty, local Markdown links
    resolvable, status matrices synchronized, and documented CLI subcommands valid.
15. **Clean delivery.** Inspect the diff, run whitespace/static checks, execute every
    root quick-start command, and leave generated outputs outside the commit.

## JEPA evaluation and promotion gate

JEPA optimizes per-target mean squared error (MSE) between conditioned predictions and
stop-gradient target embeddings. Target parameters receive no gradients and use only
post-step EMA: `target = 0.99 × previous_target + 0.01 × updated_context`. Loss alone is
not acceptance evidence. Context, target, and predicted holdout families must all contain
finite values, have mean per-dimension population variance greater than `1e-6`, mean L2
norm greater than `1e-3`, and at least two unique embeddings after six-decimal rounding.

Frozen support/query retrieval uses cosine similarity with first-record tie-breaking and
held-out queries. Trained accuracy must be greater than or equal to both the
random-initialization and chance baselines. Equality is reported as equality, not
improvement. The observed 0.5 trained = 0.5 random = 0.5 chance result satisfies only
that toy acceptance gate. `evaluation.json` is the deterministic protocol record;
`summary.json` is the timed run record and its wall-time/RSS fields are excluded from
model-artifact determinism comparisons. JEPA has no generation metric.

Promotion requires every correctness, evaluation, and exact-commit evidence gate plus the
applicable median, RSS, binary-size, and direct-runtime-crate budgets. The frozen benchmark
source is `5f70455a5de60ea9e8c96563b2c98c5577b4179e`; the observed PERF document was added
by `297e8fe784985ffc281373b052d4a5903da586b6`. The measured 0.28 s median, 5.640625 MiB
worst RSS, 4,619,328-byte release binary, and five direct crates pass. The observed 2,106
non-test Rust LOC is a **miss** against 1,500. Following the flagship precedent, a
disclosed miss confined to non-test Rust LOC does not block promotion. Any other
performance-budget miss blocks promotion. Never hide or relabel any pass/miss, and keep
the observed value in PERF, catalog/Pages evidence, and release notes.

## Complete recorded gate

From the repository root, after `cargo fetch --locked` has populated the native crate
cache:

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

CI uses the Python socket guard for Python processes and mandatory direct or sudo
`unshare` namespaces for native execution; its locked dependency fetch is separate from
offline native test steps. If direct namespace creation is denied, the explicit fallback
variables are `TOY_SLM_UNSHARE_SUDO=1` and `JEPA_ENCODER_UNSHARE_SUDO=1`; unavailable
isolation fails rather than skipping or running unisolated. A release is ready only when
the repository and both native suites, repository validation, both standalone smokes,
quick-start verification, deterministic site generation, and manual editorial review all
pass. Scratch smoke validates final native artifacts, metrics, environment/RSS fields, and
deterministic generation. JEPA smoke validates strict artifacts, 32 steps, parameter counts,
collapse/retrieval acceptance, and encoding. Both remove temporary outputs.

## Evidence and release discipline

The observed environments, exact commands, runtimes, test counts, and toy metrics are
in the scratch [PERF record](scratch-toy-dialog/docs/PERF.md) and JEPA
[PERF record](jepa-encoder/docs/PERF.md). Those numbers apply only to each recorded
environment and bundled-fixture protocol. Benchmark provenance names the clean frozen
source commit and binary SHA-256; a later documentation or promotion commit never
reassigns measurements to itself. Generated `docs/data.json` must preserve each variant's
own exact-commit evidence and all pass/miss labels.

A blueprint becomes implemented/proven only with its implementation directory,
manifest entry, passing tests, nonempty observed `PERF.md`, and a verified smoke
script. The other four planned blueprints retain null evidence. Release review must also
compare prose and quick-start commands with observed behavior; JSON consistency alone
cannot prove editorial accuracy or model quality.
