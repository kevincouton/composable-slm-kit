# Minimal Native Flagship and Pages Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the reference with one minimal, fast Rust + Candle `toy-slm run` workflow and publish a dependency-free catalog/blueprint/evidence Pages browser.

**Architecture:** Keep the Python standard-library decision CLI unchanged. Port only the reference to one native CPU crate with strict artifacts and exact resume, then generate and render static Pages data from repository sources. Every task has TDD evidence, independent review, and a commit.

**Tech Stack:** Rust stable, Candle CPU, SafeTensors, serde/serde_json, Python standard library for repository tooling, semantic HTML/CSS/vanilla JS, GitHub legacy Pages.

## Global Constraints

- Work on myserver in `/root/composable-slm-kit/.worktrees/minimal-fast-pages`, branch `feature/minimal-fast-pages`.
- One flagship only: `scratch-toy-dialog`; no split Python/native runtime and no bigram shortcut.
- Keep original fixtures, tokenizer fingerprint, `toy-chat-v1`, strict lineage, exact same-host resume, and offline behavior.
- CPU/f32 only; no GPU features, Python runtime, model downloads, or external runtime services.
- Public happy path is exactly `toy-slm run`; generation is `toy-slm generate CHECKPOINT --prompt TEXT --max-new-tokens N`.
- Do not change any original blueprint status or claim toy quality; the JEPA scope addendum keeps `jepa-encoder` planned.
- Use `CARGO_BUILD_JOBS=2` and `OMP_NUM_THREADS=2`; heavy builds must stay within server memory limits.
- Performance numbers require observed commands, medians/ranges, environment, and exact commit. No assumed speedup.

---

### Task 1: Python baseline and Candle feasibility spike

**Files:** Create `implementations/scratch-toy-dialog/docs/PYTHON_BASELINE.md` and `implementations/scratch-toy-dialog/Cargo.toml`; create no production Rust model yet.
**Interfaces:** Records the incumbent and locks a working CPU Candle dependency set for later tasks.

- [ ] Run the existing canonical smoke once as warmup and 10 times with `/usr/bin/time -v`, recording elapsed, max RSS, and deterministic summary. Record Python/Torch/NumPy versions, current commit, CPU, and commands in `PYTHON_BASELINE.md`.
- [ ] Create a temporary Rust spike outside the repository that constructs a tiny Candle tensor, computes a backward pass, and saves/loads SafeTensors. Use current compatible Candle crates pinned in Cargo.lock; do not enable GPU features.
- [ ] Run `cargo test --locked --offline` after dependency prefetch and confirm it succeeds. Record direct dependencies and Rust/Candle versions in the baseline document.
- [ ] Add the minimal `Cargo.toml` package `toy-slm`, binary `toy-slm`, release settings (`lto = "thin"`, `codegen-units = 1`, `strip = true`), and lockfile. No Python files are removed in this task.
- [ ] Commit `chore: record Python baseline and pin Candle`.

### Task 2: Native data and causal model

**Files:** Create `src/data.rs`, `src/model.rs`, `src/lib.rs`; create `tests/data_model.rs`.
**Interfaces:** Produce `ModelConfig`, `ByteTokenizer`, `ChatTemplate`, `read_jsonl`, `split_documents`, `ToyModel::forward`, and `ToyModel::generate` equivalents used by training.

- [ ] Write failing Rust tests for all byte/special IDs and fingerprint, malformed JSONL with path/line, stable split, exact assistant masks, invalid config, causal logits (`1e-6`), tied weights, and generation context/mode errors.
- [ ] Run `cargo test --test data_model`; expect compile failure because modules are absent.
- [ ] Implement deterministic UTF-8 byte tokenization, strict serde JSONL records, stable SHA-256 document partitioning, canonical chat rendering, and tensor batches.
- [ ] Implement Candle CPU pre-norm RMSNorm, interleaved RoPE, causal attention, SwiGLU, tied embeddings, and KV-cached greedy generation. Add cached/uncached token parity tests and EOS/max-new-token tests.
- [ ] Run `cargo test --test data_model --locked`; expect all tests green with no warnings.
- [ ] Commit `feat: add native SLM data and model`.

### Task 3: Stateful training, strict artifacts, and exact resume

**Files:** Create `src/train.rs`, `src/artifact.rs`, `tests/training.rs`.
**Interfaces:** Produce `train_pretrain`, `train_sft`, `save_checkpoint`, `load_checkpoint`, `assert_compatible`, and serializable optimizer/RNG/cursor state consumed by `run`.

- [ ] Write failing tests for canonical metadata/digests, null/non-null parent rules, corrupt/unknown fields, atomic I/O failure cleanup, strict shape/tokenizer/template/data/parent rejection, fixed 30-step overfit, and exact uninterrupted/resumed final model+AdamW+scheduler+RNG+cursor state.
- [ ] Run `cargo test --test training`; expect compile failure before modules exist.
- [ ] Implement canonical JSON/SHA-256 metadata, SafeTensors tensors, same-directory temp/fsync/rename, strict loading, seeded owned RNG, cosine schedule, gradient clipping, stateful AdamW, and optimizer-boundary resume. Resume rejects changed training configuration.
- [ ] Run `cargo test --test training --locked`; require exact tensor/state equality and the existing 5% overfit criterion.
- [ ] Commit `feat: add native reproducible training`.

### Task 4: One-command workflow, evaluation, and measured replacement

**Files:** Create `src/main.rs`, `tests/workflow.rs`; replace reference `README.md`, `requirements-smoke.txt` with native setup documentation, update `scripts/smoke.sh`, root CLI smoke dispatch, repository tests, and PERF. Remove Python reference source/tests only after native gates pass.
**Interfaces:** `toy-slm run [--output DIR] [--steps N] [--resume CHECKPOINT]` and `toy-slm generate ...`; existing `slmcompose verify --smoke` invokes the native smoke.

- [ ] Write failing subprocess tests for `run`, output artifacts, malformed flags/exit codes, resume, deterministic evaluation JSON, generation, and no-socket execution.
- [ ] Implement the single-process workflow and concise errors. Run token-weighted held-out evaluation with finite overflow-safe perplexity, write final artifacts atomically, and include actual device/environment/RSS evidence.
- [ ] Run full native tests and network-disabled `toy-slm run`. Compare behavior against the Python baseline and fix semantic differences before performance work.
- [ ] Build release; measure one warmup plus 10 canonical runs and 10 four-token generations. Record median/range, per-stage timings, tokens/sec, max RSS, binary/artifact sizes, non-test LOC, and direct dependency count.
- [ ] Check targets: run median ≤5s, generate median ≤100ms, RSS ≤64MiB, binary ≤32MiB, ≤1000 non-test Rust LOC, ≤8 direct runtime crates. If missed, profile and optimize only the dominant measured cost once; report any residual miss honestly.
- [ ] Remove Python reference files and obsolete requirements only after all native correctness gates pass. Update README/PERF/root commands and tests to the actual native workflow.
- [ ] Run repository tests, `cargo test --locked --offline`, and smoke; commit `feat: replace reference with minimal native runtime`.

### Task 5: Deterministic Pages data generator

**Files:** Create `tools/generate_site.py`, `tests/test_site.py`, and generated `docs/data.json`.
**Interfaces:** `build_data() -> dict` joins catalog, blueprints, manifest, and proven PERF evidence; CLI rewrites only `docs/data.json`.

- [ ] Write failing tests for unique IDs, valid required-layer references, exact blueprint/manifest sets, anchored evidence parsing, planned null evidence, malformed evidence rejection, deterministic formatting, and committed-data drift.
- [ ] Run `python3 -m unittest tests.test_site -v`; expect import/file failure.
- [ ] Implement the standard-library generator using the approved spec's source order and full-line PERF labels. Never parse arbitrary prose or invent layer descriptions.
- [ ] Generate `docs/data.json` and run repository plus site tests; expect green.
- [ ] Commit `feat: generate project site data`.

### Task 6: Static accessible Pages browser

**Files:** Create `docs/index.html`, `docs/.nojekyll`, `docs/sitemap.xml`, `docs/robots.txt`; extend `tests/test_site.py`.
**Interfaces:** Browser consumes `./data.json`; anchored sections are `#blueprints`, `#catalog`, and `#evidence`.

- [ ] Add failing checks for semantic landmarks, labels, skip link, focus styles, status text, relative data URL, canonical/OG metadata, responsive grid, noscript links, live result counts, and visible error/empty states.
- [ ] Implement a bespoke responsive static page with inline CSS/vanilla JS only. Blueprint cards expose choose/reject/adopt guidance and native details; catalog search/layer/pairing filters work; evidence separates test/smoke runs and links exact sources.
- [ ] Run generator drift and site tests. Validate all local links and JavaScript syntax with installed Node; do not add npm or remote assets.
- [ ] Commit `feat: add SLM catalog and evidence site`.

### Task 7: Review and public rollout

**Files:** Whole-branch diff plus concrete review fixes only.
**Interfaces:** Public repo and `https://kevincouton.github.io/composable-slm-kit/`.

- [ ] Generate a full base-to-head review package and dispatch a broad reviewer covering native numerical correctness, exact resume, unsafe/artifact handling, runtime claims, site source drift, and accessibility.
- [ ] Fix all Critical/Important findings in one batched fix task and repeat review if correctness code changes.
- [ ] Run fresh merged-result repository tests, native offline tests, smoke, generator drift, and performance smoke. Verify public statuses and claims.
- [ ] Enable legacy Pages `main` `/docs` before the first site push, push `main`, wait for Actions and Pages builds, and verify `/` plus `/data.json` return 200 with correct content.
- [ ] Set repository homepage, clean the merged worktree, and update AGENTS.md with measured native results and any unmet targets.

## Self-review

- Tasks 1–4 cover native replacement and measured performance; Tasks 5–6 independently deliver Pages; Task 7 controls review and rollout.
- Exact resume, artifact lineage, tokenizer/template semantics, and offline gates are preserved explicitly.
- Python removal occurs only after native correctness, preventing a broken intermediate release.
- The plan has no placeholder tasks or unverified performance assertions.

## JEPA scope addendum (2026-12-28)

At the owner request asking whether a small model can use JEPA, Task 4b expands the catalog
to six blueprints by adding only the planned, decision-only `jepa-encoder` record, its
schema fixture, tests, and documentation. It predicts target embeddings from context to
learn latent representations; it is not an autoregressive text generator and does not
replace the proven native `scratch-toy-dialog` flagship. All five original blueprint IDs
and statuses remain unchanged, and Task 4b makes no Rust model changes or heavy build.

Task 5 must include `jepa-encoder` in source-order blueprint output and assign null evidence
just as for every other planned blueprint. Any future implementation remains a separate
evidence-gated task requiring collapse and downstream evaluation, measured budgets, and a
decoder or separate generative objective if generation is later desired.
