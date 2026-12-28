# Minimal native flagship and Pages browser design

Date: 2026-12-28
Status: approved target under the owner's request for one minimalist, efficient flagship and a Pages browser

## Goals

1. Make exactly one reference implementation the flagship: `scratch-toy-dialog`.
2. Replace its Python/PyTorch runtime in place with one original Rust + Candle crate and one `toy-slm` binary.
3. Preserve credible SLM semantics and existing artifact compatibility rules; do not substitute a bigram, lookup table, or pretrained weights.
4. Make the canonical path simply `toy-slm run`, with efficient CPU execution and measured evidence.
5. Publish a dependency-free GitHub Pages browser for blueprints, components, and observed evidence.

## Approaches reviewed

- **Trim Python/PyTorch:** lowest migration risk, but keeps the large interpreter/runtime stack. Retained as fallback if the native implementation cannot meet correctness gates.
- **Python training plus native inference:** rejected because two runtimes and two model implementations violate the minimalist goal.
- **One Rust + Candle binary:** selected. Candle provides native tensors, backpropagation, and SafeTensors without a broader framework. Burn's additional backend/training abstractions are unnecessary for this fixed CPU example.

## Native reference architecture

One crate replaces `implementations/scratch-toy-dialog/src/toy_slm` while retaining the implementation ID, bundled original fixtures, provenance, and blueprint status. Five focused modules are allowed: `data`, `model`, `train`, `artifact`, and `main`; focused submodules may be added only when a measured review shows a file is too large to reason about safely.

The public workflow is:

```sh
toy-slm run
toy-slm run --output DIR --steps N --resume CHECKPOINT
toy-slm generate CHECKPOINT --prompt TEXT --max-new-tokens N
```

`toy-slm run` executes byte tokenization, pretraining, SFT, held-out evaluation, and fixed greedy generation in one process using bundled fixtures. Defaults are canonical and validated rather than exposing architecture knobs on the happy path. Outputs are `pretrain.safetensors`, `sft.safetensors`, `evaluation.json`, and `summary.json` under `./out` or `--output`.

### Preserved behavior

- Deterministic 256-byte UTF-8 tokenizer with the existing special-token ordering and fingerprint.
- Strict JSONL validation, stable document splits, `toy-chat-v1`, exact assistant-only next-token masks, and original CC0 fixtures.
- Dense pre-norm decoder with RMSNorm, interleaved RoPE, causal attention, SwiGLU, tied embeddings, and explicit context bounds.
- Seeded initialization/data order, optimizer-boundary checkpoints, cosine scheduling, gradient clipping, and exact same-host resume.
- Strict model/tokenizer/template/data/parent compatibility and atomic artifact replacement.
- Token-weighted held-out loss/perplexity, deterministic generation, and no model-quality claims.

### Native simplifications

- CPU/f32 only; no GPU features, Transformers, Python, NumPy, or separate model-conversion stage.
- One process for the canonical workflow rather than five Python CLI launches.
- Final-only checkpoints by default; per-step snapshots are exercised in tests or an explicitly documented development option.
- KV-cached generation with cached/uncached parity tests.
- A small explicitly stateful AdamW implementation because Candle's built-in optimizer does not expose enough state for exact resume.
- Owned seeded RNG with serializable position; no hidden global RNG dependency.

## Acceptance and evidence

Correctness takes precedence over speed. Before replacing the Python reference, record its canonical baseline on myserver. The native implementation must pass repository tests plus Rust unit/integration tests covering all preserved behaviors, malformed inputs, causality, exact resume, cached generation parity, and network-disabled execution.

Release targets on myserver after one warmup, using a release build and two threads:

- Canonical 2+2-step `toy-slm run`: median of 10 runs at most 5 seconds.
- Four-token `generate`, including process startup: median of 10 runs at most 100 ms.
- Peak RSS at most 64 MiB.
- Release binary at most 32 MiB.
- At most 1,000 non-test Rust lines and 8 direct runtime crate dependencies.
- `cargo test --locked --offline` and network-disabled `toy-slm run` pass.

If a performance target fails but correctness passes, report the measured result and optimize the dominant measured cost once. Do not claim superiority over Python without matching recorded commands and environment. If correctness or exact resume cannot be achieved, retain Python rather than weakening contracts.

`PERF.md` records both language baselines where applicable, commits/versions, exact commands, per-stage timings, median/range, tokens/sec, RSS, binary/artifact sizes, and test counts. Determinism claims are limited to the tested binary/host/thread configuration.

## Pages browser

Use legacy GitHub Pages from `main` `/docs`; no npm, framework, external font, Actions deployment, or separate branch.

Files:

- `tools/generate_site.py`: standard-library deterministic generator.
- `docs/data.json`: generated joined catalog/blueprint/manifest/evidence data.
- `docs/index.html`: semantic static shell, inline CSS, and vanilla JS enhancement.
- `docs/.nojekyll`: disables Jekyll processing.
- `tests/test_site.py`: source joins, strict evidence parsing, drift, and accessibility-contract tests.

The page has three anchored sections: blueprint decision cards, searchable/filterable component catalog, and observed reference evidence. Native `<details>` exposes prerequisites and schemas. Status is textual, not color-only. Search/filter controls have labels, visible focus, live result counts, an empty state, and visible fetch/JSON failures. `data.json` loads via `./data.json`; static project links and a noscript fallback remain available without JavaScript.

The generator derives layers, joins manifest entries to blueprints, parses only anchored PERF labels, and fails on missing/malformed evidence. Planned blueprints have null evidence. The page separates repository tests, reference tests, and smoke timings and prominently labels toy results as mechanics—not quality, safety, usefulness, or production readiness. Include canonical/OG metadata, a sitemap, robots.txt, responsive layout, and GitHub source links.

Enable legacy Pages before pushing the first docs site commit, then push a docs-touching change, verify the build and public URLs, and set the repository homepage.

## Scope exclusions

No second flagship, no split runtime, no model hub downloads, no external benchmark claims, no new training stages, no GPU support, and no web framework. The five original blueprint IDs/statuses remain unchanged; the JEPA scope addendum adds only the sixth planned decision blueprint.

## JEPA scope addendum (2026-12-28)

At the owner request asking whether a small model can use JEPA, the approved scope expands
to six blueprints by adding exactly one `jepa-encoder` decision blueprint with `planned`
status. It learns latent representations by predicting target embeddings from context;
it is not an autoregressive text generator and does not replace the proven native
`scratch-toy-dialog` flagship. The original five blueprint IDs and statuses remain unchanged.

The addendum is schema and documentation only: no JEPA runtime, training result, parameter
count, compute measurement, or quality/sample-efficiency/speed claim exists. A future
experiment must use the blueprint's context/predictor/stop-gradient-EMA-target design,
explicit spans/views, positional/target conditioning, collapse diagnostics, and downstream
evaluation; generation would require a decoder or separate generative objective. The later
site generator must include this planned blueprint with null evidence because it has no
implementation or PERF record.
