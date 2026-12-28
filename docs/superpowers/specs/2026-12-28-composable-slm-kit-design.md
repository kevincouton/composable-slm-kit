# composable-slm-kit design

Date: 2026-12-28
Status: approved target design for the repository owner's build request

## Purpose

`composable-slm-kit` will be an original decision framework, component catalog, scaffolding CLI, and runnable reference pipeline for people creating small language models (SLMs). It is inspired by MiniMind's legible tokenizer-to-chat journey and by composable-db-kit's diagnose → select → scaffold → verify product shape. It is not a MiniMind fork, a pretrained model release, or a replacement for mature training frameworks.

The toolkit answers four questions in order:

1. Should the user train anything, or adopt an existing SLM?
2. Which training stage is actually required?
3. Which components and artifact contracts form the smallest valid stack?
4. Can the user run and verify an end-to-end starter locally?

This document describes the release target. No capability is marked implemented merely because it appears here.

## Assumptions and scope

- Repository: public `kevincouton/composable-slm-kit`, default branch `main`.
- License: MIT for original repository code and text. Referenced projects retain their own licenses.
- Upstream inspiration: MiniMind at https://github.com/simajinghua/minimind and its canonical parent https://github.com/jingyaogong/minimind. No upstream source, weights, datasets, templates, images, or branded assets are copied.
- CLI and catalog tests use Python's standard library. The reference model uses PyTorch and is tested separately from the zero-dependency decision layer.
- Bundled data is original synthetic toy data with explicit provenance. It demonstrates mechanics, not language ability.
- No pretrained weights or third-party corpora are vendored or downloaded by tests.
- Advanced archetypes remain decision blueprints with `implementation_status: planned` until a corresponding implementation passes the release gate.

## Approaches considered

### 1. Decision layer plus one proven reference pipeline — selected

A small CLI diagnoses objectives and emits thin projects backed by stable kit contracts. One original dense decoder implementation proves tokenizer, data, pretraining, SFT, checkpointing, generation, and evaluation. This minimizes the test matrix while delivering a complete useful vertical slice.

### 2. Implementation matrix from day one — deferred

Multiple model, tokenizer, adaptation, and serving implementations would mirror composable-db-kit's mature matrix, but would multiply artifact compatibility and CI cost before the contracts stabilize. Variants may be added later only when independently proven.

### 3. Standalone source generator — rejected for the initial release

Copying implementation internals into generated projects gives users ownership but causes version drift and combinatorial support costs. The scaffolder instead emits configuration, fixtures, documentation, and entry points that consume a pinned kit checkout.

## User-facing product

The standard-library CLI is `cli/slmcompose.py` and supports:

```bash
python cli/slmcompose.py diagnose
python cli/slmcompose.py diagnose --objective chat --base-model yes --data conversations --compute gpu
python cli/slmcompose.py catalog
python cli/slmcompose.py blueprint scratch-toy-dialog
python cli/slmcompose.py scaffold --archetype scratch-toy-dialog --name my-slm --output my-slm
python cli/slmcompose.py verify my-slm
python cli/slmcompose.py verify my-slm --smoke
```

The diagnostic must be able to recommend `adopt-existing`, `scratch-toy-dialog`, `sft-existing-slm`, `domain-lora`, `preference-dpo`, or `logit-distillation`. It rejects invalid compositions such as preference optimization without an SFT base or logit distillation without tokenizer compatibility. Interactive input and fully non-interactive flags share the same rule engine.

The scaffolder refuses to overwrite a non-empty destination. Generated files contain no secrets, absolute server paths, or copied implementation internals.

### Scaffold and verification contract

Each generated project contains `slm-project.json` with `schema_version`, `project_name`, `archetype`, `implementation_status`, `kit_version`, and the full 40-character `kit_commit` of the checkout supplying the CLI. The CLI obtains the commit with `git rev-parse HEAD`; if the kit is not a Git checkout, scaffolding fails rather than writing an ambiguous pin.

The generated project locates that checkout through `SLMCOMPOSE_KIT_ROOT`; when unset, the CLI uses its own resolved repository root. Verification never clones or downloads anything. A missing checkout, non-Git checkout, or commit mismatch fails with exit code 3 and a remediation message.

Plain `verify` performs structural checks available to every blueprint: required generated files, valid JSON, known archetype, catalog integrity, and exact kit commit match. It exits 0 on success, 2 for malformed project input, or 3 for a missing/mismatched kit checkout. `verify --smoke` additionally runs the implemented archetype's network-free smoke command and exits 4 if it fails. For a planned archetype, `--smoke` exits 4 with `implementation not available` and never pretends to train.

## Catalog and blueprints

`catalog/components.json` records stable component IDs, layer, package, repository URL, license, maturity, role, pairings, hardware notes, and limitations. Initial layers are data, tokenization, model, training, adaptation, preference, evaluation, artifacts, and serving.

`blueprints/archetypes.json` contains five recipes:

- `scratch-toy-dialog`: education and architecture experiments on a tiny corpus. It starts as `planned` in the catalog and may become `implemented` only after merged code, passing tests, and recorded smoke evidence exist.
- `sft-existing-slm`: supervised conversational adaptation of a compatible pretrained base; planned integration.
- `domain-lora`: low-compute domain adaptation with an identified base checkpoint; planned integration.
- `preference-dpo`: offline chosen/rejected preference training after SFT; planned integration.
- `logit-distillation`: teacher-logit distillation with explicit tokenizer compatibility; planned integration.

Each blueprint states when to choose it, when not to choose it, required layers, minimum data schema, prerequisites, evaluation requirements, hardware assumptions, implementation status, and an adopt-instead verdict. JSON integrity tests verify unique IDs, syntactically valid HTTPS repository URLs, known component references, and consistency between each blueprint status and the implementation manifest. Offline tests never assert URL reachability.

An `implemented` blueprint requires an implementation directory, a manifest entry with `status: proven`, a passing quality-gate result file, and a matching README matrix row. Any missing condition is a test failure. Editorial accuracy and absence of unsupported prose claims are checked in the manual release review rather than disguised as JSON tests.

## Reference implementation

The initial implementation target is `implementations/scratch-toy-dialog`, an installable Python package with CLI entry points. It contains these bounded modules:

### Configuration and artifacts

Dataclass-based validated configurations define model, tokenizer, data, training, and generation parameters. JSON manifests use canonical UTF-8 JSON (`sort_keys=True`, separators `(",", ":")`, no NaN) when a digest covers their content. SHA-256 is the digest algorithm. File digests cover exact file bytes; object digests cover canonical JSON bytes.

The tokenizer fingerprint is SHA-256 over canonical JSON containing tokenizer schema version, the ordered 256 byte-token definitions, and ordered special-token strings/IDs. Model configuration is canonical JSON of every shape- or numerics-affecting field. Data digests cover exact input JSONL bytes.

Checkpoint metadata has these required fields: `schema_version` (integer), `artifact_kind` (`checkpoint`), `stage` (`pretrain` or `sft`), `model_config` (object), `tokenizer_fingerprint` (64 lowercase hex characters), `template_version` (string), `parent_sha256` (64 lowercase hex characters or null only for initial pretraining), `data_sha256` (object mapping logical dataset names to digests), `seed` (integer), and `created_at` (UTC ISO-8601 string). Optional fields are limited to `run_id`, `notes`, and `environment`. SFT rejects null, missing, or mismatched parents before optimization starts.

Run reports separately require `schema_version`, `artifact_kind: evaluation`, `checkpoint_sha256`, `data_sha256`, `tokenizer_fingerprint`, `model_config`, `seed`, `parameter_count`, `metrics`, `generations`, `elapsed_seconds`, and `environment`; `peak_memory_bytes` is an integer when exposed by the runtime and null otherwise.

Checkpoints are written atomically and loaded strictly. SFT rejects incompatible parents before optimization starts.

### Data

Versioned JSONL readers validate pretraining records (`{"text": "..."}`) and conversation records (`{"conversations": [{"role": "...", "content": "..."}]}`). Readers reject malformed JSON, unknown roles, empty content, and invalid turn sequences with file and line context. Dataset splitting occurs at document level with a stable SHA-256-based partition and explicit validation fraction; no random token-level split is permitted.

### Tokenizer and conversation template

The reference uses an original deterministic byte-level tokenizer with 256 byte tokens and explicitly registered special tokens. It favors auditability and zero extra dependencies over compression. Encode/decode round trips and special-token behavior are golden-tested. A single versioned conversation template renders training and evaluation prompts and produces exact assistant-only target masks. Padding and prompt tokens never contribute to SFT loss.

### Model

An original dense decoder-only PyTorch model uses pre-normalization, RMSNorm, causal scaled-dot-product attention, RoPE, and a SwiGLU feed-forward network. Weight tying is explicit. Configuration validation rejects inconsistent head and vocabulary dimensions. The model exposes parameter counts and supports greedy generation with `max_new_tokens` measured independently of prompt length.

### Training

Separate pretrain and SFT commands share a small single-device training loop. The loop supports deterministic seeding, gradient accumulation, gradient clipping, cosine learning-rate decay, concise JSONL metrics, and complete atomic checkpoints. Pretraining starts from a new model. SFT requires a compatible pretraining checkpoint.

The deterministic data order is a seeded document permutation persisted as `data_order_sha256`, with order regenerated from the recorded seed and dataset digest. A checkpoint is valid only at an optimizer-step boundary after gradient synchronization; partial accumulation batches are not checkpointed. Training state includes model and optimizer tensors, scheduler last step, global optimizer step, epoch, next document cursor, microbatch cursor (zero at the boundary), accumulation count, data-order digest, Python RNG state, PyTorch CPU RNG state, and CUDA RNG states when CUDA is used. Resume restores all of these and continues at the next unconsumed document. The acceptance test compares final model tensors, optimizer state, and global step from an uninterrupted run and an interrupted/resumed run on CPU with exact tensor equality.

The MVP intentionally excludes distributed training and mixed-precision claims.

### Evaluation and generation

Evaluation computes held-out token loss and perplexity with explicit non-finite overflow handling, plus fixed greedy generations and exact prompt/settings records. A machine-readable JSON report records data and tokenizer hashes, model configuration, seed, parameter count, elapsed time, platform details, and peak memory where the runtime exposes it. Toy metrics are labeled as smoke evidence, never model-quality evidence.

## Data and artifact flow

```text
original local text/conversation JSONL
        ↓ validation + document-level deterministic split
byte tokenizer → tokenizer artifact + fingerprint
        ↓
pretrain text → causal batches → pretrained checkpoint
                                      ↓ strict lineage and shape checks
conversations → versioned template → assistant-masked batches → SFT
                                      ↓
                              SFT checkpoint + run manifest
                                      ↓
                    held-out metrics + deterministic greedy samples
```

Tokenizer fingerprints, template versions, model configurations, and parent hashes are the compatibility seams. No stage silently repairs or bypasses a mismatch.

## Error handling and safety

- User input errors produce concise nonzero-exit messages without tracebacks in CLI use.
- Checkpoint writes use a same-directory temporary file and atomic replacement.
- Missing, corrupt, or incompatible checkpoints fail before training resumes.
- Dataset errors include source path and line number but never dump full records.
- Tests and fixtures perform no network access, hub downloads, or remote code execution.
- Documentation distinguishes sequence-level distillation from logit distillation and reasoning-formatted SFT from reinforcement learning.
- Documentation warns that data, base models, and generated outputs have separate licenses and usage terms.

## Testing and acceptance

### Zero-dependency repository tests

- Catalog and blueprint schema integrity, unique IDs, syntactically valid HTTPS URLs, and valid component references.
- Implementation manifest/status/directory/quality-record consistency.
- Diagnostic recommendations and invalid-composition rejection.
- Scaffold contents, 40-character commit pin, repeatability, non-overwrite behavior, and structural verification exit codes.
- Planned-blueprint `--smoke` rejection and implemented-blueprint smoke dispatch.

### PyTorch reference tests

- Tokenizer round trips, all 256 byte values, special tokens, fingerprint stability, and save/load equivalence.
- JSONL validation, stable splits, truncation, padding, and exact assistant-only masks.
- Model shapes, parameter counts, configuration rejection, and causality. With seed 7 and the tiny test configuration, changing future tokens must leave all earlier logits equal within absolute tolerance `1e-6` on CPU.
- A fixed CPU overfit case: seed 13, four bundled documents, hidden dimension 32, two layers, two heads, sequence length 32, batch size 2, and 30 optimizer steps. The mean loss of steps 21–30 must be lower than the mean of steps 1–10 by at least 5%, and the test must finish within 120 seconds in the recorded smoke environment. This tests optimization mechanics only.
- Atomic checkpoint round trip, exact uninterrupted-versus-resumed final state, and parent/tokenizer mismatch rejection.
- Repeated greedy generation produces identical token IDs in the recorded environment; tests do not promise cross-version or cross-hardware bitwise equality.
- End-to-end tokenizer → pretrain → SFT → evaluate on bundled toy fixtures and verification of every required artifact field.

### Offline execution

The standard-library suite, PyTorch suite, and end-to-end run execute with network access actively disabled by the test runner and all dependencies preinstalled. Any attempted socket connection fails the test. The supported smoke dependency is pinned in `implementations/scratch-toy-dialog/requirements-smoke.txt`; the observed Python, PyTorch, OS, CPU, command, and runtime are recorded in `implementations/scratch-toy-dialog/docs/PERF.md`. A release cannot pass while those records describe an unobserved environment.

### Release gate

A release is ready only when the standard-library suite and PyTorch suite pass on myserver, the end-to-end smoke run completes on CPU, all generated artifacts match the documented schema, and a manual review confirms that README claims match observed behavior. Performance documentation contains only measured values with environment and command records.

## Explicit exclusions

The first implementation excludes MoE, LoRA/PEFT execution, DPO/PPO/GRPO execution, white-box distillation execution, multimodality, distributed training, DeepSpeed, quantization, serving, WebUI, automatic dataset collection, external benchmark claims, and hub downloads. These exclusions do not prevent planned blueprints from documenting decision rules.

## Documentation set

- `README.md`: positioning, quick start, observed blueprint status, and verified commands.
- `NOTICE`: conceptual MiniMind acknowledgment and inspected-source record.
- `docs/problem-discovery.md`: decision axes and adopt-instead guidance.
- `docs/composable-seams.md`: component boundaries and artifact contracts.
- `docs/evaluation-and-reproducibility.md`: metrics, seeds, lineage, and claim discipline.
- `implementations/README.md` and `implementations/QUALITY.md`: implementation matrix and hard quality rules.
- `implementations/scratch-toy-dialog/README.md`: exact commands, data formats, limitations, and smoke evidence.
