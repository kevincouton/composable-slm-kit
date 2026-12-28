# composable-slm-kit design

Date: 2026-12-28
Status: approved for implementation under the repository owner's build request

## Purpose

`composable-slm-kit` is an original decision framework, component catalog, scaffolding CLI, and runnable reference pipeline for people creating small language models (SLMs). It is inspired by MiniMind's legible tokenizer-to-chat journey and by composable-db-kit's diagnose → select → scaffold → verify product shape. It is not a MiniMind fork, a pretrained model release, or a replacement for mature training frameworks.

The toolkit answers four questions in order:

1. Should the user train anything, or adopt an existing SLM?
2. Which training stage is actually required?
3. Which components and artifact contracts form the smallest valid stack?
4. Can the user run and verify an end-to-end starter locally?

## Assumptions and scope

- Repository: public `kevincouton/composable-slm-kit`, default branch `main`.
- License: MIT for original repository code and text. Referenced projects retain their own licenses.
- Upstream inspiration: MiniMind at https://github.com/simajinghua/minimind and its canonical parent https://github.com/jingyaogong/minimind. No upstream source, weights, datasets, templates, images, or branded assets are copied.
- CLI and catalog tests use Python's standard library. The reference model uses PyTorch and is tested separately from the zero-dependency decision layer.
- Bundled data is original synthetic toy data with explicit provenance. It demonstrates mechanics, not language ability.
- No pretrained weights or third-party corpora are vendored or downloaded by tests.
- Advanced archetypes are decision blueprints only until a corresponding implementation passes the repository quality gate.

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
```

The diagnostic must be able to recommend `adopt-existing`, `scratch-toy-dialog`, `sft-existing-slm`, `domain-lora`, `preference-dpo`, or `logit-distillation`. It rejects invalid compositions such as preference optimization without an SFT base or logit distillation without tokenizer compatibility. Interactive input and fully non-interactive flags share the same rule engine.

The scaffolder refuses to overwrite a non-empty destination. Generated files contain no secrets, absolute server paths, or copied implementation internals.

## Catalog and blueprints

`catalog/components.json` records stable component IDs, layer, package, repository URL, license, maturity, role, pairings, hardware notes, and limitations. Initial layers are data, tokenization, model, training, adaptation, preference, evaluation, artifacts, and serving.

`blueprints/archetypes.json` contains five recipes:

- `scratch-toy-dialog`: education and architecture experiments on a tiny corpus; implemented by the reference pipeline.
- `sft-existing-slm`: supervised conversational adaptation of a compatible pretrained base; planned integration.
- `domain-lora`: low-compute domain adaptation with an identified base checkpoint; planned integration.
- `preference-dpo`: offline chosen/rejected preference training after SFT; planned integration.
- `logit-distillation`: teacher-logit distillation with explicit tokenizer compatibility; planned integration.

Each blueprint states when to choose it, when not to choose it, required layers, minimum data schema, prerequisites, evaluation requirements, hardware assumptions, implementation status, and an adopt-instead verdict. JSON integrity tests verify every component reference and every implementation-status claim.

## Reference implementation

The initial implementation is `implementations/scratch-toy-dialog`, an installable Python package with CLI entry points. It contains these bounded modules:

### Configuration and artifacts

Dataclass-based validated configurations define model, tokenizer, data, training, and generation parameters. Artifacts carry a schema version, model shape, tokenizer fingerprint, conversation-template version, stage, parent checkpoint digest, data digests, seed, and UTC timestamps. Checkpoints are written atomically and loaded strictly. SFT rejects incompatible parents before optimization starts.

### Data

Versioned JSONL readers validate pretraining records (`{"text": "..."}`) and conversation records (`{"conversations": [{"role": "...", "content": "..."}]}`). Readers reject malformed JSON, unknown roles, empty content, and invalid turn sequences with file and line context. Dataset splitting occurs at document level with a stable hash and explicit validation fraction; no random token-level split is permitted.

### Tokenizer and conversation template

The reference uses an original deterministic byte-level tokenizer with 256 byte tokens and explicitly registered special tokens. It favors auditability and zero extra dependencies over compression. Encode/decode round trips and special-token behavior are golden-tested. A single versioned conversation template renders training and evaluation prompts and produces exact assistant-only target masks. Padding and prompt tokens never contribute to SFT loss.

### Model

An original dense decoder-only PyTorch model uses pre-normalization, RMSNorm, causal scaled-dot-product attention, RoPE, and a SwiGLU feed-forward network. Weight tying is explicit. Configuration validation rejects inconsistent head and vocabulary dimensions. The model exposes parameter counts and supports greedy generation with `max_new_tokens` measured independently of prompt length.

### Training

Separate pretrain and SFT commands share a small single-device training loop. The loop supports deterministic seeding, gradient accumulation, gradient clipping, cosine learning-rate decay, concise JSONL metrics, and complete atomic checkpoints. Pretraining starts from a new model. SFT requires a compatible pretraining checkpoint. Resume restores model, optimizer, scheduler position, global step, and RNG state. The MVP intentionally excludes distributed training and mixed-precision claims.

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

- Catalog and blueprint schema integrity, unique IDs, valid URLs, and valid component references.
- Diagnostic recommendations and invalid-composition rejection.
- Scaffold contents, repeatability, non-overwrite behavior, and verification.
- No placeholders, stale implementation claims, or accidental third-party fixture provenance.

### PyTorch reference tests

- Tokenizer round trips, byte coverage, special tokens, and save/load equivalence.
- JSONL validation, stable splits, truncation, padding, and exact assistant-only masks.
- Model shapes, parameter counts, configuration rejection, and a causal test showing future-token edits do not change earlier logits.
- A tiny CPU overfit test demonstrating loss mechanics without quality claims.
- Atomic checkpoint round trip, complete resume, and parent/tokenizer mismatch rejection.
- Repeated greedy generation equality in the same pinned environment.
- End-to-end tokenizer → pretrain → SFT → evaluate on bundled toy fixtures.

### Release gate

A release is ready only when the standard-library suite and PyTorch suite pass on myserver, the end-to-end smoke run completes on CPU, all generated artifacts match the documented schema, and the README claims match the observed implementation. Performance documentation contains only measured values with environment and command records.

## Explicit exclusions

The first implementation excludes MoE, LoRA/PEFT execution, DPO/PPO/GRPO execution, white-box distillation execution, multimodality, distributed training, DeepSpeed, quantization, serving, WebUI, automatic dataset collection, external benchmark claims, and hub downloads. These exclusions do not prevent planned blueprints from documenting decision rules.

## Documentation set

- `README.md`: positioning, quick start, blueprint status, and verified commands.
- `NOTICE`: conceptual MiniMind acknowledgment and inspected-source record.
- `docs/problem-discovery.md`: decision axes and adopt-instead guidance.
- `docs/composable-seams.md`: component boundaries and artifact contracts.
- `docs/evaluation-and-reproducibility.md`: metrics, seeds, lineage, and claim discipline.
- `implementations/README.md` and `implementations/QUALITY.md`: implementation matrix and hard quality rules.
- `implementations/scratch-toy-dialog/README.md`: exact commands, data formats, limitations, and smoke evidence.
