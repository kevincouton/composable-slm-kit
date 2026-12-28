# composable-slm-kit Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and publish the tested decision CLI, five SLM blueprints, and one original CPU-runnable tokenizer → pretrain → SFT → evaluation reference pipeline.

**Architecture:** A standard-library repository CLI owns diagnostics, catalog lookup, thin scaffolding, and verification. An isolated PyTorch package owns deterministic data/tokenization, a dense decoder, strict artifacts, training, and evaluation. Tasks land sequentially on an isolated feature branch; each task has an implementer and independent reviewer.

**Tech Stack:** Python 3.14.11 standard library, unittest, PyTorch CPU (installed in `.venv`), JSON/JSONL, GitHub Actions for zero-dependency and CPU tests.

## Global Constraints

- Original MIT-licensed code only; no MiniMind source, weights, datasets, templates, images, or brand assets.
- Repository CLI remains standard-library-only; PyTorch is confined to `implementations/scratch-toy-dialog`.
- No network access in tests or smoke runs; dependencies are installed before the offline gate.
- All artifact compatibility checks use the approved spec's canonical JSON, SHA-256, schema, and strict-lineage rules.
- Toy results demonstrate mechanics only. Never claim general model quality or unmeasured performance.
- Each task follows TDD, runs its covering tests, commits its changes, and receives spec plus quality review.
- Run commands on myserver from `/root/composable-slm-kit/.worktrees/initial-release`; use `/root/composable-slm-kit/.venv/bin/python` for PyTorch tasks.

## File map and shared interfaces

```text
cli/slmcompose.py                         repository CLI
catalog/components.json                   component catalog
blueprints/archetypes.json                five recipes
implementations/manifest.json             implementation state
scripts/quality_gate.py                   offline repository gate
tests/test_slmcompose.py                  CLI and schema tests

implementations/scratch-toy-dialog/
  pyproject.toml                          package metadata and console entry
  src/toy_slm/config.py                   ModelConfig, TrainConfig
  src/toy_slm/tokenizer.py                ByteTokenizer, SpecialTokens
  src/toy_slm/data.py                     read_jsonl, split_documents, batches
  src/toy_slm/template.py                 ChatTemplate, assistant masks
  src/toy_slm/model.py                    ToySLM, greedy_generate
  src/toy_slm/artifacts.py                digest, save/load, compatibility
  src/toy_slm/training.py                 pretrain, sft, resume
  src/toy_slm/evaluation.py               evaluate, report
  src/toy_slm/cli.py                      argparse entry points
  data/pretrain.jsonl                     original synthetic corpus
  data/sft.jsonl                          original synthetic conversations
  tests/                                  network-free PyTorch tests
  docs/PERF.md                            observed smoke evidence only
```

Shared signatures (type hints are normative):

```python
# config.py
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int; hidden_size: int = 32; num_layers: int = 2
    num_heads: int = 2; max_seq_len: int = 64; rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    def validate(self) -> None: ...

@dataclass(frozen=True)
class TrainConfig:
    seed: int = 13; batch_size: int = 2; learning_rate: float = 3e-3
    max_steps: int = 30; gradient_accumulation: int = 1
    grad_clip: float = 1.0; validation_fraction: float = 0.25

# tokenizer.py
class ByteTokenizer:
    def __init__(self, special_tokens: SpecialTokens | None = None): ...
    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str: ...
    def fingerprint(self) -> str: ...
    def save(self, path: Path) -> None: ...
    @classmethod
    def load(cls, path: Path) -> "ByteTokenizer": ...
    @property
    def vocab_size(self) -> int: ...

# data.py
def read_jsonl(path: Path, kind: Literal["pretrain", "sft"]) -> list[dict]: ...
def split_documents(rows: list[dict], validation_fraction: float) -> tuple[list[dict], list[dict]]: ...
def pretrain_batch(rows: list[dict], tokenizer: ByteTokenizer, max_seq_len: int, indices: list[int]) -> dict[str, torch.Tensor]: ...
def sft_batch(rows: list[dict], tokenizer: ByteTokenizer, template: ChatTemplate, max_seq_len: int, indices: list[int]) -> dict[str, torch.Tensor]: ...

# template.py
class ChatTemplate:
    version: str = "toy-chat-v1"
    def encode(self, conversations: list[dict], tokenizer: ByteTokenizer) -> tuple[list[int], list[int]]: ...

# model.py
class ToySLM(nn.Module):
    def __init__(self, config: ModelConfig): ...
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor: ...
    def parameter_count(self) -> int: ...

def greedy_generate(model: ToySLM, tokenizer: ByteTokenizer, prompt: str, max_new_tokens: int) -> list[int]: ...

# artifacts.py
def canonical_json_bytes(value: Any) -> bytes: ...
def sha256_file(path: Path) -> str: ...
def save_checkpoint(path: Path, model: ToySLM, optimizer: torch.optim.Optimizer, scheduler: Any, training_state: dict, metadata: dict) -> None: ...
def load_checkpoint(path: Path, map_location: str = "cpu") -> dict: ...
def assert_compatible(parent: dict, config: ModelConfig, tokenizer: ByteTokenizer, template_version: str) -> None: ...

# training.py
def train_pretrain(config: ModelConfig, train: TrainConfig, data_path: Path, output_dir: Path, resume_from: Path | None = None) -> Path: ...
def train_sft(config: ModelConfig, train: TrainConfig, data_path: Path, pretrained: Path, output_dir: Path, resume_from: Path | None = None) -> Path: ...

# evaluation.py
def evaluate(checkpoint: Path, data_path: Path, stage: Literal["pretrain", "sft"], output: Path) -> dict: ...
```

---

### Task 1: Decision catalog, blueprints, and repository CLI

**Files:** Create `catalog/components.json`, `blueprints/archetypes.json`, `implementations/manifest.json`, `cli/slmcompose.py`, `tests/test_slmcompose.py`.
**Interfaces:** Produces the CLI and JSON contracts consumed by all later tasks. Reference implementation remains `planned` until Task 5 evidence is accepted.

- [ ] Write failing unittest cases for six diagnoses, DPO-without-SFT rejection, catalog reference integrity, five blueprint IDs, non-overwrite scaffolding, full commit pins, verify exit codes 0/2/3/4, and planned-smoke rejection. Example:

```python
result = run_cli("diagnose", "--objective", "preference", "--base-model", "none", "--data", "preferences", "--compute", "gpu")
self.assertNotEqual(result.returncode, 0)
self.assertIn("SFT", result.stderr)
```

- [ ] Run `python3 -m unittest tests.test_slmcompose -v`; expect import failure before implementation.
- [ ] Implement a deterministic rule table and argparse CLI. `diagnose` returns `adopt-existing` for generic assistant goals with a suitable base, `scratch-toy-dialog` for learning without a base, `sft-existing-slm` for chat with a base, `domain-lora` for domain adaptation with a base, `preference-dpo` only with an SFT base and preferences, and `logit-distillation` only with teacher logits plus compatible tokenizers.
- [ ] Populate accurate upstream component metadata and five blueprint records. Use `implementation_status: planned` for every blueprint in this task.
- [ ] Implement scaffolding and verification exactly as the spec defines; derive `kit_commit` using `git rev-parse HEAD` and never download during verify.
- [ ] Run `python3 -m unittest tests.test_slmcompose -v`; expect all tests to pass.
- [ ] Commit `feat: add SLM decision and scaffolding CLI`.

### Task 2: Tokenizer, JSONL data, template, and original fixtures

**Files:** Create `implementations/scratch-toy-dialog/pyproject.toml`, package `__init__.py`, `config.py`, `tokenizer.py`, `data.py`, `template.py`, `data/*.jsonl`, `data/PROVENANCE.md`, and `tests/test_{config,tokenizer,data,template}.py`.
**Interfaces:** Implements the shared config/tokenizer/data/template signatures; no model or training imports.

- [ ] Write golden tests for all 256 bytes, Unicode round trips, special-token IDs, fingerprint stability, save/load, malformed JSONL line context, stable splits, exact assistant masks, and truncation. Example:

```python
ids, labels = ChatTemplate().encode(conversation, tokenizer)
self.assertEqual(ids[1:], labels[:-1])
for index, token_id in enumerate(ids[:-1]):
    if not assistant_span_contains(index + 1):
        self.assertEqual(labels[index], -100)
```

- [ ] Run the new tests with `.venv/bin/python -m unittest discover -s implementations/scratch-toy-dialog/tests -p 'test_*.py'`; expect import failures.
- [ ] Implement dataclass validation and the deterministic byte tokenizer with `<unk>`, `<pad>`, `<bos>`, `<eos>` after the 256 byte IDs. Define explicit UTF-8 replacement behavior when decoding arbitrary IDs.
- [ ] Implement strict role alternation (`system` optional first, then alternating `user`/`assistant`) and one shared `toy-chat-v1` renderer. Ensure only assistant response tokens contribute labels.
- [ ] Author at least 32 short original pretrain documents and 16 paired conversations about colors, counting, directions, and simple facts; record them as repository-generated CC0 fixtures.
- [ ] Run the four test modules; expect all to pass without network or torch model use.
- [ ] Commit `feat: add deterministic SLM data pipeline`.

### Task 3: Dense decoder and deterministic generation

**Files:** Create `src/toy_slm/model.py` and `tests/test_model.py`.
**Interfaces:** Consumes `ModelConfig` and `ByteTokenizer`; produces `ToySLM` and `greedy_generate` for training/evaluation.

- [ ] Write failing tests for invalid head divisibility, output `[batch, sequence, vocab]`, tied weights, positive parameter count, causality with seed 7 and tolerance `1e-6`, and `max_new_tokens` independent of prompt length.
- [ ] Run `test_model.py`; expect import failure.
- [ ] Implement pre-norm RMSNorm blocks, RoPE, PyTorch `scaled_dot_product_attention(is_causal=True)`, SwiGLU, tied output embeddings, and greedy EOS-aware decoding. Avoid a cached dense causal mask.
- [ ] Run the test module; expect all tests to pass on CPU.
- [ ] Commit `feat: add tiny causal language model`.

### Task 4: Strict artifacts, pretraining, SFT, and exact resume

**Files:** Create `artifacts.py`, `training.py`, `tests/test_artifacts.py`, `tests/test_training.py`.
**Interfaces:** Consumes all earlier modules; produces checkpoint paths consumed by evaluation.

- [ ] Write failing tests for canonical digest vectors, required metadata, null parent only at initial pretrain, atomic replacement, corrupt checkpoint rejection, tokenizer/parent mismatch, tiny overfit criterion from the spec, and exact uninterrupted-versus-resumed final tensors/optimizer/global step.
- [ ] Run the two modules; expect import failures.
- [ ] Implement safe `torch.load` with explicit tensor/primitive handling, atomic same-directory replacement, strict keys, and all metadata/digest contracts from the spec.
- [ ] Implement deterministic seeded order, optimizer-boundary checkpoints, complete RNG/data cursor state, cosine decay, gradient accumulation/clipping, pretrain, and SFT. Persist next unconsumed document and compare resumed final state exactly on CPU.
- [ ] Run the covering tests; expect the overfit criterion and resume equality to pass within the spec's 120-second budget.
- [ ] Commit `feat: add reproducible pretraining and SFT`.

### Task 5: Evaluation, CLI workflow, end-to-end smoke, and proof record

**Files:** Create `evaluation.py`, package `cli.py`, `scripts/smoke.sh`, `tests/test_evaluation.py`, `tests/test_end_to_end.py`, `docs/PERF.md`; update implementation manifest and blueprint status only after passing evidence exists.
**Interfaces:** Implements `evaluate`; console entry `toy-slm` supports `pretrain`, `sft`, `evaluate`, and `generate`.

- [ ] Write failing tests for held-out loss/perplexity, overflow-safe perplexity, required report fields, deterministic token IDs, CLI failure exit codes, and a complete fixture workflow.
- [ ] Run evaluation and end-to-end tests; expect import/entry-point failures.
- [ ] Implement evaluation and argparse commands, then a smoke script that creates a temporary output directory, trains tiny pretrain/SFT runs, evaluates, generates, and validates artifacts with network disabled.
- [ ] Run the full reference suite and `bash implementations/scratch-toy-dialog/scripts/smoke.sh`; record exact observed commands, versions, runtimes, and results in `PERF.md` without quality claims.
- [ ] Change `scratch-toy-dialog` to `implemented` and its manifest entry to `proven` only if the quality record and smoke evidence exist. Add the repository quality gate to enforce this consistency.
- [ ] Run all repository and reference tests; expect all to pass.
- [ ] Commit `feat: prove end-to-end toy SLM workflow`.

### Task 6: Documentation, CI, and release polish

**Files:** Create root `LICENSE`, `NOTICE`, `.gitignore`, `docs/problem-discovery.md`, `docs/composable-seams.md`, `docs/evaluation-and-reproducibility.md`, `implementations/README.md`, `implementations/QUALITY.md`, reference `README.md`, `.github/workflows/tests.yml`; replace root `README.md`.
**Interfaces:** Documents only commands and statuses proven in Tasks 1–5.

- [ ] Add documentation lint tests for required local links, exact blueprint status consistency, no empty files, and no references to nonexistent commands.
- [ ] Run documentation tests; expect failures for missing files.
- [ ] Write concise decision guidance, seam contracts, reproducibility rules, exact quick start, limitations, and MiniMind inspiration acknowledgment with pinned fork commit `04b56ea86c48411c7c83914cd2a81a1f7a5ad522` and canonical parent link.
- [ ] Add CI for Python 3.12 zero-dependency tests and CPU PyTorch reference tests; dependency installation may use network, test steps must set offline environment and disable sockets in tests.
- [ ] Run the complete offline gate, inspect `git diff`, and verify every README command from the worktree.
- [ ] Commit `docs: publish SLM toolkit guide and quality gates`.

### Task 7: Whole-branch review and public release

**Files:** Review the complete base-to-head diff; modify only concrete reviewed defects; update root documentation if status changes.
**Interfaces:** Final public repository at `kevincouton/composable-slm-kit`.

- [ ] Generate a full review package from the feature branch merge base and dispatch a fresh broad code reviewer.
- [ ] Fix every Critical/Important finding with one fix implementer and rerun all affected tests.
- [ ] Repeat broad review if correctness findings changed code.
- [ ] Run standard-library tests, reference tests, and end-to-end smoke on myserver; capture counts and observed runtime.
- [ ] Push the feature branch and fast-forward `main` only after all checks are green; verify the public GitHub README and commit SHA.
- [ ] Set repository description/topics and report the public URL, test evidence, and explicit planned-versus-implemented scope.

## Plan self-review

- Every spec section maps to Tasks 1–6; Task 7 controls evidence and publication.
- No task copies upstream source or downloads during tests.
- Shared dataclass fields and function signatures are defined before dependent tasks.
- `implemented`/`proven` status changes only after Task 5's observed gate.
- Exact resume and smoke acceptance criteria are preserved rather than weakened.
