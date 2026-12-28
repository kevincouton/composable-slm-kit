# composable-slm-kit

Decide whether to train a small language model, choose the smallest appropriate
training stage, and scaffold a project pinned to an exact kit commit. One original,
CPU-runnable native reference proves the tokenizer → pretrain → SFT → evaluation
workflow on bundled synthetic fixtures.

This is not a MiniMind fork, a pretrained-model release, or a replacement for
mature training frameworks. MiniMind supplied conceptual inspiration only; see
[NOTICE](NOTICE) for the exact inspected commit and canonical parent.

## Implemented versus planned

The decision CLI, catalog, six blueprints, scaffolding, and structural verification
are implemented. Only `scratch-toy-dialog` has a proven executable implementation.
The other blueprints are decision guidance, not downloadable pipelines.

| Blueprint | Blueprint status | Manifest status |
|---|---|---|
| `scratch-toy-dialog` | implemented | proven |
| `sft-existing-slm` | planned | planned |
| `domain-lora` | planned | planned |
| `preference-dpo` | planned | planned |
| `logit-distillation` | planned | planned |
| `jepa-encoder` | planned | planned |

The [implementation matrix](implementations/README.md) links to the reference and
its measured evidence. The [decision guide](docs/problem-discovery.md) explains
when adopting an existing model is the smaller and better answer.

## Quick start

Run the decision commands from the repository root with Python 3.12 or newer. The
decision CLI uses only the Python standard library and never downloads during
verification. The final smoke command additionally needs stable Rust and the
reference's locked crates; fetch those crates before entering an offline environment.

```sh
python cli/slmcompose.py diagnose --objective learn --base-model none --data toy --compute cpu
python cli/slmcompose.py catalog
python cli/slmcompose.py blueprint scratch-toy-dialog
python cli/slmcompose.py scaffold --archetype scratch-toy-dialog --name my-slm --output my-slm
SLMCOMPOSE_KIT_ROOT="$PWD" python cli/slmcompose.py verify my-slm
cargo fetch --manifest-path implementations/scratch-toy-dialog/Cargo.toml --locked
SLMCOMPOSE_KIT_ROOT="$PWD" python cli/slmcompose.py verify my-slm --smoke
```

Scaffolding writes a thin project, original toy fixtures, and a 40-character
`kit_commit`; it does not copy implementation internals or train a model. Plain
`verify` checks structure, fixtures, blueprint consistency, and the exact checkout
commit. `verify --smoke` runs the implemented native reference's offline smoke test.
For a planned blueprint it exits 4 with `implementation not available`.

Set `SLMCOMPOSE_KIT_ROOT` to the checkout at the generated project's recorded
commit. A missing, non-Git, or mismatched checkout exits 3 rather than silently
using different code. Verification never clones or downloads.

Run the complete native workflow directly from the reference directory after fetching
and building its locked dependencies:

```sh
cd implementations/scratch-toy-dialog
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
OMP_NUM_THREADS=2 target/release/toy-slm run
OMP_NUM_THREADS=2 target/release/toy-slm generate out/sft.safetensors \
  --prompt $'user\nWhat color is the sky?\nassistant\n' --max-new-tokens 4
```

`toy-slm run` writes final checkpoints, held-out evaluation, and a timed JSON summary
under `./out`. See the [native reference README](implementations/scratch-toy-dialog/README.md)
for custom output, resume, errors, artifacts, and offline tests.

## Decision map

| Objective and available inputs | Recommendation |
|---|---|
| General assistant goal with a suitable existing model | Adopt the existing SLM |
| Learning with no base and toy data | `scratch-toy-dialog` |
| Conversations plus a compatible base | `sft-existing-slm` (planned) |
| Domain text plus a compatible base | `domain-lora` (planned) |
| Chosen/rejected pairs plus an SFT base | `preference-dpo` (planned) |
| Aligned teacher logits plus compatible tokenizers | `logit-distillation` (planned) |
| Explicit text spans/views plus a representation-learning goal | `jepa-encoder` (planned) |

The CLI rejects preference optimization without an SFT base and logit distillation
without aligned logits and tokenizer compatibility. Sequence-level distillation is
not logit distillation; reasoning-formatted SFT is not reinforcement learning.

### Planned JEPA representation-learning option

JEPA learns latent representations by predicting target embeddings from context. The
planned `jepa-encoder` blueprint scopes a small text-encoder experiment with a context
encoder, predictor, stop-gradient EMA target encoder, explicit context/target spans or
views, latent prediction loss, and positional/target conditioning. It is not an
autoregressive text generator and does not replace the native `scratch-toy-dialog`
flagship. Later text generation would require a decoder or separate generative objective.

Latent loss alone is insufficient: the blueprint requires collapse diagnostics using
embedding variance/statistics and downstream evaluation such as a frozen-encoder linear
probe or retrieval. Parameter and compute budgets are design targets to be measured,
not observed results. JEPA does not guarantee better sample efficiency, quality, or speed.

## Reference scope

The reference contains an original deterministic byte tokenizer, strict JSONL
validation, assistant-only SFT masks, a dense decoder-only Rust + Candle model,
stateful AdamW, optimizer-boundary SafeTensors checkpoints, exact CPU resume,
pretraining, SFT, token-weighted held-out evaluation, and cached greedy generation.
Its fixtures demonstrate mechanics only; toy losses and generations are not evidence
of general language ability.

The release excludes LoRA/PEFT execution, DPO/PPO/GRPO execution, logit or sequence
distillation execution, JEPA training/execution, MoE, multimodality, distributed
training, mixed precision, DeepSpeed, quantization, serving, WebUI, automatic dataset collection, hub downloads,
and external benchmark claims.

See [component and artifact seams](docs/composable-seams.md) and
[evaluation and reproducibility rules](docs/evaluation-and-reproducibility.md).

## Development and release gate

Fetch locked Rust crates before the offline commands. The local gate below was
observed on Linux with `unshare -n`. CI loads `tests/sitecustomize.py` through
`PYTHONPATH` so every Python test process actively denies sockets; native workflow
tests and smoke require a fresh network namespace through direct or sudo `unshare`.

```sh
python scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python -m unittest discover -s tests -v
(cd implementations/scratch-toy-dialog && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
bash implementations/scratch-toy-dialog/scripts/smoke.sh
```

[Quality rules](implementations/QUALITY.md) govern status transitions and proof.
GitHub Actions installs Python 3.12 and stable Rust, fetches locked crates, runs the
standard-library repository suite with socket denial, and runs the native tests and
smoke with locked offline dependencies.

## License and data terms

Original code and documentation are MIT-licensed. Bundled original fixture texts
are CC0-dedicated as recorded in their [provenance](implementations/scratch-toy-dialog/data/PROVENANCE.md).
Third-party components, datasets, base models, and generated outputs retain separate
licenses and usage terms.
