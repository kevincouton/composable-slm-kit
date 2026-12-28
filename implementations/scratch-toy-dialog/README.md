# scratch-toy-dialog native reference

An original, minimal tokenizer → pretrain → SFT → evaluation pipeline for learning
SLM mechanics on bundled synthetic fixtures. One stable-Rust binary performs the
complete workflow on CPU. It is not a pretrained assistant, a MiniMind fork, or a
model-quality demonstration.

## Implemented scope

- Deterministic byte tokenizer with 256 byte tokens and four explicit special tokens.
- Strict pretrain/conversation JSONL readers and stable document-level held-out splits.
- `toy-chat-v1` prompts with assistant-only SFT loss masks.
- Dense decoder-only Candle model with RMSNorm, RoPE, causal attention, SwiGLU, and
  tied embeddings; CPU/f32 only.
- Seeded pretraining/SFT, gradient accumulation/clipping, cosine decay, strict
  SafeTensors checkpoints, parent lineage, and exact same-host optimizer resume.
- Token-weighted held-out loss/perplexity, fixed cached greedy generations, atomic
  JSON reports, actual CPU/environment information, and Linux peak-RSS evidence.

Not included: Python/PyTorch execution, LoRA/PEFT, DPO/PPO/GRPO, distillation or JEPA
execution, MoE, multimodality, distributed or mixed-precision training, DeepSpeed,
quantization, serving, WebUI, automatic dataset collection, hub downloads, or external
benchmark claims.

## Setup

Install stable Rust. From this directory, fetch the exact locked crates while network
access is available, then build without network access:

```sh
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
```

The binary is `target/release/toy-slm`. The five direct runtime crates are
`candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`; CUDA, Metal, MKL,
Accelerate, Python, and hub integrations are not enabled.

## One-command workflow

```sh
OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/toy-slm.XXXXXX")"
OMP_NUM_THREADS=2 target/release/toy-slm run --output "$OUTPUT_DIR/out"
```

`run` defaults to two pretraining and two SFT optimizer steps over the bundled
fixtures. `--steps N` selects the same positive total schedule length for both stages.
A fresh run refuses to overwrite previous final artifacts; choose a new output
directory. The command prints the same canonical JSON object that it writes to
`summary.json`.

The output directory contains:

- `pretrain.safetensors` and `sft.safetensors`: strict model, AdamW, scheduler, RNG,
  cursor, metadata, and lineage checkpoints.
- `evaluation.json`: held-out SFT metrics and two deterministic eight-token samples.
- `summary.json`: status, artifact paths/sizes, metrics, per-stage wall times,
  generation tokens/second, actual environment, and peak RSS.
- `pretrain/metrics.jsonl` and `sft/metrics.jsonl`: optimizer-step diagnostics.

Successful runs retain final checkpoints only. If training is interrupted,
optimizer-boundary snapshots under the stage's `steps/` directory remain available;
they are removed after successful completion.

## Generate

```sh
OMP_NUM_THREADS=2 target/release/toy-slm generate \
  "$OUTPUT_DIR/out/sft.safetensors" \
  --prompt $'user\nWhat color is the sky?\nassistant\n' \
  --max-new-tokens 4
```

Generation prints canonical JSON containing the prompt, greedy settings, raw token
IDs, and decoded text. The checkpoint is loaded strictly and generation is deterministic
for the recorded binary/host/two-thread configuration. `--max-new-tokens` defaults to 8
and must be positive.

## Resume

Resume an interrupted stage from one of its optimizer-boundary snapshots, using the
same output directory and total `--steps` schedule:

```sh
OMP_NUM_THREADS=2 target/release/toy-slm run \
  --output "$OUTPUT_DIR/out" --steps 2 \
  --resume "$OUTPUT_DIR/out/sft/steps/sft-00000001.safetensors"
```

An SFT resume also requires `OUTPUT/pretrain.safetensors`. A pretrain resume completes
pretraining and then starts SFT from the resulting parent. Model, tokenizer, template,
data, parent, seed, schedule, and training configuration must match. `--steps` is the
original total, not an increment. Runtime input/checkpoint failures exit 2 with a
concise `toy-slm: error:` diagnostic and no traceback.

## Offline tests and smoke

After `cargo fetch --locked`, all execution gates are offline:

```sh
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1
bash scripts/smoke.sh
```

Network namespace isolation is mandatory. The smoke script first tries direct
`unshare -n`; when direct creation is denied, run `TOY_SLM_UNSHARE_SUDO=1 bash scripts/smoke.sh`
to use non-interactive sudo. The Rust workflow suite uses the same direct or sudo policy.
When namespace isolation is unavailable, both fail explicitly rather than running the
native binary without isolation. The smoke verifies a changed namespace identity and a
denied connection before building with locked offline dependencies. It then runs the
canonical workflow, validates final artifact sizes and the evaluation checkpoint SHA-256,
checks artifacts/metrics/environment, repeats four-token generation, and removes its
temporary output.

See [PERF.md](docs/PERF.md) for observed native commands, per-stage runtimes,
medians/ranges, memory, binary/artifact sizes, source/dependency counts, and the
recorded Python baseline. Measurements and toy metrics demonstrate mechanics only.

## Data formats

Pretraining requires one nonempty text object per line:

```json
{"text":"The sky is blue."}
```

SFT requires an optional initial system turn followed by alternating user/assistant
turns:

```json
{"conversations":[{"role":"user","content":"What color is the sky?"},{"role":"assistant","content":"The sky is blue."}]}
```

Unknown roles, empty content, malformed JSON, and invalid turn sequences are rejected
with file and line context. Replace fixtures only with data you have rights to use;
preserve provenance and expect different digests and results.

The bundled texts are original repository-generated CC0 fixtures; see
[data/PROVENANCE.md](data/PROVENANCE.md). Other repository code and documentation are
MIT-licensed. Base models, external data, components, and generated outputs have
separate terms.

## Interpretation limits

The corpus is intentionally tiny. A falling optimization loss, finite held-out loss,
or repeated greedy IDs demonstrates deterministic mechanics only. It does not show
generalization, factuality, usefulness, safety, or production readiness. Determinism is
not claimed across arbitrary Rust/Candle versions, binaries, thread counts, or hardware.
