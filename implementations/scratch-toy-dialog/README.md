# scratch-toy-dialog reference

An original, minimal tokenizer → pretrain → SFT → evaluation pipeline for learning
SLM mechanics on bundled synthetic fixtures. It is not a pretrained assistant, a
MiniMind fork, or a model-quality demonstration.

## Implemented scope

- Deterministic byte tokenizer with 256 byte tokens and four explicit special tokens.
- Strict pretrain/conversation JSONL readers and stable document-level held-out splits.
- `toy-chat-v1` prompts with assistant-only SFT loss masks.
- Dense decoder-only PyTorch model with RMSNorm, RoPE, causal attention, SwiGLU, and
  tied embeddings.
- Seeded pretraining/SFT, gradient accumulation/clipping, cosine decay, atomic
  optimizer-boundary checkpoints, strict lineage, and exact CPU resume.
- Held-out loss/perplexity, fixed greedy generations, and machine-readable reports.

Not included: LoRA/PEFT, DPO/PPO/GRPO, distillation execution, MoE, multimodality,
distributed or mixed-precision training, DeepSpeed, quantization, serving, WebUI,
automatic dataset collection, hub downloads, or external benchmark claims.

## Setup

Use Python 3.12 or newer. From this directory:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements-smoke.txt
```

The smoke requirements pin `torch==2.16.0+cpu` and `numpy==2.5.5`. Installation may
use network; tests and training do not. The decision CLI at the repository root does
not require these packages.

## Offline tests and smoke

The recorded Linux commands use `unshare -n` for kernel network isolation:

```sh
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/../../tests" python -m unittest discover -s tests -v
PYTHON="$(command -v python)" bash scripts/smoke.sh
```

Smoke trains for two pretrain and two SFT optimizer steps, evaluates the SFT
checkpoint, generates twice, checks final and per-step artifacts and lineage, compares
token IDs, and deletes its temporary directory. CI uses `tests/sitecustomize.py` to
deny sockets without requiring `unshare`.

See [PERF.md](docs/PERF.md) for the observed environment, commands, runtimes, and toy
metrics. Those measurements are specific to the recorded CPU environment.

## Direct CLI workflow

The following are the same workflow commands used by smoke. Run from this directory
after setup; output goes to a new temporary directory.

```sh
OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/tmp}/toy-slm.XXXXXX")"
PYTHONPATH=src OMP_NUM_THREADS=2 python -m toy_slm.cli pretrain --data data/pretrain.jsonl --output-dir "$OUTPUT_DIR/pretrain" --hidden-size 16 --num-layers 1 --num-heads 2 --max-seq-len 96 --seed 13 --batch-size 2 --max-steps 2 --validation-fraction 0.25
PYTHONPATH=src OMP_NUM_THREADS=2 python -m toy_slm.cli sft --data data/sft.jsonl --pretrained "$OUTPUT_DIR/pretrain/pretrain.pt" --output-dir "$OUTPUT_DIR/sft" --hidden-size 16 --num-layers 1 --num-heads 2 --max-seq-len 96 --seed 13 --batch-size 2 --max-steps 2 --validation-fraction 0.25
PYTHONPATH=src OMP_NUM_THREADS=2 python -m toy_slm.cli evaluate --checkpoint "$OUTPUT_DIR/sft/sft.pt" --data data/sft.jsonl --stage sft --output "$OUTPUT_DIR/evaluation.json"
PYTHONPATH=src OMP_NUM_THREADS=2 python -m toy_slm.cli generate --checkpoint "$OUTPUT_DIR/sft/sft.pt" --prompt $'user\nWhat color is the sky?\nassistant\n' --max-new-tokens 4
```

Pretraining writes `pretrain.pt`; SFT writes `sft.pt`. Both output directories also
contain `metrics.jsonl` and per-step checkpoints under `steps/`. Evaluation writes the
requested JSON report. All training/evaluation commands print JSON as well.

`pretrain` and `sft` accept `--resume-from` for a compatible optimizer-boundary
checkpoint. Resume restores model, optimizer, scheduler, RNG, and cursor state; it
does not permit changing the SFT parent. Use `--help` on a subcommand for all bounded
options. Runtime input/checkpoint failures exit 2 without a traceback.

## Data formats

Pretraining requires one nonempty text object per line:

```json
{"text":"The sky is blue."}
```

SFT requires an optional initial system turn followed by alternating user/assistant
turns. This minimal example has one pair:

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
generalization, factuality, usefulness, safety, or production readiness. Greedy
repeatability is asserted in the recorded environment, not across arbitrary PyTorch
versions or hardware.
