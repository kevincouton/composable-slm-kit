#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-/root/composable-slm-kit/.venv/bin/python}"
export OMP_NUM_THREADS=2
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1

if [[ "${TOY_SLM_NETWORK_NAMESPACE:-0}" != "1" ]]; then
    exec unshare -n env TOY_SLM_NETWORK_NAMESPACE=1 PYTHON="$PYTHON" OMP_NUM_THREADS=2 \
        bash "$ROOT/scripts/smoke.sh" "$@"
fi

"$PYTHON" - <<'PY'
import socket
try:
    socket.create_connection(("192.0.2.1", 9), timeout=0.2)
except OSError as error:
    print(f"network connection denied: {type(error).__name__}")
else:
    raise SystemExit("network denial check failed: socket connection succeeded")
PY

OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/var/tmp}/toy-slm-smoke.XXXXXX")"
trap 'rm -rf "$OUTPUT_DIR"' EXIT

COMMON=(
    --hidden-size 16
    --num-layers 1
    --num-heads 2
    --max-seq-len 96
    --seed 13
    --batch-size 2
    --max-steps 2
    --validation-fraction 0.25
)

"$PYTHON" -m toy_slm.cli pretrain \
    --data "$ROOT/data/pretrain.jsonl" \
    --output-dir "$OUTPUT_DIR/pretrain" \
    "${COMMON[@]}" > "$OUTPUT_DIR/pretrain-command.json"
"$PYTHON" -m toy_slm.cli sft \
    --data "$ROOT/data/sft.jsonl" \
    --pretrained "$OUTPUT_DIR/pretrain/pretrain.pt" \
    --output-dir "$OUTPUT_DIR/sft" \
    "${COMMON[@]}" > "$OUTPUT_DIR/sft-command.json"
"$PYTHON" -m toy_slm.cli evaluate \
    --checkpoint "$OUTPUT_DIR/sft/sft.pt" \
    --data "$ROOT/data/sft.jsonl" \
    --stage sft \
    --output "$OUTPUT_DIR/evaluation.json" > "$OUTPUT_DIR/evaluate-command.json"
"$PYTHON" -m toy_slm.cli generate \
    --checkpoint "$OUTPUT_DIR/sft/sft.pt" \
    --prompt $'user\nWhat color is the sky?\nassistant\n' \
    --max-new-tokens 4 > "$OUTPUT_DIR/generation-first.json"
"$PYTHON" -m toy_slm.cli generate \
    --checkpoint "$OUTPUT_DIR/sft/sft.pt" \
    --prompt $'user\nWhat color is the sky?\nassistant\n' \
    --max-new-tokens 4 > "$OUTPUT_DIR/generation-second.json"

"$PYTHON" - "$ROOT" "$OUTPUT_DIR" <<'PY'
import json
import math
from pathlib import Path
import sys

from toy_slm.artifacts import load_checkpoint, sha256_file

root = Path(sys.argv[1])
output = Path(sys.argv[2])
required_report = {
    "schema_version", "artifact_kind", "checkpoint_sha256", "data_sha256",
    "tokenizer_fingerprint", "model_config", "seed", "parameter_count",
    "metrics", "generations", "elapsed_seconds", "environment", "peak_memory_bytes",
}
pretrained = output / "pretrain/pretrain.pt"
tuned = output / "sft/sft.pt"
pretrained_sha256 = sha256_file(pretrained)
validated_step_checkpoints = []
for checkpoint, stage in ((pretrained, "pretrain"), (tuned, "sft")):
    loaded = load_checkpoint(checkpoint)
    assert loaded["metadata"]["stage"] == stage
    assert loaded["training_state"]["global_step"] == 2
    for step in (1, 2):
        step_checkpoint = checkpoint.parent / "steps" / f"{stage}-{step:08d}.pt"
        step_loaded = load_checkpoint(step_checkpoint)
        assert step_loaded["metadata"]["stage"] == stage
        assert step_loaded["training_state"]["global_step"] == step
        expected_parent = None if stage == "pretrain" else pretrained_sha256
        assert step_loaded["metadata"]["parent_sha256"] == expected_parent
        validated_step_checkpoints.append(f"{stage}:{step}")
    metrics = [json.loads(line) for line in (checkpoint.parent / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 2
    assert all(math.isfinite(record["loss"]) for record in metrics)
assert load_checkpoint(tuned)["metadata"]["parent_sha256"] == pretrained_sha256

report = json.loads((output / "evaluation.json").read_text())
assert set(report) == required_report
assert report["schema_version"] == 1
assert report["artifact_kind"] == "evaluation"
assert report["checkpoint_sha256"] == sha256_file(tuned)
assert report["data_sha256"] == {"sft": sha256_file(root / "data/sft.jsonl")}
assert report["parameter_count"] > 0
assert report["metrics"]["stage"] == "sft"
assert report["metrics"]["split"] == "held-out"
assert report["metrics"]["document_count"] > 0
assert report["metrics"]["token_count"] > 0
assert math.isfinite(report["metrics"]["loss"])
perplexity = report["metrics"]["perplexity"]
assert perplexity is None or (math.isfinite(perplexity) and perplexity > 0)
assert report["metrics"]["perplexity_overflow"] == (perplexity is None)
assert report["elapsed_seconds"] >= 0
assert report["environment"]["device"] == "cpu"
assert report["peak_memory_bytes"] is None or type(report["peak_memory_bytes"]) is int
assert len(report["generations"]) == 2
for generation in report["generations"]:
    assert set(generation) == {"prompt", "settings", "token_ids", "text"}
    assert generation["settings"] == {"strategy": "greedy", "max_new_tokens": 8}
    assert all(type(token) is int for token in generation["token_ids"])
first = json.loads((output / "generation-first.json").read_text())
second = json.loads((output / "generation-second.json").read_text())
assert first["token_ids"] == second["token_ids"]
assert first["settings"] == {"strategy": "greedy", "max_new_tokens": 4}
assert 0 < len(first["token_ids"]) <= 4
assert json.loads((output / "evaluate-command.json").read_text()) == report
print(json.dumps({
    "status": "ok",
    "network": "disabled",
    "output_dir": str(output),
    "pretrain_steps": 2,
    "sft_steps": 2,
    "validated_step_checkpoints": validated_step_checkpoints,
    "held_out_documents": report["metrics"]["document_count"],
    "held_out_tokens": report["metrics"]["token_count"],
    "held_out_loss": report["metrics"]["loss"],
    "held_out_perplexity": perplexity,
    "generation_token_ids": first["token_ids"],
}, sort_keys=True, allow_nan=False))
PY
