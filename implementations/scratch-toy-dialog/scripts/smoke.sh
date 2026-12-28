#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=2
export CARGO_BUILD_JOBS=2

if [[ "${TOY_SLM_NETWORK_NAMESPACE:-0}" != "1" ]]; then
    PARENT_NETNS="$(readlink /proc/self/ns/net)" || {
        printf '%s\n' 'smoke: error: cannot read parent network namespace identity' >&2
        exit 1
    }
    UNSHARE=(unshare)
    if [[ "${TOY_SLM_UNSHARE_SUDO:-0}" == "1" ]]; then
        UNSHARE=(sudo -n unshare)
    fi
    if "${UNSHARE[@]}" -n true; then
        :
    else
        status=$?
        printf 'smoke: error: failed to establish native network isolation (exit %s)\n' "$status" >&2
        exit "$status"
    fi
    if "${UNSHARE[@]}" -n env "PATH=$PATH" "HOME=$HOME" \
        TOY_SLM_NETWORK_NAMESPACE=1 TOY_SLM_PARENT_NETNS="$PARENT_NETNS" \
        OMP_NUM_THREADS=2 CARGO_BUILD_JOBS=2 bash "$ROOT/scripts/smoke.sh" "$@"; then
        exit 0
    else
        status=$?
        printf 'smoke: error: isolated native smoke failed (exit %s)\n' "$status" >&2
        exit "$status"
    fi
fi

python3 - <<'PY_ISOLATION'
import os
import socket
import sys


def fail(message):
    print(f"smoke: error: native network isolation invalid: {message}", file=sys.stderr)
    raise SystemExit(1)


parent = os.environ.get("TOY_SLM_PARENT_NETNS")
if not parent:
    fail("missing parent network namespace identity")
try:
    current = os.readlink("/proc/self/ns/net")
except OSError as error:
    fail(f"cannot read current network namespace identity: {error}")
if current == parent:
    fail("network namespace identity did not change")

probe = socket.socket()
probe.settimeout(0.25)
try:
    probe.connect(("192.0.2.1", 9))
except OSError:
    pass
else:
    fail("outbound socket connection succeeded")
finally:
    probe.close()
PY_ISOLATION

cargo build --manifest-path "$ROOT/Cargo.toml" --locked --offline
BINARY="${TOY_SLM_BIN:-$ROOT/target/debug/toy-slm}"
OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/var/tmp}/toy-slm-smoke.XXXXXX")"
trap 'rm -rf "$OUTPUT_DIR"' EXIT

"$BINARY" run --output "$OUTPUT_DIR/out" --steps 2 > "$OUTPUT_DIR/run-command.json"
for run in first second; do
    "$BINARY" generate "$OUTPUT_DIR/out/sft.safetensors" \
        --prompt $'user\nWhat color is the sky?\nassistant\n' \
        --max-new-tokens 4 > "$OUTPUT_DIR/generation-$run.json"
done

python3 - "$OUTPUT_DIR" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

output = Path(sys.argv[1])
out = output / "out"
required = {
    "pretrain.safetensors", "sft.safetensors", "evaluation.json", "summary.json"
}
assert all((out / name).is_file() for name in required)
summary = json.loads((out / "summary.json").read_text())
assert json.loads((output / "run-command.json").read_text()) == summary
assert summary["schema_version"] == 1
assert summary["artifact_kind"] == "workflow-summary"
assert summary["status"] == "ok"
assert summary["steps"] == 2
assert summary["resumed_stage"] is None
assert summary["environment"]["device"] == "cpu"
assert type(summary["peak_memory_bytes"]) is int and summary["peak_memory_bytes"] > 0
for stage in ("pretrain", "sft", "evaluation", "generation"):
    assert math.isfinite(summary["stages"][stage]["elapsed_seconds"])
assert summary["stages"]["generation"]["tokens"] == 16
assert math.isfinite(summary["stages"]["generation"]["tokens_per_second"])
for name in ("pretrain", "sft", "evaluation"):
    artifact = summary["artifacts"][name]
    path = out / artifact["path"]
    assert artifact["bytes"] == path.stat().st_size

report = json.loads((out / "evaluation.json").read_text())
assert report["schema_version"] == 1
assert report["artifact_kind"] == "evaluation"
assert report["checkpoint_sha256"] == hashlib.sha256((out / "sft.safetensors").read_bytes()).hexdigest()
assert report["metrics"]["stage"] == "sft"
assert report["metrics"]["split"] == "held-out"
assert report["metrics"]["document_count"] == 4
assert report["metrics"]["token_count"] == 110
assert math.isfinite(report["metrics"]["loss"])
perplexity = report["metrics"]["perplexity"]
assert perplexity is None or (math.isfinite(perplexity) and perplexity > 0)
assert report["metrics"]["perplexity_overflow"] == (perplexity is None)
assert report["environment"]["device"] == "cpu"
assert type(report["peak_memory_bytes"]) is int and report["peak_memory_bytes"] > 0
assert len(report["generations"]) == 2
for generation in report["generations"]:
    assert generation["settings"] == {"strategy": "greedy", "max_new_tokens": 8}
    assert 0 < len(generation["token_ids"]) <= 8

first = json.loads((output / "generation-first.json").read_text())
second = json.loads((output / "generation-second.json").read_text())
assert first == second
assert first["settings"] == {"strategy": "greedy", "max_new_tokens": 4}
assert len(first["token_ids"]) == 4
assert not list(out.rglob("*.tmp"))
print(json.dumps({
    "status": "ok",
    "network": "disabled",
    "pretrain_steps": 2,
    "sft_steps": 2,
    "held_out_documents": report["metrics"]["document_count"],
    "held_out_tokens": report["metrics"]["token_count"],
    "held_out_loss": report["metrics"]["loss"],
    "held_out_perplexity": perplexity,
    "generation_token_ids": first["token_ids"],
    "peak_memory_bytes": summary["peak_memory_bytes"],
    "elapsed_seconds": summary["elapsed_seconds"],
}, sort_keys=True, allow_nan=False))
PY
