#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OMP_NUM_THREADS=2
export CARGO_BUILD_JOBS=2

if [[ "${JEPA_NETWORK_NAMESPACE:-0}" != "1" ]]; then
    PARENT_NETNS="$(readlink /proc/self/ns/net)" || {
        printf '%s\n' 'smoke: error: cannot read parent network namespace identity' >&2
        exit 1
    }
    UNSHARE=(unshare)
    if [[ "${JEPA_ENCODER_UNSHARE_SUDO:-0}" == "1" ]]; then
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
        JEPA_NETWORK_NAMESPACE=1 JEPA_PARENT_NETNS="$PARENT_NETNS" \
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


parent = os.environ.get("JEPA_PARENT_NETNS")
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
BINARY="${JEPA_BIN:-$ROOT/target/debug/jepa-encoder}"
OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/var/tmp}/jepa-encoder-smoke.XXXXXX")"
trap 'rm -rf "$OUTPUT_DIR"' EXIT

"$BINARY" run --output "$OUTPUT_DIR/out" > "$OUTPUT_DIR/run-command.json"
"$BINARY" encode "$OUTPUT_DIR/out/jepa.safetensors" --text "The berry is red." --start 4 --end 9 > "$OUTPUT_DIR/encode.json"

python3 - "$OUTPUT_DIR" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import sys

def check(condition, message):
    if not condition:
        print(f"smoke: error: artifact validation failed: {message}", file=sys.stderr)
        raise SystemExit(1)


root = Path(sys.argv[1])
out = root / "out"
summary = json.loads((out / "summary.json").read_text())
report = json.loads((out / "evaluation.json").read_text())
encoded = json.loads((root / "encode.json").read_text())
check(
    json.loads((root / "run-command.json").read_text()) == summary,
    "run command output does not match summary",
)
check(
    summary.get("steps") == 32 and summary.get("environment", {}).get("device") == "cpu",
    "canonical step count or CPU device mismatch",
)
check(
    report.get("parameter_counts") == {"total": 6016, "trainable": 3096},
    "parameter counts mismatch",
)
check(
    report["parameter_counts"]["total"] - report["parameter_counts"]["trainable"] == 2920,
    "target parameter count mismatch",
)
check(len(report.get("loss_records", [])) == 32, "loss record count mismatch")
check(
    all(math.isfinite(record["loss"]) for record in report["loss_records"]),
    "non-finite loss record",
)
check(report.get("retrieval", {}).get("accepted") is True, "retrieval was not accepted")
check(report["retrieval"].get("chance") == 0.5, "chance accuracy mismatch")
check(
    all(
        report.get("collapse", {}).get(name, {}).get("passes") is True
        for name in ("context", "target", "predicted")
    ),
    "collapse gate failure",
)
check(
    summary["artifacts"]["checkpoint"]["sha256"]
    == hashlib.sha256((out / "jepa.safetensors").read_bytes()).hexdigest(),
    "checkpoint digest mismatch",
)
check(
    summary["artifacts"]["evaluation"]["sha256"]
    == hashlib.sha256((out / "evaluation.json").read_bytes()).hexdigest(),
    "evaluation digest mismatch",
)
check(
    encoded.get("dimension") == 8 and len(encoded.get("embedding", [])) == 8,
    "encoded embedding dimension mismatch",
)
check(all(math.isfinite(x) for x in encoded["embedding"]), "non-finite encoded embedding")
check(not list(out.rglob("*.tmp")), "temporary artifact remains")
print(json.dumps({
    "status": "ok",
    "network": "disabled",
    "steps": summary["steps"],
    "parameter_counts": report["parameter_counts"],
    "retrieval_accepted": report["retrieval"]["accepted"],
    "chance_accuracy": report["retrieval"]["chance"],
    "encode_dimension": encoded["dimension"],
}, sort_keys=True, allow_nan=False))
PY
