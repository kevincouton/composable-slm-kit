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

root = Path(sys.argv[1])
out = root / "out"
summary = json.loads((out / "summary.json").read_text())
report = json.loads((out / "evaluation.json").read_text())
encoded = json.loads((root / "encode.json").read_text())
assert json.loads((root / "run-command.json").read_text()) == summary
assert summary["steps"] == 32 and summary["environment"]["device"] == "cpu"
assert report["parameter_counts"] == {"total": 6016, "trainable": 3096}
assert report["parameter_counts"]["total"] - report["parameter_counts"]["trainable"] == 2920
assert len(report["loss_records"]) == 32
assert all(math.isfinite(record["loss"]) for record in report["loss_records"])
assert report["retrieval"]["accepted"] is True
assert report["retrieval"]["chance"] == 0.5
assert all(report["collapse"][name]["passes"] for name in ("context", "target", "predicted"))
assert summary["artifacts"]["checkpoint"]["sha256"] == hashlib.sha256((out / "jepa.safetensors").read_bytes()).hexdigest()
assert summary["artifacts"]["evaluation"]["sha256"] == hashlib.sha256((out / "evaluation.json").read_bytes()).hexdigest()
assert encoded["dimension"] == 8 and len(encoded["embedding"]) == 8
assert all(math.isfinite(x) for x in encoded["embedding"])
assert not list(out.rglob("*.tmp"))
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
