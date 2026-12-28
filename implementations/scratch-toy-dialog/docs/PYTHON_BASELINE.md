# Python canonical smoke baseline

Date: 2026-12-28
Host: `myserver` (`vmi2803892.contaboserver.net`)
Reference commit: `a62a38f23a39ae1022875a2a847394f504676ab3`
Working directory: `/root/composable-slm-kit/.worktrees/minimal-fast-pages/implementations/scratch-toy-dialog`

This records the incumbent Python implementation before any native model code exists. These are toy mechanics measurements, not model-quality claims.

## Environment

- CPU: Intel Core Processor (Broadwell, no TSX, IBRS), 8 cores, 8 threads, 1 socket, x86_64.
- Kernel: Linux 7.3.11-200.fc44.x86_64, Fedora 44 userland.
- Python: 3.14.11 at `/root/composable-slm-kit/.venv/bin/python`.
- PyTorch: 2.16.0+cpu.
- NumPy: 2.5.5.
- GNU time: 1.9 (`/usr/bin/time`). The package was installed because the first attempted warmup exited 127 before running the smoke; no failed attempt is included below.
- `OMP_NUM_THREADS=2`; the canonical script also disables network access with `unshare -n`.

Environment capture commands:

```sh
/root/composable-slm-kit/.venv/bin/python -c 'import json, platform, numpy, torch; print(json.dumps({"python": platform.python_version(), "python_executable": __import__("sys").executable, "torch": torch.__version__, "numpy": numpy.__version__, "platform": platform.platform(), "machine": platform.machine()}, sort_keys=True))'
lscpu
uname -a
/usr/bin/time --version
git -C /root/composable-slm-kit/.worktrees/minimal-fast-pages rev-parse HEAD
```

## Commands

One warmup followed by ten measured runs was executed from the reference directory. Raw stdout and `/usr/bin/time -v` output were retained outside the repository under `/var/tmp/composable-slm-task1-python-baseline`.

```sh
export PYTHON=/root/composable-slm-kit/.venv/bin/python
export OMP_NUM_THREADS=2
out=/var/tmp/composable-slm-task1-python-baseline

for run in warmup 01 02 03 04 05 06 07 08 09 10; do
    /usr/bin/time -v bash scripts/smoke.sh \
        > "$out/$run.stdout.json" 2> "$out/$run.time.txt"
done
```

The actual invocation used per-command environment assignments equivalent to the exports above. Every timed command exited 0. The smoke emitted `network connection denied: OSError` followed by its JSON summary.

## Results

Elapsed time is wall clock; RSS is GNU time's maximum resident set size for the whole smoke process tree.

| Run | Elapsed | Maximum RSS (KiB) | Status |
| --- | ---: | ---: | --- |
| Warmup | 26.81 s | 380,488 | ok |
| 1 | 26.41 s | 380,168 | ok |
| 2 | 29.84 s | 380,180 | ok |
| 3 | 29.06 s | 380,432 | ok |
| 4 | 28.32 s | 380,400 | ok |
| 5 | 28.21 s | 380,480 | ok |
| 6 | 24.94 s | 380,476 | ok |
| 7 | 24.18 s | 380,404 | ok |
| 8 | 27.28 s | 380,484 | ok |
| 9 | 26.69 s | 380,280 | ok |
| 10 | 25.21 s | 380,396 | ok |

Measured runs only:

- Median elapsed: **26.985 s**; range: **24.18–29.84 s**.
- Median maximum RSS: **380,402 KiB**; range: **380,168–380,484 KiB** (maximum approximately **371.57 MiB**).
- All 11 summaries, including warmup, were identical after removing the intentionally random `output_dir`.

Canonical deterministic summary fields:

```json
{
  "generation_token_ids": [10, 10, 10, 10],
  "held_out_documents": 4,
  "held_out_loss": 16.61595625443892,
  "held_out_perplexity": 16451977.7257587,
  "held_out_tokens": 110,
  "network": "disabled",
  "pretrain_steps": 2,
  "sft_steps": 2,
  "status": "ok",
  "validated_step_checkpoints": ["pretrain:1", "pretrain:2", "sft:1", "sft:2"]
}
```

Determinism is asserted only for this Python implementation, host, and two-thread configuration.

## Candle CPU feasibility spike

The temporary spike is outside the repository at `/var/tmp/composable-slm-candle-spike`; no spike source or build output is part of the implementation. It constructs the CPU f32 tensor `[1.0, 2.0]`, computes `sum(x^2).backward()`, verifies gradient `[2.0, 4.0]`, then saves and loads the tensor through Candle's SafeTensors API and verifies `[1.0, 2.0]`.

Versions and direct dependency:

- rustc 1.100.1 (`20ddd0171`, 2026-11-25).
- cargo 1.100.1 (`3acc79c0c`, 2026-11-05).
- Direct runtime dependency: `candle-core = "=0.11.1"` with `default-features = false`.
- SafeTensors is exercised through `candle-core`; locked transitive crate: `safetensors 0.8.0`.
- The resolved normal dependency tree contains no CUDA, Metal, Accelerate, or MKL feature dependency.

Test-first evidence and exact commands:

```sh
cargo generate-lockfile
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline
```

Before implementation, the offline test exited 101 with the expected `E0425`: `backward_and_roundtrip` was not found. After the minimal implementation, the same locked offline command exited 0: one integration test passed, with zero failed and no warnings. The resulting `Cargo.lock` pins the complete dependency graph for reuse by `toy-slm`.
