# Observed native workflow evidence

Date: 2026-12-29. Report date uses Asia/Hong_Kong. These are toy mechanics measurements, not model-quality claims.

## Environment and source

- Host: `myserver`; Fedora Linux 44 (Cloud Edition), kernel `7.3.11-200.fc44.x86_64`, x86_64.
- CPU: Intel Core Processor (Broadwell, no TSX, IBRS), 8 logical CPUs, 8 cores, 1 socket.
- Runtime: stable Rust `rustc 1.101.0 (4fe83d837 2026-12-22)`, Cargo `1.101.0 (6b5fa4792 2026-12-16)`, Candle Core `0.11.1`, CPU/f32 only.
- `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, GNU time 1.9, fresh network namespaces via `unshare -n`.
- **Benchmark source commit:** `f2ae1241a77feb9552f008bdde0205b69a4cdda7` (`fix: correct training objective and artifact safety`). The worktree was verified clean before the release build and benchmark and again after the benchmark.
- **Release binary SHA-256:** `d3ac9afb51eccadb549bd2e575b93a2f257d8de044915f07c85d1c940bf750d3`.
- Benchmark started `2026-12-28T17:33:05.624305+00:00` and canonical measurements finished `2026-12-28T17:33:35.118156+00:00`; matched smoke finished `2026-12-28T17:34:06.152486+00:00`.
- Raw measurements with the same commit and binary hash are under `/var/tmp/composable-slm-task4-corrected-performance-f2ae1241a77feb9552f008bdde0205b69a4cdda7` on the observed host; the primary file is `performance.json`, and matched-smoke evidence is `matched-smoke/performance.json`.
- Every native performance table below was regenerated from the corrected source. No earlier native timing or deterministic loss is reused.
- Archived incumbent details and raw-command description: [PYTHON_BASELINE.md](PYTHON_BASELINE.md).

The release binary was built from the implementation directory at the identified clean commit:

```sh
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
```

## Canonical `toy-slm run`

One warmup followed by ten measured runs used a fresh output directory each time:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2 target/release/toy-slm run --output FRESH_DIR --steps 2
```

| Run | Wall seconds | Maximum RSS (KiB) |
| --- | ---: | ---: |
| Warmup | 2.59 | 17,068 |
| 1 | 2.57 | 16,964 |
| 2 | 2.59 | 17,188 |
| 3 | 2.57 | 17,268 |
| 4 | 2.46 | 17,116 |
| 5 | 2.71 | 17,220 |
| 6 | 2.57 | 17,244 |
| 7 | 2.62 | 16,948 |
| 8 | 2.51 | 16,716 |
| 9 | 2.84 | 16,804 |
| 10 | 2.64 | 17,188 |
| **Median (measured only)** | **2.58** | **17,152** |
| **Range (measured only)** | **2.46–2.84** | **16,716–17,268** |

Worst measured canonical-run RSS was **16.86 MiB**. All eleven runs exited 0 and produced the same held-out metrics. Internal per-stage wall-time medians and ranges across the ten measured runs were:

| Stage | Median seconds | Range seconds |
| --- | ---: | ---: |
| Pretraining, 2 steps | 1.0820 | 1.0174–1.1735 |
| SFT, 2 steps | 1.0389 | 0.9816–1.2400 |
| Evaluation including fixed generations | 0.4645 | 0.3651–0.5425 |
| Fixed generation portion, 16 tokens | 0.0992 | 0.0820–0.1155 |

The fixed-generation portion's internally measured throughput had median **161.25 tokens/s**, range **138.53–195.24 tokens/s**. Evaluation used 4 held-out documents and 110 supervised tokens. Deterministic native metrics were loss `14.943726811424845`, perplexity `3090139.55543365`, and `perplexity_overflow: false`. The corrected cross-entropy objective produces a finite positive loss.

## Standalone four-token generation

For each canonical warmup or measured run above, exactly one corresponding standalone generation loaded that run's SFT checkpoint: **11 invocations total**, comprising one warmup generation and ten measured generations. Each included process startup and network namespace setup:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2 target/release/toy-slm generate CHECKPOINT --prompt PROMPT --max-new-tokens 4
```

Every invocation returned `[101, 101, 101, 101]`.

| Run | Wall seconds | Maximum RSS (KiB) | Tokens/s |
| --- | ---: | ---: | ---: |
| Warmup | 0.06 | 6,336 | 66.67 |
| 1 | 0.04 | 6,228 | 100.00 |
| 2 | 0.07 | 6,380 | 57.14 |
| 3 | 0.07 | 6,404 | 57.14 |
| 4 | 0.05 | 6,328 | 80.00 |
| 5 | 0.04 | 6,324 | 100.00 |
| 6 | 0.06 | 6,232 | 66.67 |
| 7 | 0.05 | 6,296 | 80.00 |
| 8 | 0.10 | 6,468 | 40.00 |
| 9 | 0.04 | 6,128 | 100.00 |
| 10 | 0.04 | 6,444 | 100.00 |
| **Median (measured only)** | **0.05** | **6,326** | **80.00** |
| **Range (measured only)** | **0.04–0.10** | **6,128–6,468** | **40.00–100.00** |

GNU time reported wall values at 0.01-second resolution, so these standalone throughput values are coarse. Worst measured generation RSS was **6.32 MiB**.

## Python incumbent comparison

The archived Python/PyTorch smoke median was **26.985 s** (range **24.18–29.84 s**), with median maximum RSS **380,402 KiB** and maximum **380,484 KiB (371.57 MiB)**. That smoke performs the 2+2-step workflow, evaluation/fixed samples, and two separate four-token generation commands. These baseline values are historical Python evidence, not measurements of the corrected native source commit.

For a like-for-like native comparison, one warmup plus ten runs at commit `f2ae1241a77feb9552f008bdde0205b69a4cdda7` executed `run` and two standalone four-token `generate` commands under the same host, two-thread setting, `unshare -n`, and GNU time. This newly rerun matched native smoke had median **2.80 s**, range **2.66–3.12 s**; median maximum RSS **16,910 KiB**, range **16,712–17,192 KiB** (maximum **16.79 MiB**). The median wall-time ratio is **9.64x** and the worst-RSS ratio is approximately **22.13x** relative to the archived Python maxima. These are host-specific measurements, not a cross-language model-equivalence claim. The native model uses its tested owned initialization/data-order implementation, so native and Python losses and generated IDs are not expected to be numerically identical.

Raw matched-smoke timings in warmup, then run 1–10 order (wall seconds, maximum RSS KiB): 2.70, 17144; 2.94, 16832; 2.78, 17192; 2.82, 16876; 3.12, 17116; 2.92, 16712; 2.79, 16852; 2.72, 17076; 2.81, 16944; 2.66, 17044; 2.68, 16860.

## Size, dependencies, and target review

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | ---: |
| Canonical run median | 2.58 s | ≤5 s | pass |
| Four-token generation median | 0.05 s | ≤0.100 s | pass |
| Worst canonical-run RSS | 16.86 MiB | ≤64 MiB | pass |
| Release binary | 4,928,120 bytes (4.70 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2,729 | ≤1,000 | **miss** |

The direct crates are `candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`. The non-test count includes physical lines in `src/{lib,data,model,train,artifact,main}.rs` before each file's `#[cfg(test)]` boundary: 43 + 407 + 510 + 700 + 522 + 547 = 2,729. External Rust test files and inline test modules are excluded. No validation, correctness behavior, or tests were removed to chase the already-missed LOC target. Runtime, memory, binary-size, and dependency targets pass on this corrected rerun; the LOC target remains missed.

Warmup output sizes were:

| Artifact | Bytes |
| --- | ---: |
| `pretrain.safetensors` | 103,752 |
| `sft.safetensors` | 103,808 |
| `evaluation.json` | 1,317 |
| `summary.json` | 971 |
| Four required root artifacts total | 209,848 |
| Complete output including both metrics JSONL files | 210,449 |

## Correctness and smoke gates at the benchmark source commit

The corrected source passed **50 Rust tests** (`12` library unit, `2` binary evaluation unit, `15` data/model, `15` training, and `6` workflow subprocess tests) with `cargo test --locked --offline -- --test-threads=1`. New regressions independently verify positive cross-entropy against a known answer, a real gradient update that decreases the objective, finite positive overfit/schedule losses, non-empty-output refusal without data modification, optional legacy metadata compatibility, and exact resumed SFT state.

The repository passed **87 tests**, including the new scoped-row-header regression and real native smoke dispatch; `python3 scripts/quality_gate.py` returned `{"status": "verified"}`. The isolated native smoke exited 0 with network disabled. `cargo fmt --all -- --check`, strict `cargo clippy --locked --offline --all-targets -- -D warnings`, `bash -n implementations/scratch-toy-dialog/scripts/smoke.sh`, and `git diff --check` also passed before the source commit.

Verification logs are under `/var/tmp/composable-slm-task4-*` on the observed host. Hosted CI was not observed because this branch was not pushed.
