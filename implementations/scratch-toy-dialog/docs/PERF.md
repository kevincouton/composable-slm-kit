# Observed native workflow evidence

Date: 2026-12-28. These are toy mechanics measurements, not model-quality claims.

## Environment and source

- Host: `myserver`; Fedora Linux 44 (Cloud Edition), kernel `7.3.11-200.fc44.x86_64`, x86_64.
- CPU: Intel Core Processor (Broadwell, no TSX, IBRS), 8 logical CPUs, 8 cores, 1 socket.
- Runtime: stable Rust `rustc 1.101.0 (4fe83d837 2026-12-22)`, Cargo `1.101.0`, Candle Core `0.11.1`, CPU/f32 only.
- `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, GNU time 1.9, fresh network namespaces via `unshare -n`.
- **Benchmark source commit:** `8c1b613449531d912c27053d2cb0d81f78bc9ad5` (`fix: enforce native network isolation`). The worktree was verified clean before the release build and benchmark and again after the benchmark.
- **Release binary SHA-256:** `481e994ad8c356bd31a424a534ae240443ee20c763635e119ddba4280fb62ce9`.
- Raw measurements with the same commit and binary hash are under `/var/tmp/composable-slm-task4-review-performance-8c1b613449531d912c27053d2cb0d81f78bc9ad5` on the observed host; the primary file is `performance.json`, and matched-smoke evidence is `matched-smoke/performance.json`.
- Every performance table below comes from a fresh benchmark at that exact source commit. No measurements from the earlier replacement commit are attributed to it.
- Archived incumbent details and raw-command description: [PYTHON_BASELINE.md](PYTHON_BASELINE.md).

The binary was built from the implementation directory at the identified clean commit:

```sh
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
```

## Canonical `toy-slm run`

One warmup followed by ten measured runs used a fresh output directory each time:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2   target/release/toy-slm run --output FRESH_DIR --steps 2
```

| Run | Wall seconds | Maximum RSS (KiB) |
| --- | ---: | ---: |
| Warmup | 2.67 | 17,068 |
| 1 | 3.09 | 17,172 |
| 2 | 2.88 | 16,852 |
| 3 | 3.83 | 17,072 |
| 4 | 3.05 | 16,876 |
| 5 | 2.73 | 17,036 |
| 6 | 3.29 | 17,008 |
| 7 | 3.01 | 17,132 |
| 8 | 2.67 | 17,172 |
| 9 | 3.24 | 16,896 |
| 10 | 2.67 | 16,968 |
| **Median (measured only)** | **3.03** | **17,022** |
| **Range (measured only)** | **2.67–3.83** | **16,852–17,172** |

Worst measured canonical-run RSS was **16.77 MiB**. All eleven runs exited 0 and
produced the same held-out metrics. Internal per-stage wall-time medians and ranges
across the ten measured runs were:

| Stage | Median seconds | Range seconds |
| --- | ---: | ---: |
| Pretraining, 2 steps | 1.2138 | 1.0942–2.0558 |
| SFT, 2 steps | 1.2230 | 1.0657–1.3892 |
| Evaluation including fixed generations | 0.4403 | 0.4107–0.6366 |
| Fixed generation portion, 16 tokens | 0.0892 | 0.0812–0.1514 |

The fixed-generation portion's internally measured throughput had median **179.37
tokens/s**, range **105.71–197.09 tokens/s**. Evaluation used 4 held-out documents and
110 supervised tokens. Deterministic native metrics were loss `15.827592584351784`,
perplexity `7478872.358327329`, and `perplexity_overflow: false`.

## Standalone four-token generation

For each canonical warmup or measured run above, exactly one corresponding standalone
generation loaded that run's SFT checkpoint: **11 invocations total**, comprising one
warmup generation and ten measured generations. Each included process startup and
network namespace setup:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2   target/release/toy-slm generate CHECKPOINT   --prompt $'user
What color is the sky?
assistant
' --max-new-tokens 4
```

Every invocation returned `[101, 101, 101, 101]`.

| Run | Wall seconds | Maximum RSS (KiB) | Tokens/s |
| --- | ---: | ---: | ---: |
| Warmup | 0.04 | 6,172 | 100.00 |
| 1 | 0.05 | 6,312 | 80.00 |
| 2 | 0.08 | 6,100 | 50.00 |
| 3 | 0.08 | 6,332 | 50.00 |
| 4 | 0.06 | 6,284 | 66.67 |
| 5 | 0.07 | 6,276 | 57.14 |
| 6 | 0.06 | 6,384 | 66.67 |
| 7 | 0.05 | 6,320 | 80.00 |
| 8 | 0.07 | 6,340 | 57.14 |
| 9 | 0.07 | 6,252 | 57.14 |
| 10 | 0.04 | 6,252 | 100.00 |
| **Median (measured only)** | **0.065** | **6,298** | **61.90** |
| **Range (measured only)** | **0.04–0.08** | **6,100–6,384** | **50.00–100.00** |

GNU time reported wall values at 0.01-second resolution, so these standalone throughput
values are coarse. Worst measured generation RSS was **6.23 MiB**.

## Python incumbent comparison

The archived Python/PyTorch smoke median was **26.985 s** (range **24.18–29.84 s**),
with median maximum RSS **380,402 KiB** and maximum **380,484 KiB (371.57 MiB)**.
That smoke performs the 2+2-step workflow, evaluation/fixed samples, and two separate
four-token generation commands. These baseline values are historical Python evidence,
not measurements of the native source commit above.

For a like-for-like native comparison, one warmup plus ten runs at commit
`8c1b613449531d912c27053d2cb0d81f78bc9ad5` executed `run` and two standalone
four-token `generate` commands under the same host, two-thread setting, `unshare -n`,
and GNU time. This matched native smoke had median **2.845 s**, range **2.62–3.22 s**;
median maximum RSS **17,018 KiB**, range **16,680–17,284 KiB** (maximum **16.88 MiB**).
The median wall-time ratio is **9.49x** and the worst-RSS ratio is approximately
**22.01x** relative to the archived Python maxima. These are host-specific measurements,
not a cross-language model-equivalence claim. The native model uses its tested owned
initialization/data-order implementation, so native and Python losses and generated IDs
are not expected to be numerically identical.

Raw matched-smoke timings (wall seconds, maximum RSS KiB): warmup `2.88, 16972`;
runs 1–10 `3.22, 16680`; `2.73, 16904`; `3.18, 17084`; `3.00, 17012`;
`2.82, 17024`; `2.75, 17024`; `2.75, 17284`; `2.87, 16904`; `2.62, 17256`;
`3.15, 16952`.

## Size, dependencies, and target review

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 3.03 s | ≤5 s | pass |
| Four-token generation median | 0.065 s | ≤0.100 s | pass |
| Worst canonical-run RSS | 16.77 MiB | ≤64 MiB | pass |
| Release binary | 4,894,256 bytes (4.67 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2,726 | ≤1,000 | **miss** |

The direct crates are `candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`.
The non-test count includes physical lines in `src/{lib,data,model,train,artifact,main}.rs`
before each file's `#[cfg(test)]` boundary: 43 + 407 + 510 + 700 + 513 + 553 = 2,726.
External Rust test files and inline test modules are excluded. No validation,
correctness behavior, or tests were removed to chase the already-missed LOC target.
No profiling/optimization pass was needed because every runtime, memory, binary-size,
and dependency target passed on the initial release measurement and remains within
target in the exact-commit rerun above.

Warmup output sizes were:

| Artifact | Bytes |
| --- | ---: |
| `pretrain.safetensors` | 103,752 |
| `sft.safetensors` | 103,808 |
| `evaluation.json` | 1,316 |
| `summary.json` | 971 |
| Four required root artifacts total | 209,847 |
| Complete output including both metrics JSONL files | 210,455 |

## Correctness and smoke gates

Before Python removal, the exact native implementation passed **46 Rust tests**
(`10` library unit, `2` binary evaluation unit, `15` data/model, `14` training, and
`5` workflow subprocess tests) with `cargo test --locked --offline -- --test-threads=1`.
The workflow suite includes a mandatory network-namespace run, deterministic metrics and
generations, concise exit-2 errors, atomic output checks, and exact resumed SFT model /
AdamW / scheduler / RNG / cursor equality.

The unchanged legacy implementation simultaneously passed **74 Python reference tests**
and the archived canonical smoke; the repository passed **50 tests** at that point.
Native and Python both selected 4 held-out SFT documents and 110 supervised tokens.
Native evaluation is finite, token-weighted, canonical JSON, and atomically replaced.
This established native correctness before the Python source, tests, packaging, and
requirements were removed.

After Python removal, the same **46 Rust tests** passed again with locked offline
dependencies. The original repository suite passed **50 tests** with real native smoke
dispatch; `python3 scripts/quality_gate.py` returned `{"status": "verified"}`.
`cargo fmt --all -- --check` and strict `cargo clippy --locked --offline --all-targets --
-D warnings` also passed.

Following independent review, the network-isolation fix at the benchmark source commit
passed all **5 workflow subprocess tests** and the expanded **52-test repository suite**.
The repository tests include explicit failed-isolation and forged-marker cases plus real
native smoke dispatch. Logs are `/var/tmp/composable-slm-task4-review-workflow.log` and
`/var/tmp/composable-slm-task4-review-repository.log`; test-first RED evidence is
`/var/tmp/composable-slm-task4-review-isolation-red.log`, and focused GREEN evidence is
`/var/tmp/composable-slm-task4-review-isolation-green.log`. Earlier replacement logs
remain `/var/tmp/composable-slm-task4-{final-rust,final-smoke,final-repository,quality}.log`.
