# Observed native workflow evidence

Date: 2026-12-28. These are toy mechanics measurements, not model-quality claims.

## Environment and source

- Host: `myserver`; Fedora Linux 44 (Cloud Edition), kernel `7.3.11-200.fc44.x86_64`, x86_64.
- CPU: Intel Core Processor (Broadwell, no TSX, IBRS), 8 logical CPUs, 8 cores, 1 socket.
- Runtime: stable Rust `rustc 1.101.0 (4fe83d837 2026-12-22)`, Cargo `1.101.0`, Candle Core `0.11.1`, CPU/f32 only.
- `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, GNU time 1.9, fresh network namespaces via `unshare -n`.
- Base commit before Task 4: `9dc4c3905be8f83cfbbac346b97e8eda7fb61d3a`. The measured release contains the Task 4 Rust sources in this replacement change. Raw measurements are under `/var/tmp/composable-slm-task4-native-performance` on the observed host.
- Archived incumbent details and raw-command description: [PYTHON_BASELINE.md](PYTHON_BASELINE.md).

The binary was built from the implementation directory:

```sh
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline
```

## Canonical `toy-slm run`

One warmup followed by ten measured runs used a fresh output directory each time:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2 \
  target/release/toy-slm run --output FRESH_DIR --steps 2
```

| Run | Wall seconds | Maximum RSS (KiB) |
| --- | ---: | ---: |
| Warmup | 2.57 | 16,912 |
| 1 | 2.54 | 16,864 |
| 2 | 2.33 | 17,072 |
| 3 | 2.41 | 17,016 |
| 4 | 2.50 | 16,976 |
| 5 | 2.65 | 17,040 |
| 6 | 2.45 | 17,092 |
| 7 | 2.64 | 17,020 |
| 8 | 2.50 | 17,092 |
| 9 | 2.76 | 17,008 |
| 10 | 2.59 | 17,036 |
| **Median (measured only)** | **2.52** | **17,028** |
| **Range (measured only)** | **2.33–2.76** | **16,864–17,092** |

Worst measured canonical-run RSS was **16.69 MiB**. All eleven runs exited 0 and
produced the same held-out metrics. Internal per-stage wall-time medians and ranges
across the ten measured runs were:

| Stage | Median seconds | Range seconds |
| --- | ---: | ---: |
| Pretraining, 2 steps | 1.0587 | 0.9360–1.2351 |
| SFT, 2 steps | 1.0328 | 0.9765–1.1471 |
| Evaluation including fixed generations | 0.4170 | 0.3773–0.4799 |
| Fixed generation portion, 16 tokens | 0.0850 | 0.0768–0.0908 |

The fixed-generation portion's internally measured throughput had median **188.30
tokens/s**, range **176.14–208.22 tokens/s**. Evaluation used 4 held-out documents and
110 supervised tokens. Deterministic native metrics were loss `15.827592584351784`,
perplexity `7478872.358327329`, and `perplexity_overflow: false`.

## Standalone four-token generation

After each canonical run above, one warmup and ten measured invocations loaded that
run's SFT checkpoint and generated four tokens, including process startup and network
namespace setup:

```sh
/usr/bin/time -v unshare -n env OMP_NUM_THREADS=2 \
  target/release/toy-slm generate CHECKPOINT \
  --prompt $'user\nWhat color is the sky?\nassistant\n' --max-new-tokens 4
```

Every invocation returned `[101, 101, 101, 101]`.

| Run | Wall seconds | Maximum RSS (KiB) | Tokens/s |
| --- | ---: | ---: | ---: |
| Warmup | 0.06 | 6,208 | 66.67 |
| 1 | 0.04 | 6,356 | 100.00 |
| 2 | 0.04 | 6,204 | 100.00 |
| 3 | 0.09 | 6,328 | 44.44 |
| 4 | 0.07 | 6,336 | 57.14 |
| 5 | 0.04 | 6,064 | 100.00 |
| 6 | 0.04 | 6,220 | 100.00 |
| 7 | 0.07 | 6,108 | 57.14 |
| 8 | 0.05 | 6,260 | 80.00 |
| 9 | 0.05 | 6,264 | 80.00 |
| 10 | 0.05 | 6,156 | 80.00 |
| **Median (measured only)** | **0.05** | **6,240** | **80.00** |
| **Range (measured only)** | **0.04–0.09** | **6,064–6,356** | **44.44–100.00** |

GNU time reported wall values at 0.01-second resolution, so these standalone throughput
values are coarse. Worst measured generation RSS was **6.21 MiB**.

## Python incumbent comparison

The archived Python/PyTorch smoke median was **26.985 s** (range **24.18–29.84 s**),
with median maximum RSS **380,402 KiB** and maximum **380,484 KiB (371.57 MiB)**.
That smoke performs the 2+2-step workflow, evaluation/fixed samples, and two separate
four-token generation commands.

For a like-for-like native comparison, one warmup plus ten runs executed `run` and two
standalone four-token `generate` commands under the same host, two-thread setting,
`unshare -n`, and GNU time. This matched native smoke had median **2.65 s**, range
**2.48–2.74 s**; median maximum RSS **17,084 KiB**, range **16,776–17,316 KiB**
(maximum **16.91 MiB**). The median wall-time ratio is **10.18x** and the worst-RSS
ratio is approximately **21.97x** relative to the archived Python maxima. These are
host-specific measurements, not a cross-language model-equivalence claim. The native
model uses its tested owned initialization/data-order implementation, so native and
Python losses and generated IDs are not expected to be numerically identical.

Raw matched-smoke timings (wall seconds, maximum RSS KiB): warmup `2.82, 17032`;
runs 1–10 `2.74, 17300`; `2.66, 17316`; `2.67, 16776`; `2.58, 17068`;
`2.71, 17064`; `2.48, 16944`; `2.54, 17004`; `2.54, 17168`; `2.66, 17176`;
`2.64, 17100`.

## Size, dependencies, and target review

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 2.52 s | ≤5 s | pass |
| Four-token generation median | 0.05 s | ≤0.100 s | pass |
| Worst canonical-run RSS | 16.69 MiB | ≤64 MiB | pass |
| Release binary | 4,894,256 bytes (4.67 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2,726 | ≤1,000 | **miss** |

The direct crates are `candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`.
The non-test count includes physical lines in `src/{lib,data,model,train,artifact,main}.rs`
before each file's `#[cfg(test)]` boundary: 43 + 407 + 510 + 700 + 513 + 553 = 2,726.
External Rust test files and inline test modules are excluded. No validation,
correctness behavior, or tests were removed to chase the already-missed LOC target.
No profiling/optimization pass was needed because every runtime, memory, binary-size,
and dependency target passed on the first release measurement.

Warmup output sizes were:

| Artifact | Bytes |
| --- | ---: |
| `pretrain.safetensors` | 103,752 |
| `sft.safetensors` | 103,808 |
| `evaluation.json` | 1,318 |
| `summary.json` | 971 |
| Four required root artifacts total | 209,849 |
| Complete output including both metrics JSONL files | 210,457 |

## Correctness and smoke gates

Before Python removal, the exact native implementation passed **46 Rust tests**
(`10` library unit, `2` binary evaluation unit, `15` data/model, `14` training, and
`5` workflow subprocess tests) with `cargo test --locked --offline -- --test-threads=1`.
The workflow suite includes an actual network-namespace run, deterministic metrics and
generations, concise exit-2 errors, atomic output checks, and exact resumed SFT model /
AdamW / scheduler / RNG / cursor equality.

The unchanged legacy implementation simultaneously passed **74 Python reference tests**
and the archived canonical smoke; the repository passed **50 tests**. Native and Python
both selected 4 held-out SFT documents and 110 supervised tokens. Native evaluation is
finite, token-weighted, canonical JSON, and atomically replaced. This established native
correctness before the Python source, tests, packaging, and requirements were removed.

After Python removal, the same **46 Rust tests** passed again with locked offline
dependencies. The repository suite passed **50 tests** with real native smoke dispatch;
`python3 scripts/quality_gate.py` returned `{"status": "verified"}`. Standalone
`bash scripts/smoke.sh` passed under `unshare -n`, reported 4 held-out documents, 110
supervised tokens, loss `15.827592584351784`, perplexity `7478872.358327329`, generation
`[101, 101, 101, 101]`, and debug-workflow peak RSS `23,584,768` bytes. Its internal
debug run took 9.896 seconds; this is correctness evidence, separate from the release
benchmark above. `cargo fmt --all -- --check` and strict `cargo clippy --locked --offline
--all-targets -- -D warnings` also passed. Raw final logs are
`/var/tmp/composable-slm-task4-{final-rust,final-smoke,quality}.log` and
`/var/tmp/composable-slm-task4-final-repository.log` on the observed host.
