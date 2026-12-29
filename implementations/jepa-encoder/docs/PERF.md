# Observed JEPA native workflow evidence

Date: 2026-12-29.

These are measurements of the bundled original toy fixture and fixed protocol only. They are not general representation-quality, sample-efficiency, safety, production-readiness, or superiority claims.

## Exact source and environment

- **Benchmark source commit:** `5f70455a5de60ea9e8c96563b2c98c5577b4179e`.
- **Release binary SHA-256:** `7b13d59d9e2a0ee702e1f56f29da9f810ec37e9efec40fb8abe06768bb0af7d6`.
- Raw evidence root: `/var/tmp/composable-slm-jepa-5f70455a5de60ea9e8c96563b2c98c5577b4179e`.
- The exact HEAD and a clean source tree were verified before timing and again before rendering.
- One warmup and ten measured runs used fresh 32-step output directories, GNU time, `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, and fresh network namespaces.

```json
{
  "arch": "x86_64",
  "benchmark_finished_utc": "2026-12-29T11:06:25.475311+00:00",
  "benchmark_started_utc": "2026-12-29T11:06:22.204678+00:00",
  "cargo": "cargo 1.101.0 (6b5fa4792 2026-12-16)",
  "cargo_build_jobs": "2",
  "cargo_target_dir": "/root/composable-slm-kit/.worktrees/jepa-encoder/implementations/jepa-encoder/target",
  "cpu": "Intel Core Processor (Broadwell, no TSX, IBRS)",
  "gnu_time": "time (GNU Time) 1.9",
  "host": "vmi2803892.contaboserver.net",
  "kernel": "7.3.11-200.fc44.x86_64",
  "logical_cpus": 8,
  "network_isolation_probes": [
    {
      "command": [
        "unshare"
      ],
      "exit_code": 0,
      "stderr": "",
      "stderr_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "stdout_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    }
  ],
  "omp_num_threads": "2",
  "os": "Fedora Linux 44 (Cloud Edition)",
  "python": "3.14.11",
  "release_binary": "/root/composable-slm-kit/.worktrees/jepa-encoder/implementations/jepa-encoder/target/release/jepa-encoder",
  "release_build_command": [
    "cargo",
    "build",
    "--release",
    "--locked",
    "--offline",
    "--message-format=json-render-diagnostics"
  ],
  "rustc": "rustc 1.101.0 (4fe83d837 2026-12-22)",
  "selected_isolation": [
    "unshare"
  ],
  "source_tree_clean_after": true,
  "source_tree_clean_before": true
}
```

## Verification gates at benchmark source

The following already-completed gate was observed at clean benchmark source `5f70455a5de60ea9e8c96563b2c98c5577b4179e` before this measurement and before the refreshed PERF or site-data commits.

Command scope:

```sh
python3 scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 JEPA_ENCODER_UNSHARE_SUDO=1 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v
(cd implementations/scratch-toy-dialog && cargo fmt --check && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo clippy --locked --offline -- -D warnings && cargo test --locked --offline -- --test-threads=1)
(cd implementations/jepa-encoder && cargo fmt --check && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo clippy --locked --offline -- -D warnings && JEPA_ENCODER_UNSHARE_SUDO=1 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
bash implementations/scratch-toy-dialog/scripts/smoke.sh
bash implementations/jepa-encoder/scripts/smoke.sh
```

Observed at that exact benchmark source: quality passed with `{"status": "verified"}`; **121 Python + 50 scratch Rust + 69 JEPA Rust = 240 tests passed**; fmt and strict clippy passed for both crates; and both standalone network-isolated smokes exited 0 with `status: ok` and `network: disabled`.

These are verification observations at benchmark source `5f70455a5de60ea9e8c96563b2c98c5577b4179e` only. They are distinct from the later post-PERF tests at the document and site-data commits and do not claim that those later commits have the same test count.

## Canonical command and all run records

```sh
/usr/bin/time -v -o TIME unshare -n env OMP_NUM_THREADS=2 CARGO_SELECTED_JEPA_BINARY run --output FRESH_DIR --steps 32
```

`CARGO_SELECTED_JEPA_BINARY` is the executable path emitted by the controlled Cargo JSON release build and recorded in the environment evidence, never an assumed default path.

When direct namespace creation is denied, the recorded command uses the successfully probed `sudo -n unshare` fallback instead. No run is attempted when both probes fail.

| Run | Exit | Wall seconds | Maximum RSS (KiB) | stdout SHA-256 | stderr SHA-256 |
| --- | ---: | ---: | ---: | --- | --- |
| warmup | 0 | 0.26 | 5380 | `194f8ff6a26aee9c920be42edb5c5d0b2c341c38c453997038e83d646ebf4711` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-01 | 0 | 0.28 | 5540 | `2d92dc474134ae73ea13c3a376435bcc676317f7713d0a7c07960f9766695d6f` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-02 | 0 | 0.29 | 5376 | `c4c643ae798ff1b97c720cd3ec62f918f459de54e1139ce2f97c03d7f6170562` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-03 | 0 | 0.28 | 5324 | `ab53a17f886c2603ab42f7e89964a12bb8633d316fb87ebd73ad86f66c0dca1e` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-04 | 0 | 0.26 | 5568 | `b2fbd81de46b093574b3f30c036613f015f936797791849493578bd3c06c4249` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-05 | 0 | 0.29 | 5744 | `2cce02d3ab3eff6c5585f924653c2db23f900619004175a085944896b7d85ce6` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-06 | 0 | 0.26 | 5452 | `6939087853475ea83d6cf134baee5743a46d8cb4f2488ae7e2a0f6cc05e4ddf4` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-07 | 0 | 0.29 | 5604 | `9792ee77e402c0625dcba4d568a552e216d8addc62adaa11949eeee48f0c47f6` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-08 | 0 | 0.28 | 5612 | `47aa86bb64845ca2cff23df40b85881e2f25179b026e21a3ea3380fa64e78fbd` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-09 | 0 | 0.28 | 5776 | `fb5ee2fd9308bc75aa74428197abe3de9dc814b238c1c573456fbadb042427f7` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| run-10 | 0 | 0.28 | 5228 | `d3a18046ac0133339d557bbd860ccce8ad01306488003c68ca6f153e7868dd9e` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

Aggregates exclude the warmup:

| Metric | Median | Range |
| --- | ---: | ---: |
| Wall seconds | 0.28 | 0.26–0.29 |
| Maximum RSS (KiB) | 5554.0 | 5228–5776 |

Worst measured RSS was **5.640625 MiB**.

## Applicable design budgets

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 0.28 s | ≤5 s | pass |
| Worst canonical-run RSS | 5.640625 MiB | ≤64 MiB | pass |
| Release binary | 4619328 bytes (4.41 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2106 | ≤1,500 | **miss** |

Direct runtime crates: `candle-core`, `safetensors`, `serde`, `serde_json`, `sha2`.

Non-test Rust LOC counts physical lines in `src/**/*.rs` before each file's first `#[cfg(test)]` boundary; external test files and inline test modules are excluded. No generation or resume metric exists for this implementation.

## Fixtures and tokenizer

```json
{
  "fixture_sha256": {
    "jepa": "c7b0625909d35b556bc2da04042a44f5a31214eb3345f184d3da1d75614144b2",
    "retrieval": "2a31b37a6d8f0cb809758b36522f6c6af8f91c41aff4c34b7e4fc74023604cff"
  },
  "protocol": "jepa-holdout-retrieval-v1",
  "tokenizer_fingerprint": "9828b0dca92105e5a72ebf383c3d9c14c43cb89345841f7f4fea5adb12495e40"
}
```

## Generated evaluation

The complete warmup `evaluation.json` object follows, including configuration, every loss record, collapse diagnostics, retrieval baselines, and artifact identities.

```json
{
  "artifact_kind": "jepa-evaluation",
  "checkpoint_sha256": "8d6a5b7638ee985ce20b4835512b223195ad018a33361273723407901afca6e4",
  "collapse": {
    "context": {
      "finite": true,
      "mean_l2_norm": 0.30769687089960485,
      "mean_variance": 0.003638008690870289,
      "min_l2_norm": 0.17177853464062595,
      "min_variance": 0.0012374190010219248,
      "passes": true,
      "unique_count": 4,
      "variance_per_dimension": [
        0.004024829295837125,
        0.0012374190010219248,
        0.0034078296927961722,
        0.0051308437773283505,
        0.003085176076157669,
        0.003490787734024267,
        0.001863057600234386,
        0.006864126349562419
      ]
    },
    "predicted": {
      "finite": true,
      "mean_l2_norm": 0.22529789278986648,
      "mean_variance": 0.0002433285779559301,
      "min_l2_norm": 0.19351845932838732,
      "min_variance": 1.5754340285799306e-05,
      "passes": true,
      "unique_count": 4,
      "variance_per_dimension": [
        0.00018986984082076594,
        0.0001806258388073259,
        0.0008066933550795845,
        0.0002610807712028762,
        0.00014298381672712968,
        1.5754340285799306e-05,
        0.00024603841452181235,
        0.00010358224620214684
      ]
    },
    "target": {
      "finite": true,
      "mean_l2_norm": 0.24716159199133325,
      "mean_variance": 0.003321769089938374,
      "min_l2_norm": 0.13043270540075497,
      "min_variance": 0.0011036436595444846,
      "passes": true,
      "unique_count": 4,
      "variance_per_dimension": [
        0.0027177329929060573,
        0.003547618914335969,
        0.005629238859073982,
        0.002905984273877679,
        0.003250769693603629,
        0.004718162821435232,
        0.0011036436595444846,
        0.0027010015047299607
      ]
    }
  },
  "config": {
    "batch_size": 4,
    "ema": 0.99,
    "embedding_dim": 8,
    "gradient_clip": 1.0,
    "learning_rate": 0.003,
    "max_text_bytes": 96,
    "optimizer_steps": 32,
    "seed": 13,
    "vocab_size": 260
  },
  "fixture_sha256": {
    "jepa": "c7b0625909d35b556bc2da04042a44f5a31214eb3345f184d3da1d75614144b2",
    "retrieval": "2a31b37a6d8f0cb809758b36522f6c6af8f91c41aff4c34b7e4fc74023604cff"
  },
  "loss_records": [
    {
      "gradient_norm": 0.06888232001519197,
      "loss": 0.008940375,
      "step": 1
    },
    {
      "gradient_norm": 0.052686226771046604,
      "loss": 0.008380347,
      "step": 2
    },
    {
      "gradient_norm": 0.05750428094375111,
      "loss": 0.008662844,
      "step": 3
    },
    {
      "gradient_norm": 0.03894395793338397,
      "loss": 0.0055487477,
      "step": 4
    },
    {
      "gradient_norm": 0.04267819125518722,
      "loss": 0.005866815,
      "step": 5
    },
    {
      "gradient_norm": 0.04090479797901644,
      "loss": 0.0058546294,
      "step": 6
    },
    {
      "gradient_norm": 0.037740420365189875,
      "loss": 0.0059117638,
      "step": 7
    },
    {
      "gradient_norm": 0.0321563078823776,
      "loss": 0.004134891,
      "step": 8
    },
    {
      "gradient_norm": 0.03070891398539913,
      "loss": 0.0052871876,
      "step": 9
    },
    {
      "gradient_norm": 0.024049252887148768,
      "loss": 0.0033282558,
      "step": 10
    },
    {
      "gradient_norm": 0.025069084226008707,
      "loss": 0.0045269975,
      "step": 11
    },
    {
      "gradient_norm": 0.02200348879101711,
      "loss": 0.0030549844,
      "step": 12
    },
    {
      "gradient_norm": 0.02074956754864923,
      "loss": 0.0029317979,
      "step": 13
    },
    {
      "gradient_norm": 0.025315981240873923,
      "loss": 0.0036451826,
      "step": 14
    },
    {
      "gradient_norm": 0.019357472467571312,
      "loss": 0.0027386332,
      "step": 15
    },
    {
      "gradient_norm": 0.015485915808539863,
      "loss": 0.003309864,
      "step": 16
    },
    {
      "gradient_norm": 0.01436068465899491,
      "loss": 0.0029362356,
      "step": 17
    },
    {
      "gradient_norm": 0.018866552953984123,
      "loss": 0.0027622315,
      "step": 18
    },
    {
      "gradient_norm": 0.018320065181403822,
      "loss": 0.0030309733,
      "step": 19
    },
    {
      "gradient_norm": 0.01866323843285688,
      "loss": 0.0023174053,
      "step": 20
    },
    {
      "gradient_norm": 0.017257498301187193,
      "loss": 0.002922743,
      "step": 21
    },
    {
      "gradient_norm": 0.025817661998836835,
      "loss": 0.0022945446,
      "step": 22
    },
    {
      "gradient_norm": 0.018270625905792745,
      "loss": 0.0026240025,
      "step": 23
    },
    {
      "gradient_norm": 0.02833934366500163,
      "loss": 0.0024083094,
      "step": 24
    },
    {
      "gradient_norm": 0.01652602229635908,
      "loss": 0.0027461394,
      "step": 25
    },
    {
      "gradient_norm": 0.019119931122623484,
      "loss": 0.0021180974,
      "step": 26
    },
    {
      "gradient_norm": 0.01374466602910779,
      "loss": 0.001914697,
      "step": 27
    },
    {
      "gradient_norm": 0.01935429101296702,
      "loss": 0.002760752,
      "step": 28
    },
    {
      "gradient_norm": 0.015515741951562509,
      "loss": 0.0021154326,
      "step": 29
    },
    {
      "gradient_norm": 0.017479841919483454,
      "loss": 0.0024393143,
      "step": 30
    },
    {
      "gradient_norm": 0.02737731992318449,
      "loss": 0.0024265302,
      "step": 31
    },
    {
      "gradient_norm": 0.02993771389891041,
      "loss": 0.0019750274,
      "step": 32
    }
  ],
  "parameter_counts": {
    "total": 6016,
    "trainable": 3096
  },
  "protocol": "jepa-holdout-retrieval-v1",
  "retrieval": {
    "accepted": true,
    "chance": 0.5,
    "random": {
      "correct_count": 2,
      "query_count": 4,
      "top1_accuracy": 0.5
    },
    "trained": {
      "correct_count": 2,
      "query_count": 4,
      "top1_accuracy": 0.5
    },
    "trained_vs_chance": "equal",
    "trained_vs_random": "equal"
  },
  "schema_version": 1,
  "tokenizer_fingerprint": "9828b0dca92105e5a72ebf383c3d9c14c43cb89345841f7f4fea5adb12495e40"
}
```

## Warmup artifact sizes

```json
{
  "evaluation.json": 4301,
  "jepa.safetensors": 25760,
  "summary.json": 788,
  "total_bytes": 30849
}
```

All values above come from the identified binary, source tree, host, GNU-time records, and fresh generated artifacts. Equality is reported as equality, not improvement.
