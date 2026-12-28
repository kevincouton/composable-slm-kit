# Implementation quality rules

These rules are release gates, not aspirations. The zero-dependency decision layer
and each native implementation remain separately testable.

## Required rules

1. **Original, scoped work.** Keep repository code/text under MIT and fixture
   dedications explicit. Do not copy upstream source, weights, corpora, templates,
   images, or brand assets. Review third-party terms independently.
2. **Honest status.** A blueprint is `implemented` only when its manifest entry is
   `proven`, the expected directory and smoke script exist, tests pass, and a
   readable nonempty `docs/PERF.md` records observed evidence. Otherwise it remains
   planned in both places and in both README matrices.
3. **Test first.** Add failing behavioral contracts before implementation. Cover
   success, malformed input, mismatch rejection, and boundary behavior with real
   artifacts rather than claims about mocks.
4. **No test network.** Install dependencies first. Actively deny sockets in every
   Python test process. Python `sitecustomize` socket denial does not isolate native
   processes in CI: native workflow tests and smoke require a fresh network namespace
   through direct or sudo `unshare -n` and fail explicitly when it is unavailable.
   Never require URL reachability, hub downloads, or remote code.
5. **Pinned native environment.** Keep `Cargo.lock` committed, use stable Rust and
   `cargo test --locked --offline`, and record Rust, Candle, OS, CPU, thread setting,
   commands, runtimes, memory, and results. The archived Python baseline has its own
   pinned environment record.
6. **Strict input validation.** Validate JSONL schema, roles, turn order, nonempty
   content, configuration dimensions, and generation limits with concise errors.
   Dataset errors include file and line, not full record contents.
7. **Stable data semantics.** Split at document level using the specified stable
   SHA-256 partition. Preserve exact input bytes and SHA-256 digests. Apply one
   versioned conversation template with assistant-only SFT targets.
8. **Canonical artifacts.** Use sorted, compact UTF-8 JSON without NaN for
   digest-covered objects. Use SHA-256 for exact file bytes and canonical object
   bytes. Write checkpoints and JSON summaries atomically in the destination
   directory and load checkpoints strictly.
9. **Explicit compatibility.** Require tokenizer fingerprint, template version,
   model configuration, stage, and parent lineage to match. SFT must reject a
   missing, null, or changed parent before optimization.
10. **Exact resume.** Checkpoint only at synchronized optimizer boundaries. Persist
    model, optimizer, scheduler, cursors, data-order digest, accumulation state, and
    owned RNG state/position. Prove uninterrupted and resumed CPU final states equal.
11. **Honest evaluation.** Use held-out documents, exact supervised-token weighting,
    overflow-safe perplexity, fixed prompts/settings, raw token IDs, and environment
    records. Toy results are smoke evidence only.
12. **Bounded claims.** Document only commands actually exercised and performance
    actually measured. Do not claim cross-version/hardware bitwise equality, general
    quality, safety, external benchmark results, or unimplemented execution paths.
13. **Thin scaffolding.** Generated projects pin the full kit commit, contain no
    secrets or absolute server paths, refuse non-empty destinations, and never clone
    or download during verification.
14. **Local links and commands.** Keep release files nonempty, local Markdown links
    resolvable, status matrices synchronized, and documented CLI subcommands valid.
15. **Clean delivery.** Inspect the diff, run whitespace/static checks, execute every
    root quick-start command, and leave generated outputs outside the commit.

## Complete recorded gate

From the repository root, after `cargo fetch --locked` has populated the native crate
cache:

```sh
python scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python -m unittest discover -s tests -v
(cd implementations/scratch-toy-dialog && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
bash implementations/scratch-toy-dialog/scripts/smoke.sh
```

CI uses the Python socket guard for Python processes and mandatory direct or sudo
`unshare` namespaces for native execution; its locked dependency fetch is separate from
offline native test steps. A release is ready only when the
repository and native suites, repository validation, standalone smoke, quick-start
verification, and manual editorial review all pass. The smoke validates final native
artifacts, metrics, environment/RSS fields, and deterministic generation, then removes
its temporary outputs.

## Evidence and release discipline

The observed environment, exact commands, runtimes, test counts, and toy metrics are
in the reference [PERF record](scratch-toy-dialog/docs/PERF.md). Those numbers apply
only to that recorded environment and bundled-fixture smoke run.

A blueprint becomes implemented/proven only with its implementation directory,
manifest entry, passing tests, nonempty observed `PERF.md`, and a verified smoke
script. Planned status remains explicit. Release review must also compare prose and
quick-start commands with observed behavior; JSON consistency alone cannot prove
editorial accuracy or model quality.
