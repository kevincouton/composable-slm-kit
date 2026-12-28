# Evaluation and reproducibility

The reference proves software mechanics on original toy fixtures. It does not
establish general language quality, safety, benchmark standing, or production
fitness.

## What evaluation records

Held-out token loss is summed cross-entropy divided by the exact number of
supervised target tokens, so batches are token-weighted. Perplexity is derived from
that loss. Overflow is represented as JSON `null` with `perplexity_overflow: true`;
non-finite losses and nonstandard JSON NaN/Infinity values are rejected.

SFT evaluation uses assistant-only targets and the same `toy-chat-v1` template as
training. Pretraining evaluation uses causal text targets. Both use the stable
held-out document split, never the training split.

Each evaluation report records:

- schema and artifact kind;
- checkpoint and input-data SHA-256 digests;
- tokenizer fingerprint and complete model configuration;
- seed, parameter count, held-out document/token counts, loss, and perplexity state;
- exact fixed prompts, greedy settings, generated token IDs, and decoded text;
- elapsed seconds, runtime/platform/device details, and peak memory when available.

Repeated greedy generation is compared by token IDs in the recorded environment.
No bitwise cross-version, cross-library, or cross-hardware promise is made.

## Reproducibility rules

1. Pin the kit commit and all smoke dependencies. Generated projects carry a full
   40-character `kit_commit`; verification rejects a different checkout.
2. Keep original input bytes and record their SHA-256 digests. Never silently replace
   a corpus, tokenizer, template, parent, or model configuration.
3. Record seed, deterministic document order digest, optimizer/scheduler state, RNG
   state, and next unconsumed document. Resume only from a valid optimizer boundary.
4. Treat checkpoint lineage as a compatibility contract. SFT requires its exact
   compatible pretrained parent; resume cannot substitute a different parent.
5. Keep evaluation prompts and settings fixed. Report environment and runtime with
   measured values rather than estimated performance.
6. Install dependencies before disabling network access. Tests and smoke perform no
   downloads, hub calls, remote-code execution, or URL-reachability checks.
7. Review data, base-model, third-party component, and generated-output terms
   independently.

## Offline execution

The recorded myserver gate uses Linux network namespaces:

```sh
python scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python -m unittest discover -s tests -v
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python -m unittest discover -s implementations/scratch-toy-dialog/tests -v
PYTHON="$(command -v python)" bash implementations/scratch-toy-dialog/scripts/smoke.sh
```

Run from the repository root with dependencies already installed. The smoke script
also performs a denied-connection probe, validates final and per-step checkpoints,
and removes its temporary outputs.

GitHub Actions does not depend on `unshare`. It puts `tests/` on `PYTHONPATH`, so
`sitecustomize.py` actively denies socket connection, datagram sending, and name
resolution in the runner and child Python processes. The repository job runs on Python
3.12 and exercises native smoke dispatch. The native job installs stable Rust, fetches
the exact locked crates, then runs `cargo test --locked --offline` and native smoke.

## Evidence and release discipline

The observed environment, exact commands, runtimes, test counts, and toy metrics are
in the native reference [PERF record](../implementations/scratch-toy-dialog/docs/PERF.md).
Those numbers apply only to that recorded environment and bundled-fixture smoke run.

A blueprint becomes implemented/proven only with its implementation directory,
manifest entry, passing tests, nonempty observed `PERF.md`, and a verified smoke
script. Planned status remains explicit. Release review must also compare prose and
quick-start commands with observed behavior; JSON consistency alone cannot prove
editorial accuracy or model quality.
