# Observed smoke evidence

## Environment

Observed on `myserver` on 2026-12-28:

- OS: Fedora release 44 (Forty Four), kernel `7.3.11-200.fc44.x86_64`, x86_64.
- CPU: Intel Core Processor (Broadwell, no TSX, IBRS), 8 logical CPUs, 1 thread per core, 8 cores on 1 socket.
- Python: 3.14.11 (GCC 16.2.1 20261029), `/root/composable-slm-kit/.venv/bin/python`.
- PyTorch: 2.16.0+cpu; CUDA available: false.
- NumPy: 2.5.5.
- `OMP_NUM_THREADS=2`.
- Installed smoke pins: `torch==2.16.0+cpu` and `numpy==2.5.5` in `requirements-smoke.txt`.

## Commands and results

Commands were run from `/root/composable-slm-kit/.worktrees/initial-release`.

### Complete repository suite

```sh
unshare -n env OMP_NUM_THREADS=2 /root/composable-slm-kit/.venv/bin/python \
  -m unittest discover -s tests -v
```

- Result: exit 0; 37 tests passed, 0 failures, 0 errors.
- `unittest` runtime: 31.627 seconds.
- Observed command wall time: 31.811 seconds.
- The implemented-blueprint verification test dispatched to the reference smoke script and returned `smoke: passed`.
- Network access was disabled with a fresh network namespace.

### Complete reference suite

```sh
unshare -n env OMP_NUM_THREADS=2 /root/composable-slm-kit/.venv/bin/python \
  -m unittest discover -s implementations/scratch-toy-dialog/tests -v
```

- Result: exit 0; 67 tests passed, 0 failures, 0 errors.
- `unittest` runtime: 60.372 seconds.
- Observed command wall time: 64.105 seconds.
- Network access was disabled with a fresh network namespace.

### End-to-end smoke

```sh
bash implementations/scratch-toy-dialog/scripts/smoke.sh
```

The script re-executed itself with `unshare -n`; a socket connection probe failed with `OSError` before training started.

- Result: exit 0 in 24.624 seconds.
- Pretraining: 2 optimizer steps; final checkpoint, two step checkpoints, and 2 JSONL metric records validated.
- SFT: 2 optimizer steps; final checkpoint, two step checkpoints, 2 JSONL metric records, and the exact pretrain-parent SHA-256 validated.
- Evaluation: all required report fields validated against the SFT checkpoint and bundled SFT data digest.
- Held-out split: 4 documents and 110 supervised tokens.
- Held-out token loss: 16.61595625443892.
- Held-out perplexity: 16451977.7257587.
- Two independent generate commands returned the same token IDs: `[10, 10, 10, 10]`.
- Temporary output directory `/var/tmp/toy-slm-smoke.ukMPxW` was absent after the command exited.

These values describe the bundled-fixture smoke run in the environment above.
