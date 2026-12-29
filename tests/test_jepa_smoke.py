"""Fail-closed native network-isolation contracts for the JEPA smoke."""

from __future__ import annotations

import json
import math
import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from tools import generate_site


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "implementations/jepa-encoder/scripts/benchmark.py"
spec = spec_from_file_location("jepa_benchmark", BENCHMARK)
module = module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


def performance_record() -> dict:
    run = {
        "exit_code": 0,
        "wall_seconds": 0.42,
        "maximum_rss_kib": 15616,
        "stdout_sha256": "a" * 64,
        "stderr_sha256": "b" * 64,
    }
    return {
        "source_commit": "c" * 40,
        "release_binary_sha256": "d" * 64,
        "release_binary_bytes": 4_100_000,
        "warmup": {"name": "warmup", **run},
        "measured": [{"name": f"run-{index:02d}", **run} for index in range(1, 11)],
        "median_wall_seconds": 0.42,
        "worst_rss_mib": 15.25,
        "direct_runtime_crates": [
            "candle-core", "safetensors", "serde", "serde_json", "sha2",
        ],
        "non_test_rust_loc": 2106,
        "environment": {"benchmark_started_utc": "2026-12-29T00:00:00+00:00"},
        "fixtures": {},
        "evaluation": {},
        "artifact_sizes": {},
    }


def cargo_artifact(crate: Path, executable: Path) -> str:
    return json.dumps({
        "reason": "compiler-artifact",
        "manifest_path": str(crate / "Cargo.toml"),
        "target": {"name": "jepa-encoder", "kind": ["bin"]},
        "executable": str(executable),
    })


class JepaBenchmarkContractTests(unittest.TestCase):
    def test_parse_elapsed_supports_gnu_time_formats(self) -> None:
        self.assertEqual(module.parse_elapsed("0:01.25"), 1.25)
        self.assertEqual(module.parse_elapsed("1:02:03.50"), 3723.5)

    def test_parse_time_extracts_wall_seconds_and_maximum_rss(self) -> None:
        captured = (
            b"Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.25\n"
            b"Maximum resident set size (kbytes): 17000\n"
        )
        self.assertEqual(module.parse_time(captured), (1.25, 17000))

    def test_parse_time_accepts_actual_tab_indented_gnu_time_output(self) -> None:
        captured = (
            b"\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:00.27\n"
            b"\tMaximum resident set size (kbytes): 5260\n"
        )
        self.assertEqual(module.parse_time(captured), (0.27, 5260))

    def test_parse_time_rejects_missing_or_malformed_measurements(self) -> None:
        cases = (
            (
                "missing RSS",
                b"Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.25\n",
            ),
            (
                "missing elapsed",
                b"Maximum resident set size (kbytes): 17000\n",
            ),
            (
                "malformed elapsed",
                b"Elapsed (wall clock) time (h:mm:ss or m:ss): not-a-time\n"
                b"Maximum resident set size (kbytes): 17000\n",
            ),
            (
                "malformed RSS",
                b"Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.25\n"
                b"Maximum resident set size (kbytes): not-a-number\n",
            ),
            (
                "out-of-range elapsed",
                b"Elapsed (wall clock) time (h:mm:ss or m:ss): 0:61.00\n"
                b"Maximum resident set size (kbytes): 17000\n",
            ),
        )
        for label, captured in cases:
            with self.subTest(measurement=label):
                with self.assertRaises(ValueError):
                    module.parse_time(captured)

    def test_metric_specification_has_only_five_applicable_budgets(self) -> None:
        labels = [metric["label"] for metric in module.METRICS]
        self.assertEqual(len(labels), 5)
        self.assertNotIn("Four-token generation median", labels)

    def test_actual_renderer_output_satisfies_site_parser_contract(self) -> None:
        record = performance_record()
        rendered = module.render_performance(
            record, Path("/var/tmp/composable-slm-jepa-" + "c" * 40)
        )
        evidence = generate_site.parse_perf(
            rendered,
            "implementations/jepa-encoder/docs/PERF.md",
            "jepa-encoder",
        )
        self.assertEqual(evidence["benchmark_source_commit"], "c" * 40)
        self.assertEqual(evidence["release_binary_sha256"], "d" * 64)
        self.assertEqual(evidence["recorded_date"], "2026-12-29")
        self.assertEqual(evidence["outcomes"]["non_test_rust_loc"], "miss")

    def test_redirected_cargo_output_is_selected_and_stale_default_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            crate = Path(directory) / "crate"
            stale = crate / "target/release/jepa-encoder"
            actual = crate / "target/redirected-target/release/jepa-encoder"
            stale.parent.mkdir(parents=True)
            actual.parent.mkdir(parents=True)
            stale.write_bytes(b"stale default-path sentinel")
            actual.write_bytes(b"fresh executable selected from Cargo JSON")
            stale.chmod(0o755)
            actual.chmod(0o755)
            completed = subprocess.CompletedProcess(
                args=[], returncode=0, stdout=cargo_artifact(crate, actual) + "\n", stderr=""
            )
            with (
                mock.patch.object(module, "CRATE", crate),
                mock.patch.dict(
                    module.os.environ,
                    {
                        "CARGO_TARGET_DIR": str(Path(directory) / "inherited-target"),
                        "CARGO_BUILD_TARGET": "inherited-target-triple",
                    },
                ),
                mock.patch.object(module.subprocess, "run", return_value=completed) as run,
            ):
                binary = module.build_release_binary()
                selected_sha256 = module.sha256_file(binary)
                actual_sha256 = module.sha256_file(actual)
                stale_sha256 = module.sha256_file(stale)
        self.assertEqual(binary, actual.resolve())
        self.assertEqual(selected_sha256, actual_sha256)
        self.assertNotEqual(selected_sha256, stale_sha256)
        arguments = run.call_args
        self.assertEqual(
            arguments.args[0],
            [
                "cargo", "build", "--release", "--locked", "--offline",
                "--message-format=json-render-diagnostics",
            ],
        )
        self.assertEqual(arguments.kwargs["cwd"], crate)
        self.assertFalse(arguments.kwargs["check"])
        environment = arguments.kwargs["env"]
        self.assertEqual(environment["CARGO_BUILD_JOBS"], "2")
        self.assertEqual(environment["OMP_NUM_THREADS"], "2")
        self.assertEqual(environment["CARGO_TARGET_DIR"], str((crate / "target").resolve()))
        self.assertNotIn("CARGO_BUILD_TARGET", environment)

    def test_release_build_failure_preserves_rendered_compiler_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            crate = Path(directory) / "crate"
            message = {
                "reason": "compiler-message",
                "message": {"rendered": "error[E0000]: controlled compiler diagnostic"},
            }
            completed = subprocess.CompletedProcess(
                args=[], returncode=101, stdout=json.dumps(message) + "\n",
                stderr="cargo: controlled build failure",
            )
            with (
                mock.patch.object(module, "CRATE", crate),
                mock.patch.object(module.subprocess, "run", return_value=completed),
            ):
                with self.assertRaises(RuntimeError) as raised:
                    module.build_release_binary()
        diagnostic = str(raised.exception)
        self.assertIn("exit 101", diagnostic)
        self.assertIn("controlled build failure", diagnostic)
        self.assertIn("controlled compiler diagnostic", diagnostic)

    def test_renderer_and_parser_preserve_exact_budget_boundary_misses(self) -> None:
        cases = (
            (
                "median_wall_seconds", "canonical_run_median_seconds",
                math.nextafter(5.0, math.inf), 5.0,
            ),
            (
                "worst_rss_mib", "worst_canonical_run_rss_mib",
                (64 * 1024 + 1) / 1024, 64.0,
            ),
        )
        for key, parsed_key, raw, budget in cases:
            with self.subTest(measurement=key):
                record = performance_record()
                record[key] = raw
                for run in [record["warmup"], *record["measured"]]:
                    if key == "median_wall_seconds":
                        run["wall_seconds"] = raw
                    else:
                        run["maximum_rss_kib"] = 64 * 1024 + 1
                rendered = module.render_performance(
                    record, Path("/var/tmp/composable-slm-jepa-" + "c" * 40)
                )
                label = (
                    "Canonical run median"
                    if key == "median_wall_seconds"
                    else "Worst canonical-run RSS"
                )
                row = next(
                    line for line in rendered.splitlines()
                    if line.startswith(f"| {label} |")
                )
                self.assertNotRegex(row, r"[eE][+-]")
                evidence = generate_site.parse_perf(
                    rendered,
                    "implementations/jepa-encoder/docs/PERF.md",
                    "jepa-encoder",
                )
                self.assertEqual(evidence["measurements"][parsed_key], raw)
                self.assertGreater(evidence["measurements"][parsed_key], budget)
                self.assertEqual(evidence["outcomes"][parsed_key], "miss")

    def test_renderer_and_parser_preserve_small_decimal_measurements(self) -> None:
        raw = 1e-5
        record = performance_record()
        record["median_wall_seconds"] = raw
        for run in [record["warmup"], *record["measured"]]:
            run["wall_seconds"] = raw
        rendered = module.render_performance(
            record, Path("/var/tmp/composable-slm-jepa-" + "c" * 40)
        )
        row = next(
            line for line in rendered.splitlines()
            if line.startswith("| Canonical run median |")
        )
        self.assertEqual(row, "| Canonical run median | 0.00001 s | ≤5 s | pass |")
        self.assertNotRegex(row, r"[eE][+-]")
        evidence = generate_site.parse_perf(
            rendered,
            "implementations/jepa-encoder/docs/PERF.md",
            "jepa-encoder",
        )
        self.assertEqual(evidence["measurements"]["canonical_run_median_seconds"], raw)

    def test_number_rejects_non_finite_measurements(self) -> None:
        for value in (math.inf, -math.inf, math.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite"):
                module.number(value)

    def test_arbitrary_supplied_binary_cannot_acquire_head_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            stale = Path(directory) / "stale-or-unrelated-binary"
            stale.write_bytes(b"not a canonical release build")
            stale.chmod(0o755)
            with mock.patch.object(module, "benchmark") as benchmark:
                with self.assertRaises(SystemExit) as raised:
                    module.main(["--binary", str(stale)])
        self.assertEqual(raised.exception.code, 2)
        benchmark.assert_not_called()

    def test_non_test_loc_excludes_nested_rust_test_modules(self) -> None:
        source = ROOT / "implementations/jepa-encoder/src"
        expected = 0
        for path in source.glob("*.rs"):
            lines = path.read_text(encoding="utf-8").splitlines()
            expected += next(
                (
                    index
                    for index, line in enumerate(lines)
                    if line.strip() == "#[cfg(test)]"
                ),
                len(lines),
            )
        self.assertEqual(module.non_test_rust_loc(), expected)


class JepaSmokeTests(unittest.TestCase):
    def test_jepa_smoke_fails_explicitly_when_namespace_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake = Path(directory) / "unshare"
            fake.write_text(
                "#!/bin/sh\necho 'injected JEPA namespace denial' >&2\nexit 42\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{directory}:{env['PATH']}"
            env.pop("JEPA_NETWORK_NAMESPACE", None)
            env.pop("JEPA_ENCODER_UNSHARE_SUDO", None)
            result = subprocess.run(
                ["bash", "scripts/smoke.sh"],
                cwd=ROOT / "implementations/jepa-encoder",
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(result.returncode, 42, result.stderr + result.stdout)
        self.assertIn("injected JEPA namespace denial", result.stderr)
        self.assertIn("failed to establish native network isolation", result.stderr)

    def test_optimized_smoke_rejects_deliberately_incorrect_controlled_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tools = Path(directory)
            fake_cargo = tools / "cargo"
            fake_cargo.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_cargo.chmod(0o755)
            fake_binary = tools / "fake-jepa"
            fake_binary.write_text(
                """#!/usr/bin/env python3
import json
from pathlib import Path
import sys

if sys.argv[1] == "run":
    out = Path(sys.argv[sys.argv.index("--output") + 1])
    out.mkdir(parents=True)
    summary = {"steps": 32, "environment": {"device": "cpu"}}
    evaluation = {
        "parameter_counts": {"total": 6016, "trainable": 3096},
        "loss_records": [],
        "retrieval": {"accepted": True, "chance": 0.5},
        "collapse": {},
    }
    (out / "summary.json").write_text(json.dumps(summary))
    (out / "evaluation.json").write_text(json.dumps(evaluation))
    print(json.dumps({"deliberately": "incorrect controlled output"}))
else:
    print(json.dumps({"dimension": 8, "embedding": [0.0] * 8}))
""",
                encoding="utf-8",
            )
            fake_binary.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{tools}:{env['PATH']}"
            env["JEPA_NETWORK_NAMESPACE"] = "1"
            env["JEPA_PARENT_NETNS"] = "net:[controlled-parent]"
            env["JEPA_BIN"] = str(fake_binary)
            env["PYTHONOPTIMIZE"] = "1"
            result = subprocess.run(
                ["bash", "scripts/smoke.sh"],
                cwd=ROOT / "implementations/jepa-encoder",
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('"status": "ok"', result.stdout)
        self.assertIn("run command output does not match summary", result.stderr)

    def test_jepa_smoke_rejects_missing_or_unchanged_namespace(self) -> None:
        current = os.readlink("/proc/self/ns/net")
        for parent, diagnostic in (
            (None, "parent network namespace identity"),
            (current, "network namespace identity did not change"),
        ):
            with self.subTest(parent=parent), tempfile.TemporaryDirectory() as directory:
                fake_cargo = Path(directory) / "cargo"
                fake_cargo.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
                fake_cargo.chmod(0o755)
                env = os.environ.copy()
                env["PATH"] = f"{directory}:{env['PATH']}"
                env["JEPA_NETWORK_NAMESPACE"] = "1"
                env.pop("JEPA_PARENT_NETNS", None)
                if parent is not None:
                    env["JEPA_PARENT_NETNS"] = parent
                result = subprocess.run(
                    ["bash", "scripts/smoke.sh"],
                    cwd=ROOT / "implementations/jepa-encoder",
                    env=env,
                    text=True,
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotEqual(result.returncode, 97)
                self.assertIn(diagnostic, result.stderr)


if __name__ == "__main__":
    unittest.main()
