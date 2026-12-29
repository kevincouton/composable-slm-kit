"""Fail-closed native network-isolation contracts for the JEPA smoke."""

from __future__ import annotations

import os
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "implementations/jepa-encoder/scripts/benchmark.py"
spec = spec_from_file_location("jepa_benchmark", BENCHMARK)
module = module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(module)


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

    def test_metric_specification_has_only_five_applicable_budgets(self) -> None:
        labels = [metric["label"] for metric in module.METRICS]
        self.assertEqual(len(labels), 5)
        self.assertNotIn("Four-token generation median", labels)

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
