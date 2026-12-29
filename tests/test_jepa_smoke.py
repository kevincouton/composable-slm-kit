"""Fail-closed native network-isolation contracts for the JEPA smoke."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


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
