"""Release documentation, command, status, link, and CI contracts."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from cli import slmcompose


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "LICENSE",
    "NOTICE",
    ".gitignore",
    "README.md",
    "docs/problem-discovery.md",
    "docs/composable-seams.md",
    "docs/evaluation-and-reproducibility.md",
    "implementations/README.md",
    "implementations/QUALITY.md",
    "implementations/scratch-toy-dialog/README.md",
    "implementations/jepa-encoder/README.md",
    "implementations/jepa-encoder/docs/PERF.md",
    "implementations/jepa-encoder/data/PROVENANCE.md",
    ".github/workflows/tests.yml",
)
MARKDOWN_FILES = (
    "README.md",
    "docs/problem-discovery.md",
    "docs/composable-seams.md",
    "docs/evaluation-and-reproducibility.md",
    "implementations/README.md",
    "implementations/QUALITY.md",
    "implementations/scratch-toy-dialog/README.md",
    "implementations/scratch-toy-dialog/docs/PERF.md",
    "implementations/scratch-toy-dialog/data/PROVENANCE.md",
    "implementations/jepa-encoder/README.md",
    "implementations/jepa-encoder/docs/PERF.md",
    "implementations/jepa-encoder/data/PROVENANCE.md",
)


def read(relative: str) -> str:
    return (ROOT / relative).read_text(encoding="utf-8")


def shell_blocks(text: str) -> list[str]:
    return re.findall(r"```(?:sh|bash)\n(.*?)```", text, flags=re.DOTALL)


class ReleaseDocumentationTests(unittest.TestCase):
    def test_required_release_files_are_nonempty_utf8(self) -> None:
        missing = []
        empty = []
        for relative in REQUIRED_FILES:
            path = ROOT / relative
            if not path.is_file():
                missing.append(relative)
                continue
            if not path.read_text(encoding="utf-8").strip():
                empty.append(relative)
        self.assertEqual(missing, [], "missing release files")
        self.assertEqual(empty, [], "empty release files")

    def test_local_markdown_links_resolve(self) -> None:
        broken = []
        for relative in MARKDOWN_FILES:
            document = ROOT / relative
            if not document.is_file():
                continue
            for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)]+)\)", read(relative)):
                target = target.split(maxsplit=1)[0].strip("<>")
                if target.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                path_text = target.partition("#")[0]
                if path_text and not (document.parent / path_text).resolve().exists():
                    broken.append(f"{relative}: {target}")
        self.assertEqual(broken, [])

    def test_readme_status_tables_exactly_match_blueprints_and_manifest(self) -> None:
        blueprints = {
            entry["id"]: entry
            for entry in json.loads(read("blueprints/archetypes.json"))["archetypes"]
        }
        manifest = {
            entry["archetype"]: entry
            for entry in json.loads(read("implementations/manifest.json"))["implementations"]
        }
        for relative in ("README.md", "implementations/README.md"):
            text = read(relative)
            rows = re.findall(
                r"^\|\s*`([^`]+)`\s*\|\s*([^|\s]+)\s*\|\s*([^|\s]+)\s*\|\s*$",
                text,
                flags=re.MULTILINE,
            )
            self.assertEqual({row[0] for row in rows}, set(blueprints))
            self.assertEqual(len(rows), len(blueprints))
            for archetype, blueprint in blueprints.items():
                with self.subTest(document=relative, archetype=archetype):
                    row = re.findall(
                        rf"^\|\s*`{re.escape(archetype)}`\s*\|\s*([^|\s]+)\s*\|\s*([^|\s]+)\s*\|\s*$",
                        text,
                        flags=re.MULTILINE,
                    )
                    self.assertEqual(
                        row,
                        [(blueprint["implementation_status"], manifest[archetype]["status"])],
                    )

    def test_jepa_scope_addendum_is_traceable_in_approved_spec_and_plan(self) -> None:
        for relative in (
            "docs/superpowers/specs/2026-12-28-minimal-fast-pages-design.md",
            "docs/superpowers/plans/2026-12-28-minimal-fast-pages.md",
        ):
            with self.subTest(document=relative):
                normalized = " ".join(read(relative).split()).lower()
                for required in (
                    "jepa scope addendum", "owner request", "jepa-encoder",
                    "six blueprints", "planned", "scratch-toy-dialog",
                ):
                    self.assertIn(required, normalized)
        readme = " ".join(read("README.md").split()).lower()
        self.assertIn("latent representations", readme)
        self.assertIn("not an autoregressive text generator", readme)
        self.assertIn("null evidence", read("docs/superpowers/specs/2026-12-28-minimal-fast-pages-design.md").lower())

    def test_native_docs_match_final_artifact_checks_and_mandatory_namespaces(self) -> None:
        evaluation = " ".join(read("docs/evaluation-and-reproducibility.md").split())
        self.assertIn("final artifacts", evaluation)
        self.assertIn("checkpoint_sha256", evaluation)
        self.assertIn("SHA-256", evaluation)
        self.assertIn("TOY_SLM_UNSHARE_SUDO=1", evaluation)
        self.assertIn("JEPA_ENCODER_UNSHARE_SUDO=1", evaluation)
        self.assertIn("(cd implementations/jepa-encoder && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)", evaluation)
        self.assertRegex(evaluation, r"(?i)fail(?:s|ure).*namespace|namespace.*fail(?:s|ure)")
        self.assertNotIn("GitHub Actions does not depend on `unshare`", evaluation)
        self.assertNotIn("discover -s implementations/scratch-toy-dialog/tests", evaluation)

        quality = " ".join(read("implementations/QUALITY.md").split())
        self.assertRegex(quality, r"(?i)sitecustomize.*does not isolate native")
        self.assertRegex(quality, r"(?i)direct or sudo")
        self.assertIn("JEPA_ENCODER_UNSHARE_SUDO=1", quality)
        self.assertIn("(cd implementations/jepa-encoder && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)", quality)
        self.assertNotIn("where permitted", quality)

        native = " ".join(read("implementations/scratch-toy-dialog/README.md").split())
        self.assertIn("TOY_SLM_UNSHARE_SUDO=1", native)
        self.assertRegex(native, r"(?i)direct or sudo")
        self.assertRegex(native, r"(?i)unavailable.*fail|fail.*unavailable")
        self.assertNotIn("where the host permits", native)

    def test_jepa_promotion_docs_record_protocol_limits_and_exact_evidence(self) -> None:
        evaluation = " ".join(read("docs/evaluation-and-reproducibility.md").split())
        for required in (
            "mean squared error", "stop-gradient", "post-step EMA",
            "0.99 × previous_target + 0.01 × updated_context",
            "greater than `1e-6`", "greater than `1e-3`",
            "at least two unique embeddings", "support", "query",
            "greater than or equal to both", "Equality is reported as equality, not improvement",
            "evaluation.json", "summary.json", "deterministic", "timed",
            "5f70455a5de60ea9e8c96563b2c98c5577b4179e", "2,106", "miss",
        ):
            self.assertIn(required, evaluation)
        self.assertIn("JEPA_ENCODER_UNSHARE_SUDO=1", evaluation)

        quality = " ".join(read("implementations/QUALITY.md").split())
        for required in (
            "median", "RSS", "binary", "direct", "1,500", "2,106",
            "non-test Rust LOC", "miss", "does not block", "Any other",
        ):
            self.assertIn(required, quality)

        llms = " ".join(read("docs/llms.txt").split())
        for required in (
            "0.2.0", "jepa-encoder", "implemented", "proven", "MSE",
            "stop-gradient", "EMA", "0.28 s", "5.640625 MiB", "4,619,328",
            "2,106", "miss", "0.5", "equal", "no generation",
        ):
            self.assertIn(required, llms)

        readme = read("README.md")
        self.assertIn("target/release/jepa-encoder run --output out --steps 32", readme)
        self.assertIn("target/release/jepa-encoder encode", readme)
        self.assertIn("implementations/jepa-encoder/docs/PERF.md", readme)
        self.assertNotIn("JEPA training/execution", readme)

    def test_current_jepa_evidence_is_synchronized_across_public_docs(self) -> None:
        source = "5f70455a5de60ea9e8c96563b2c98c5577b4179e"
        document = "297e8fe784985ffc281373b052d4a5903da586b6"
        documents = {
            name: " ".join(read(name).split())
            for name in (
                "README.md",
                "docs/evaluation-and-reproducibility.md",
                "docs/llms.txt",
                "implementations/QUALITY.md",
                "implementations/README.md",
            )
        }
        for name, text in documents.items():
            with self.subTest(document=name):
                for value in ("0.28 s", "5.640625 MiB", "4,619,328", "2,106"):
                    self.assertIn(value, text)
        for name in (
            "README.md",
            "docs/evaluation-and-reproducibility.md",
            "docs/llms.txt",
            "implementations/QUALITY.md",
        ):
            self.assertIn(source, documents[name])
        for name in (
            "docs/evaluation-and-reproducibility.md",
            "docs/llms.txt",
            "implementations/QUALITY.md",
        ):
            self.assertIn(document, documents[name])
        for name in (
            "README.md",
            "docs/evaluation-and-reproducibility.md",
            "docs/llms.txt",
        ):
            self.assertIn("0.26–0.29 s", documents[name])
        self.assertIn(
            "https://github.com/kevincouton/composable-slm-kit/blob/"
            f"{document}/implementations/jepa-encoder/docs/PERF.md",
            documents["docs/llms.txt"],
        )

    def test_compute_is_documented_as_a_constraint_not_a_recommendation_rule(self) -> None:
        document = read("docs/problem-discovery.md")
        normalized = " ".join(document.split())
        self.assertIn("captured as a constraint", normalized)
        self.assertIn("does not currently alter recommendations", normalized)
        self.assertNotIn("guides the blueprint choice", normalized)

    def test_notice_records_conceptual_inspiration_and_exact_source_pin(self) -> None:
        notice = read("NOTICE")
        self.assertIn("https://github.com/simajinghua/minimind", notice)
        self.assertIn("https://github.com/jingyaogong/minimind", notice)
        self.assertIn("04b56ea86c48411c7c83914cd2a81a1f7a5ad522", notice)
        self.assertRegex(notice, r"(?i)conceptual")
        self.assertRegex(notice, r"(?i)no minimind .*copied")

    def test_license_is_the_mit_license(self) -> None:
        license_text = read("LICENSE")
        self.assertIn("MIT License", license_text)
        self.assertIn("Permission is hereby granted", license_text)
        self.assertIn("THE SOFTWARE IS PROVIDED \"AS IS\"", license_text)

    def test_documented_cli_subcommands_and_script_paths_exist(self) -> None:
        repository_parser = slmcompose.build_parser()
        subparser_actions = [
            action for action in repository_parser._actions
            if isinstance(action, argparse._SubParsersAction)
        ]
        self.assertEqual(len(subparser_actions), 1)
        repository_commands = set(subparser_actions[0].choices)
        native_source = read("implementations/scratch-toy-dialog/src/main.rs")
        native_commands = {'run', 'generate'}
        for command in native_commands:
            self.assertIn(f'Some("{command}")', native_source)
        errors = []
        for relative in MARKDOWN_FILES:
            if not (ROOT / relative).is_file():
                continue
            for block in shell_blocks(read(relative)):
                logical_block = block.replace("\\\n", " ")
                for command in re.findall(r"python(?:3)?\s+cli/slmcompose\.py\s+([a-z][a-z-]*)", logical_block):
                    if command not in repository_commands:
                        errors.append(f"{relative}: unknown repository command {command}")
                for command in re.findall(r"(?:target/(?:release|debug)/)?toy-slm\s+([a-z][a-z-]*)", logical_block):
                    if command not in native_commands:
                        errors.append(f"{relative}: unknown native command {command}")
                for script in re.findall(r"(?:bash|python(?:3)?)\s+((?:implementations/|scripts/)[^\s]+\.(?:sh|py))", logical_block):
                    if not (ROOT / relative).parent.joinpath(script).resolve().is_file() and not (ROOT / script).is_file():
                        errors.append(f"{relative}: missing script {script}")
        self.assertEqual(errors, [])


class ContinuousIntegrationTests(unittest.TestCase):
    def test_native_matrix_covers_both_locked_crates_and_isolation(self) -> None:
        workflow = read(".github/workflows/tests.yml")
        self.assertIn("implementation: [scratch-toy-dialog, jepa-encoder]", workflow)
        self.assertIn("working-directory: implementations/${{ matrix.implementation }}", workflow)
        self.assertEqual(workflow.count('TOY_SLM_UNSHARE_SUDO: "1"'), 2)
        self.assertEqual(workflow.count('JEPA_ENCODER_UNSHARE_SUDO: "1"'), 2)
        self.assertIn("cargo fetch --manifest-path implementations/${{ matrix.implementation }}/Cargo.toml --locked", workflow)
        self.assertIn("cargo test --locked --offline -- --test-threads=1", workflow)

    def test_workflow_covers_python_stable_rust_and_locked_offline_native_gates(self) -> None:
        workflow = read(".github/workflows/tests.yml")
        self.assertIn('python-version: "3.12"', workflow)
        self.assertIn("python -m unittest discover -s tests -v", workflow)
        self.assertIn("uses: dtolnay/rust-toolchain@stable", workflow)
        self.assertIn("cargo fetch --manifest-path implementations/scratch-toy-dialog/Cargo.toml --locked", workflow)
        self.assertIn("cargo fetch --manifest-path implementations/jepa-encoder/Cargo.toml --locked", workflow)
        self.assertIn("cargo test --locked --offline -- --test-threads=1", workflow)
        self.assertIn("bash scripts/smoke.sh", workflow)
        self.assertNotIn("requirements-smoke.txt", workflow)
        self.assertNotIn("PyTorch reference", workflow)
        self.assertNotIn("discover -s implementations/scratch-toy-dialog/tests", workflow)

    def test_native_steps_enforce_network_namespaces_without_skip_flags(self) -> None:
        workflow = read(".github/workflows/tests.yml")
        for variable in ("OMP_NUM_THREADS", "PYTHONPATH"):
            self.assertRegex(workflow, rf"(?m)^\s*{variable}:")
        self.assertIn("${{ github.workspace }}/tests", workflow)
        self.assertNotIn("TOY_SLM_NETWORK_NAMESPACE", workflow)
        self.assertEqual(workflow.count('TOY_SLM_UNSHARE_SUDO: "1"'), 2)
        self.assertIn("Run native smoke in fresh network namespace", workflow)
        smoke = read("implementations/scratch-toy-dialog/scripts/smoke.sh")
        self.assertIn("sudo -n unshare", smoke)
        jepa_smoke = read("implementations/jepa-encoder/scripts/smoke.sh")
        self.assertIn("sudo -n unshare", jepa_smoke)
        self.assertIn("JEPA_ENCODER_UNSHARE_SUDO", jepa_smoke)
        native_test = read("implementations/scratch-toy-dialog/tests/workflow.rs")
        namespace_test = native_test.split("fn run_succeeds_with_network_disabled()", 1)[1]
        self.assertIn("sudo", namespace_test)
        self.assertNotIn("network namespace unavailable", namespace_test)

    def test_smoke_fails_explicitly_when_namespace_cannot_be_established(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            fake_unshare = Path(directory) / "unshare"
            fake_unshare.write_text(
                "#!/bin/sh\necho 'injected namespace denial' >&2\nexit 42\n",
                encoding="utf-8",
            )
            fake_unshare.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{directory}:{env['PATH']}"
            env.pop("TOY_SLM_NETWORK_NAMESPACE", None)
            env.pop("TOY_SLM_PARENT_NETNS", None)
            env.pop("TOY_SLM_UNSHARE_SUDO", None)
            result = subprocess.run(
                ["bash", "scripts/smoke.sh"],
                cwd=ROOT / "implementations/scratch-toy-dialog",
                env=env,
                text=True,
                capture_output=True,
                timeout=10,
                check=False,
            )
        self.assertEqual(result.returncode, 42, result.stderr + result.stdout)
        self.assertIn("injected namespace denial", result.stderr)
        self.assertIn(
            "smoke: error: failed to establish native network isolation",
            result.stderr,
        )

    def test_smoke_rejects_unverified_or_unchanged_namespace_markers(self) -> None:
        current_namespace = os.readlink("/proc/self/ns/net")
        cases = (
            (None, "parent network namespace identity"),
            (current_namespace, "network namespace identity did not change"),
        )
        for parent_namespace, diagnostic in cases:
            with self.subTest(parent_namespace=parent_namespace):
                with tempfile.TemporaryDirectory() as directory:
                    fake_cargo = Path(directory) / "cargo"
                    fake_cargo.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
                    fake_cargo.chmod(0o755)
                    env = os.environ.copy()
                    env["PATH"] = f"{directory}:{env['PATH']}"
                    env["TOY_SLM_NETWORK_NAMESPACE"] = "1"
                    env.pop("TOY_SLM_PARENT_NETNS", None)
                    if parent_namespace is not None:
                        env["TOY_SLM_PARENT_NETNS"] = parent_namespace
                    result = subprocess.run(
                        ["bash", "scripts/smoke.sh"],
                        cwd=ROOT / "implementations/scratch-toy-dialog",
                        env=env,
                        text=True,
                        capture_output=True,
                        timeout=10,
                        check=False,
                    )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assertNotEqual(result.returncode, 97, "cargo ran before isolation validation")

    def test_locked_fetch_is_separate_from_offline_test_steps(self) -> None:
        workflow = read(".github/workflows/tests.yml")
        self.assertNotIn("\nenv:\n", workflow.split("jobs:", 1)[0])
        fetch_steps = workflow.split("- name: Fetch locked native dependencies")[1:]
        self.assertEqual(len(fetch_steps), 3)
        for fetch_step in fetch_steps:
            body = fetch_step.split("      - name:", 1)[0]
            self.assertIn("cargo fetch", body)
            self.assertNotIn("PYTHONPATH", body)
        test_step = workflow.split("- name: Run native tests offline", 1)[1].split(
            "      - name:", 1
        )[0]
        self.assertIn("--locked --offline", test_step)

    def test_sitecustomize_denies_sockets_in_fresh_python_processes(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "tests")
        probe = r'''
import socket
import sitecustomize
assert sitecustomize.SOCKETS_DISABLED is True
assert socket.SocketType is sitecustomize.NetworkBlockedSocket
operations = (
    lambda: socket.create_connection(("192.0.2.1", 9), timeout=0.01),
    lambda: socket.socket().connect(("192.0.2.1", 9)),
    lambda: socket.SocketType().connect(("192.0.2.1", 9)),
    lambda: socket.getaddrinfo("example.invalid", 443),
)
for operation in operations:
    try:
        operation()
    except OSError:
        pass
    else:
        raise AssertionError("network operation was not denied")
print("sockets disabled")
'''
        result = subprocess.run(
            [sys.executable, "-c", probe],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(result.stdout.strip(), "sockets disabled")


if __name__ == "__main__":
    unittest.main()
