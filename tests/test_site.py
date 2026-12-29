"""Deterministic Pages data joins and strict PERF evidence contracts."""

from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

from tools import generate_site


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "f2ae1241a77feb9552f008bdde0205b69a4cdda7"
SCRATCH_DOCUMENT_COMMIT = "7ad10e56688a9969aec9d8b1c66d12a530c7e087"
JEPA_SOURCE_COMMIT = "5f70455a5de60ea9e8c96563b2c98c5577b4179e"
JEPA_DOCUMENT_COMMIT = "297e8fe784985ffc281373b052d4a5903da586b6"
BINARY_SHA256 = "d3ac9afb51eccadb549bd2e575b93a2f257d8de044915f07c85d1c940bf750d3"
VALID_PERF = f"""# Observed evidence

Date: 2026-12-29. Toy mechanics only.
Inline decoy commit `{"a" * 40}` and binary `{"b" * 64}` are not labels.
- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.
- **Release binary SHA-256:** `{BINARY_SHA256}`.

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 2.58 s | ≤5 s | pass |
| Four-token generation median | 0.05 s | ≤0.100 s | pass |
| Worst canonical-run RSS | 16.86 MiB | ≤64 MiB | pass |
| Release binary | 4,928,120 bytes (4.70 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2,729 | ≤1,000 | **miss** |
"""


VALID_JEPA_PERF = f"""# Observed JEPA evidence

Date: 2026-12-29. Toy mechanics only.
- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.
- **Release binary SHA-256:** `{BINARY_SHA256}`.

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 0.42 s | ≤5 s | pass |
| Worst canonical-run RSS | 15.25 MiB | ≤64 MiB | pass |
| Release binary | 4,100,000 bytes (3.91 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 900 | ≤1,500 | pass |
"""


def load(relative: str) -> dict:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def assert_no_data_drift(test: unittest.TestCase, committed: Path) -> None:
    test.assertEqual(
        committed.read_bytes(),
        generate_site.render_data(generate_site.build_data()).encode("utf-8"),
    )


def make_repository(root: Path, perf: str = VALID_PERF) -> None:
    components = [
        {"id": "datasets", "layer": "data", "pairings": ["transformers"]},
        {"id": "transformers", "layer": "model", "pairings": ["datasets"]},
    ]
    blueprints = [
        {
            "id": "scratch-toy-dialog",
            "implementation_status": "implemented",
            "required_layers": {"data": ["datasets"], "model": ["transformers"]},
        },
        {
            "id": "jepa-encoder",
            "implementation_status": "planned",
            "required_layers": {"data": ["datasets"], "model": ["transformers"]},
        },
    ]
    implementations = [
        {
            "id": "scratch-toy-dialog",
            "archetype": "scratch-toy-dialog",
            "dir": "implementations/scratch-toy-dialog",
            "status": "proven",
        },
        {
            "id": "jepa-encoder",
            "archetype": "jepa-encoder",
            "dir": "implementations/jepa-encoder",
            "status": "planned",
        },
    ]
    for relative, payload in (
        ("catalog/components.json", {"schema_version": 1, "kit_version": "test", "components": components}),
        ("blueprints/archetypes.json", {"schema_version": 1, "archetypes": blueprints}),
        ("implementations/manifest.json", {"schema_version": 1, "implementations": implementations}),
    ):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")
    evidence = root / "implementations/scratch-toy-dialog/docs/PERF.md"
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(perf, encoding="utf-8")
    (root / "docs").mkdir(exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=root,
        check=True,
    )
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "fixture evidence"], cwd=root, check=True
    )


def make_two_proven_repository(root: Path, scratch_perf: str, jepa_perf: str) -> None:
    make_repository(root, scratch_perf)
    for relative, collection in (
        ("blueprints/archetypes.json", "archetypes"),
        ("implementations/manifest.json", "implementations"),
    ):
        path = root / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = next(
            row for row in payload[collection]
            if row["id" if collection == "archetypes" else "archetype"] == "jepa-encoder"
        )
        row["implementation_status" if collection == "archetypes" else "status"] = (
            "implemented" if collection == "archetypes" else "proven"
        )
        path.write_text(json.dumps(payload), encoding="utf-8")
    perf = root / "implementations/jepa-encoder/docs/PERF.md"
    perf.parent.mkdir(parents=True)
    perf.write_text(jepa_perf, encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "fixture JEPA evidence"], cwd=root, check=True
    )


def replace_measurement_row(text: str, label: str, observed: str, result: str = "pass") -> str:
    return re.sub(
        rf"^\| {re.escape(label)} \|.*$",
        f"| {label} | {observed} | synthetic target | {result} |",
        text,
        flags=re.MULTILINE,
    )


class SiteDataTests(unittest.TestCase):
    def test_unique_ids_and_valid_required_layer_references(self) -> None:
        data = generate_site.build_data()
        component_ids = [component["id"] for component in data["components"]]
        blueprint_ids = [blueprint["id"] for blueprint in data["blueprints"]]
        self.assertEqual(len(component_ids), len(set(component_ids)))
        self.assertEqual(len(blueprint_ids), len(set(blueprint_ids)))
        components = {component["id"]: component for component in data["components"]}
        for blueprint in data["blueprints"]:
            for layer, references in blueprint["required_layers"].items():
                self.assertIn(layer, data["layers"])
                for reference in references:
                    self.assertIn(reference, components)
                    self.assertEqual(components[reference]["layer"], layer)

    def test_duplicate_ids_are_rejected(self) -> None:
        for relative, collection in (
            ("catalog/components.json", "components"),
            ("blueprints/archetypes.json", "archetypes"),
            ("implementations/manifest.json", "implementations"),
        ):
            with self.subTest(source=relative), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_repository(root)
                path = root / relative
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload[collection].append(copy.deepcopy(payload[collection][0]))
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    generate_site.build_data(root)

    def test_invalid_required_layer_references_are_rejected(self) -> None:
        for reference in ("missing", "transformers"):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_repository(root)
                path = root / "blueprints/archetypes.json"
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["archetypes"][0]["required_layers"]["data"] = [reference]
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "required layer"):
                    generate_site.build_data(root)

    def test_blueprint_manifest_sets_and_source_order_include_jepa(self) -> None:
        data = generate_site.build_data()
        source_ids = [entry["id"] for entry in load("blueprints/archetypes.json")["archetypes"]]
        manifest = load("implementations/manifest.json")["implementations"]
        self.assertEqual([entry["id"] for entry in data["blueprints"]], source_ids)
        self.assertIn("jepa-encoder", source_ids)
        self.assertEqual(len(source_ids), 6)
        self.assertEqual(set(source_ids), {entry["archetype"] for entry in manifest})
        self.assertEqual(set(source_ids), {entry["id"] for entry in manifest})
        for blueprint in data["blueprints"]:
            self.assertEqual(blueprint["implementation"]["archetype"], blueprint["id"])

    def test_exact_commit_binary_provenance_and_measurements(self) -> None:
        data = generate_site.build_data()
        evidence = data["blueprints"][0]["evidence"]
        self.assertEqual(evidence["implementation_id"], "scratch-toy-dialog")
        self.assertEqual(evidence["benchmark_source_commit"], COMMIT)
        self.assertEqual(evidence["evidence_document_commit"], SCRATCH_DOCUMENT_COMMIT)
        self.assertEqual(evidence["release_binary_sha256"], BINARY_SHA256)
        self.assertEqual(evidence["recorded_date"], "2026-12-29")
        self.assertEqual(
            evidence["document"],
            "implementations/scratch-toy-dialog/docs/PERF.md",
        )
        self.assertEqual(
            evidence["measurements"],
            {
                "canonical_run_median_seconds": 2.58,
                "four_token_generation_median_seconds": 0.05,
                "worst_canonical_run_rss_mib": 16.86,
                "release_binary_bytes": 4928120,
                "direct_runtime_crates": 5,
                "non_test_rust_loc": 2729,
            },
        )
        self.assertEqual(
            evidence["outcomes"],
            {
                "canonical_run_median_seconds": "pass",
                "four_token_generation_median_seconds": "pass",
                "worst_canonical_run_rss_mib": "pass",
                "release_binary_bytes": "pass",
                "direct_runtime_crates": "pass",
                "non_test_rust_loc": "miss",
            },
        )

    def test_jepa_perf_has_five_applicable_metrics_without_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_repository(root)
            perf = root / "implementations/jepa-encoder/docs/PERF.md"
            perf.parent.mkdir(parents=True)
            perf.write_text(VALID_JEPA_PERF, encoding="utf-8")
            evidence = generate_site.parse_perf(
                VALID_JEPA_PERF,
                "implementations/jepa-encoder/docs/PERF.md",
                "jepa-encoder",
            )
            self.assertEqual(evidence["implementation_id"], "jepa-encoder")
            self.assertEqual(len(evidence["measurements"]), 5)
            self.assertNotIn("four_token_generation_median_seconds", evidence["measurements"])
            self.assertEqual(evidence["outcomes"]["canonical_run_median_seconds"], "pass")
            self.assertEqual(
                evidence["measurements"],
                {
                    "canonical_run_median_seconds": 0.42,
                    "worst_canonical_run_rss_mib": 15.25,
                    "release_binary_bytes": 4100000,
                    "direct_runtime_crates": 5,
                    "non_test_rust_loc": 900,
                },
            )

    def test_two_proven_variants_keep_independent_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_two_proven_repository(root, VALID_PERF, VALID_JEPA_PERF)
            data = generate_site.build_data(root)
            evidence = {row["id"]: row["evidence"] for row in data["blueprints"]}
            self.assertEqual(len(evidence["scratch-toy-dialog"]["measurements"]), 6)
            self.assertEqual(len(evidence["jepa-encoder"]["measurements"]), 5)
            self.assertEqual(evidence["scratch-toy-dialog"]["implementation_id"], "scratch-toy-dialog")
            self.assertEqual(evidence["jepa-encoder"]["implementation_id"], "jepa-encoder")
            self.assertEqual(evidence["jepa-encoder"]["outcomes"]["non_test_rust_loc"], "pass")

    def test_document_commit_resolver_validates_git_identity(self) -> None:
        document = "implementations/jepa-encoder/docs/PERF.md"
        completed = subprocess.CompletedProcess(
            args=[], returncode=0, stdout=JEPA_DOCUMENT_COMMIT + "\n", stderr=""
        )
        with mock.patch.object(
            generate_site.subprocess, "run", return_value=completed
        ) as run:
            self.assertEqual(
                generate_site.evidence_document_commit(ROOT, document),
                JEPA_DOCUMENT_COMMIT,
            )
        run.assert_called_once_with(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%H", "--", document],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )

        failures = (
            (
                "git failure",
                subprocess.CompletedProcess(
                    args=[], returncode=128, stdout="", stderr="fatal: bad revision"
                ),
            ),
            (
                "missing output",
                subprocess.CompletedProcess(args=[], returncode=0, stdout="\n", stderr=""),
            ),
            (
                "invalid identity",
                subprocess.CompletedProcess(args=[], returncode=0, stdout="Z" * 40, stderr=""),
            ),
        )
        for label, result in failures:
            with self.subTest(failure=label), mock.patch.object(
                generate_site.subprocess, "run", return_value=result
            ):
                with self.assertRaisesRegex(
                    ValueError, "cannot resolve evidence document commit"
                ):
                    generate_site.evidence_document_commit(ROOT, document)

    def test_real_jepa_document_commit_resolves_to_its_historical_perf_blob(self) -> None:
        document = "implementations/jepa-encoder/docs/PERF.md"
        data = generate_site.build_data()
        evidence = next(
            row["evidence"] for row in data["blueprints"] if row["id"] == "jepa-encoder"
        )
        self.assertEqual(evidence["benchmark_source_commit"], JEPA_SOURCE_COMMIT)
        self.assertEqual(evidence["evidence_document_commit"], JEPA_DOCUMENT_COMMIT)
        self.assertNotEqual(
            evidence["evidence_document_commit"], evidence["benchmark_source_commit"]
        )
        logged = subprocess.run(
            ["git", "log", "-1", "--format=%H", "--", document],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(logged.returncode, 0, logged.stderr)
        self.assertEqual(logged.stdout.strip(), JEPA_DOCUMENT_COMMIT)
        blob = subprocess.run(
            ["git", "cat-file", "blob", f"{JEPA_DOCUMENT_COMMIT}:{document}"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(blob.returncode, 0, blob.stderr)
        historical = generate_site.parse_perf(blob.stdout, document, "jepa-encoder")
        self.assertEqual(historical["benchmark_source_commit"], JEPA_SOURCE_COMMIT)

    def test_outcome_labels_must_match_observed_values_and_canonical_budgets(self) -> None:
        cases = (
            ("jepa-encoder", VALID_JEPA_PERF, "Canonical run median", "5.01 s", "pass"),
            ("scratch-toy-dialog", VALID_PERF, "Four-token generation median", "0.101 s", "pass"),
            ("jepa-encoder", VALID_JEPA_PERF, "Worst canonical-run RSS", "64.01 MiB", "pass"),
            (
                "jepa-encoder", VALID_JEPA_PERF, "Release binary",
                "33,554,433 bytes (32.00 MiB)", "pass",
            ),
            ("jepa-encoder", VALID_JEPA_PERF, "Direct runtime crates", "9", "pass"),
            ("jepa-encoder", VALID_JEPA_PERF, "Non-test Rust LOC", "2,106", "pass"),
            ("scratch-toy-dialog", VALID_PERF, "Non-test Rust LOC", "900", "**miss**"),
        )
        for implementation_id, valid_perf, label, observed, outcome in cases:
            with self.subTest(implementation=implementation_id, label=label):
                perf = replace_measurement_row(valid_perf, label, observed, outcome)
                with self.assertRaisesRegex(ValueError, "outcome.*budget"):
                    generate_site.parse_perf(
                        perf,
                        f"implementations/{implementation_id}/docs/PERF.md",
                        implementation_id,
                    )

    def test_legitimate_jepa_loc_miss_remains_publishable(self) -> None:
        perf = replace_measurement_row(
            VALID_JEPA_PERF, "Non-test Rust LOC", "2,106", "**miss**"
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_two_proven_repository(root, VALID_PERF, perf)
            data = generate_site.build_data(root)
        evidence = next(
            row["evidence"] for row in data["blueprints"] if row["id"] == "jepa-encoder"
        )
        self.assertEqual(evidence["measurements"]["non_test_rust_loc"], 2106)
        self.assertEqual(evidence["outcomes"]["non_test_rust_loc"], "miss")

    def test_only_anchored_full_line_perf_labels_are_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_repository(root)
            evidence = generate_site.build_data(root)["blueprints"][0]["evidence"]
            self.assertEqual(evidence["benchmark_source_commit"], COMMIT)
            self.assertNotEqual(evidence["benchmark_source_commit"], "a" * 40)
            self.assertEqual(evidence["release_binary_sha256"], BINARY_SHA256)

    def test_all_planned_blueprints_have_null_evidence(self) -> None:
        data = generate_site.build_data()
        planned = [
            blueprint for blueprint in data["blueprints"]
            if blueprint["implementation_status"] == "planned"
        ]
        self.assertEqual(len(planned), 4)
        self.assertNotIn("jepa-encoder", {blueprint["id"] for blueprint in planned})
        for blueprint in planned:
            self.assertEqual(blueprint["implementation"]["status"], "planned")
            self.assertIsNone(blueprint["evidence"])

    def test_committed_browser_data_has_both_proven_evidence_objects(self) -> None:
        data = load("docs/data.json")
        self.assertEqual(data["kit_version"], "0.2.0")
        proven = {
            row["id"]: row["evidence"] for row in data["blueprints"]
            if row["implementation_status"] == "implemented"
        }
        self.assertEqual(set(proven), {"scratch-toy-dialog", "jepa-encoder"})
        self.assertEqual(len(proven["scratch-toy-dialog"]["measurements"]), 6)
        self.assertEqual(
            proven["scratch-toy-dialog"]["evidence_document_commit"],
            SCRATCH_DOCUMENT_COMMIT,
        )
        self.assertIn(
            "four_token_generation_median_seconds",
            proven["scratch-toy-dialog"]["measurements"],
        )
        jepa = proven["jepa-encoder"]
        self.assertEqual(jepa["benchmark_source_commit"], JEPA_SOURCE_COMMIT)
        self.assertEqual(jepa["evidence_document_commit"], JEPA_DOCUMENT_COMMIT)
        self.assertEqual(jepa["release_binary_sha256"], "7b13d59d9e2a0ee702e1f56f29da9f810ec37e9efec40fb8abe06768bb0af7d6")
        self.assertEqual(jepa["measurements"], {
            "canonical_run_median_seconds": 0.28,
            "worst_canonical_run_rss_mib": 5.640625,
            "release_binary_bytes": 4619328,
            "direct_runtime_crates": 5,
            "non_test_rust_loc": 2106,
        })
        self.assertEqual(jepa["outcomes"], {
            "canonical_run_median_seconds": "pass",
            "worst_canonical_run_rss_mib": "pass",
            "release_binary_bytes": "pass",
            "direct_runtime_crates": "pass",
            "non_test_rust_loc": "miss",
        })
        self.assertNotIn("four_token_generation_median_seconds", jepa["measurements"])
        planned = [row for row in data["blueprints"] if row["implementation_status"] == "planned"]
        self.assertEqual(len(planned), 4)
        self.assertTrue(all(row["evidence"] is None for row in planned))

    def test_missing_malformed_or_duplicate_evidence_is_rejected(self) -> None:
        variants = (
            ("scratch-toy-dialog", VALID_PERF, "implementations/scratch-toy-dialog/docs/PERF.md"),
            ("jepa-encoder", VALID_JEPA_PERF, "implementations/jepa-encoder/docs/PERF.md"),
        )
        for implementation_id, valid_perf, document in variants:
            canonical_row = next(
                line for line in valid_perf.splitlines()
                if line.startswith("| Canonical run median | ")
            )
            cases = {
                "missing commit": valid_perf.replace(
                    f"- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.\n", ""
                ),
                "short commit": valid_perf.replace(COMMIT, COMMIT[:39]),
                "duplicate commit": valid_perf.replace(
                    "- **Release binary SHA-256:**",
                    f"- **Benchmark source commit:** `{COMMIT}`\n- **Release binary SHA-256:**",
                ),
                "invalid binary": valid_perf.replace(BINARY_SHA256, "z" * 64),
                "duplicate binary": valid_perf.replace(
                    "| Measurement |",
                    f"- **Release binary SHA-256:** `{BINARY_SHA256}`.\n\n| Measurement |",
                ),
                "missing date": valid_perf.replace("Date: 2026-12-29. Toy mechanics only.\n", ""),
                "malformed date": valid_perf.replace("Date: 2026-12-29.", "Date: 29-12-2026."),
                "missing measurement": valid_perf.replace(canonical_row + "\n", ""),
                "duplicate measurement": valid_perf.replace(canonical_row, canonical_row + "\n" + canonical_row),
                "malformed measurement": replace_measurement_row(valid_perf, "Release binary", "many bytes"),
                "malformed comma grouping": replace_measurement_row(
                    valid_perf, "Release binary", "4,89,4,256 bytes (3.91 MiB)"
                ),
                "unanchored measurement label": valid_perf.replace(canonical_row, "decoy " + canonical_row),
                "missing result": replace_measurement_row(valid_perf, "Canonical run median", "0.42 s", ""),
                "unknown outcome": replace_measurement_row(valid_perf, "Canonical run median", "0.42 s", "passed"),
                "uppercase outcome": replace_measurement_row(valid_perf, "Canonical run median", "0.42 s", "PASS"),
            }
            if implementation_id == "scratch-toy-dialog":
                generation_row = next(
                    line for line in valid_perf.splitlines()
                    if line.startswith("| Four-token generation median | ")
                )
                cases["missing generation"] = valid_perf.replace(generation_row + "\n", "")
            for name, perf in cases.items():
                with self.subTest(implementation=implementation_id, case=name):
                    with self.assertRaises(ValueError):
                        generate_site.parse_perf(perf, document, implementation_id)

    def test_inline_measurement_decoys_do_not_replace_anchored_rows(self) -> None:
        for implementation_id, valid_perf in (
            ("scratch-toy-dialog", VALID_PERF),
            ("jepa-encoder", VALID_JEPA_PERF),
        ):
            with self.subTest(implementation=implementation_id):
                canonical_row = next(
                    line for line in valid_perf.splitlines()
                    if line.startswith("| Canonical run median | ")
                )
                decoy = canonical_row.replace("Canonical run median", "Inline canonical run median")
                evidence = generate_site.parse_perf(
                    valid_perf.replace(canonical_row, decoy + "\n" + canonical_row),
                    f"implementations/{implementation_id}/docs/PERF.md",
                    implementation_id,
                )
                self.assertIn("canonical_run_median_seconds", evidence["measurements"])

    def test_unknown_proven_variant_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown.*variant"):
            generate_site.parse_perf(
                VALID_PERF,
                "implementations/unknown-variant/docs/PERF.md",
                "unknown-variant",
            )

    def test_jepa_rejects_generation_measurement(self) -> None:
        generation_row = "| Four-token generation median | 0.05 s | ≤0.100 s | pass |\n"
        perf = VALID_JEPA_PERF.replace("| Worst canonical-run RSS |", generation_row + "| Worst canonical-run RSS |")
        with self.assertRaisesRegex(ValueError, "generation"):
            generate_site.parse_perf(
                perf,
                "implementations/jepa-encoder/docs/PERF.md",
                "jepa-encoder",
            )

    def test_deterministic_formatting(self) -> None:
        first = generate_site.build_data()
        second = generate_site.build_data()
        rendered = generate_site.render_data(first)
        self.assertEqual(rendered, generate_site.render_data(second))
        self.assertEqual(json.loads(rendered), first)
        self.assertTrue(rendered.endswith("\n"))
        self.assertNotIn("\r", rendered)
        self.assertIn('\n  "blueprints": [', rendered)

    def test_cli_rewrites_only_docs_data_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_repository(root)
            output = root / "docs/data.json"
            output.write_text("stale\n", encoding="utf-8")
            sentinel = root / "docs/index.html"
            sentinel.write_text("leave me unchanged\n", encoding="utf-8")
            catalog = root / "catalog/components.json"
            before = catalog.read_bytes()
            self.assertEqual(generate_site.main(["--root", str(root)]), 0)
            self.assertEqual(output.read_text(encoding="utf-8"), generate_site.render_data(generate_site.build_data(root)))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "leave me unchanged\n")
            self.assertEqual(catalog.read_bytes(), before)
            first = output.read_bytes()
            self.assertEqual(generate_site.main(["--root", str(root)]), 0)
            self.assertEqual(output.read_bytes(), first)

    def test_committed_data_has_no_generator_drift(self) -> None:
        committed = ROOT / "docs/data.json"
        self.assertTrue(committed.is_file(), "generated docs/data.json is missing")
        assert_no_data_drift(self, committed)

    def test_crlf_drift_fails_byte_for_byte_comparison(self) -> None:
        rendered = generate_site.render_data(generate_site.build_data()).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            drifted = Path(directory) / "data.json"
            drifted.write_bytes(rendered.replace(b"\n", b"\r\n"))
            with self.assertRaises(AssertionError):
                assert_no_data_drift(self, drifted)


class ParsedPage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, {key: value or "" for key, value in attrs}))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


class StaticPageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.path = ROOT / "docs/index.html"
        self.assertTrue(self.path.is_file(), "docs/index.html is missing")
        self.html = self.path.read_text(encoding="utf-8")
        self.parser = ParsedPage()
        self.parser.feed(self.html)
        self.script = "\n".join(
            re.findall(r"<script>(.*?)</script>", self.html, flags=re.DOTALL)
        )

    def attributes(self, tag: str, identifier: str) -> dict[str, str]:
        for candidate, attrs in self.parser.tags:
            if candidate == tag and attrs.get("id") == identifier:
                return attrs
        self.fail(f"missing {tag}#{identifier}")

    def test_semantic_landmarks_and_anchored_sections(self) -> None:
        names = [tag for tag, _ in self.parser.tags]
        for landmark in ("header", "nav", "main", "footer", "h1"):
            self.assertIn(landmark, names)
        self.assertEqual(self.attributes("main", "main-content").get("tabindex"), "-1")
        section_ids = {
            attrs.get("id") for tag, attrs in self.parser.tags if tag == "section"
        }
        self.assertTrue({"blueprints", "catalog", "evidence"} <= section_ids)
        for anchor in ("blueprints", "catalog", "evidence"):
            self.assertIn(f'href="#{anchor}"', self.html)

    def test_skip_link_and_visible_focus_styles(self) -> None:
        skip = next(
            attrs for tag, attrs in self.parser.tags
            if tag == "a" and attrs.get("class") == "skip-link"
        )
        self.assertEqual(skip.get("href"), "#main-content")
        self.assertIn(":focus-visible", self.html)
        self.assertRegex(self.html, r"outline:\s*[^;]+")
        self.assertIn("@media (prefers-reduced-motion: reduce)", self.html)

    def test_anchor_navigation_does_not_depend_on_smooth_scrolling(self) -> None:
        self.assertNotRegex(self.html, r"html\s*\{[^}]*scroll-behavior:\s*smooth")
        self.assertIn("html { scroll-padding-top: 1.5rem; }", self.html)

    def test_filter_labels_live_count_and_working_controls(self) -> None:
        for identifier in ("catalog-search", "layer-filter", "pairing-filter"):
            control = self.attributes("input" if identifier == "catalog-search" else "select", identifier)
            label = next(
                (attrs for tag, attrs in self.parser.tags
                 if tag == "label" and attrs.get("for") == identifier),
                None,
            )
            self.assertIsNotNone(label, f"missing label for {identifier}")
            self.assertTrue(control.get("id"))
        self.assertEqual(self.attributes("p", "result-count").get("aria-live"), "polite")
        self.assertEqual(self.attributes("p", "result-count").get("role"), "status")
        self.assertEqual(self.attributes("button", "reset-filters").get("type"), "button")
        self.assertEqual(self.attributes("button", "retry-load").get("type"), "button")
        self.assertIn('addEventListener("input", applyFilters)', self.script)
        self.assertIn('addEventListener("change", applyFilters)', self.script)
        self.assertIn('addEventListener("click", resetFilters)', self.script)
        self.assertIn('addEventListener("click", loadData)', self.script)

    def test_relative_data_url_and_real_loading_error_empty_states(self) -> None:
        self.assertIn('const DATA_URL = "./data.json";', self.script)
        self.assertIn("fetch(DATA_URL", self.script)
        self.assertEqual(self.attributes("p", "loading-status").get("role"), "status")
        self.assertIn("Loading", self.attributes("p", "loading-status").get("aria-label", "Loading"))
        self.assertEqual(self.attributes("div", "load-error").get("role"), "alert")
        self.assertIn("hidden", self.attributes("div", "load-error"))
        self.assertIn("hidden", self.attributes("p", "empty-state"))
        page_text = " ".join(self.parser.text)
        self.assertIn("Could not load catalog data", page_text)
        self.assertIn("No components match", page_text)
        self.assertIn("loadError.hidden = false", self.script)
        self.assertIn("emptyState.hidden = false", self.script)
        self.assertIn("loadingStatus.hidden = true", self.script)

    def test_canonical_open_graph_and_descriptive_metadata(self) -> None:
        canonical = next(
            attrs.get("href") for tag, attrs in self.parser.tags
            if tag == "link" and attrs.get("rel") == "canonical"
        )
        self.assertEqual(canonical, "https://kevincouton.github.io/composable-slm-kit/")
        meta = {
            attrs.get("property", attrs.get("name")): attrs.get("content")
            for tag, attrs in self.parser.tags if tag == "meta"
        }
        self.assertTrue(meta.get("description"))
        self.assertEqual(meta.get("og:url"), canonical)
        self.assertEqual(meta.get("og:type"), "website")
        self.assertTrue(meta.get("og:title"))
        self.assertTrue(meta.get("og:description"))
        self.assertEqual(meta.get("twitter:card"), "summary_large_image")

    def test_responsive_grid_readable_type_and_local_font_stacks(self) -> None:
        self.assertIn("display: grid", self.html)
        self.assertIn("minmax(", self.html)
        self.assertIn("@media (min-width: 48rem)", self.html)
        self.assertIn("@media (min-width: 64rem)", self.html)
        self.assertRegex(self.html, r"body\s*\{[^}]*font-size:\s*1rem")
        self.assertIn("Georgia", self.html)
        self.assertIn("system-ui", self.html)
        self.assertIn("clamp(", self.html)

    def test_noscript_source_links_and_static_project_links(self) -> None:
        noscript = re.search(r"<noscript>(.*?)</noscript>", self.html, flags=re.DOTALL)
        self.assertIsNotNone(noscript)
        fallback = noscript.group(1)
        self.assertIn("https://github.com/kevincouton/composable-slm-kit", fallback)
        self.assertIn("blueprints/archetypes.json", fallback)
        self.assertIn("catalog/components.json", fallback)
        self.assertIn('./data.json', fallback)
        self.assertIn("Open the project on GitHub", " ".join(self.parser.text))

    def test_renderer_iterates_every_proven_record(self) -> None:
        renderer = self.script.split("function renderEvidence", 1)[1].split("function populateFilters", 1)[0]
        self.assertIn("blueprints.filter((blueprint) => blueprint.evidence)", renderer)
        self.assertIn("for (const blueprint of proven)", renderer)
        self.assertNotIn("blueprints.find", renderer)
        self.assertIn('article.id = `evidence-${blueprint.id}`', renderer)

    def test_evidence_rows_are_variant_specific(self) -> None:
        base = {"canonical_run_median_seconds": 1.0, "worst_canonical_run_rss_mib": 20.0,
            "release_binary_bytes": 1000, "direct_runtime_crates": 5, "non_test_rust_loc": 900}
        expression = f"""({{
            jepa: evidenceRows({{implementation_id: 'jepa-encoder', measurements: {json.dumps(base)}}}).map(row => row[0]),
            scratch: evidenceRows({{implementation_id: 'scratch-toy-dialog', measurements: {{
                ...{json.dumps(base)}, four_token_generation_median_seconds: 0.05
            }}}}).map(row => row[0])
        }})"""
        result = self.run_javascript(expression)
        self.assertEqual(len(result["jepa"]), 5)
        self.assertNotIn("Four-token generation median", result["jepa"])
        self.assertEqual(len(result["scratch"]), 6)

    def test_dynamic_measurement_rows_use_scoped_row_headers(self) -> None:
        renderer = self.script.split("for (const values of rows) {", 1)[1].split(
            "table.append(body);", 1
        )[0]
        self.assertIn('index === 0 ? "th" : "td"', renderer)
        self.assertIn("const cell = makeElement(", renderer)
        self.assertRegex(
            renderer,
            r'if \(index === 0\) \{\s*cell\.scope = "row";\s*\}',
        )
        self.assertIn("row.append(cell);", renderer)

    def test_native_details_guidance_and_jepa_non_generative_status(self) -> None:
        for function_name in ("renderBlueprints", "renderComponents", "renderEvidence"):
            self.assertIn(f"function {function_name}", self.script)
        self.assertIn('document.createElement("details")', self.script)
        for heading in ("Choose when", "Reject when", "Adopt instead"):
            self.assertIn(heading, self.script)
        self.assertIn("blueprint.generation_boundary", self.script)
        self.assertIn("blueprint.claim_limits", self.script)
        self.assertIn("Planned · decision only · no observed evidence", self.script)
        page_text = " ".join(self.parser.text)
        self.assertIn("proven native references", page_text)
        self.assertIn("non-generative", page_text)
        self.assertIn("toy-only", page_text)
        for contradictory in (
            "One measured native reference.",
            "No observed evidence for planned blueprints.",
            "The representation-learning path is decision-only, non-generative, and has no runtime or performance result.",
        ):
            self.assertNotIn(contradictory, page_text)

    def test_evidence_separates_tests_and_smoke_with_exact_source_links(self) -> None:
        page_text = " ".join(self.parser.text)
        for heading in ("Repository tests", "Native reference tests", "Smoke timings"):
            self.assertIn(heading, page_text)
        self.assertIn("87", page_text)
        self.assertIn("50", page_text)
        self.assertIn("mechanics", page_text)
        self.assertIn("not model quality", page_text)
        self.assertIn("evidence.evidence_document_commit", self.script)
        self.assertNotIn(
            "${evidence.benchmark_source_commit}/${evidence.document}", self.script
        )
        self.assertIn("evidence.document", self.script)
        self.assertIn("https://github.com/kevincouton/composable-slm-kit/blob/", self.script)
        self.assertIn("The four planned blueprints have no observed evidence", page_text)

    def test_incoming_seo_and_llms_match_native_single_page_architecture(self) -> None:
        meta = {
            attrs.get("property", attrs.get("name")): attrs.get("content")
            for tag, attrs in self.parser.tags if tag == "meta"
        }
        self.assertEqual(meta.get("og:site_name"), "composable-slm-kit")
        self.assertEqual(
            meta.get("og:image"),
            "https://opengraph.githubassets.com/1/kevincouton/composable-slm-kit",
        )
        alternate = [
            attrs for tag, attrs in self.parser.tags
            if tag == "link" and attrs.get("rel") == "alternate"
        ]
        self.assertEqual(len(alternate), 1)
        self.assertEqual(alternate[0].get("href"), "./llms.txt")

        blocks = re.findall(
            r'<script type="application/ld\+json">(.*?)</script>',
            self.html,
            flags=re.DOTALL,
        )
        payloads = [json.loads(block) for block in blocks]
        sources = [item for item in payloads if item.get("@type") == "SoftwareSourceCode"]
        self.assertEqual(len(sources), 1)
        languages = {item["name"] for item in sources[0]["programmingLanguage"]}
        self.assertEqual(languages, {"Rust", "Python"})
        self.assertEqual(len(payloads), 1)
        self.assertNotIn("FAQPage", {item.get("@type") for item in payloads})
        self.assertIn("six small-language-model blueprints", sources[0]["description"])
        self.assertIn("JEPA", sources[0]["keywords"])
        self.assertNotIn("PyTorch", json.dumps(payloads))

        llms = (ROOT / "docs/llms.txt").read_text(encoding="utf-8")
        self.assertIn("Rust + Candle", llms)
        self.assertIn("six", llms.lower())
        for blueprint in (
            "scratch-toy-dialog", "sft-existing-slm", "domain-lora",
            "preference-dpo", "logit-distillation", "jepa-encoder",
        ):
            self.assertIn(blueprint, llms)
        self.assertNotIn("CPU PyTorch reference", llms)
        for superseded_page in (
            "problem-discovery.html", "composable-seams.html",
            "evaluation-and-reproducibility.html", "reference.html", "evidence.html",
        ):
            self.assertNotIn(superseded_page, llms)

    def test_no_remote_assets_nested_cards_or_animation_dependency(self) -> None:
        for tag, attrs in self.parser.tags:
            if tag in ("script", "img", "iframe", "video", "audio"):
                self.assertNotIn("src", attrs)
            if tag == "link" and attrs.get("rel") == "stylesheet":
                self.fail("external or separate stylesheets are not allowed")
        self.assertNotIn("@import", self.html)
        self.assertNotIn("linear-gradient", self.html)
        self.assertNotIn("@keyframes", self.html)
        self.assertNotIn("blueprint-card blueprint-card", self.html)
        self.assertNotIn("requestAnimationFrame", self.script)

    def test_local_links_resolve_and_support_files_are_valid(self) -> None:
        for tag, attrs in self.parser.tags:
            target = attrs.get("href" if tag in ("a", "link") else "src")
            if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            path = urlsplit(target).path
            resolved = (self.path.parent / path).resolve()
            self.assertTrue(resolved.is_file(), f"broken local link: {target}")
        self.assertEqual((ROOT / "docs/.nojekyll").read_bytes(), b"")
        robots = (ROOT / "docs/robots.txt").read_text(encoding="utf-8")
        self.assertIn("User-agent: *", robots)
        self.assertIn("Allow: /", robots)
        self.assertIn(
            "Sitemap: https://kevincouton.github.io/composable-slm-kit/sitemap.xml",
            robots,
        )
        sitemap = ET.parse(ROOT / "docs/sitemap.xml").getroot()
        location = sitemap.find("{http://www.sitemaps.org/schemas/sitemap/0.9}url/{http://www.sitemaps.org/schemas/sitemap/0.9}loc")
        self.assertIsNotNone(location)
        self.assertEqual(location.text, "https://kevincouton.github.io/composable-slm-kit/")

    def test_noscript_removes_false_loading_state(self) -> None:
        loading = self.attributes("p", "loading-status")
        self.assertIn("requires-js", loading.get("class", "").split())
        noscript = re.search(r"<noscript>(.*?)</noscript>", self.html, flags=re.DOTALL)
        self.assertIsNotNone(noscript)
        self.assertIn(".requires-js { display: none !important; }", noscript.group(1))

    def test_retry_focus_moves_through_loading_success_and_failure_states(self) -> None:
        self.assertEqual(self.attributes("p", "loading-status").get("tabindex"), "-1")
        self.assertEqual(self.attributes("p", "result-count").get("tabindex"), "-1")
        self.assertIn("async function loadData(event)", self.script)
        self.assertIn('const retryInitiated = event?.type === "click";', self.script)
        loading_visible = self.script.index("loadingStatus.hidden = false")
        loading_focus = self.script.index("loadingStatus.focus()")
        error_hidden = self.script.index("loadError.hidden = true")
        self.assertLess(loading_visible, loading_focus)
        self.assertLess(loading_focus, error_hidden)
        success_focus = self.script.index('byId("result-count").focus()')
        self.assertLess(success_focus, self.script.index("} finally {"))
        error_visible = self.script.index("loadError.hidden = false")
        retry_focus = self.script.index("retry.focus()")
        self.assertLess(error_visible, retry_focus)
        self.assertIn("loadData();", self.script)

    def test_all_static_perf_links_use_the_observed_commit(self) -> None:
        evidence_links = [
            attrs.get("href", "") for tag, attrs in self.parser.tags
            if tag == "a" and attrs.get("href", "").endswith("/PERF.md")
        ]
        self.assertGreaterEqual(len(evidence_links), 4)
        self.assertEqual(len(set(evidence_links)), 1)
        for link in evidence_links:
            self.assertIn(f"/blob/{COMMIT}/", link)
            self.assertNotIn("/blob/main/", link)

    def test_evidence_table_region_is_keyboard_focusable_and_labeled(self) -> None:
        region = self.attributes("div", "evidence-table")
        self.assertEqual(region.get("tabindex"), "0")
        self.assertEqual(region.get("role"), "region")
        self.assertIn("smoke", region.get("aria-label", "").lower())
        self.assertIn(":focus-visible", self.html)

    def test_status_badges_shrink_and_wrap_on_narrow_screens(self) -> None:
        badge = re.search(r"\.status-badge\s*\{([^}]*)\}", self.html)
        heading = re.search(r"\.card-top h3\s*\{([^}]*)\}", self.html)
        self.assertIsNotNone(badge)
        self.assertIsNotNone(heading)
        self.assertIn("flex: 0 1 auto", badge.group(1))
        self.assertIn("min-width: 0", badge.group(1))
        self.assertIn("max-width: 100%", badge.group(1))
        self.assertIn("overflow-wrap: anywhere", badge.group(1))
        self.assertIn("min-width: 0", heading.group(1))
        self.assertIn("overflow-wrap: anywhere", heading.group(1))

    def test_inline_javascript_syntax_with_installed_node(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is not installed")
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "site.js"
            script.write_text(self.script, encoding="utf-8")
            result = subprocess.run(
                [node, "--check", str(script)], capture_output=True, text=True, check=False
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def run_javascript(self, expression: str) -> object:
        node = shutil.which("node")
        if node is None:
            self.skipTest("Node.js is not installed")
        result = subprocess.run(
            [node],
            input=self.script + f"\nconsole.log(JSON.stringify({expression}));\n",
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_component_filters_search_layer_pairing_and_empty_result(self) -> None:
        components = [
            {
                "id": "datasets", "package": "datasets", "layer": "data",
                "role": "Load original records", "pairings": ["transformers"],
            },
            {
                "id": "transformers", "package": "transformers", "layer": "model",
                "role": "Load model definitions", "pairings": ["tokenizers"],
            },
        ]
        expression = f"""({{
            query: filterComponents({json.dumps(components)}, 'original', '', '').map(x => x.id),
            layer: filterComponents({json.dumps(components)}, '', 'model', '').map(x => x.id),
            pairing: filterComponents({json.dumps(components)}, '', '', 'tokenizers').map(x => x.id),
            combined: filterComponents({json.dumps(components)}, 'model', 'model', 'tokenizers').map(x => x.id),
            empty: filterComponents({json.dumps(components)}, 'not-present', '', '').map(x => x.id)
        }})"""
        self.assertEqual(
            self.run_javascript(expression),
            {
                "query": ["datasets"], "layer": ["transformers"],
                "pairing": ["transformers"], "combined": ["transformers"], "empty": [],
            },
        )

    def test_jepa_status_and_exact_evidence_url_are_derived_from_data(self) -> None:
        expression = """({
            status: blueprintStatus({id: 'jepa-encoder', implementation_status: 'planned', evidence: null}),
            source: evidenceSourceUrl({
                benchmark_source_commit: '5f70455a5de60ea9e8c96563b2c98c5577b4179e',
                evidence_document_commit: '297e8fe784985ffc281373b052d4a5903da586b6',
                document: 'implementations/jepa-encoder/docs/PERF.md'
            })
        })"""
        self.assertEqual(
            self.run_javascript(expression),
            {
                "status": "Planned · decision only · no observed evidence",
                "source": "https://github.com/kevincouton/composable-slm-kit/blob/297e8fe784985ffc281373b052d4a5903da586b6/implementations/jepa-encoder/docs/PERF.md",
            },
        )


if __name__ == "__main__":
    unittest.main()
