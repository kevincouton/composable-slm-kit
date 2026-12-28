"""Deterministic Pages data joins and strict PERF evidence contracts."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest

from tools import generate_site


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "8c1b613449531d912c27053d2cb0d81f78bc9ad5"
BINARY_SHA256 = "481e994ad8c356bd31a424a534ae240443ee20c763635e119ddba4280fb62ce9"
VALID_PERF = f"""# Observed evidence

Date: 2026-12-28. Toy mechanics only.
Inline decoy commit `{"a" * 40}` and binary `{"b" * 64}` are not labels.
- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.
- **Release binary SHA-256:** `{BINARY_SHA256}`.

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 3.03 s | ≤5 s | pass |
| Four-token generation median | 0.065 s | ≤0.100 s | pass |
| Worst canonical-run RSS | 16.77 MiB | ≤64 MiB | pass |
| Release binary | 4,894,256 bytes (4.67 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 2,726 | ≤1,000 | **miss** |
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
        self.assertEqual(evidence["benchmark_source_commit"], COMMIT)
        self.assertEqual(evidence["release_binary_sha256"], BINARY_SHA256)
        self.assertEqual(evidence["recorded_date"], "2026-12-28")
        self.assertEqual(
            evidence["document"],
            "implementations/scratch-toy-dialog/docs/PERF.md",
        )
        self.assertEqual(
            evidence["measurements"],
            {
                "canonical_run_median_seconds": 3.03,
                "four_token_generation_median_seconds": 0.065,
                "worst_canonical_run_rss_mib": 16.77,
                "release_binary_bytes": 4894256,
                "direct_runtime_crates": 5,
                "non_test_rust_loc": 2726,
            },
        )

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
        self.assertEqual(len(planned), 5)
        self.assertIn("jepa-encoder", {blueprint["id"] for blueprint in planned})
        for blueprint in planned:
            self.assertEqual(blueprint["implementation"]["status"], "planned")
            self.assertIsNone(blueprint["evidence"])

    def test_missing_malformed_or_duplicate_evidence_is_rejected(self) -> None:
        cases = {
            "missing commit": VALID_PERF.replace(
                f"- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.\n", ""
            ),
            "short commit": VALID_PERF.replace(COMMIT, COMMIT[:39]),
            "duplicate commit": VALID_PERF.replace(
                "- **Release binary SHA-256:**",
                f"- **Benchmark source commit:** `{COMMIT}`\n- **Release binary SHA-256:**",
            ),
            "invalid binary": VALID_PERF.replace(BINARY_SHA256, "z" * 64),
            "missing measurement": VALID_PERF.replace(
                "| Canonical run median | 3.03 s | ≤5 s | pass |\n", ""
            ),
            "malformed measurement": VALID_PERF.replace(
                "| Release binary | 4,894,256 bytes", "| Release binary | many bytes"
            ),
            "malformed comma grouping": VALID_PERF.replace(
                "4,894,256 bytes", "4,89,4,256 bytes"
            ),
        }
        for name, perf in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                make_repository(root, perf)
                with self.assertRaises(ValueError):
                    generate_site.build_data(root)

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


if __name__ == "__main__":
    unittest.main()
