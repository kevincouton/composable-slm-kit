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
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET

from tools import generate_site


ROOT = Path(__file__).resolve().parents[1]
COMMIT = "f2ae1241a77feb9552f008bdde0205b69a4cdda7"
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
                "| Canonical run median | 2.58 s | ≤5 s | pass |\n", ""
            ),
            "malformed measurement": VALID_PERF.replace(
                "| Release binary | 4,928,120 bytes", "| Release binary | many bytes"
            ),
            "malformed comma grouping": VALID_PERF.replace(
                "4,928,120 bytes", "4,89,4,256 bytes"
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
        static_html = re.sub(
            r"<script(?:\s[^>]*)?>.*?</script>", "", self.html, flags=re.DOTALL
        )
        self.assertNotIn("jepa-encoder", static_html)

    def test_evidence_separates_tests_and_smoke_with_exact_source_links(self) -> None:
        page_text = " ".join(self.parser.text)
        for heading in ("Repository tests", "Native reference tests", "Smoke timings"):
            self.assertIn(heading, page_text)
        self.assertIn("87", page_text)
        self.assertIn("50", page_text)
        self.assertIn("mechanics", page_text)
        self.assertIn("not model quality", page_text)
        self.assertIn("evidence.benchmark_source_commit", self.script)
        self.assertIn("evidence.document", self.script)
        self.assertIn("https://github.com/kevincouton/composable-slm-kit/blob/", self.script)
        self.assertIn("No observed evidence for planned blueprints", page_text)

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
                benchmark_source_commit: 'f2ae1241a77feb9552f008bdde0205b69a4cdda7',
                document: 'implementations/scratch-toy-dialog/docs/PERF.md'
            })
        })"""
        self.assertEqual(
            self.run_javascript(expression),
            {
                "status": "Planned · decision only · no observed evidence",
                "source": "https://github.com/kevincouton/composable-slm-kit/blob/f2ae1241a77feb9552f008bdde0205b69a4cdda7/implementations/scratch-toy-dialog/docs/PERF.md",
            },
        )


if __name__ == "__main__":
    unittest.main()
