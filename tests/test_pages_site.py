"""Offline contracts for the generated GitHub Pages site in docs/."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from html.parser import HTMLParser


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SITE_URL = "https://kevincouton.github.io/composable-slm-kit/"


def load_generator():
    spec = importlib.util.spec_from_file_location("slm_build_site", ROOT / "scripts" / "build_site.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load scripts/build_site.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[tuple[str, str | None]] = []
        self.ld_blocks: list[str] = []
        self.scripts_src: list[str] = []
        self.stylesheets: list[str] = []
        self._in_ld = False
        self._ld_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = dict(attrs)
        if amap.get("id"):
            self.ids.add(amap["id"] or "")
        if tag == "a" and amap.get("href"):
            self.links.append(("href", amap["href"]))
        if tag == "link":
            rel = amap.get("rel") or ""
            if "stylesheet" in rel:
                self.stylesheets.append(amap.get("href") or "")
        if tag == "script":
            if amap.get("src"):
                self.scripts_src.append(amap["src"] or "")
            if amap.get("type") == "application/ld+json":
                self._in_ld = True
                self._ld_buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_ld:
            self.ld_blocks.append("".join(self._ld_buf))
            self._in_ld = False

    def handle_data(self, data: str) -> None:
        if self._in_ld:
            self._ld_buf.append(data)


def parse_html(text: str) -> PageParser:
    parser = PageParser()
    parser.feed(text)
    return parser


class PagesSiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gen = load_generator()
        cls.outputs = cls.gen.generate_all()

    def test_committed_site_matches_generator_and_has_nojekyll(self) -> None:
        for name, expected in self.outputs.items():
            path = DOCS / name
            self.assertTrue(path.is_file(), f"missing docs/{name}")
            self.assertEqual(
                path.read_text(encoding="utf-8"),
                expected,
                f"docs/{name} is stale; run python scripts/build_site.py",
            )
        self.assertTrue((DOCS / ".nojekyll").exists())

    def test_index_seo_og_and_jsonld(self) -> None:
        html_text = (DOCS / "index.html").read_text(encoding="utf-8")
        parser = parse_html(html_text)
        self.assertIn("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">", html_text)
        self.assertRegex(html_text, r"<title>composable-slm-kit[^<]*</title>")
        self.assertIn('name="description"', html_text)
        self.assertIn(f'rel="canonical" href="{SITE_URL}"', html_text)
        for prop in ("og:title", "og:description", "og:url", "og:type"):
            self.assertIn(f'property="{prop}"', html_text)
        self.assertFalse(parser.stylesheets, "external stylesheets are forbidden")
        self.assertFalse(parser.scripts_src, "external scripts are forbidden")

        payloads = [json.loads(block) for block in parser.ld_blocks]
        self.assertGreaterEqual(len(payloads), 1)
        source_codes = [p for p in payloads if p.get("@type") == "SoftwareSourceCode"]
        self.assertEqual(len(source_codes), 1)
        ssc = source_codes[0]
        self.assertEqual(ssc["name"], "composable-slm-kit")
        self.assertEqual(ssc["codeRepository"], "https://github.com/kevincouton/composable-slm-kit")
        self.assertEqual(ssc["url"], SITE_URL)
        self.assertIn("MIT", ssc["license"])
        self.assertTrue(ssc["programmingLanguage"])
        self.assertTrue(ssc["description"])

    def test_blueprint_statuses_and_key_sections(self) -> None:
        html_text = (DOCS / "index.html").read_text(encoding="utf-8")
        for section in ("quickstart", "blueprints", "decision-guide", "catalog", "pipeline", "limitations", "development"):
            self.assertIn(f'id="{section}"', html_text)
        archetypes = json.loads((ROOT / "blueprints/archetypes.json").read_text(encoding="utf-8"))["archetypes"]
        manifest = {
            m["archetype"]: m["status"]
            for m in json.loads((ROOT / "implementations/manifest.json").read_text(encoding="utf-8"))["implementations"]
        }
        proven_count = 0
        for bp in archetypes:
            bid = bp["id"]
            self.assertIn(f'id="bp-{bid}"', html_text)
            if manifest[bid] == "proven":
                proven_count += 1
                card = html_text.split(f'id="bp-{bid}"', 1)[1].split("</article>", 1)[0]
                self.assertIn("status proven", card)
            else:
                self.assertIn("planned", bp["implementation_status"])
        self.assertEqual(proven_count, 1, "site must not imply unbuilt blueprints are proven")
        self.assertIn("implementation not available", html_text)
        self.assertIn("Mechanics, not model quality", html_text)

    def test_all_local_links_and_fragments_resolve(self) -> None:
        generated_html = {name: parse_html(text) for name, text in self.outputs.items() if name.endswith(".html")}
        errors: list[str] = []
        for name, parser in generated_html.items():
            for kind, target in parser.links:
                assert target is not None
                if target.startswith(("https://", "http://", "mailto:", "data:")):
                    continue
                path_part, sep, fragment = target.partition("#")
                if not path_part:
                    resolved = name
                else:
                    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), path_part))
                    if resolved in ("", "."):
                        resolved = "index.html"
                    elif resolved.endswith("/"):
                        resolved += "index.html"
                if resolved not in self.outputs:
                    errors.append(f"{name}: {target} -> missing local file {resolved}")
                    continue
                target_parser = generated_html.get(resolved)
                if target_parser is not None and fragment and fragment not in target_parser.ids:
                    errors.append(f"{name}: {target} -> missing fragment #{fragment} in {resolved}")
        self.assertEqual(errors, [])

    def test_sitemap_and_robots(self) -> None:
        sitemap = ET.parse(DOCS / "sitemap.xml")
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        locs = {el.text for el in sitemap.findall(".//sm:loc", ns)}
        self.assertIn(SITE_URL, locs)
        self.assertIn(SITE_URL + "problem-discovery.html", locs)
        self.assertEqual(len(locs), 6)
        robots = (DOCS / "robots.txt").read_text(encoding="utf-8")
        self.assertIn("User-agent: *", robots)
        self.assertIn(f"Sitemap: {SITE_URL}sitemap.xml", robots)

    def test_inline_javascript_parses_with_node_if_available(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        html_text = (DOCS / "index.html").read_text(encoding="utf-8")
        scripts = re.findall(r"<script>(.*?)</script>", html_text, flags=re.DOTALL)
        self.assertTrue(scripts)
        with tempfile.TemporaryDirectory() as tmp:
            js_file = Path(tmp) / "inline.js"
            js_file.write_text("\n".join(scripts), encoding="utf-8")
            result = subprocess.run(
                [node, "--check", str(js_file)],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
