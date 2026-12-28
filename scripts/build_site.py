#!/usr/bin/env python3
"""Build the composable-slm-kit GitHub Pages site from repository sources.

Standard library only. Deterministic output: running this script twice on the
same checkout produces byte-identical files. Served by legacy GitHub Pages from
the `main` branch `/docs` directory (no Jekyll via `.nojekyll`).

Usage:
    python scripts/build_site.py          # write docs/ site artifacts
    python scripts/build_site.py --check  # verify committed output is up to date
"""

from __future__ import annotations

import argparse
import html
import json
import posixpath
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

REPO_URL = "https://github.com/kevincouton/composable-slm-kit"
SITE_URL = "https://kevincouton.github.io/composable-slm-kit/"
REPO_REF = "main"
LICENSE_SPDX = "MIT"
LICENSE_URL = "https://opensource.org/licenses/MIT"
DESCRIPTION = (
    "Decide which small language model to build, compose the minimal open-source "
    "stack, and start from a verified end-to-end reference pipeline."
)
AUTHOR_URL = "https://github.com/kevincouton"

# Repository-relative Markdown files rendered as HTML pages on this site.
MD_TO_HTML = {
    "README.md": "index.html",
    "docs/problem-discovery.md": "problem-discovery.html",
    "docs/composable-seams.md": "composable-seams.html",
    "docs/evaluation-and-reproducibility.md": "evaluation-and-reproducibility.html",
    "implementations/scratch-toy-dialog/README.md": "reference.html",
    "implementations/scratch-toy-dialog/docs/PERF.md": "evidence.html",
}

GUIDE_PAGES = [
    {
        "source": "docs/problem-discovery.md",
        "output": "problem-discovery.html",
        "label": "Decision guide",
        "blurb": "When to adopt instead of train, which stage fits, and binding constraints.",
    },
    {
        "source": "docs/composable-seams.md",
        "output": "composable-seams.html",
        "label": "Composable seams & contracts",
        "blurb": "Layer boundary questions, JSONL schemas, tokenizer fingerprints, and lineage.",
    },
    {
        "source": "docs/evaluation-and-reproducibility.md",
        "output": "evaluation-and-reproducibility.html",
        "label": "Evaluation & reproducibility",
        "blurb": "Token-weighted loss, offline socket guards, and what smoke runs actually prove.",
    },
    {
        "source": "implementations/scratch-toy-dialog/README.md",
        "output": "reference.html",
        "label": "Reference setup & CLI",
        "blurb": "Install pinned CPU dependencies and run pretrain, SFT, evaluate, and generate.",
    },
    {
        "source": "implementations/scratch-toy-dialog/docs/PERF.md",
        "output": "evidence.html",
        "label": "Observed smoke evidence",
        "blurb": "Recorded environment, exact commands, runtimes, and toy-fixture metrics.",
    },
]

TOPICS = [
    "composable", "education", "fine-tuning", "llm", "machine-learning",
    "pretraining", "pytorch", "slm", "small-language-models", "tokenizers",
]


def esc(text: str) -> str:
    return html.escape(str(text), quote=False)


def esc_attr(text: str) -> str:
    return html.escape(str(text), quote=True)


def slugify(text: str) -> str:
    plain = re.sub(r"<[^>]+>", "", text)
    plain = re.sub(r"[`*_]", "", plain).strip().lower()
    plain = re.sub(r"[^\w\s-]", "", plain, flags=re.UNICODE)
    return re.sub(r"[\s-]+", "-", plain).strip("-")


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def read_json(rel: str) -> Any:
    return json.loads(read(rel))


def readme_section(markdown_text: str, heading: str) -> str:
    match = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)",
        markdown_text,
        flags=re.MULTILINE | re.DOTALL,
    )
    if not match:
        raise RuntimeError(f"README section not found: {heading}")
    return match.group(1).strip()


def must_search(pattern: str, text: str) -> str:
    match = re.search(pattern, text, flags=re.MULTILINE)
    if not match:
        raise RuntimeError(f"Expected evidence label missing: {pattern}")
    return match.group(1)


# ---------------------------------------------------------------------------
# Lightweight, self-contained Markdown rendering (headings, tables, lists, code)
# ---------------------------------------------------------------------------

def resolve_href(target: str, base_dir: str) -> str:
    target = target.split(maxsplit=1)[0].strip("<>")
    if target.startswith(("https://", "http://", "mailto:")):
        return target
    if target.startswith("#"):
        return target
    path_part, sep, fragment = target.partition("#")
    resolved = posixpath.normpath(posixpath.join(base_dir, path_part)) if path_part else ""
    suffix = f"#{fragment}" if sep and fragment else ""
    if resolved in MD_TO_HTML:
        page = MD_TO_HTML[resolved]
        return ("./" if page == "index.html" else page) + suffix
    if resolved.endswith(".md") or resolved.endswith((".json", ".txt", ".sh", ".py", ".toml")) or resolved in ("LICENSE", "NOTICE"):
        return f"{REPO_URL}/blob/{REPO_REF}/{resolved}{suffix}"
    return f"{REPO_URL}/tree/{REPO_REF}/{resolved}{suffix}"


def inline_md(text: str, base_dir: str) -> str:
    codes: list[str] = []

    def stash_code(match: re.Match[str]) -> str:
        codes.append(f"<code>{esc(match.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    work = re.sub(r"`([^`]+)`", stash_code, text)
    work = esc(work)
    work = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<a href="\1">\1</a>', work)

    def link_repl(match: re.Match[str]) -> str:
        label, target = match.group(1), html.unescape(match.group(2))
        return f'<a href="{esc_attr(resolve_href(target, base_dir))}">{label}</a>'

    work = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link_repl, work)
    work = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", work)
    work = re.sub(r"\*([^*\n]+)\*", r"<em>\1</em>", work)

    def restore(match: re.Match[str]) -> str:
        return codes[int(match.group(1))]

    return re.sub(r"\x00(\d+)\x00", restore, work)


def highlight_code(code: str, lang: str) -> str:
    """Escape code and apply conservative, language-appropriate token colors."""
    if lang in ("sh", "bash", "shell"):
        pattern = re.compile(
            r"(?P<comment>#[^\n]*)|(?P<string>\"(?:[^\"\\]|\\.)*\"|'[^']*')|"
            r"(?P<var>\$\{[^}]+\}|\$[A-Za-z_]+)|(?P<num>\b\d+(?:\.\d+)?\b)"
        )
        classes = {"comment": "tok-c", "string": "tok-s", "var": "tok-v", "num": "tok-n"}
    elif lang == "json":
        pattern = re.compile(
            r'(?P<key>"(?:[^"\\]|\\.)*")(?=\s*:)|(?P<string>"(?:[^"\\]|\\.)*")|'
            r"(?P<num>\b-?\d+(?:\.\d+)?\b)|(?P<kw>\btrue\b|\bfalse\b|\bnull\b)"
        )
        classes = {"key": "tok-k", "string": "tok-s", "num": "tok-n", "kw": "tok-v"}
    else:
        return esc(code)

    out: list[str] = []
    pos = 0
    for match in pattern.finditer(code):
        out.append(esc(code[pos:match.start()]))
        kind = match.lastgroup or ""
        out.append(f'<span class="{classes[kind]}">{esc(match.group(0))}</span>')
        pos = match.end()
    out.append(esc(code[pos:]))
    return "".join(out)


def code_block(code: str, lang: str, label: str | None = None, copyable: bool = False) -> str:
    title = label or lang or "code"
    btn = (
        '<button type="button" class="copy-btn" data-copy>Copy</button>'
        if copyable
        else ""
    )
    highlighted = highlight_code(code.rstrip("\n"), lang)
    return (
        '<div class="codeblock">'
        f'<div class="codebar"><span>{esc(title)}</span>{btn}</div>'
        f'<pre><code>{highlighted}</code></pre>'
        "</div>"
    )


def is_table_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$", line))


def split_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [cell.strip() for cell in stripped.split("|")]


def markdown_to_html(md: str, source_rel: str, copy_blocks: bool = False) -> str:
    base_dir = posixpath.dirname(source_rel)
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    def starts_block(idx: int) -> bool:
        line = lines[idx]
        if not line.strip():
            return True
        if line.startswith("```") or re.match(r"^#{1,4}\s+", line):
            return True
        if line.lstrip().startswith("|"):
            return True
        if re.match(r"^[-*]\s+", line) or re.match(r"^\d+\.\s+", line):
            return True
        return False

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        if line.startswith("```"):
            lang = line[3:].strip()
            buf: list[str] = []
            i += 1
            while i < n and not lines[i].startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1  # closing fence
            code = "\n".join(buf)
            label = {"sh": "shell", "json": "json", "text": "pipeline"}.get(lang, lang or "code")
            out.append(code_block(code, lang, label=label, copyable=copy_blocks or lang in ("sh", "bash")))
            continue

        heading = re.match(r"^(#{1,4})\s+(.*)$", line)
        if heading:
            level = min(len(heading.group(1)), 4)
            text = inline_md(heading.group(2).strip(), base_dir)
            hid = slugify(heading.group(2))
            out.append(f'<h{level} id="{esc_attr(hid)}">{text}</h{level}>')
            i += 1
            continue

        if line.lstrip().startswith("|") and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].lstrip().startswith("|"):
                rows.append(split_row(lines[i]))
                i += 1
            thead = "".join(f"<th>{inline_md(c, base_dir)}</th>" for c in headers)
            tbody_rows = []
            for row in rows:
                cells = "".join(f"<td>{inline_md(c, base_dir)}</td>" for c in row)
                tbody_rows.append(f"<tr>{cells}</tr>")
            out.append(
                '<div class="table-wrap"><table>'
                f"<thead><tr>{thead}</tr></thead>"
                f"<tbody>{''.join(tbody_rows)}</tbody></table></div>"
            )
            continue

        ul_match = re.match(r"^[-*]\s+(.*)$", line)
        ol_match = re.match(r"^\d+\.\s+(.*)$", line)
        if ul_match or ol_match:
            tag = "ul" if ul_match else "ol"
            pattern = r"^[-*]\s+(.*)$" if tag == "ul" else r"^\d+\.\s+(.*)$"
            items: list[str] = []
            while i < n:
                m = re.match(pattern, lines[i])
                if m:
                    items.append(m.group(1).strip())
                    i += 1
                elif lines[i].startswith(("  ", "\t")) and lines[i].strip() and not starts_block(i):
                    items[-1] += " " + lines[i].strip()
                    i += 1
                else:
                    break
            lis = "".join(f"<li>{inline_md(item, base_dir)}</li>" for item in items)
            out.append(f"<{tag}>{lis}</{tag}>")
            continue

        para: list[str] = [line.strip()]
        i += 1
        while i < n and not starts_block(i):
            para.append(lines[i].strip())
            i += 1
        out.append(f"<p>{inline_md(' '.join(para), base_dir)}</p>")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Page chrome (CSS + small progressive-enhancement JS, zero external assets)
# ---------------------------------------------------------------------------

CSS = """
:root {
  --bg: #0d1117; --panel: #161b22; --panel2: #1c2129; --border: #2d333b;
  --text: #e6edf3; --dim: #9da7b3; --accent: #d29922; --accent2: #58a6ff;
  --chip: #21262d; --green: #3fb950; --red: #f85149; --purple: #bc8cff;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 74px; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.65 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent2); text-decoration: none; }
a:hover { text-decoration: underline; }
:focus-visible { outline: 2px solid var(--accent2); outline-offset: 2px; border-radius: 4px; }
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
code { font-size: 0.92em; }
p code, li code, td code, .card code { background: var(--chip); padding: 1px 5px; border-radius: 4px; }
.skip { position: absolute; left: -9999px; top: 0; background: var(--accent); color: #0d1117; padding: 8px 14px; z-index: 50; font-weight: 600; }
.skip:focus { left: 12px; top: 8px; }
.wrap { max-width: 1120px; margin: 0 auto; padding: 0 20px; }

.topbar { border-bottom: 1px solid var(--border); background: rgba(13,17,23,.95); }
.topbar .wrap { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; padding-top: 10px; padding-bottom: 10px; font-size: 13px; }
.topbar a { color: var(--dim); }
.topbar a:hover { color: var(--text); text-decoration: none; }
.topbar .crumb strong { color: var(--text); font-weight: 600; }

header.hero { padding: 46px 0 28px; background: radial-gradient(900px 360px at 18% -20%, rgba(210,153,34,.13), transparent 70%), radial-gradient(700px 320px at 88% 0%, rgba(88,166,255,.09), transparent 70%); border-bottom: 1px solid var(--border); }
.eyebrow { font-size: 12px; letter-spacing: .1em; text-transform: uppercase; color: var(--accent); font-weight: 700; margin: 0 0 10px; }
h1 { font-size: 40px; line-height: 1.15; margin: 0 0 14px; letter-spacing: -0.025em; }
h1 code { color: var(--accent); background: none; padding: 0; font-size: 1em; }
.tagline { color: var(--dim); font-size: 18px; line-height: 1.6; margin: 0 0 20px; max-width: 820px; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 24px; }
.badge { display: inline-block; font-size: 12px; border-radius: 999px; padding: 3px 11px; background: var(--chip); border: 1px solid var(--border); color: var(--dim); font-weight: 500; }
.badge.accent { color: var(--accent); border-color: rgba(210,153,34,.45); }
.badge.green { color: var(--green); border-color: rgba(63,185,80,.4); }
.badge.planned { color: var(--dim); }
.actions { display: flex; flex-wrap: wrap; gap: 10px; }
.btn { display: inline-block; padding: 10px 18px; border-radius: 8px; font-weight: 600; font-size: 14px; border: 1px solid var(--border); background: var(--panel); color: var(--text); }
.btn.primary { background: var(--accent); border-color: var(--accent); color: #0d1117; }
.btn:hover { text-decoration: none; filter: brightness(1.12); }
.flow-strip { margin-top: 26px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; color: var(--dim); background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 11px 14px; overflow-x: auto; white-space: nowrap; }
.flow-strip b { color: var(--accent); font-weight: 600; }

nav.topnav { position: sticky; top: 0; z-index: 20; background: rgba(13,17,23,.94); backdrop-filter: blur(8px); border-bottom: 1px solid var(--border); }
nav.topnav .wrap { display: flex; gap: 20px; overflow-x: auto; white-space: nowrap; padding-top: 11px; padding-bottom: 11px; font-size: 13.5px; scrollbar-width: thin; }
nav.topnav a { color: var(--dim); }
nav.topnav a:hover { color: var(--text); text-decoration: none; }
nav.topnav a.docs-link { color: var(--accent2); margin-left: auto; }

main { padding: 12px 0 64px; }
section { padding-top: 30px; }
h2 { font-size: 24px; margin: 0 0 6px; letter-spacing: -0.01em; }
h3 { font-size: 16.5px; margin: 0 0 8px; }
.sub { color: var(--dim); font-size: 14px; margin: 0 0 18px; max-width: 860px; }
.section-head { margin-bottom: 16px; }

.grid { display: grid; gap: 14px; }
.g2 { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.g3 { grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); }
.card { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
.card h3 { overflow-wrap: anywhere; }
.card p { color: var(--dim); margin: 6px 0 0; font-size: 14px; }
.card.planned-card { border-style: dashed; }
.bp-head { display: flex; align-items: flex-start; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
.status { display: inline-block; font-size: 11.5px; font-weight: 600; border-radius: 999px; padding: 2px 9px; white-space: nowrap; border: 1px solid var(--border); }
.status.proven { color: var(--green); border-color: rgba(63,185,80,.45); background: rgba(63,185,80,.08); }
.status.plan { color: var(--dim); background: var(--chip); }
.pill-row { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.pill { font-size: 11.5px; border-radius: 999px; padding: 1px 8px; background: var(--chip); border: 1px solid var(--border); color: var(--dim); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.pill.layer { color: var(--accent2); }

.lbl { font-size: 11px; text-transform: uppercase; letter-spacing: .06em; color: var(--dim); margin: 14px 0 4px; font-weight: 600; }
ul.choose, ul.reject { margin: 4px 0; padding-left: 0; list-style: none; font-size: 13.5px; }
ul.choose li, ul.reject li { margin: 4px 0; padding-left: 22px; position: relative; color: var(--text); }
ul.choose li::before { content: "\\2713"; position: absolute; left: 2px; color: var(--green); font-weight: 700; }
ul.reject li::before { content: "\\2717"; position: absolute; left: 2px; color: var(--red); font-weight: 700; }
.adopt { background: var(--bg); border-left: 3px solid var(--accent); border-radius: 6px; padding: 9px 12px; font-size: 13px; color: var(--dim); margin-top: 12px; }
.adopt strong { color: var(--accent); }

details { background: rgba(13,17,23,.45); border: 1px solid var(--border); border-radius: 8px; margin-top: 12px; padding: 9px 12px; }
summary { cursor: pointer; font-weight: 600; font-size: 13.5px; color: var(--accent2); }
details[open] summary { margin-bottom: 6px; }

.banner { border: 1px solid rgba(63,185,80,.35); background: var(--panel); border-left: 3px solid var(--green); border-radius: 8px; padding: 12px 16px; font-size: 14px; color: var(--dim); margin: 14px 0; }
.banner.warn { border-color: rgba(210,153,34,.4); border-left-color: var(--accent); }
.banner strong { color: var(--text); }

.codeblock { background: #0b0f14; border: 1px solid var(--border); border-radius: 10px; margin: 14px 0; overflow: hidden; }
.codebar { display: flex; justify-content: space-between; align-items: center; padding: 6px 12px; background: var(--panel); border-bottom: 1px solid var(--border); font-size: 11.5px; color: var(--dim); text-transform: uppercase; letter-spacing: .06em; }
.copy-btn { background: var(--chip); color: var(--dim); border: 1px solid var(--border); border-radius: 5px; font-size: 11px; padding: 2px 8px; cursor: pointer; text-transform: none; letter-spacing: 0; }
.copy-btn:hover { color: var(--text); border-color: var(--accent2); }
pre { margin: 0; padding: 14px 16px; overflow-x: auto; font-size: 13px; line-height: 1.6; color: var(--text); }
.codeblock pre code { background: none; padding: 0; }
.tok-c { color: #8b949e; font-style: italic; }
.tok-s { color: #a5d6ff; }
.tok-k { color: #79c0ff; }
.tok-n { color: #d29922; }
.tok-v { color: #d2a8ff; }

.table-wrap { overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; margin: 12px 0 18px; }
table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
th, td { padding: 10px 13px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
th { background: var(--panel2); color: var(--text); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
td { color: var(--dim); }
td strong { color: var(--text); }

.controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 16px; }
.field { display: flex; flex-direction: column; gap: 5px; }
.field.grow { flex: 1 1 240px; }
.field label { font-size: 12px; color: var(--dim); font-weight: 600; }
input[type="search"], select { background: var(--bg); border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 9px 12px; font-size: 14px; width: 100%; }
.count { font-size: 13px; color: var(--dim); margin: 0 0 12px 2px; }
.empty { display: none; background: var(--panel); border: 1px dashed var(--border); border-radius: 10px; padding: 20px; text-align: center; color: var(--dim); }

.flow { display: flex; flex-wrap: wrap; align-items: stretch; gap: 8px; margin: 16px 0; }
.flow .step { flex: 1 1 150px; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }
.flow .step b { display: block; color: var(--accent); font-size: 13.5px; margin-bottom: 4px; }
.flow .step span { font-size: 12.5px; color: var(--dim); display: block; }
.metric { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
.metric .num { font-size: 24px; font-weight: 700; color: var(--accent); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.metric .cap { font-size: 12.5px; color: var(--dim); margin-top: 3px; }

.prose { max-width: 880px; padding-top: 28px; }
.prose h2 { font-size: 22px; margin-top: 34px; padding-top: 10px; }
.prose h3 { font-size: 17px; margin-top: 24px; color: var(--text); }
.prose p, .prose li { color: #c9d1d9; }
.prose ul, .prose ol { padding-left: 24px; }
.prose li { margin: 6px 0; }
.prose h1 { font-size: 32px; }
.related { display: flex; flex-wrap: wrap; gap: 10px; margin: 22px 0 4px; }
.page-hero { padding: 30px 0 22px; border-bottom: 1px solid var(--border); background: var(--panel); }
.page-hero h1 { font-size: 32px; margin-bottom: 8px; }
.page-hero p { color: var(--dim); margin: 0; max-width: 780px; }

footer.site { border-top: 1px solid var(--border); padding: 28px 0 44px; color: var(--dim); font-size: 13.5px; }
footer.site .links { display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 10px; }
footer.site p { margin: 6px 0; }

@media (max-width: 640px) {
  h1 { font-size: 30px; }
  header.hero { padding: 32px 0 22px; }
  h2 { font-size: 21px; }
  .g2, .g3 { grid-template-columns: 1fr; }
  .card { padding: 15px; }
  .btn { width: 100%; text-align: center; }
  .actions { flex-direction: column; }
}
"""

JS = """
(function () {
  document.addEventListener('click', function (ev) {
    var btn = ev.target.closest('[data-copy]');
    if (!btn) return;
    var block = btn.closest('.codeblock');
    var code = block && block.querySelector('code');
    if (!code || !navigator.clipboard) return;
    navigator.clipboard.writeText(code.textContent).then(function () {
      var old = btn.textContent;
      btn.textContent = 'Copied';
      setTimeout(function () { btn.textContent = old; }, 1500);
    }).catch(function () {});
  });

  var search = document.getElementById('catalog-q');
  var layer = document.getElementById('catalog-layer');
  if (search && layer) {
    var cards = Array.prototype.slice.call(document.querySelectorAll('.comp-card'));
    var count = document.getElementById('catalog-count');
    var empty = document.getElementById('catalog-empty');
    var apply = function () {
      var q = search.value.trim().toLowerCase();
      var l = layer.value;
      var shown = 0;
      cards.forEach(function (card) {
        var okLayer = !l || card.getAttribute('data-layer') === l;
        var hay = (card.textContent + ' ' + (card.getAttribute('data-pairings') || '')).toLowerCase();
        var okQ = !q || hay.indexOf(q) !== -1;
        var vis = okLayer && okQ;
        card.style.display = vis ? '' : 'none';
        if (vis) shown++;
      });
      count.textContent = 'Showing ' + shown + ' of ' + cards.length + ' catalog components';
      empty.style.display = shown === 0 ? 'block' : 'none';
    };
    search.addEventListener('input', apply);
    layer.addEventListener('change', apply);
    apply();
  }
})();
"""


def json_ld_script(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    json.loads(raw)  # verify serializability and parseability at build time
    return f'<script type="application/ld+json">\n{raw}\n</script>'


FAVICON = (
    "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='14' fill='%230d1117'/%3E%3Cpath d='M14 44V20h8v16h14v8z' "
    "fill='%23d29922'/%3E%3Crect x='40' y='20' width='10' height='24' rx='2' fill='%2358a6ff'/%3E%3C/svg%3E"
)


def head_html(title: str, desc: str, canonical: str, extra_ld: list[dict[str, Any]]) -> str:
    lds = "\n".join(json_ld_script(p) for p in extra_ld)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc_attr(desc)}">
<link rel="canonical" href="{esc_attr(canonical)}">
<link rel="icon" href="{FAVICON}">
<meta property="og:type" content="website">
<meta property="og:site_name" content="composable-slm-kit">
<meta property="og:title" content="{esc_attr(title)}">
<meta property="og:description" content="{esc_attr(desc)}">
<meta property="og:url" content="{esc_attr(canonical)}">
<meta property="og:image" content="https://opengraph.githubassets.com/1/kevincouton/composable-slm-kit">
<meta name="twitter:card" content="summary_large_image">
<link rel="alternate" type="text/plain" href="llms.txt" title="llms.txt">
{lds}
<style>{CSS}</style>
</head>"""


def topbar(rel_prefix: str = "") -> str:
    return f"""<div class="topbar">
  <div class="wrap">
    <div class="crumb"><a href="https://kevincouton.github.io/">&larr; Kevin Couton &middot; Projects</a> &nbsp;/&nbsp; <strong>composable-slm-kit</strong></div>
    <div><a href="{REPO_URL}">GitHub repository</a> &middot; <a href="https://kevincouton.github.io/">kevincouton.github.io</a></div>
  </div>
</div>"""


def footer_html() -> str:
    guides = "".join(
        f'<a href="{g["output"]}">{esc(g["label"])}</a>' for g in GUIDE_PAGES
    )
    return f"""<footer class="site">
  <div class="wrap">
    <div class="links">
      <a href="{REPO_URL}">GitHub: kevincouton/composable-slm-kit</a>
      <a href="{REPO_URL}/blob/main/LICENSE">MIT License</a>
      <a href="{REPO_URL}/blob/main/NOTICE">NOTICE</a>
      <a href="llms.txt">llms.txt</a>
      <a href="sitemap.xml">sitemap.xml</a>
      <a href="https://kevincouton.github.io/">More projects by Kevin Couton &rarr;</a>
    </div>
    <div class="links">{guides}</div>
    <p>Original code and documentation under MIT; bundled synthetic fixtures CC0-dedicated. This site is generated offline from repository README, docs, catalog, and blueprint manifests by <a href="{REPO_URL}/blob/main/scripts/build_site.py"><code>scripts/build_site.py</code></a>. No tracking, no external scripts or fonts.</p>
  </div>
</footer>"""


# ---------------------------------------------------------------------------
# Index sections
# ---------------------------------------------------------------------------

def status_list(items: list[str], cls: str) -> str:
    lis = "".join(f"<li>{esc(x)}</li>" for x in items)
    return f'<ul class="{cls}">{lis}</ul>'


def blueprint_card(bp: dict[str, Any], manifest_status: str) -> str:
    bid = bp["id"]
    implemented = bp["implementation_status"] == "implemented"
    pill = (
        f'<span class="status proven">{esc(bp["implementation_status"])} &middot; {esc(manifest_status)}</span>'
        if implemented
        else f'<span class="status plan">planned &middot; no executable pipeline</span>'
    )
    cls = "card bp-card" if implemented else "card bp-card planned-card"

    layers_html = ""
    for layer, pkgs in sorted(bp["required_layers"].items()):
        chips = "".join(f'<span class="pill">{esc(p)}</span>' for p in pkgs)
        layers_html += (
            f'<div style="margin-top:8px"><span class="pill layer">{esc(layer)}</span> '
            f'<span class="pill-row" style="display:inline-flex">{chips}</span></div>'
        )

    prereqs = status_list(bp["prerequisites"], "choose")
    evals = status_list(bp["evaluation_requirements"], "choose")
    hardware = "".join(f"<li>{esc(h)}</li>" for h in bp["hardware_assumptions"])
    schema_json = code_block(json.dumps(bp["minimum_data_schema"], indent=2, ensure_ascii=False), "json", label="minimum data schema")

    return f"""<article class="{cls}" id="bp-{esc_attr(bid)}">
  <div class="bp-head">
    <h3><a href="{REPO_URL}/blob/main/blueprints/archetypes.json"><code>{esc(bid)}</code></a></h3>
    {pill}
  </div>
  <div class="lbl">When to choose</div>
  {status_list(bp["when_to_choose"], "choose")}
  <div class="lbl">When not to choose</div>
  {status_list(bp["when_not_to_choose"], "reject")}
  <div class="adopt"><strong>Adopt instead:</strong> {esc(bp["adopt_instead"])}</div>
  <details>
    <summary>Stack layers, data schema, prerequisites &amp; evaluation</summary>
    <div class="lbl">Required catalog layers</div>
    {layers_html}
    <div class="lbl">Prerequisites</div>
    {prereqs}
    <div class="lbl">Minimum data schema ({esc(bp["minimum_data_schema"].get("format", "JSONL"))})</div>
    {schema_json}
    <div class="lbl">Evaluation requirements</div>
    {evals}
    <div class="lbl">Hardware assumptions</div>
    <ul class="choose">{hardware}</ul>
  </details>
</article>"""


def build_index(
    readme: str,
    archetypes: list[dict[str, Any]],
    manifest_by_arch: dict[str, dict[str, Any]],
    catalog: dict[str, Any],
    perf: str,
    seams_md: str,
) -> str:
    quick_section = readme_section(readme, "Quick start")
    quick_paras = "\n\n".join(
        p for p in quick_section.split("\n\n") if not p.lstrip().startswith("```")
    )
    quick_block = re.search(r"```sh\n(.*?)```", quick_section, flags=re.DOTALL)
    if not quick_block:
        raise RuntimeError("README quick-start shell block missing")
    quick_commands = quick_block.group(1).strip()

    # Decision map table parsed from README, linked to blueprint cards with status tags.
    decision_md = readme_section(readme, "Decision map")
    decision_lines = [l for l in decision_md.splitlines() if l.strip().startswith("|")]
    decision_headers = split_row(decision_lines[0])
    decision_body_rows: list[str] = []
    for raw_row in decision_lines[2:]:
        cells = split_row(raw_row)
        first_cell = inline_md(cells[0], "README.md")
        for bp_id in re.findall(r"`([^`]+)`", cells[0]):
            if bp_id in {b["id"] for b in archetypes}:
                first_cell = re.sub(
                    rf"<code>{re.escape(esc(bp_id))}</code>",
                    f'<a href="#bp-{esc_attr(bp_id)}"><code>{esc(bp_id)}</code></a>',
                    first_cell,
                    count=1,
                )
        rec_cell = inline_md(cells[1], "README.md")
        for bp_id in re.findall(r"`([^`]+)`", cells[1]):
            status_cls = "proven" if manifest_by_arch[bp_id]["status"] == "proven" else "plan"
            status_txt = "proven" if manifest_by_arch[bp_id]["status"] == "proven" else "planned recipe"
            rec_cell += f' <span class="status {status_cls}">{status_txt}</span>'
        decision_body_rows.append(f"<tr><td>{first_cell}</td><td>{rec_cell}</td></tr>")
    decision_html = (
        '<div class="table-wrap"><table><thead><tr>'
        + "".join(f"<th>{esc(h)}</th>" for h in decision_headers[:2])
        + "</tr></thead><tbody>"
        + "".join(decision_body_rows)
        + "</tbody></table></div>"
    )

    problem_md = read("docs/problem-discovery.md")
    diag_examples = re.search(
        r"## CLI examples.*?```sh\n(.*?)```", problem_md, flags=re.DOTALL
    )
    if not diag_examples:
        raise RuntimeError("problem-discovery CLI examples block missing")

    # Layer boundaries table from composable-seams.md
    layer_table_md = re.search(
        r"## Layer boundaries\n(.*?)(?=\n## )", seams_md, flags=re.DOTALL
    )
    if not layer_table_md:
        raise RuntimeError("Layer boundaries table missing")
    layer_table_html = markdown_to_html(layer_table_md.group(1).strip(), "docs/composable-seams.md")

    # Catalog component cards
    components = catalog["components"]
    layers = sorted({c["layer"] for c in components})
    layer_options = '<option value="">All layers</option>' + "".join(
        f'<option value="{esc_attr(l)}">{esc(l)}</option>' for l in layers
    )
    comp_cards = []
    for c in components:
        pairings = "".join(f'<span class="pill">{esc(p)}</span>' for p in c["pairings"])
        comp_cards.append(f"""<article class="card comp-card" data-layer="{esc_attr(c["layer"])}" data-pairings="{esc_attr(' '.join(c["pairings"]))}">
  <div class="bp-head">
    <h3><code>{esc(c["package"])}</code></h3>
    <span class="status plan">{esc(c["layer"])}</span>
  </div>
  <p style="margin-top:0">{esc(c["role"])}</p>
  <div class="pill-row">
    <span class="badge">{esc(c["license"])}</span>
    <span class="badge">{esc(c["maturity"])}</span>
  </div>
  <div class="lbl">Pairs with</div>
  <div class="pill-row">{pairings}</div>
  <div class="lbl">Hardware &amp; memory notes</div>
  <p>{esc(c["hardware_notes"])}</p>
  <div class="lbl">Limitations</div>
  <p>{esc(c["limitations"])}</p>
  <p style="margin-top:12px"><a href="{esc_attr(c["repository_url"])}">Upstream repository &rarr;</a></p>
</article>""")

    # Blueprint cards & summary status rows
    bp_cards_html = "\n".join(
        blueprint_card(b, manifest_by_arch[b["id"]]["status"]) for b in archetypes
    )
    status_rows = []
    for b in archetypes:
        ms = manifest_by_arch[b["id"]]["status"]
        bstatus = b["implementation_status"]
        badge_cls = "proven" if ms == "proven" else "plan"
        label = f"{bstatus} / {ms}" if bstatus != ms else ms
        note = (
            "Runnable reference + scaffold + offline smoke verification."
            if ms == "proven"
            else "Decision recipe only. `verify --smoke` exits 4 (`implementation not available`)."
        )
        status_rows.append(
            f'<tr><td><a href="#bp-{esc_attr(b["id"])}"><code>{esc(b["id"])}</code></a></td>'
            f'<td>{esc(bstatus)}</td>'
            f'<td><span class="status {badge_cls}">{esc(label)}</span></td>'
            f'<td>{inline_md(note, "")}</td></tr>'
        )

    # Measured evidence from PERF.md (strict anchored labels)
    test_runs = re.findall(r"- Result: exit 0; (\d+) tests passed, \d+ failures, \d+ errors\.", perf)
    unittest_times = re.findall(r"- `unittest` runtime: ([\d.]+) seconds\.", perf)
    if len(test_runs) < 2 or len(unittest_times) < 2:
        raise RuntimeError("PERF.md test suite counts not found")
    repo_tests, ref_tests = test_runs[0], test_runs[1]
    smoke_secs = must_search(r"- Result: exit 0 in ([\d.]+) seconds\.", perf)
    split_m = re.search(r"- Held-out split: (\d+) documents and (\d+) supervised tokens\.", perf)
    if not split_m:
        raise RuntimeError("PERF.md held-out split line missing")
    split_docs, split_tokens = split_m.group(1), split_m.group(2)
    loss = must_search(r"- Held-out token loss: (\S+)\.", perf)
    ppl = must_search(r"- Held-out perplexity: (\S+)\.", perf)
    greedy_ids = must_search(r"token IDs: `(\[[^\]]*\])`", perf)
    torch_ver = must_search(r"- PyTorch: ([^;]+);", perf)

    # Scope bullets from reference README
    ref_readme = read("implementations/scratch-toy-dialog/README.md")
    scope_md = readme_section(ref_readme, "Implemented scope")
    scope_html = markdown_to_html(scope_md, "implementations/scratch-toy-dialog/README.md")

    # Seam flow text block from composable-seams.md
    flow_text_m = re.search(r"```text\n(.*?)```", seams_md, flags=re.DOTALL)
    flow_text = flow_text_m.group(1).strip() if flow_text_m else ""
    pretrain_json = '{"text":"The sky is blue."}'
    sft_json = '{"conversations":[{"role":"user","content":"What color is the sky?"},{"role":"assistant","content":"The sky is blue."}]}'

    ref_scope_md = readme_section(readme, "Reference scope")
    dev_md = readme_section(readme, "Development and release gate")
    lic_md = readme_section(readme, "License and data terms")

    software_ld = {
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "composable-slm-kit",
        "description": DESCRIPTION,
        "codeRepository": REPO_URL,
        "url": SITE_URL,
        "license": LICENSE_URL,
        "programmingLanguage": [{"@type": "ComputerLanguage", "name": "Python"}],
        "runtimePlatform": "Python 3.12+",
        "version": str(catalog.get("kit_version", "0.1.0")),
        "author": {"@type": "Person", "name": "Kevin Couton", "url": AUTHOR_URL},
        "keywords": ", ".join(TOPICS + ["small language model", "SFT", "DPO", "LoRA", "PyTorch"]),
        "isAccessibleForFree": True,
    }
    faq_ld = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": "Should I train a small language model or adopt an existing model?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "Adopt an existing SLM when a suitable model already meets held-out task, latency, memory, safety, and license requirements — prompting or retrieval can also remove the need for adaptation. Train only for a measured gap that training can address, such as learning mechanics, conversation behavior, domain adaptation, preference alignment, or a provisioned distillation objective.",
                },
            },
            {
                "@type": "Question",
                "name": "Which blueprints in composable-slm-kit are implemented today?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "Only scratch-toy-dialog is implemented and proven: a CPU-runnable reference covering tokenizer, pretrain, SFT, evaluation, and greedy generation on bundled synthetic fixtures. The other four blueprints — sft-existing-slm, domain-lora, preference-dpo, and logit-distillation — are planned decision guidance; verify --smoke on a planned blueprint exits 4 with 'implementation not available'.",
                },
            },
            {
                "@type": "Question",
                "name": "What does slmcompose verify and verify --smoke check?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "Plain verify checks project structure, fixtures, blueprint consistency, and that SLMCOMPOSE_KIT_ROOT points to the exact 40-character kit_commit checkout recorded by scaffold. verify --smoke additionally runs the implemented reference's offline smoke test. Verification never clones or downloads code.",
                },
            },
            {
                "@type": "Question",
                "name": "What do the scratch-toy-dialog smoke metrics prove?",
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": "They prove deterministic software mechanics: strict JSONL parsing, assistant-only SFT masks, checkpoint lineage, exact CPU resume, token-weighted held-out evaluation, and repeatable greedy token IDs. Toy losses and generations on bundled synthetic fixtures are not evidence of general language quality, safety, or production readiness.",
                },
            },
        ],
    }

    page_head = head_html(
        "composable-slm-kit — decide, compose, and verify a small language model",
        "Decide whether to train a small language model, compose a minimal open-source stack, and scaffold from a verified CPU reference. Decision CLI, 5 blueprints (1 proven, 4 planned), and honest toy-fixture evidence.",
        SITE_URL,
        [software_ld, faq_ld],
    )

    nav = """<nav class="topnav" aria-label="Section navigation">
  <div class="wrap">
    <a href="#quickstart">Quick start</a>
    <a href="#blueprints">Blueprints</a>
    <a href="#decision-guide">Decision guide</a>
    <a href="#catalog">Stack catalog</a>
    <a href="#pipeline">Reference pipeline</a>
    <a href="#limitations">Scope &amp; limits</a>
    <a href="#development">Development</a>
    <a class="docs-link" href="problem-discovery.html">Full guides &rarr;</a>
  </div>
</nav>"""

    return f"""{page_head}
<body>
<a class="skip" href="#main">Skip to content</a>
{topbar()}
<header class="hero">
  <div class="wrap">
    <p class="eyebrow">Composable SLM decision &amp; reference kit</p>
    <h1><code>composable-slm-kit</code></h1>
    <p class="tagline">Decide whether to train a small language model, choose the smallest appropriate training stage, and scaffold a project pinned to an exact kit commit. One original, CPU-runnable reference proves the tokenizer &rarr; pretrain &rarr; SFT &rarr; evaluation workflow on bundled synthetic fixtures.</p>
    <div class="badges">
      <span class="badge accent">MIT License</span>
      <span class="badge">Python 3.12+ &middot; stdlib decision CLI</span>
      <span class="badge">Never downloads during verify</span>
      <span class="badge green">1 proven blueprint</span>
      <span class="badge">4 planned blueprints</span>
    </div>
    <div class="actions">
      <a class="btn primary" href="{REPO_URL}">View on GitHub</a>
      <a class="btn" href="#quickstart">Quick start &darr;</a>
      <a class="btn" href="problem-discovery.html">Read the decision guide</a>
    </div>
    <div class="flow-strip"><b>decide</b> diagnose &rarr; catalog &rarr; blueprint &nbsp;|&nbsp; <b>build</b> scaffold &rarr; pin 40-char kit_commit &rarr; verify &nbsp;|&nbsp; <b>prove</b> tokenizer &rarr; pretrain &rarr; SFT &rarr; eval</div>
  </div>
</header>
{nav}
<main id="main" class="wrap">

  <section id="quickstart">
    <div class="section-head">
      <h2>Quick start</h2>
      <p class="sub">Run from the repository root with Python 3.12 or newer. The decision CLI uses only the Python standard library and never downloads during verification.</p>
    </div>
    {code_block(quick_commands, "sh", label="shell — decision, scaffold, verify", copyable=True)}
    <div class="prose" style="padding-top:4px">{markdown_to_html(quick_paras, "README.md")}</div>
    <div class="grid g3" style="margin-top:16px">
      <div class="card"><h3>1. Diagnose honestly</h3><p><code>slmcompose.py diagnose</code> weighs objective, base model, data, and compute constraints. A suitable existing model is a first-class recommendation — not a failure state.</p></div>
      <div class="card"><h3>2. Scaffold a thin project</h3><p><code>scaffold</code> writes original toy fixtures and a 40-character <code>kit_commit</code>. It does not copy implementation internals or start training.</p></div>
      <div class="card"><h3>3. Verify the exact pin</h3><p><code>verify</code> rejects a missing, non-Git, or mismatched checkout (exit 3) via <code>SLMCOMPOSE_KIT_ROOT</code>. It never clones or downloads to &ldquo;fix&rdquo; a mismatch.</p></div>
    </div>
  </section>

  <section id="blueprints">
    <div class="section-head">
      <h2>Five blueprints — one proven, four planned</h2>
      <p class="sub">Only <code>scratch-toy-dialog</code> has a proven executable implementation in this repository. The other four blueprints are explicit decision recipes: they tell you what inputs, contracts, and evidence a stage requires without pretending a pipeline exists.</p>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Blueprint</th><th>Blueprint status</th><th>Status</th><th>What you get today</th></tr></thead>
        <tbody>{''.join(status_rows)}</tbody>
      </table>
    </div>
    <div class="grid g2" style="margin-top:16px">
      {bp_cards_html}
    </div>
  </section>

  <section id="decision-guide">
    <div class="section-head">
      <h2>Decision guide: adopt first, smallest stage second</h2>
      <p class="sub">The smallest valid solution is often an existing model, not a training run. Work through the gates in order before selecting components.</p>
    </div>
    <div class="grid g2">
      <div class="card">
        <h3>1. Is training necessary?</h3>
        <p>Adopt an existing SLM when it already meets held-out task, latency, memory, safety, and license requirements. Prompting or retrieval can also remove the need for adaptation. Record a baseline and acceptance criteria before training.</p>
      </div>
      <div class="card">
        <h3>2. Which stage is actually required?</h3>
        <p>DPO is offline preference optimization on chosen/rejected pairs after SFT — not reinforcement learning. Logit distillation needs teacher logits aligned to student tokens and tokenizer compatibility. Reasoning-formatted SFT remains SFT.</p>
      </div>
      <div class="card">
        <h3>3. What are the binding constraints?</h3>
        <p>Data rights &amp; provenance, exact base checkpoint and tokenizer compatibility, optimizer/activation memory, held-out task evaluation, and artifact rollback. The CLI <code>compute</code> input is captured as a constraint but does not currently alter recommendations.</p>
      </div>
      <div class="card">
        <h3>4. What is the smallest valid composition?</h3>
        <p>Choose only the layers required by the selected blueprint, then prove compatibility at the <a href="composable-seams.html">composable seams</a>. The catalog records candidates and limitations — it is not a claim every package is installed or integrated.</p>
      </div>
    </div>

    <h3 style="margin-top:26px;font-size:18px">Decision map</h3>
    <div class="prose" style="padding-top:0">{decision_html}</div>

    <h3 style="margin-top:22px;font-size:18px">Try the decision CLI</h3>
    <p class="sub" style="margin-bottom:6px">These commands print decisions and current implementation status. They do not install packages, fetch weights, or start training.</p>
    {code_block(diag_examples.group(1).strip(), "sh", label="shell — diagnose examples")}
    <p style="font-size:14px"><a href="problem-discovery.html">Read the full problem discovery &amp; decision guide &rarr;</a></p>
  </section>

  <section id="catalog">
    <div class="section-head">
      <h2>Composable stack layers &amp; component catalog</h2>
      <p class="sub">Candidate open-source components across {len(layers)} layers, with their pairings, licenses, hardware notes, and explicit limitations. Catalog entries are decision metadata, not bundled integrations: the scratch reference uses its own original tokenizer and model.</p>
    </div>
    {layer_table_html}
    <div class="controls" role="search" aria-label="Filter component catalog">
      <div class="field grow">
        <label for="catalog-q">Search by package, role, or pairing</label>
        <input id="catalog-q" type="search" placeholder="e.g. pytorch, LoRA, evaluation, vllm&hellip;" autocomplete="off">
      </div>
      <div class="field">
        <label for="catalog-layer">Layer</label>
        <select id="catalog-layer">{layer_options}</select>
      </div>
    </div>
    <p id="catalog-count" class="count" aria-live="polite">Showing {len(components)} of {len(components)} catalog components</p>
    <div id="catalog-empty" class="empty">No components match that filter. Clear the search or choose another layer.</div>
    <div class="grid g3" id="catalog-grid">
      {''.join(comp_cards)}
    </div>
  </section>

  <section id="pipeline">
    <div class="section-head">
      <h2>Verified reference pipeline: <code>scratch-toy-dialog</code></h2>
      <p class="sub">An original, minimal tokenizer &rarr; pretrain &rarr; SFT &rarr; evaluation pipeline for learning SLM mechanics on bundled synthetic fixtures. It is not a pretrained assistant, a MiniMind fork, or a model-quality demonstration.</p>
    </div>

    <div class="flow" aria-label="Reference workflow stages">
      <div class="step"><b>1. Strict JSONL</b><span>Schema, roles &amp; turn order validation; stable SHA-256 document-level split</span></div>
      <div class="step"><b>2. Byte tokenizer</b><span>256 byte tokens + &lt;unk&gt;, &lt;pad&gt;, &lt;bos&gt;, &lt;eos&gt;; SHA-256 fingerprint</span></div>
      <div class="step"><b>3. Pretrain</b><span>Dense decoder (RMSNorm, RoPE, SwiGLU, tied embeddings); causal next-token loss</span></div>
      <div class="step"><b>4. SFT</b><span><code>toy-chat-v1</code> template; assistant-only labels (-100 elsewhere); exact parent check</span></div>
      <div class="step"><b>5. Evaluate &amp; generate</b><span>Token-weighted held-out loss/PPL, fixed greedy token IDs, strict lineage report</span></div>
    </div>

    <div class="grid g2" style="margin-top:14px">
      <div class="card">
        <h3>Implemented scope</h3>
        <div class="prose" style="padding-top:0">{scope_html}</div>
        <p style="margin-top:12px"><a href="reference.html">Setup, offline tests &amp; direct CLI commands &rarr;</a></p>
      </div>
      <div class="card">
        <h3>Data &amp; pipeline contracts</h3>
        <p style="margin-top:0">Pretraining JSONL:</p>
        {code_block(pretrain_json, "json", label="pretrain.jsonl")}
        <p>SFT conversation JSONL:</p>
        {code_block(sft_json, "json", label="sft.jsonl")}
        {code_block(flow_text, "text", label="checkpoint lineage flow")}
      </div>
    </div>

    <h3 style="margin-top:28px;font-size:19px">Observed smoke evidence (recorded CPU environment)</h3>
    <div class="banner warn">
      <strong>Mechanics, not model quality.</strong> These numbers come from a recorded network-isolated smoke run on bundled toy fixtures (2 pretrain + 2 SFT optimizer steps). A finite loss or repeated greedy IDs demonstrates deterministic execution only — not generalization, factuality, safety, or production fitness.
    </div>
    <div class="grid g3">
      <div class="metric"><div class="num">{esc(repo_tests)} / {esc(ref_tests)}</div><div class="cap">Repository tests / PyTorch reference tests passed (unshare -n network isolation), {esc(unittest_times[0])}s and {esc(unittest_times[1])}s unittest runtimes</div></div>
      <div class="metric"><div class="num">{esc(smoke_secs)} s</div><div class="cap">End-to-end smoke wall time, exit 0; 4 validated step checkpoints (pretrain:1–2, sft:1–2)</div></div>
      <div class="metric"><div class="num">{esc(split_docs)} docs</div><div class="cap">Held-out split ({esc(split_tokens)} supervised tokens); token-weighted evaluation</div></div>
      <div class="metric"><div class="num">{esc(loss[:6])}&hellip;</div><div class="cap">Held-out token loss (exact: {esc(loss)})</div></div>
      <div class="metric"><div class="num">{esc(ppl[:8])}&hellip;</div><div class="cap">Held-out perplexity — expected to be enormous on a 2-step toy run</div></div>
      <div class="metric"><div class="num" style="font-size:20px">{esc(greedy_ids)}</div><div class="cap">Two independent greedy generations returned identical token IDs</div></div>
    </div>
    <p class="sub" style="margin-top:12px">Recorded environment: {esc(torch_ver)}, NumPy 2.5.5, CPU-only (CUDA unavailable), <code>OMP_NUM_THREADS=2</code>, pinned in <code>requirements-smoke.txt</code>. Full details in the <a href="evidence.html">observed smoke evidence record</a> and <a href="evaluation-and-reproducibility.html">evaluation &amp; reproducibility rules</a>.</p>
  </section>

  <section id="limitations">
    <div class="section-head">
      <h2>Honest scope, exclusions &amp; status boundaries</h2>
      <p class="sub">What this kit deliberately does not do in its initial release — and the terms that still apply to anything you bring to it.</p>
    </div>
    <div class="banner warn">
      <strong>Read before relying on a blueprint:</strong> scaffolding a planned blueprint produces a project whose <code>verify --smoke</code> intentionally exits <code>4</code> with <code>implementation not available</code>. The <code>compute</code> diagnostic input is a recorded constraint, not a hardware-performance guarantee.
    </div>
    <div class="prose">{markdown_to_html(ref_scope_md, "README.md")}</div>
    <div class="grid g2" style="margin-top:14px">
      <div class="card">
        <h3>License &amp; data terms</h3>
        <div class="prose" style="padding-top:0">{markdown_to_html(lic_md, "README.md")}</div>
      </div>
      <div class="card">
        <h3>Original work, not a MiniMind fork</h3>
        <p>MiniMind supplied conceptual inspiration only. The inspected fork was <a href="https://github.com/simajinghua/minimind">simajinghua/minimind</a> at commit <code>04b56ea86c48411c7c83914cd2a81a1f7a5ad522</code> (canonical parent <a href="https://github.com/jingyaogong/minimind">jingyaogong/minimind</a>). No MiniMind source code, weights, datasets, templates, images, or brand assets are copied, vendored, or redistributed. See <a href="{REPO_URL}/blob/main/NOTICE">NOTICE</a>.</p>
      </div>
    </div>
  </section>

  <section id="development">
    <div class="section-head">
      <h2>Development &amp; offline release gate</h2>
      <p class="sub">Every claim of &ldquo;proven&rdquo; is gated by executable tests, socket-denied runs, and recorded evidence — not prose.</p>
    </div>
    <div class="prose" style="padding-top:0">{markdown_to_html(dev_md, "README.md")}</div>
    <div class="related">
      <a class="btn" href="{REPO_URL}/blob/main/implementations/QUALITY.md">Implementation quality rules</a>
      <a class="btn" href="{REPO_URL}/blob/main/implementations/README.md">Implementation matrix</a>
      <a class="btn" href="evidence.html">Observed PERF.md record</a>
    </div>
  </section>

  <section id="deep-dives">
    <div class="section-head">
      <h2>Full guides &amp; reference documents</h2>
      <p class="sub">Rendered directly from the repository&rsquo;s Markdown sources, with original files linked on GitHub.</p>
    </div>
    <div class="grid g3">
      {''.join(f'<div class="card"><h3><a href="{g["output"]}">{esc(g["label"])}</a></h3><p>{esc(g["blurb"])}</p></div>' for g in GUIDE_PAGES)}
    </div>
  </section>

</main>
{footer_html()}
<script>{JS}</script>
</body>
</html>
"""


def build_guide_page(g: dict[str, str]) -> str:
    md_text = read(g["source"])
    lines = md_text.splitlines()
    title = g["label"]
    body_start = 0
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        body_start = 1
    body_md = "\n".join(lines[body_start:]).strip()
    rendered = markdown_to_html(body_md, g["source"])
    canonical = SITE_URL + g["output"]
    desc = g["blurb"] + " — composable-slm-kit documentation."

    ld = {
        "@context": "https://schema.org",
        "@type": "TechArticle",
        "headline": title,
        "description": desc,
        "url": canonical,
        "isPartOf": {"@type": "WebSite", "name": "composable-slm-kit", "url": SITE_URL},
        "author": {"@type": "Person", "name": "Kevin Couton", "url": AUTHOR_URL},
        "license": LICENSE_URL,
    }
    page_head = head_html(f"{title} — composable-slm-kit", desc, canonical, [ld])

    other_links = "".join(
        f'<a class="btn" href="{o["output"]}">{esc(o["label"])}</a>'
        for o in GUIDE_PAGES
        if o["output"] != g["output"]
    )
    github_md = f"{REPO_URL}/blob/{REPO_REF}/{g['source']}"

    return f"""{page_head}
<body>
<a class="skip" href="#main">Skip to content</a>
{topbar()}
<header class="page-hero">
  <div class="wrap">
    <p class="eyebrow" style="margin-bottom:8px"><a href="./">composable-slm-kit</a> &nbsp;/&nbsp; {esc(g["label"])}</p>
    <h1>{esc(title)}</h1>
    <p>{esc(g["blurb"])}</p>
    <div class="actions" style="margin-top:16px">
      <a class="btn primary" href="./">&larr; Back to project overview</a>
      <a class="btn" href="{esc_attr(github_md)}">View Markdown on GitHub</a>
    </div>
  </div>
</header>
<main id="main" class="wrap">
  <article class="prose">
    {rendered}
    <h2>More from composable-slm-kit</h2>
    <div class="related">
      <a class="btn" href="./">Project overview</a>
      {other_links}
    </div>
  </article>
</main>
{footer_html()}
<script>{JS}</script>
</body>
</html>
"""


def build_sitemap() -> str:
    urls = [SITE_URL] + [SITE_URL + g["output"] for g in GUIDE_PAGES]
    items = "".join(
        f"  <url><loc>{u}</loc><changefreq>monthly</changefreq></url>\n" for u in urls
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{items}</urlset>\n"
    )


def build_robots() -> str:
    return f"User-agent: *\nAllow: /\n\nSitemap: {SITE_URL}sitemap.xml\n"


def build_llms(archetypes: list[dict[str, Any]], manifest_by_arch: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# composable-slm-kit",
        "",
        f"> {DESCRIPTION}",
        "",
        "Only `scratch-toy-dialog` is implemented/proven (CPU PyTorch reference on bundled CC0 toy fixtures). "
        "`sft-existing-slm`, `domain-lora`, `preference-dpo`, and `logit-distillation` are planned decision blueprints; "
        "`verify --smoke` on a planned blueprint exits 4 (`implementation not available`). Toy metrics are mechanics evidence, not model quality.",
        "",
        "## Project pages",
        "",
        f"- [Project overview]({SITE_URL}): decision map, blueprint cards, 9-layer component catalog, reference pipeline, and measured smoke evidence.",
    ]
    for g in GUIDE_PAGES:
        lines.append(f"- [{g['label']}]({SITE_URL}{g['output']}): {g['blurb']}")
    lines += [
        "",
        "## Repository",
        "",
        f"- [GitHub repository]({REPO_URL}): Python 3.12+ stdlib CLI `cli/slmcompose.py` (diagnose, catalog, blueprint, scaffold, verify).",
        f"- [License]({REPO_URL}/blob/main/LICENSE): MIT for original code and docs; CC0 for bundled original fixture texts.",
        "",
        "## Blueprint status",
        "",
    ]
    for b in archetypes:
        ms = manifest_by_arch[b["id"]]["status"]
        lines.append(
            f"- `{b['id']}`: blueprint `{b['implementation_status']}`, manifest `{ms}`. Adopt instead: {b['adopt_instead']}"
        )
    return "\n".join(lines) + "\n"


def generate_all() -> dict[str, str]:
    readme = read("README.md")
    blueprints_doc = read_json("blueprints/archetypes.json")
    catalog = read_json("catalog/components.json")
    manifest = read_json("implementations/manifest.json")
    archetypes = blueprints_doc["archetypes"]
    manifest_by_arch = {m["archetype"]: m for m in manifest["implementations"]}

    # Mirror repository status invariants: never render diverging statuses.
    if set(manifest_by_arch) != {b["id"] for b in archetypes}:
        raise RuntimeError("Blueprint IDs and implementation manifest entries differ")
    for b in archetypes:
        ms = manifest_by_arch[b["id"]]["status"]
        if b["implementation_status"] == "implemented" and ms != "proven":
            raise RuntimeError(f"Implemented blueprint {b['id']} is not proven in manifest")

    perf = read("implementations/scratch-toy-dialog/docs/PERF.md")
    seams_md = read("docs/composable-seams.md")

    outputs: dict[str, str] = {
        "index.html": build_index(readme, archetypes, manifest_by_arch, catalog, perf, seams_md),
    }
    for g in GUIDE_PAGES:
        outputs[g["output"]] = build_guide_page(g)

    outputs["sitemap.xml"] = build_sitemap()
    outputs["robots.txt"] = build_robots()
    outputs[".nojekyll"] = ""
    outputs["llms.txt"] = build_llms(archetypes, manifest_by_arch)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if docs/ differs from generated output")
    args = parser.parse_args()

    outputs = generate_all()
    if args.check:
        drift = []
        for name, content in outputs.items():
            path = DOCS / name
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                drift.append(name)
        if drift:
            print(f"site drift: run python scripts/build_site.py (stale: {', '.join(drift)})", file=sys.stderr)
            return 1
        print("site artifacts match repository sources")
        return 0

    DOCS.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (DOCS / name).write_text(content, encoding="utf-8")
    print(f"wrote {len(outputs)} site files to docs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
