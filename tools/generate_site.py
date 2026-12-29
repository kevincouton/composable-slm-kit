#!/usr/bin/env python3
"""Generate deterministic, source-ordered data for the static Pages browser."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Callable


ROOT = Path(__file__).resolve().parent.parent
CATALOG = "catalog/components.json"
BLUEPRINTS = "blueprints/archetypes.json"
MANIFEST = "implementations/manifest.json"
OUTPUT = "docs/data.json"
INTEGER_PATTERN = r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
DECIMAL = r"[0-9]+(?:\.[0-9]+)?"

def _load(root: Path, relative: str) -> dict[str, Any]:
    try:
        payload = json.loads((root / relative).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {relative}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{relative}: expected a JSON object")
    return payload


def _unique(entries: list[dict[str, Any]], source: str, key: str = "id") -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        identifier = entry.get(key)
        if not isinstance(identifier, str) or not identifier:
            raise ValueError(f"{source}: missing or invalid {key}")
        if identifier in result:
            raise ValueError(f"{source}: duplicate {key} {identifier!r}")
        result[identifier] = entry
    return result


def _full_line_value(lines: list[str], prefix: str, pattern: str, label: str) -> str:
    values = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = re.fullmatch(pattern, line)
        if match is None:
            raise ValueError(f"PERF.md: malformed {label}")
        values.append(match.group(1))
    if len(values) != 1:
        problem = "missing" if not values else "duplicate"
        raise ValueError(f"PERF.md: {problem} {label}")
    return values[0]


def _integer(value: str) -> int:
    if re.fullmatch(INTEGER_PATTERN, value) is None:
        raise ValueError(f"malformed integer measurement: {value!r}")
    return int(value.replace(",", ""))


def _decimal(value: str) -> float:
    return float(value.split(" ", 1)[0])


COMMON_METRICS = (
    ("canonical_run_median_seconds", "Canonical run median", rf"{DECIMAL} s", _decimal),
    ("worst_canonical_run_rss_mib", "Worst canonical-run RSS", rf"{DECIMAL} MiB", _decimal),
    (
        "release_binary_bytes",
        "Release binary",
        rf"{INTEGER_PATTERN} bytes \({DECIMAL} MiB\)",
        lambda value: _integer(value.split(" ", 1)[0]),
    ),
    ("direct_runtime_crates", "Direct runtime crates", INTEGER_PATTERN, _integer),
    ("non_test_rust_loc", "Non-test Rust LOC", INTEGER_PATTERN, _integer),
)
SCRATCH_METRICS = COMMON_METRICS[:1] + (
    (
        "four_token_generation_median_seconds",
        "Four-token generation median",
        rf"{DECIMAL} s",
        _decimal,
    ),
) + COMMON_METRICS[1:]
VARIANT_METRICS = {"scratch-toy-dialog": SCRATCH_METRICS, "jepa-encoder": COMMON_METRICS}
COMMON_BUDGETS = {
    "canonical_run_median_seconds": 5.0,
    "worst_canonical_run_rss_mib": 64.0,
    "release_binary_bytes": 32 * 1024 * 1024,
    "direct_runtime_crates": 8,
}
VARIANT_BUDGETS = {
    "scratch-toy-dialog": {
        **COMMON_BUDGETS,
        "four_token_generation_median_seconds": 0.100,
        "non_test_rust_loc": 1000,
    },
    "jepa-encoder": {**COMMON_BUDGETS, "non_test_rust_loc": 1500},
}


def _measurement(
    lines: list[str],
    label: str,
    value_pattern: str,
    convert: Callable[[str], int | float],
) -> tuple[int | float, str]:
    prefix = f"| {label} | "
    outcome_pattern = r"(?:pass|miss|\*\*pass\*\*|\*\*miss\*\*)"
    pattern = (
        rf"\| {re.escape(label)} \| ({value_pattern}) \|[^|]*\| "
        rf"({outcome_pattern}) \|"
    )
    values = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        match = re.fullmatch(pattern, line)
        if match is None:
            raise ValueError(f"PERF.md: malformed {label}")
        values.append((match.group(1), match.group(2)))
    if len(values) != 1:
        problem = "missing" if not values else "duplicate"
        raise ValueError(f"PERF.md: {problem} {label}")
    value, outcome = values[0]
    return convert(value), outcome.removeprefix("**").removesuffix("**")


def parse_perf(text: str, document: str, implementation_id: str) -> dict[str, Any]:
    """Parse exact provenance labels and the selected variant's measurement rows."""
    try:
        metrics = VARIANT_METRICS[implementation_id]
    except KeyError as error:
        raise ValueError(f"unknown proven variant {implementation_id!r}") from error
    lines = text.splitlines()
    applicable = {key for key, _label, _pattern, _convert in metrics}
    for key, label, _pattern, _convert in SCRATCH_METRICS:
        if key not in applicable and any(line.startswith(f"| {label} | ") for line in lines):
            raise ValueError(f"PERF.md: {label} is not valid for {implementation_id}")
    commit = _full_line_value(
        lines,
        "- **Benchmark source commit:**",
        r"- \*\*Benchmark source commit:\*\* `([0-9a-f]{40})`.*",
        "benchmark source commit",
    )
    binary_sha256 = _full_line_value(
        lines,
        "- **Release binary SHA-256:**",
        r"- \*\*Release binary SHA-256:\*\* `([0-9a-f]{64})`.*",
        "release binary SHA-256",
    )
    recorded_date = _full_line_value(
        lines,
        "Date: ",
        r"Date: ([0-9]{4}-[0-9]{2}-[0-9]{2})\..*",
        "recorded date",
    )
    parsed = {
        key: _measurement(lines, label, value_pattern, convert)
        for key, label, value_pattern, convert in metrics
    }
    labels = {key: label for key, label, _pattern, _convert in metrics}
    for key, (value, outcome) in parsed.items():
        budget = VARIANT_BUDGETS[implementation_id][key]
        expected = "pass" if value <= budget else "miss"
        if outcome != expected:
            raise ValueError(
                f"PERF.md: {labels[key]} outcome {outcome!r} does not match "
                f"observed value {value!r} and budget {budget!r} (expected {expected!r})"
            )
    return {
        "implementation_id": implementation_id,
        "document": document,
        "recorded_date": recorded_date,
        "benchmark_source_commit": commit,
        "release_binary_sha256": binary_sha256,
        "measurements": {key: value for key, (value, _outcome) in parsed.items()},
        "outcomes": {key: outcome for key, (_value, outcome) in parsed.items()},
    }


def evidence_document_commit(repository: Path, document: str) -> str:
    """Resolve the last commit that changed an observed evidence document."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "log", "-1", "--format=%H", "--", document],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(
            f"cannot resolve evidence document commit for {document}: {error}"
        ) from error
    commit = result.stdout.strip()
    if result.returncode != 0:
        detail = result.stderr.strip() or f"git log exited {result.returncode}"
        raise ValueError(
            f"cannot resolve evidence document commit for {document}: {detail}"
        )
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError(
            f"cannot resolve evidence document commit for {document}: "
            f"expected one 40-hex commit, got {commit!r}"
        )
    return commit


def build_data(root: Path | str | None = None) -> dict[str, Any]:
    """Join source arrays in their original order and attach proven evidence."""
    repository = ROOT if root is None else Path(root)
    catalog = _load(repository, CATALOG)
    blueprint_source = _load(repository, BLUEPRINTS)
    manifest_source = _load(repository, MANIFEST)

    components = catalog.get("components")
    blueprints = blueprint_source.get("archetypes")
    implementations = manifest_source.get("implementations")
    if not all(isinstance(entries, list) for entries in (components, blueprints, implementations)):
        raise ValueError("catalog, blueprints, and manifest collections must be arrays")

    components_by_id = _unique(components, CATALOG)
    blueprints_by_id = _unique(blueprints, BLUEPRINTS)
    implementations_by_id = _unique(implementations, MANIFEST)
    implementations_by_archetype = _unique(implementations, MANIFEST, "archetype")
    blueprint_ids = set(blueprints_by_id)
    if set(implementations_by_id) != blueprint_ids or set(implementations_by_archetype) != blueprint_ids:
        raise ValueError("blueprint and manifest ID/archetype sets do not match exactly")

    layers = list(dict.fromkeys(component.get("layer") for component in components))
    if None in layers:
        raise ValueError(f"{CATALOG}: missing component layer")
    for blueprint in blueprints:
        for layer, references in blueprint.get("required_layers", {}).items():
            if layer not in layers:
                raise ValueError(f"blueprint {blueprint['id']!r}: unknown required layer {layer!r}")
            for reference in references:
                component = components_by_id.get(reference)
                if component is None or component["layer"] != layer:
                    raise ValueError(
                        f"blueprint {blueprint['id']!r}: invalid required layer reference "
                        f"{layer}/{reference}"
                    )

    joined_blueprints = []
    for blueprint in blueprints:
        implementation = implementations_by_archetype[blueprint["id"]]
        status_pair = (blueprint.get("implementation_status"), implementation.get("status"))
        if status_pair == ("planned", "planned"):
            evidence = None
        elif status_pair == ("implemented", "proven"):
            document = (Path(implementation["dir"]) / "docs/PERF.md").as_posix()
            try:
                text = (repository / document).read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise ValueError(f"cannot read {document}: {error}") from error
            evidence = parse_perf(text, document, blueprint["id"])
            evidence["evidence_document_commit"] = evidence_document_commit(
                repository, document
            )
        else:
            raise ValueError(
                f"blueprint {blueprint['id']!r}: unsupported status pair {status_pair!r}"
            )
        joined = dict(blueprint)
        joined["implementation"] = dict(implementation)
        joined["evidence"] = evidence
        joined_blueprints.append(joined)

    return {
        "schema_version": catalog.get("schema_version"),
        "kit_version": catalog.get("kit_version"),
        "layers": layers,
        "components": components,
        "blueprints": joined_blueprints,
    }


def render_data(data: dict[str, Any]) -> str:
    """Render stable UTF-8 JSON while retaining source-array order."""
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    output = arguments.root / OUTPUT
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_data(build_data(arguments.root)), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
