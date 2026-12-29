#!/usr/bin/env python3
"""Measure the canonical JEPA workflow and render evidence from fresh artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tomllib
from typing import Any


CRATE = Path(__file__).resolve().parents[1]
RELEASE_BUILD_COMMAND = [
    "cargo", "build", "--release", "--locked", "--offline",
    "--message-format=json-render-diagnostics",
]
UNSHARE = ["unshare"]
METRICS = (
    {"label": "Canonical run median", "target": "≤5 s"},
    {"label": "Worst canonical-run RSS", "target": "≤64 MiB"},
    {"label": "Release binary", "target": "≤32 MiB"},
    {"label": "Direct runtime crates", "target": "≤8"},
    {"label": "Non-test Rust LOC", "target": "≤1,500"},
)


def parse_elapsed(value: str) -> float:
    """Parse GNU time's seconds, minutes:seconds, or hours:minutes:seconds."""
    parts = value.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"invalid GNU elapsed time: {value!r}")
    try:
        seconds = float(parts[-1])
        minutes = int(parts[-2]) if len(parts) >= 2 else 0
        hours = int(parts[-3]) if len(parts) == 3 else 0
    except ValueError as error:
        raise ValueError(f"invalid GNU elapsed time: {value!r}") from error
    if (
        not math.isfinite(seconds)
        or seconds < 0
        or seconds >= 60
        or minutes < 0
        or minutes >= 60
        or hours < 0
    ):
        raise ValueError(f"invalid GNU elapsed time: {value!r}")
    return hours * 3600 + minutes * 60 + seconds


def parse_time(captured: bytes) -> tuple[float, int]:
    """Extract wall time and maximum RSS from GNU time -v output."""
    text = captured.decode("utf-8")
    elapsed = re.search(
        r"^[ \t]*Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*(\S+)\s*$",
        text,
        re.MULTILINE,
    )
    rss = re.search(r"^[ \t]*Maximum resident set size \(kbytes\):\s*(\d+)\s*$", text, re.MULTILINE)
    if elapsed is None or rss is None:
        raise ValueError("GNU time output is missing elapsed time or maximum RSS")
    return parse_elapsed(elapsed.group(1)), int(rss.group(1))


def measured_command(binary: Path, output: Path, timing: Path) -> list[str]:
    command = [str(binary.resolve()), "run", "--output", str(output), "--steps", "32"]
    isolated = [*UNSHARE, "-n", "env", "OMP_NUM_THREADS=2", *command]
    return ["/usr/bin/time", "-v", "-o", str(timing), *isolated]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def command_text(command: list[str]) -> str:
    return subprocess.run(command, text=True, capture_output=True, check=True).stdout.strip()


def clean_head(expected: str | None = None) -> str:
    commit = command_text(["git", "-C", str(CRATE), "rev-parse", "HEAD"])
    status = command_text(["git", "-C", str(CRATE), "status", "--porcelain=v1"])
    if status:
        raise RuntimeError(f"source tree must be clean at HEAD; git status reports:\n{status}")
    if expected is not None and commit != expected:
        raise RuntimeError(f"source HEAD changed during measurement: {expected} -> {commit}")
    return commit


def build_release_binary() -> Path:
    """Select the executable emitted by a controlled locked/offline release build."""
    target_root = (CRATE / "target").resolve()
    environment = {
        **os.environ,
        "CARGO_BUILD_JOBS": "2",
        "OMP_NUM_THREADS": "2",
        "CARGO_TARGET_DIR": str(target_root),
    }
    environment.pop("CARGO_BUILD_TARGET", None)
    result = subprocess.run(
        RELEASE_BUILD_COMMAND,
        cwd=CRATE,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    messages = []
    for line in result.stdout.splitlines():
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(message, dict):
            messages.append(message)
    if result.returncode != 0:
        rendered = [
            message.get("message", {}).get("rendered", "")
            for message in messages
            if message.get("reason") == "compiler-message"
        ]
        details = "\n".join(
            part for part in [result.stderr.strip(), *rendered, result.stdout.strip()] if part
        )
        raise RuntimeError(
            f"release build failed with exit {result.returncode}"
            + (f":\n{details}" if details else "")
        )
    executables = set()
    for message in messages:
        if (
            message.get("reason") != "compiler-artifact"
            or Path(message.get("manifest_path", "")).resolve()
            != (CRATE / "Cargo.toml").resolve()
            or message.get("target", {}).get("name") != "jepa-encoder"
            or "bin" not in message.get("target", {}).get("kind", [])
        ):
            continue
        executable = message.get("executable")
        if isinstance(executable, str) and executable:
            executables.add(Path(executable).resolve())
    if len(executables) != 1:
        raise RuntimeError(
            "release build must identify exactly one jepa-encoder executable; "
            f"observed {len(executables)}"
        )
    binary = executables.pop()
    if not binary.is_relative_to(target_root):
        raise RuntimeError(f"Cargo executable escaped controlled target directory: {binary}")
    return binary


def probe(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            [*command, "-n", "true"],
            text=True,
            capture_output=True,
            check=False,
        )
        return {
            "command": command,
            "exit_code": result.returncode,
            "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
            "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
            "stderr": result.stderr.strip(),
        }
    except OSError as error:
        return {"command": command, "error": str(error)}


def probe_isolation() -> tuple[list[str], list[dict[str, Any]]]:
    """Try direct unshare once, then exactly one noninteractive sudo fallback."""
    direct = probe(["unshare"])
    probes = [direct]
    if direct.get("exit_code") == 0:
        return ["unshare"], probes
    fallback = probe(["sudo", "-n", "unshare"])
    probes.append(fallback)
    if fallback.get("exit_code") == 0:
        return ["sudo", "-n", "unshare"], probes
    raise RuntimeError(
        "native network isolation is unavailable; direct unshare and one "
        f"sudo -n fallback both failed: {json.dumps(probes, sort_keys=True)}"
    )


def direct_runtime_crates() -> list[str]:
    with (CRATE / "Cargo.toml").open("rb") as manifest_file:
        manifest = tomllib.load(manifest_file)
    return sorted(manifest.get("dependencies", {}))


def non_test_rust_loc() -> int:
    total = 0
    for path in sorted((CRATE / "src").rglob("*.rs")):
        relative = path.relative_to(CRATE / "src")
        if "tests" in relative.parts[:-1] or relative.name == "tests.rs":
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        boundary = next(
            (index for index, line in enumerate(lines) if line.strip() == "#[cfg(test)]"),
            len(lines),
        )
        total += boundary
    return total


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"expected a JSON object in {path}")
    return value


def generated_observations(output: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    summary = read_json(output / "summary.json")
    evaluation = read_json(output / "evaluation.json")
    if summary.get("steps") != 32 or evaluation.get("config") != summary.get("config"):
        raise RuntimeError("warmup artifacts do not describe the canonical 32-step configuration")
    if len(evaluation.get("loss_records", [])) != 32:
        raise RuntimeError("warmup evaluation does not contain 32 loss records")
    if evaluation.get("retrieval", {}).get("accepted") is not True:
        raise RuntimeError("warmup retrieval acceptance gate did not pass")
    for family in ("context", "target", "predicted"):
        if evaluation.get("collapse", {}).get(family, {}).get("passes") is not True:
            raise RuntimeError(f"warmup {family} collapse gate did not pass")
    fixtures = {
        "protocol": evaluation["protocol"],
        "tokenizer_fingerprint": evaluation["tokenizer_fingerprint"],
        "fixture_sha256": evaluation["fixture_sha256"],
    }
    sizes = {
        name: (output / name).stat().st_size
        for name in ("jepa.safetensors", "evaluation.json", "summary.json")
    }
    for key, name in (("checkpoint", "jepa.safetensors"), ("evaluation", "evaluation.json")):
        observed = summary["artifacts"][key]
        if observed["bytes"] != sizes[name] or observed["sha256"] != sha256_file(output / name):
            raise RuntimeError(f"summary artifact evidence does not match {name}")
    sizes["total_bytes"] = sum(sizes.values())
    return fixtures, evaluation, sizes


def operating_system() -> str:
    path = Path("/etc/os-release")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("PRETTY_NAME="):
                return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") or line.startswith("Hardware"):
                return line.split(":", 1)[-1].strip()
    return platform.processor() or platform.machine()


def json_block(value: Any) -> str:
    return f"```json\n{json.dumps(value, indent=2, sort_keys=True, allow_nan=False)}\n```"


def number(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"measurement must be finite: {value!r}")
    return format(Decimal(repr(value)), "f")


def render_performance(record: dict[str, Any], raw_root: Path) -> str:
    """Render every reported measurement from the supplied raw record."""
    runs = [record["warmup"], *record["measured"]]
    walls = [run["wall_seconds"] for run in record["measured"]]
    rss = [run["maximum_rss_kib"] for run in record["measured"]]
    binary_mib = record["release_binary_bytes"] / (1024 * 1024)
    worst_mib = record["worst_rss_mib"]
    observed = [
        f"{number(record['median_wall_seconds'])} s",
        f"{number(worst_mib)} MiB",
        f"{record['release_binary_bytes']} bytes ({binary_mib:.2f} MiB)",
        str(len(record["direct_runtime_crates"])),
        str(record["non_test_rust_loc"]),
    ]
    passed = [
        record["median_wall_seconds"] <= 5,
        worst_mib <= 64,
        record["release_binary_bytes"] <= 32 * 1024 * 1024,
        len(record["direct_runtime_crates"]) <= 8,
        record["non_test_rust_loc"] <= 1500,
    ]
    lines = [
        "# Observed JEPA native workflow evidence",
        "",
        f"Date: {datetime.fromisoformat(record['environment']['benchmark_started_utc']).date().isoformat()}.",
        "",
        "These are measurements of the bundled original toy fixture and fixed protocol only. "
        "They are not general representation-quality, sample-efficiency, safety, production-readiness, "
        "or superiority claims.",
        "",
        "## Exact source and environment",
        "",
        f"- **Benchmark source commit:** `{record['source_commit']}`.",
        f"- **Release binary SHA-256:** `{record['release_binary_sha256']}`.",
        f"- Raw evidence root: `{raw_root}`.",
        "- The exact HEAD and a clean source tree were verified before timing and again before rendering.",
        "- One warmup and ten measured runs used fresh 32-step output directories, GNU time, "
        "`OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, and fresh network namespaces.",
        "",
        json_block(record["environment"]),
        "",
        "## Canonical command and all run records",
        "",
        "```sh",
        "/usr/bin/time -v -o TIME unshare -n env OMP_NUM_THREADS=2 "
        "CARGO_SELECTED_JEPA_BINARY run --output FRESH_DIR --steps 32",
        "```",
        "",
        "`CARGO_SELECTED_JEPA_BINARY` is the executable path emitted by the controlled Cargo JSON "
        "release build and recorded in the environment evidence, never an assumed default path.",
        "",
        "When direct namespace creation is denied, the recorded command uses the successfully probed "
        "`sudo -n unshare` fallback instead. No run is attempted when both probes fail.",
        "",
        "| Run | Exit | Wall seconds | Maximum RSS (KiB) | stdout SHA-256 | stderr SHA-256 |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for run in runs:
        lines.append(
            f"| {run['name']} | {run['exit_code']} | {number(run['wall_seconds'])} | "
            f"{run['maximum_rss_kib']} | `{run['stdout_sha256']}` | `{run['stderr_sha256']}` |"
        )
    lines.extend(
        [
            "",
            "Aggregates exclude the warmup:",
            "",
            "| Metric | Median | Range |",
            "| --- | ---: | ---: |",
            f"| Wall seconds | {number(statistics.median(walls))} | "
            f"{number(min(walls))}–{number(max(walls))} |",
            f"| Maximum RSS (KiB) | {number(statistics.median(rss))} | {min(rss)}–{max(rss)} |",
            "",
            f"Worst measured RSS was **{number(worst_mib)} MiB**.",
            "",
            "## Applicable design budgets",
            "",
            "| Measurement | Observed | Target | Result |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for metric, value, ok in zip(METRICS, observed, passed, strict=True):
        lines.append(f"| {metric['label']} | {value} | {metric['target']} | {'pass' if ok else '**miss**'} |")
    lines.extend(
        [
            "",
            "Direct runtime crates: " + ", ".join(f"`{name}`" for name in record["direct_runtime_crates"]) + ".",
            "",
            "Non-test Rust LOC counts physical lines in `src/**/*.rs` before each file's first "
            "`#[cfg(test)]` boundary; external test files and inline test modules are excluded. "
            "No generation or resume metric exists for this implementation.",
            "",
            "## Fixtures and tokenizer",
            "",
            json_block(record["fixtures"]),
            "",
            "## Generated evaluation",
            "",
            "The complete warmup `evaluation.json` object follows, including configuration, every loss "
            "record, collapse diagnostics, retrieval baselines, and artifact identities.",
            "",
            json_block(record["evaluation"]),
            "",
            "## Warmup artifact sizes",
            "",
            json_block(record["artifact_sizes"]),
            "",
            "All values above come from the identified binary, source tree, host, GNU-time records, and "
            "fresh generated artifacts. Equality is reported as equality, not improvement.",
            "",
        ]
    )
    return "\n".join(lines)


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def benchmark() -> tuple[Path, Path]:
    source_commit = clean_head()
    binary = build_release_binary()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f"release binary is missing or not executable: {binary}")
    binary_sha256 = sha256_file(binary)
    binary_bytes = binary.stat().st_size
    print(
        json.dumps(
            {
                "source_commit": source_commit,
                "release_binary": str(binary),
                "release_binary_sha256": binary_sha256,
                "release_binary_bytes": binary_bytes,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    started = datetime.now(timezone.utc).isoformat()
    isolation, probes = probe_isolation()
    UNSHARE[:] = isolation
    raw_root = Path(f"/var/tmp/composable-slm-jepa-{source_commit}")
    raw_root.mkdir(parents=True, exist_ok=False)
    environment = {
        "benchmark_started_utc": started,
        "cargo": command_text(["cargo", "--version"]),
        "cargo_build_jobs": "2",
        "cargo_target_dir": str((CRATE / "target").resolve()),
        "release_binary": str(binary),
        "release_build_command": RELEASE_BUILD_COMMAND,
        "cpu": cpu_model(),
        "gnu_time": command_text(["/usr/bin/time", "--version"]).splitlines()[0],
        "host": platform.node(),
        "kernel": platform.release(),
        "logical_cpus": os.cpu_count(),
        "network_isolation_probes": probes,
        "omp_num_threads": "2",
        "os": operating_system(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "rustc": command_text(["rustc", "--version"]),
        "selected_isolation": isolation,
        "source_tree_clean_before": True,
    }
    records = []
    for index in range(11):
        name = "warmup" if index == 0 else f"run-{index:02d}"
        fresh = raw_root / name
        fresh.mkdir(parents=True)
        timing = fresh / "time.txt"
        result = subprocess.run(
            measured_command(binary, fresh / "out", timing),
            cwd=CRATE,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "2",
                "CARGO_BUILD_JOBS": "2",
                "LC_ALL": "C",
            },
            text=True,
            capture_output=True,
            check=False,
        )
        wall, rss_kib = parse_time(timing.read_bytes())
        records.append(
            {
                "name": name,
                "exit_code": result.returncode,
                "wall_seconds": wall,
                "maximum_rss_kib": rss_kib,
                "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
                "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest(),
            }
        )
        if result.returncode != 0:
            raise RuntimeError(f"canonical run {name} failed: {result.stderr.strip()}")
    clean_head(source_commit)
    environment["source_tree_clean_after"] = True
    environment["benchmark_finished_utc"] = datetime.now(timezone.utc).isoformat()
    fixtures, evaluation, artifact_sizes = generated_observations(raw_root / "warmup" / "out")
    measured = records[1:]
    record = {
        "source_commit": source_commit,
        "release_binary_sha256": binary_sha256,
        "release_binary_bytes": binary_bytes,
        "warmup": records[0],
        "measured": measured,
        "median_wall_seconds": statistics.median(run["wall_seconds"] for run in measured),
        "worst_rss_mib": max(run["maximum_rss_kib"] for run in measured) / 1024,
        "direct_runtime_crates": direct_runtime_crates(),
        "non_test_rust_loc": non_test_rust_loc(),
        "environment": environment,
        "fixtures": fixtures,
        "evaluation": evaluation,
        "artifact_sizes": artifact_sizes,
    }
    raw_path = raw_root / "performance.json"
    write_json(raw_path, record)
    report_path = CRATE / "docs" / "PERF.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_performance(record, raw_root), encoding="utf-8")
    return raw_path, report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        raw_path, report_path = benchmark()
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"benchmark: error: {error}", file=sys.stderr)
        return 1
    print(json.dumps({"performance": str(raw_path), "report": str(report_path)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
