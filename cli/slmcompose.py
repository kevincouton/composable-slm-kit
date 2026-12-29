#!/usr/bin/env python3
"""Decision catalog, blueprint, scaffolding, and verification CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parent.parent
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
REQUIRED_PROJECT_FILES = ("slm-project.json", "README.md", "smoke.py")
INITIAL_LAYERS = {
    "data",
    "tokenization",
    "model",
    "training",
    "adaptation",
    "preference",
    "evaluation",
    "artifacts",
    "serving",
}

OBJECTIVES = ("assistant", "learn", "chat", "domain", "preference", "distill")
BASE_MODELS = ("none", "yes", "sft")
DATA_KINDS = ("none", "toy", "conversations", "domain-text", "preferences", "teacher-logits")
COMPUTE_KINDS = ("cpu", "gpu")
YES_NO = ("yes", "no")

# The order is intentional: adopt first, then the smallest training intervention.
RULE_TABLE = (
    {
        "objective": "assistant",
        "base_models": ("yes", "sft"),
        "data": ("none",),
        "recommendation": "adopt-existing",
        "rationale": "A suitable existing SLM is the smallest solution for a generic assistant goal.",
    },
    {
        "objective": "learn",
        "base_models": ("none",),
        "data": ("toy",),
        "recommendation": "scratch-toy-dialog",
        "rationale": "A tiny from-scratch dialog project exposes training mechanics without requiring a base model.",
    },
    {
        "objective": "chat",
        "base_models": ("yes", "sft"),
        "data": ("conversations",),
        "recommendation": "sft-existing-slm",
        "rationale": "Conversation data and a compatible base call for supervised fine-tuning.",
    },
    {
        "objective": "domain",
        "base_models": ("yes", "sft"),
        "data": ("domain-text",),
        "recommendation": "domain-lora",
        "rationale": "A compatible base plus domain data fits parameter-efficient LoRA adaptation.",
    },
    {
        "objective": "preference",
        "base_models": ("sft",),
        "data": ("preferences",),
        "recommendation": "preference-dpo",
        "rationale": "Chosen/rejected pairs can optimize an existing SFT checkpoint with offline DPO.",
    },
    {
        "objective": "distill",
        "base_models": BASE_MODELS,
        "data": ("teacher-logits",),
        "recommendation": "logit-distillation",
        "rationale": "Aligned teacher logits and compatible tokenizers enable logit-level distillation.",
    },
)


FIXTURES = {
    "scratch-toy-dialog": {
        "data/pretrain.jsonl": [{"text": "The sky is blue."}],
        "data/sft.jsonl": [{
            "conversations": [
                {"role": "user", "content": "What color is the sky?"},
                {"role": "assistant", "content": "The sky is blue."},
            ]
        }],
    },
    "sft-existing-slm": {
        "data/sft.jsonl": [{
            "conversations": [
                {"role": "user", "content": "Count to three."},
                {"role": "assistant", "content": "One, two, three."},
            ]
        }],
    },
    "domain-lora": {
        "data/domain.jsonl": [{
            "text": "In this example corpus, a widget is a small reusable interface control."
        }],
    },
    "preference-dpo": {
        "data/preferences.jsonl": [{
            "chosen": "Two plus two equals four.",
            "rejected": "Two plus two equals five.",
        }],
    },
    "logit-distillation": {
        "data/distillation.jsonl": [{
            "input_ids": [0, 1],
            "teacher_logits": [[0.1, 0.9], [0.8, 0.2]],
        }],
    },
    "jepa-encoder": {
        "data/jepa.jsonl": [{
            "text": "The sky is blue.", "context_spans": [[4, 7]],
            "target_spans": [[11, 15]], "split": "train",
        }],
        "data/retrieval.jsonl": [
            {"text": "Berry pigment is warm.", "span": [0, 5], "label": "warm", "split": "support"},
            {"text": "Sky pigment is cool.", "span": [0, 3], "label": "cool", "split": "support"},
            {"text": "Tomato pigment is warm.", "span": [0, 6], "label": "warm", "split": "query"},
            {"text": "Ocean pigment is cool.", "span": [0, 5], "label": "cool", "split": "query"},
        ],
    },
}


class UserError(Exception):
    """Concise command-input or repository-contract failure."""


class KitError(Exception):
    """Missing, ambiguous, or mismatched kit checkout."""


def emit(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise UserError(f"Missing required file: {path}") from error
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise UserError(f"Invalid JSON in {path}: {error}") from error
    if not isinstance(value, dict):
        raise UserError(f"Expected a JSON object in {path}")
    return value


def load_catalog(root: Path = ROOT) -> dict[str, Any]:
    return read_json(root / "catalog" / "components.json")


def load_blueprints(root: Path = ROOT) -> dict[str, Any]:
    return read_json(root / "blueprints" / "archetypes.json")


def load_manifest(root: Path = ROOT) -> dict[str, Any]:
    return read_json(root / "implementations" / "manifest.json")


def blueprint_map(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    records = load_blueprints(root).get("archetypes")
    if not isinstance(records, list):
        raise UserError("blueprints/archetypes.json must contain an archetypes array")
    result = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise UserError("Every blueprint must be an object with a string id")
        if record["id"] in result:
            raise UserError(f"Duplicate blueprint id: {record['id']}")
        result[record["id"]] = record
    return result


def validate_repository(root: Path = ROOT) -> None:
    """Validate catalog references and planned/proven status consistency."""
    catalog = load_catalog(root)
    blueprints = load_blueprints(root)
    manifest = load_manifest(root)
    components = catalog.get("components")
    archetypes = blueprints.get("archetypes")
    implementations = manifest.get("implementations")
    if not all(isinstance(value, list) for value in (components, archetypes, implementations)):
        raise UserError("Catalog, blueprint, and implementation records must be arrays")

    component_by_id: dict[str, dict[str, Any]] = {}
    for component in components:
        if not isinstance(component, dict) or not isinstance(component.get("id"), str):
            raise UserError("Every catalog component must have a string id")
        component_id = component["id"]
        if component_id in component_by_id:
            raise UserError(f"Duplicate component id: {component_id}")
        if component.get("layer") not in INITIAL_LAYERS:
            raise UserError(f"Unknown component layer for {component_id}")
        repository = urlparse(component.get("repository_url", ""))
        if repository.scheme != "https" or not repository.netloc:
            raise UserError(f"Component {component_id} needs a valid HTTPS repository_url")
        pairings = component.get("pairings")
        if not isinstance(pairings, list) or not all(isinstance(item, str) for item in pairings):
            raise UserError(f"Component {component_id} pairings must be string arrays")
        component_by_id[component_id] = component

    for component in components:
        unknown = set(component["pairings"]) - set(component_by_id)
        if unknown:
            raise UserError(f"Unknown component pairings for {component['id']}: {sorted(unknown)}")

    manifest_by_archetype: dict[str, dict[str, Any]] = {}
    for entry in implementations:
        if not isinstance(entry, dict) or not isinstance(entry.get("archetype"), str):
            raise UserError("Every implementation entry must have a string archetype")
        archetype = entry["archetype"]
        if archetype in manifest_by_archetype:
            raise UserError(f"Duplicate implementation manifest entry: {archetype}")
        manifest_by_archetype[archetype] = entry

    if set(manifest_by_archetype) != set(blueprint_map(root)):
        raise UserError("Implementation manifest must cover every blueprint exactly once")

    for blueprint in archetypes:
        blueprint_id = blueprint["id"]
        status = blueprint.get("implementation_status")
        if status not in {"planned", "implemented"}:
            raise UserError(f"Invalid implementation status for {blueprint_id}")
        expected_manifest_status = "planned" if status == "planned" else "proven"
        entry = manifest_by_archetype[blueprint_id]
        if entry.get("status") != expected_manifest_status:
            raise UserError(f"Manifest status does not match blueprint {blueprint_id}")
        expected_dir = f"implementations/{blueprint_id}"
        if entry.get("dir") != expected_dir or entry.get("id") != blueprint_id:
            raise UserError(f"Manifest directory or id does not match blueprint {blueprint_id}")
        if status == "implemented":
            implementation_dir = root / expected_dir
            quality_record = implementation_dir / "docs" / "PERF.md"
            try:
                quality_text = quality_record.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as error:
                raise UserError(f"Implemented blueprint {blueprint_id} needs a readable quality record") from error
            if not quality_text.strip():
                raise UserError(f"Implemented blueprint {blueprint_id} needs an observed quality record")
            smoke_script = implementation_dir / "scripts" / "smoke.sh"
            if not smoke_script.is_file():
                raise UserError(f"Implemented blueprint {blueprint_id} needs a smoke script")
        required_fixtures = blueprint.get("required_fixtures")
        if (
            not isinstance(required_fixtures, list)
            or not required_fixtures
            or not all(isinstance(relative, str) and relative for relative in required_fixtures)
            or len(required_fixtures) != len(set(required_fixtures))
        ):
            raise UserError(f"Blueprint {blueprint_id} needs unique, non-empty required_fixtures")
        required_layers = blueprint.get("required_layers")
        if not isinstance(required_layers, dict) or not required_layers:
            raise UserError(f"Blueprint {blueprint_id} needs required_layers")
        for layer, component_ids in required_layers.items():
            if layer not in INITIAL_LAYERS or not isinstance(component_ids, list) or not component_ids:
                raise UserError(f"Invalid required layer {layer} in {blueprint_id}")
            for component_id in component_ids:
                component = component_by_id.get(component_id)
                if component is None:
                    raise UserError(f"Unknown component {component_id} in {blueprint_id}")
                if component["layer"] != layer:
                    raise UserError(f"Component {component_id} does not belong to layer {layer}")


def normalized_choice(value: str, name: str, choices: tuple[str, ...]) -> str:
    normalized = value.strip().lower()
    if normalized not in choices:
        raise UserError(f"Invalid {name}: {value}; choose from {', '.join(choices)}")
    return normalized


def diagnose(answers: dict[str, str]) -> dict[str, Any]:
    objective = normalized_choice(answers["objective"], "objective", OBJECTIVES)
    base_model = normalized_choice(answers["base_model"], "base model", BASE_MODELS)
    data = normalized_choice(answers["data"], "data", DATA_KINDS)
    normalized_choice(answers["compute"], "compute", COMPUTE_KINDS)

    if objective == "preference" and base_model != "sft":
        raise UserError("preference-dpo requires an SFT base; complete SFT before preference optimization")
    if objective == "distill":
        compatible = normalized_choice(
            answers.get("tokenizer_compatible", "no"), "tokenizer compatibility", YES_NO
        )
        if data != "teacher-logits":
            raise UserError("logit-distillation requires teacher logits aligned to the student inputs")
        if compatible != "yes":
            raise UserError("logit-distillation requires compatible teacher and student tokenizers")

    for rule in RULE_TABLE:
        if rule["objective"] != objective:
            continue
        if base_model not in rule["base_models"]:
            if objective == "learn":
                raise UserError("scratch-toy-dialog is for learning without a base model")
            raise UserError(f"{objective} requires a base model compatible with the selected rule")
        if data not in rule["data"]:
            raise UserError(f"{rule['recommendation']} requires data={rule['data'][0]}")
        result = {
            "recommendation": rule["recommendation"],
            "rationale": rule["rationale"],
        }
        if rule["recommendation"] != "adopt-existing":
            blueprint = blueprint_map()[rule["recommendation"]]
            result["implementation_status"] = blueprint["implementation_status"]
        return result
    raise UserError(f"No deterministic rule matches objective {objective}")


def ask_choice(question: str, choices: tuple[str, ...]) -> str:
    print(question, file=sys.stderr)
    for index, choice in enumerate(choices, 1):
        print(f"  {index}) {choice}", file=sys.stderr)
    while True:
        try:
            print("> ", end="", file=sys.stderr, flush=True)
            raw = input().strip()
        except EOFError as error:
            raise UserError("Interactive input ended; provide all answers with CLI flags") from error
        if raw.isdigit() and 1 <= int(raw) <= len(choices):
            return choices[int(raw) - 1]
        if raw in choices:
            return raw
        print(f"Choose one of: {', '.join(choices)}", file=sys.stderr)


def collect_answers(args: argparse.Namespace) -> dict[str, str]:
    answers = {
        "objective": args.objective or ask_choice("Objective?", OBJECTIVES),
        "base_model": args.base_model or ask_choice("Base model?", BASE_MODELS),
        "data": args.data or ask_choice("Available data?", DATA_KINDS),
        "compute": args.compute or ask_choice("Compute?", COMPUTE_KINDS),
        "tokenizer_compatible": args.tokenizer_compatible or "no",
    }
    if answers["objective"] == "distill" and args.tokenizer_compatible is None:
        answers["tokenizer_compatible"] = ask_choice("Are teacher and student tokenizers compatible?", YES_NO)
    return answers


def current_kit_commit(root: Path) -> str:
    if not root.is_dir():
        raise KitError(f"Kit checkout does not exist: {root}; set SLMCOMPOSE_KIT_ROOT to the pinned checkout")
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise KitError(f"Cannot inspect Git checkout {root}: {error}") from error
    commit = result.stdout.strip()
    if result.returncode != 0 or not COMMIT_RE.fullmatch(commit):
        raise KitError(f"Kit root is not a usable Git checkout: {root}; set SLMCOMPOSE_KIT_ROOT to the pinned checkout")
    return commit


def project_readme(project_name: str, archetype: str, status: str) -> str:
    return f"""# {project_name}

Generated by composable-slm-kit for the `{archetype}` blueprint.
Implementation status: **{status}**.

Set `SLMCOMPOSE_KIT_ROOT` to the kit checkout recorded by the full commit in
`slm-project.json`, then run structural verification from this directory:

```sh
python \"$SLMCOMPOSE_KIT_ROOT/cli/slmcompose.py\" verify .
```

Original toy fixtures under `data/` demonstrate the selected input schema; they
are not training-quality corpora. When a proven implementation is available,
request its network-free smoke check through the generated entry point:

```sh
python smoke.py
```

A planned blueprint exits with `implementation not available`; scaffolding does
not train a model or download data, weights, or implementation code.
"""


def smoke_entry_point() -> str:
    return """#!/usr/bin/env python3
\"\"\"Run the pinned kit's network-free smoke verification.\"\"\"

import os
from pathlib import Path
import subprocess
import sys

kit_root = os.environ.get("SLMCOMPOSE_KIT_ROOT")
if not kit_root:
    print("Set SLMCOMPOSE_KIT_ROOT to the pinned composable-slm-kit checkout", file=sys.stderr)
    raise SystemExit(3)
project = Path(__file__).resolve().parent
cli = Path(kit_root).expanduser().resolve() / "cli" / "slmcompose.py"
raise SystemExit(subprocess.call([sys.executable, str(cli), "verify", str(project), "--smoke"]))
"""


def cmd_scaffold(args: argparse.Namespace) -> int:
    # Resolve the provenance pin before creating any project content.
    commit = current_kit_commit(ROOT)
    blueprints = blueprint_map()
    if args.archetype not in blueprints:
        raise UserError(f"Unknown archetype: {args.archetype}")
    if not args.name.strip():
        raise UserError("Project name must not be empty")
    blueprint = blueprints[args.archetype]
    catalog = load_catalog()
    destination = Path(args.output).expanduser().resolve()
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise UserError(f"Refusing to overwrite non-empty destination: {destination}")

    project = {
        "schema_version": 1,
        "project_name": args.name,
        "archetype": args.archetype,
        "implementation_status": blueprint["implementation_status"],
        "kit_version": catalog["kit_version"],
        "kit_commit": commit,
    }
    files = {
        "slm-project.json": json.dumps(project, indent=2, sort_keys=True) + "\n",
        "README.md": project_readme(args.name, args.archetype, blueprint["implementation_status"]),
        "smoke.py": smoke_entry_point(),
    }
    for relative, records in FIXTURES[args.archetype].items():
        files[relative] = "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        )
    destination.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        output_file = destination / relative
        output_file.parent.mkdir(parents=True, exist_ok=True)
        output_file.write_text(content, encoding="utf-8")
    emit({"output": str(destination), "archetype": args.archetype, "implementation_status": project["implementation_status"]})
    return 0


def load_project(project_dir: Path) -> dict[str, Any]:
    """Load and validate project-local input before consulting any checkout."""
    project = read_json(project_dir / "slm-project.json")
    for relative in REQUIRED_PROJECT_FILES[1:]:
        path = project_dir / relative
        if not path.is_file():
            raise UserError(f"Missing required generated file: {path}")
    required = {
        "schema_version",
        "project_name",
        "archetype",
        "implementation_status",
        "kit_version",
        "kit_commit",
    }
    if not required <= project.keys():
        raise UserError(f"Project manifest is missing fields: {sorted(required - project.keys())}")
    if type(project["schema_version"]) is not int or project["schema_version"] != 1:
        raise UserError("schema_version must be the integer 1")
    if not isinstance(project["kit_version"], str) or not project["kit_version"].strip():
        raise UserError("kit_version must be a non-empty string")
    if not isinstance(project["project_name"], str) or not project["project_name"].strip():
        raise UserError("project_name must be a non-empty string")
    if not isinstance(project["archetype"], str):
        raise UserError("archetype must be a string")
    if not isinstance(project["kit_commit"], str) or not COMMIT_RE.fullmatch(project["kit_commit"]):
        raise UserError("kit_commit must be a full 40-character lowercase Git commit")
    return project


def validate_project_blueprint(
    project_dir: Path, project: dict[str, Any], kit_root: Path
) -> dict[str, Any]:
    """Apply blueprint and fixture contracts from the effective pinned checkout."""
    blueprints = blueprint_map(kit_root)
    archetype = project["archetype"]
    if archetype not in blueprints:
        raise UserError(f"Unknown project archetype: {archetype}")
    if project["implementation_status"] != blueprints[archetype]["implementation_status"]:
        raise UserError("Project implementation_status does not match its blueprint")
    for relative in blueprints[archetype]["required_fixtures"]:
        path = project_dir / relative
        if not path.is_file():
            raise UserError(f"Missing required generated fixture: {path}")
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as error:
            raise UserError(f"Cannot read generated fixture {path}: {error}") from error
        if not lines:
            raise UserError(f"Generated fixture is empty: {path}")
        for line_number, line in enumerate(lines, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise UserError(f"Invalid JSON in {path} line {line_number}") from error
            if not isinstance(record, dict):
                raise UserError(f"Expected an object in {path} line {line_number}")
    return blueprints[archetype]


def cmd_verify(args: argparse.Namespace) -> int:
    project_dir = Path(args.project).expanduser().resolve()
    kit_root = Path(os.environ.get("SLMCOMPOSE_KIT_ROOT") or ROOT).expanduser().resolve()
    project = load_project(project_dir)
    try:
        actual_commit = current_kit_commit(kit_root)
        if actual_commit != project["kit_commit"]:
            raise KitError(
                f"Kit commit mismatch: project needs {project['kit_commit']} but {kit_root} is {actual_commit}; "
                "check out the required commit or regenerate the project"
            )
    except KitError as error:
        print(str(error), file=sys.stderr)
        return 3
    validate_repository(kit_root)
    blueprint = validate_project_blueprint(project_dir, project, kit_root)
    if args.smoke:
        if blueprint["implementation_status"] == "planned":
            print(f"implementation not available for planned blueprint {blueprint['id']}", file=sys.stderr)
            return 4
        smoke_script = kit_root / "implementations" / blueprint["id"] / "scripts" / "smoke.sh"
        env = os.environ.copy()
        try:
            result = subprocess.run(
                ["bash", str(smoke_script)],
                cwd=smoke_script.parent.parent,
                env=env,
                text=True,
                capture_output=True,
                timeout=120,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"Smoke execution failed for {blueprint['id']}: {error}", file=sys.stderr)
            return 4
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip()
            print(f"Smoke failed for {blueprint['id']} with exit {result.returncode}: {detail}", file=sys.stderr)
            return 4
        emit({
            "status": "verified",
            "archetype": blueprint["id"],
            "kit_commit": actual_commit,
            "smoke": "passed",
        })
        return 0
    emit({"status": "verified", "archetype": blueprint["id"], "kit_commit": actual_commit})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    diagnose_parser = subparsers.add_parser("diagnose", help="Recommend the smallest valid SLM approach")
    diagnose_parser.add_argument("--objective")
    diagnose_parser.add_argument("--base-model")
    diagnose_parser.add_argument("--data")
    diagnose_parser.add_argument("--compute")
    diagnose_parser.add_argument("--tokenizer-compatible", choices=YES_NO)

    subparsers.add_parser("catalog", help="Print the component catalog as JSON")

    blueprint_parser = subparsers.add_parser("blueprint", help="Print one blueprint as JSON")
    blueprint_parser.add_argument("archetype")

    scaffold_parser = subparsers.add_parser("scaffold", help="Generate a thin, pinned project")
    scaffold_parser.add_argument("--archetype", required=True)
    scaffold_parser.add_argument("--name", required=True)
    scaffold_parser.add_argument("--output", required=True)

    verify_parser = subparsers.add_parser("verify", help="Verify a generated project without downloads")
    verify_parser.add_argument("project")
    verify_parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "diagnose":
            emit(diagnose(collect_answers(args)))
            return 0
        if args.command == "catalog":
            emit(load_catalog())
            return 0
        if args.command == "blueprint":
            blueprints = blueprint_map()
            if args.archetype not in blueprints:
                raise UserError(f"Unknown archetype: {args.archetype}")
            emit(blueprints[args.archetype])
            return 0
        if args.command == "scaffold":
            return cmd_scaffold(args)
        if args.command == "verify":
            return cmd_verify(args)
        raise UserError(f"Unknown command: {args.command}")
    except (UserError, KitError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
