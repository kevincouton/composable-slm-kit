"""Contract tests for the zero-dependency composable-slm-kit CLI."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from urllib.parse import urlparse

from cli import slmcompose


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cli" / "slmcompose.py"
BLUEPRINT_IDS = {
    "scratch-toy-dialog",
    "sft-existing-slm",
    "domain-lora",
    "preference-dpo",
    "logit-distillation",
    "jepa-encoder",
}
LAYERS = {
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


def run_cli(*args: str, input_text: str = "", env: dict[str, str] | None = None, timeout: int = 20) -> subprocess.CompletedProcess[str]:
    process_env = os.environ.copy()
    if env:
        process_env.update(env)
    return subprocess.run(
        [sys.executable, str(CLI), *args],
        cwd=ROOT,
        input=input_text,
        text=True,
        capture_output=True,
        env=process_env,
        timeout=timeout,
        check=False,
    )


def load_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


class DiagnosisTests(unittest.TestCase):
    def assert_recommendation(self, expected: str, *args: str) -> None:
        result = run_cli("diagnose", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["recommendation"], expected)
        self.assertTrue(payload["rationale"])

    def test_generic_assistant_with_suitable_base_adopts_existing(self) -> None:
        self.assert_recommendation(
            "adopt-existing",
            "--objective", "assistant",
            "--base-model", "yes",
            "--data", "none",
            "--compute", "cpu",
        )

    def test_learning_without_base_recommends_scratch_toy_dialog(self) -> None:
        self.assert_recommendation(
            "scratch-toy-dialog",
            "--objective", "learn",
            "--base-model", "none",
            "--data", "toy",
            "--compute", "cpu",
        )

    def test_chat_with_base_recommends_sft(self) -> None:
        self.assert_recommendation(
            "sft-existing-slm",
            "--objective", "chat",
            "--base-model", "yes",
            "--data", "conversations",
            "--compute", "gpu",
        )

    def test_domain_adaptation_with_base_recommends_lora(self) -> None:
        self.assert_recommendation(
            "domain-lora",
            "--objective", "domain",
            "--base-model", "yes",
            "--data", "domain-text",
            "--compute", "gpu",
        )

    def test_sft_base_and_preferences_recommend_dpo(self) -> None:
        self.assert_recommendation(
            "preference-dpo",
            "--objective", "preference",
            "--base-model", "sft",
            "--data", "preferences",
            "--compute", "gpu",
        )

    def test_teacher_logits_and_compatible_tokenizers_recommend_distillation(self) -> None:
        self.assert_recommendation(
            "logit-distillation",
            "--objective", "distill",
            "--base-model", "yes",
            "--data", "teacher-logits",
            "--compute", "gpu",
            "--tokenizer-compatible", "yes",
        )

    def test_dpo_without_sft_base_is_rejected(self) -> None:
        result = run_cli(
            "diagnose",
            "--objective", "preference",
            "--base-model", "none",
            "--data", "preferences",
            "--compute", "gpu",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("SFT", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_dpo_without_preferences_is_rejected(self) -> None:
        result = run_cli(
            "diagnose",
            "--objective", "preference",
            "--base-model", "sft",
            "--data", "conversations",
            "--compute", "gpu",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("preference", result.stderr.lower())

    def test_distillation_without_teacher_logits_is_rejected(self) -> None:
        result = run_cli(
            "diagnose",
            "--objective", "distill",
            "--base-model", "yes",
            "--data", "domain-text",
            "--compute", "gpu",
            "--tokenizer-compatible", "yes",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("teacher logits", result.stderr.lower())

    def test_distillation_with_incompatible_tokenizers_is_rejected(self) -> None:
        result = run_cli(
            "diagnose",
            "--objective", "distill",
            "--base-model", "yes",
            "--data", "teacher-logits",
            "--compute", "gpu",
            "--tokenizer-compatible", "no",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("tokenizer", result.stderr.lower())

    def test_interactive_and_flag_diagnostics_share_results(self) -> None:
        answers = "chat\nyes\nconversations\ngpu\n"
        interactive = run_cli("diagnose", input_text=answers)
        flags = run_cli(
            "diagnose",
            "--objective", "chat",
            "--base-model", "yes",
            "--data", "conversations",
            "--compute", "gpu",
        )
        self.assertEqual(interactive.returncode, 0, interactive.stderr)
        self.assertEqual(flags.returncode, 0, flags.stderr)
        self.assertEqual(json.loads(interactive.stdout), json.loads(flags.stdout))


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_json("catalog/components.json")
        cls.blueprints = load_json("blueprints/archetypes.json")
        cls.manifest = load_json("implementations/manifest.json")

    def test_component_ids_are_unique_and_cover_every_initial_layer(self) -> None:
        self.assertEqual(self.catalog["kit_version"], "0.2.0")
        components = self.catalog["components"]
        ids = [component["id"] for component in components]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({component["layer"] for component in components}, LAYERS)

    def test_component_metadata_and_pairings_are_valid(self) -> None:
        components = self.catalog["components"]
        ids = {component["id"] for component in components}
        required = {
            "id", "layer", "package", "repository_url", "license", "maturity",
            "role", "pairings", "hardware_notes", "limitations",
        }
        for component in components:
            with self.subTest(component=component["id"]):
                self.assertTrue(required <= component.keys())
                parsed = urlparse(component["repository_url"])
                self.assertEqual(parsed.scheme, "https")
                self.assertTrue(parsed.netloc)
                self.assertTrue(component["package"])
                self.assertTrue(component["license"])
                self.assertTrue(component["role"])
                self.assertTrue(component["limitations"])
                self.assertLessEqual(set(component["pairings"]), ids)

    def test_six_blueprints_have_complete_valid_component_references(self) -> None:
        blueprints = self.blueprints["archetypes"]
        self.assertEqual({blueprint["id"] for blueprint in blueprints}, BLUEPRINT_IDS)
        self.assertEqual(len(blueprints), 6)
        components = {component["id"]: component for component in self.catalog["components"]}
        required = {
            "when_to_choose", "when_not_to_choose", "required_layers",
            "minimum_data_schema", "prerequisites", "evaluation_requirements",
            "hardware_assumptions", "implementation_status", "adopt_instead",
            "required_fixtures",
        }
        for blueprint in blueprints:
            with self.subTest(blueprint=blueprint["id"]):
                self.assertTrue(required <= blueprint.keys())
                expected_status = "implemented" if blueprint["id"] in {"scratch-toy-dialog", "jepa-encoder"} else "planned"
                self.assertEqual(blueprint["implementation_status"], expected_status)
                self.assertTrue(blueprint["adopt_instead"])
                self.assertTrue(blueprint["required_fixtures"])
                self.assertEqual(
                    len(blueprint["required_fixtures"]),
                    len(set(blueprint["required_fixtures"])),
                )
                for layer, component_ids in blueprint["required_layers"].items():
                    self.assertIn(layer, LAYERS)
                    self.assertTrue(component_ids)
                    for component_id in component_ids:
                        self.assertIn(component_id, components)
                        self.assertEqual(components[component_id]["layer"], layer)

    def test_manifest_matches_blueprint_statuses_and_directories(self) -> None:
        entries = self.manifest["implementations"]
        by_archetype = {entry["archetype"]: entry for entry in entries}
        self.assertEqual(len(by_archetype), len(entries))
        self.assertEqual(set(by_archetype), BLUEPRINT_IDS)
        for blueprint in self.blueprints["archetypes"]:
            entry = by_archetype[blueprint["id"]]
            with self.subTest(blueprint=blueprint["id"]):
                expected_status = "proven" if blueprint["id"] in {"scratch-toy-dialog", "jepa-encoder"} else "planned"
                self.assertEqual(entry["status"], expected_status)
                self.assertEqual(
                    entry["dir"], f"implementations/{blueprint['id']}"
                )


    def test_jepa_blueprint_is_proven_representation_learning(self) -> None:
        blueprints = {item["id"]: item for item in self.blueprints["archetypes"]}
        self.assertIn("jepa-encoder", blueprints)
        blueprint = blueprints["jepa-encoder"]
        self.assertEqual(blueprint["implementation_status"], "implemented")
        manifest_entry = next(
            item for item in self.manifest["implementations"]
            if item["archetype"] == "jepa-encoder"
        )
        self.assertEqual(manifest_entry["status"], "proven")

        design = blueprint["experiment_design"]
        self.assertIn("context encoder", design["context_encoder"].lower())
        self.assertIn("predictor", design["predictor"].lower())
        target_encoder = design["target_encoder"].lower()
        self.assertIn("stop-gradient", target_encoder)
        self.assertIn("ema", target_encoder)
        self.assertIn("target encoder", target_encoder)
        self.assertIn("latent prediction loss", design["objective"].lower())
        self.assertIn("target embeddings", design["objective"].lower())
        conditioning = design["conditioning"].lower()
        self.assertIn("positional", conditioning)
        self.assertIn("target", conditioning)

        schema = blueprint["minimum_data_schema"]["jepa_record"]
        self.assertIn("context_spans", schema)
        self.assertIn("target_spans", schema)
        evaluation = " ".join(blueprint["evaluation_requirements"]).lower()
        for required in (
            "collapse", "embedding variance", "linear probe", "retrieval",
            "latent loss alone",
        ):
            self.assertIn(required, evaluation)
        generation = blueprint["generation_boundary"].lower()
        for required in (
            "not an autoregressive text generator", "scratch-toy-dialog",
            "decoder", "separate generative objective",
        ):
            self.assertIn(required, generation)
        budgets = " ".join(design["design_targets"] + blueprint["hardware_assumptions"]).lower()
        self.assertIn("design target", budgets)
        self.assertIn("measured", budgets)
        claim_limits = blueprint["claim_limits"].lower()
        for required in ("sample efficiency", "quality", "speed", "not guaranteed"):
            self.assertIn(required, claim_limits)

    def test_catalog_command_emits_machine_readable_catalog(self) -> None:
        result = run_cli("catalog")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), self.catalog)

    def test_blueprint_command_emits_selected_planned_recipe(self) -> None:
        result = run_cli("blueprint", "domain-lora")
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["id"], "domain-lora")
        self.assertEqual(payload["implementation_status"], "planned")


class ScaffoldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.base = Path(self.tempdir.name)
        self.project = self.base / "my-slm"

    def scaffold(self, archetype: str = "scratch-toy-dialog") -> subprocess.CompletedProcess[str]:
        return run_cli(
            "scaffold",
            "--archetype", archetype,
            "--name", "my-slm",
            "--output", str(self.project),
        )

    def test_scaffold_contains_full_commit_and_repeatable_files(self) -> None:
        first = self.scaffold()
        self.assertEqual(first.returncode, 0, first.stderr)
        manifest_path = self.project / "slm-project.json"
        readme_path = self.project / "README.md"
        self.assertTrue(manifest_path.is_file())
        self.assertTrue(readme_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(manifest),
            {"schema_version", "project_name", "archetype", "implementation_status", "kit_version", "kit_commit"},
        )
        self.assertEqual(manifest["project_name"], "my-slm")
        self.assertEqual(manifest["archetype"], "scratch-toy-dialog")
        self.assertEqual(manifest["implementation_status"], "implemented")
        self.assertRegex(manifest["kit_commit"], re.compile(r"^[0-9a-f]{40}$"))
        actual_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            capture_output=True, check=True,
        ).stdout.strip()
        self.assertEqual(manifest["kit_commit"], actual_commit)
        self.assertNotIn(str(ROOT), readme_path.read_text(encoding="utf-8"))

        first_files = {
            str(path.relative_to(self.project)): path.read_bytes()
            for path in self.project.rglob("*") if path.is_file()
        }
        self.project.rename(self.base / "first")
        second = self.scaffold()
        self.assertEqual(second.returncode, 0, second.stderr)
        second_files = {
            str(path.relative_to(self.project)): path.read_bytes()
            for path in self.project.rglob("*") if path.is_file()
        }
        self.assertEqual(first_files, second_files)

    def test_every_scaffold_contains_original_fixture_and_entry_point(self) -> None:
        fixture_paths = {
            "scratch-toy-dialog": {"data/pretrain.jsonl", "data/sft.jsonl"},
            "sft-existing-slm": {"data/sft.jsonl"},
            "domain-lora": {"data/domain.jsonl"},
            "preference-dpo": {"data/preferences.jsonl"},
            "logit-distillation": {"data/distillation.jsonl"},
            "jepa-encoder": {"data/jepa.jsonl", "data/retrieval.jsonl"},
        }
        for archetype in sorted(BLUEPRINT_IDS):
            with self.subTest(archetype=archetype):
                output = self.base / archetype
                result = run_cli(
                    "scaffold", "--archetype", archetype,
                    "--name", "my-slm", "--output", str(output),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue((output / "smoke.py").is_file())
                for relative in fixture_paths[archetype]:
                    rows = [
                        json.loads(line)
                        for line in (output / relative).read_text(encoding="utf-8").splitlines()
                    ]
                    self.assertTrue(rows)
                    self.assertTrue(all(isinstance(row, dict) for row in rows))

    def test_jepa_scaffold_has_valid_split_spans_and_two_label_retrieval(self) -> None:
        result = self.scaffold("jepa-encoder")
        self.assertEqual(result.returncode, 0, result.stderr)
        jepa = [
            json.loads(line)
            for line in (self.project / "data/jepa.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(jepa, [{
            "text": "The sky is blue.", "context_spans": [[4, 7]],
            "target_spans": [[11, 15]], "split": "train",
        }])
        record = jepa[0]
        encoded = record["text"].encode("utf-8")
        for start, end in record["context_spans"] + record["target_spans"]:
            self.assertTrue(0 <= start < end <= len(encoded))
            encoded[start:end].decode("utf-8")
        self.assertTrue(all(
            target_end <= context_start or context_end <= target_start
            for context_start, context_end in record["context_spans"]
            for target_start, target_end in record["target_spans"]
        ))

        retrieval = [
            json.loads(line)
            for line in (self.project / "data/retrieval.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(retrieval, [
            {"text": "Berry pigment is warm.", "span": [0, 5], "label": "warm", "split": "support"},
            {"text": "Sky pigment is cool.", "span": [0, 3], "label": "cool", "split": "support"},
            {"text": "Tomato pigment is warm.", "span": [0, 6], "label": "warm", "split": "query"},
            {"text": "Ocean pigment is cool.", "span": [0, 5], "label": "cool", "split": "query"},
        ])
        self.assertEqual({row["split"] for row in retrieval}, {"support", "query"})
        self.assertEqual({row["label"] for row in retrieval}, {"warm", "cool"})
        for row in retrieval:
            start, end = row["span"]
            raw = row["text"].encode("utf-8")
            self.assertTrue(0 <= start < end <= len(raw))
            raw[start:end].decode("utf-8")

    def test_generated_entry_point_delegates_to_pinned_planned_smoke(self) -> None:
        self.assertEqual(self.scaffold("domain-lora").returncode, 0)
        env = os.environ.copy()
        env["SLMCOMPOSE_KIT_ROOT"] = str(ROOT)
        result = subprocess.run(
            [sys.executable, str(self.project / "smoke.py")],
            text=True, capture_output=True, env=env, timeout=20, check=False,
        )
        self.assertEqual(result.returncode, 4)
        self.assertIn("implementation not available", result.stderr)

    def test_scaffold_refuses_nonempty_destination(self) -> None:
        self.project.mkdir()
        original = self.project / "keep.txt"
        original.write_text("do not overwrite\n", encoding="utf-8")
        result = self.scaffold()
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-empty", result.stderr)
        self.assertEqual(original.read_text(encoding="utf-8"), "do not overwrite\n")
        self.assertFalse((self.project / "slm-project.json").exists())

    def test_scaffold_outside_git_checkout_fails_before_writing(self) -> None:
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "cli").mkdir()
        (outside / "cli" / "slmcompose.py").write_bytes(CLI.read_bytes())
        destination = self.base / "not-created"
        result = subprocess.run(
            [
                sys.executable, str(outside / "cli" / "slmcompose.py"),
                "scaffold", "--archetype", "scratch-toy-dialog",
                "--name", "my-slm", "--output", str(destination),
            ],
            text=True, capture_output=True, timeout=20, check=False,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Git checkout", result.stderr)
        self.assertFalse(destination.exists())

    def test_verify_valid_project_exits_zero(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        result = run_cli("verify", str(self.project))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("verified", result.stdout.lower())

    def test_verify_uses_effective_pinned_kit_root_for_repository_data(self) -> None:
        scaffold = self.scaffold()
        self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
        copied_root = self.base / "copied-cli"
        (copied_root / "cli").mkdir(parents=True)
        copied_cli = copied_root / "cli" / "slmcompose.py"
        copied_cli.write_bytes(CLI.read_bytes())
        for relative, value in (
            ("catalog/components.json", {"components": []}),
            ("blueprints/archetypes.json", {"archetypes": []}),
            ("implementations/manifest.json", {"implementations": []}),
        ):
            target = copied_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(value), encoding="utf-8")
        env = os.environ.copy()
        env["SLMCOMPOSE_KIT_ROOT"] = str(ROOT)
        result = subprocess.run(
            [sys.executable, str(copied_cli), "verify", str(self.project)],
            text=True, capture_output=True, env=env, timeout=20, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified")

    def test_verify_ignores_different_invoking_fixtures_and_blueprints(self) -> None:
        scaffold = self.scaffold()
        self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
        copied_root = self.base / "different-fixtures-cli"
        (copied_root / "cli").mkdir(parents=True)
        copied_cli = copied_root / "cli" / "slmcompose.py"
        copied_code = CLI.read_text(encoding="utf-8")
        fixture_declaration = "FIXTURES = {\n"
        self.assertIn(fixture_declaration, copied_code)
        copied_code = copied_code.replace(
            fixture_declaration,
            "FIXTURES = {}\nDIFFERENT_FIXTURES = {\n",
            1,
        )
        copied_cli.write_text(copied_code, encoding="utf-8")
        local_blueprints = copied_root / "blueprints"
        local_blueprints.mkdir()
        (local_blueprints / "archetypes.json").write_text(
            json.dumps({"archetypes": []}), encoding="utf-8"
        )
        env = os.environ.copy()
        env["SLMCOMPOSE_KIT_ROOT"] = str(ROOT)
        result = subprocess.run(
            [sys.executable, str(copied_cli), "verify", str(self.project)],
            text=True, capture_output=True, env=env, timeout=20, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified")

    def test_verify_requires_schema_version_one(self) -> None:
        scaffold = self.scaffold()
        self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
        path = self.project / "slm-project.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["schema_version"] = 2
        path.write_text(json.dumps(manifest), encoding="utf-8")
        result = run_cli("verify", str(self.project))
        self.assertEqual(result.returncode, 2)
        self.assertIn("schema_version", result.stderr)

    def test_verify_malformed_project_exits_two(self) -> None:
        self.project.mkdir()
        (self.project / "slm-project.json").write_text("{not-json", encoding="utf-8")
        result = run_cli("verify", str(self.project))
        self.assertEqual(result.returncode, 2)
        self.assertIn("slm-project.json", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_verify_rejects_invalid_manifest_scalar_fields(self) -> None:
        for field, value in (("schema_version", "1"), ("kit_version", 1)):
            with self.subTest(field=field):
                self.project = self.base / f"project-{field}"
                scaffold = self.scaffold()
                self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
                path = self.project / "slm-project.json"
                manifest = json.loads(path.read_text(encoding="utf-8"))
                manifest[field] = value
                path.write_text(json.dumps(manifest), encoding="utf-8")
                result = run_cli("verify", str(self.project))
                self.assertEqual(result.returncode, 2)
                self.assertIn(field, result.stderr)

    def test_verify_rejects_malformed_fixture_jsonl(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        fixture = self.project / "data" / "pretrain.jsonl"
        fixture.write_text("{not-json\n", encoding="utf-8")
        result = run_cli("verify", str(self.project))
        self.assertEqual(result.returncode, 2)
        self.assertIn("pretrain.jsonl", result.stderr)
        self.assertIn("line 1", result.stderr)

    def test_verify_unknown_archetype_exits_two(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        path = self.project / "slm-project.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["archetype"] = "not-a-blueprint"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        result = run_cli("verify", str(self.project))
        self.assertEqual(result.returncode, 2)
        self.assertIn("archetype", result.stderr)

    def test_verify_missing_kit_checkout_exits_three_with_remediation(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        missing = self.base / "missing-kit"
        result = run_cli(
            "verify", str(self.project), env={"SLMCOMPOSE_KIT_ROOT": str(missing)}
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("SLMCOMPOSE_KIT_ROOT", result.stderr)

    def test_verify_non_git_kit_checkout_exits_three(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        result = run_cli(
            "verify", str(self.project), env={"SLMCOMPOSE_KIT_ROOT": str(self.base)}
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("Git checkout", result.stderr)

    def test_verify_commit_mismatch_exits_three(self) -> None:
        self.assertEqual(self.scaffold().returncode, 0)
        other = self.base / "other-kit"
        other.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=other, check=True)
        (other / "file").write_text("different history\n", encoding="utf-8")
        subprocess.run(["git", "add", "file"], cwd=other, check=True)
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
             "commit", "-q", "-m", "different commit"],
            cwd=other, check=True,
        )
        result = run_cli(
            "verify", str(self.project), env={"SLMCOMPOSE_KIT_ROOT": str(other)}
        )
        self.assertEqual(result.returncode, 3)
        self.assertIn("mismatch", result.stderr.lower())

    def test_planned_blueprint_smoke_exits_four_without_training(self) -> None:
        self.assertEqual(self.scaffold("domain-lora").returncode, 0)
        result = run_cli("verify", str(self.project), "--smoke")
        self.assertEqual(result.returncode, 4)
        self.assertIn("implementation not available", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


class QualityGateTests(unittest.TestCase):
    def test_quality_gate_accepts_current_repository(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "quality_gate.py")],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=20,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["status"], "verified")

    def test_implemented_status_requires_directory_smoke_and_quality_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in (
                "catalog/components.json",
                "blueprints/archetypes.json",
                "implementations/manifest.json",
            ):
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / relative).read_bytes())
            blueprints_path = root / "blueprints/archetypes.json"
            blueprints = json.loads(blueprints_path.read_text(encoding="utf-8"))
            scratch = next(item for item in blueprints["archetypes"] if item["id"] == "scratch-toy-dialog")
            scratch["implementation_status"] = "implemented"
            blueprints_path.write_text(json.dumps(blueprints), encoding="utf-8")
            manifest_path = root / "implementations/manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = next(item for item in manifest["implementations"] if item["id"] == "scratch-toy-dialog")
            entry["status"] = "proven"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            jepa_entry = next(
                item for item in manifest["implementations"] if item["id"] == "jepa-encoder"
            )
            jepa_implementation = root / jepa_entry["dir"]
            (jepa_implementation / "docs").mkdir(parents=True)
            (jepa_implementation / "docs/PERF.md").write_text(
                "Observed JEPA smoke evidence\n", encoding="utf-8"
            )
            (jepa_implementation / "scripts").mkdir()
            (jepa_implementation / "scripts/smoke.sh").write_text(
                "#!/usr/bin/env bash\n", encoding="utf-8"
            )

            implementation = root / entry["dir"]
            implementation.mkdir(parents=True)
            with self.assertRaisesRegex(slmcompose.UserError, "quality"):
                slmcompose.validate_repository(root)
            (implementation / "docs").mkdir()
            (implementation / "docs/PERF.md").write_bytes(b"\xff")
            with self.assertRaisesRegex(slmcompose.UserError, "quality"):
                slmcompose.validate_repository(root)
            (implementation / "docs/PERF.md").write_text("Observed smoke evidence\n", encoding="utf-8")
            with self.assertRaisesRegex(slmcompose.UserError, "smoke"):
                slmcompose.validate_repository(root)
            (implementation / "scripts").mkdir()
            (implementation / "scripts/smoke.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            slmcompose.validate_repository(root)

class ImplementedSmokeTests(unittest.TestCase):
    def test_implemented_smoke_nonzero_child_exits_four_with_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            scaffold = run_cli(
                "scaffold", "--archetype", "scratch-toy-dialog",
                "--name", "my-slm", "--output", str(project),
            )
            self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
            manifest = json.loads((project / "slm-project.json").read_text(encoding="utf-8"))
            child = subprocess.CompletedProcess(
                args=["bash", "smoke.sh"], returncode=17,
                stdout="partial child output\n", stderr="specific child diagnostic\n",
            )
            stderr = io.StringIO()
            with (
                mock.patch.object(slmcompose, "current_kit_commit", return_value=manifest["kit_commit"]),
                mock.patch.object(slmcompose.subprocess, "run", return_value=child),
                mock.patch.object(sys, "stderr", stderr),
            ):
                returncode = slmcompose.main(["verify", str(project), "--smoke"])
            self.assertEqual(returncode, 4)
            self.assertIn("exit 17", stderr.getvalue())
            self.assertIn("specific child diagnostic", stderr.getvalue())

    def test_implemented_smoke_launch_and_timeout_errors_exit_four(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            scaffold = run_cli(
                "scaffold", "--archetype", "scratch-toy-dialog",
                "--name", "my-slm", "--output", str(project),
            )
            self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
            manifest = json.loads((project / "slm-project.json").read_text(encoding="utf-8"))
            errors = (
                OSError("injected launch denial"),
                subprocess.TimeoutExpired(["bash", "smoke.sh"], timeout=120),
            )
            for error in errors:
                with self.subTest(error=type(error).__name__):
                    stderr = io.StringIO()
                    with (
                        mock.patch.object(slmcompose, "current_kit_commit", return_value=manifest["kit_commit"]),
                        mock.patch.object(slmcompose.subprocess, "run", side_effect=error),
                        mock.patch.object(sys, "stderr", stderr),
                    ):
                        returncode = slmcompose.main(["verify", str(project), "--smoke"])
                    self.assertEqual(returncode, 4)
                    self.assertIn("Smoke execution failed", stderr.getvalue())
                    self.assertIn(str(error), stderr.getvalue())

    def test_implemented_blueprint_smoke_dispatches_to_native_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            scaffold = run_cli(
                "scaffold", "--archetype", "scratch-toy-dialog",
                "--name", "my-slm", "--output", str(project),
            )
            self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
            result = run_cli("verify", str(project), "--smoke", timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "verified")
            self.assertEqual(payload["smoke"], "passed")

    def test_implemented_jepa_smoke_dispatches_to_native_script(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            scaffold = run_cli("scaffold", "--archetype", "jepa-encoder", "--name", "my-jepa", "--output", str(project))
            self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
            result = run_cli("verify", str(project), "--smoke", timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            payload = json.loads(result.stdout)
            self.assertEqual(payload["status"], "verified")
            self.assertEqual(payload["archetype"], "jepa-encoder")
            self.assertEqual(payload["smoke"], "passed")


if __name__ == "__main__":
    unittest.main()
