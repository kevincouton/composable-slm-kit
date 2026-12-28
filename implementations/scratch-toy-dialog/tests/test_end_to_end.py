import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toy_slm.artifacts import load_checkpoint, sha256_file


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_REPORT_FIELDS = {
    "schema_version", "artifact_kind", "checkpoint_sha256", "data_sha256",
    "tokenizer_fingerprint", "model_config", "seed", "parameter_count",
    "metrics", "generations", "elapsed_seconds", "environment", "peak_memory_bytes",
}


def run_cli(*args, timeout=30):
    env = os.environ.copy()
    pythonpath = [str(ROOT / "src"), str(ROOT.parent.parent / "tests")]
    if env.get("PYTHONPATH"):
        pythonpath.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    env["OMP_NUM_THREADS"] = "2"
    return subprocess.run(
        [sys.executable, "-m", "toy_slm.cli", *map(str, args)],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


class CliContractTests(unittest.TestCase):
    def test_run_cli_appends_inherited_pythonpath(self):
        inherited = os.pathsep.join(("/existing/first", "/existing/second"))
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="", stderr="")
        with mock.patch.dict(os.environ, {"PYTHONPATH": inherited}):
            with mock.patch("subprocess.run", return_value=completed) as run:
                run_cli("generate")
        environment = run.call_args.kwargs["env"]
        self.assertEqual(
            environment["PYTHONPATH"],
            os.pathsep.join((str(ROOT / "src"), str(ROOT.parent.parent / "tests"), inherited)),
        )

    def test_console_entry_point_targets_argparse_main(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(project["project"]["scripts"]["toy-slm"], "toy_slm.cli:main")

    def test_user_and_argument_failures_exit_two_without_tracebacks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                ("evaluate", "--checkpoint", root / "missing.pt", "--data", ROOT / "data/pretrain.jsonl", "--stage", "pretrain", "--output", root / "report.json"),
                ("pretrain", "--data", ROOT / "data/pretrain.jsonl", "--output-dir", root / "run", "--hidden-size", "0"),
                ("generate", "--checkpoint", root / "missing.pt", "--prompt", "hello"),
            )
            for arguments in cases:
                with self.subTest(command=arguments[0]):
                    result = run_cli(*arguments)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("error:", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
        missing_argument = run_cli("pretrain")
        self.assertEqual(missing_argument.returncode, 2)
        self.assertNotIn("Traceback", missing_argument.stderr)


class EndToEndTests(unittest.TestCase):
    def test_bundled_fixture_workflow_and_every_required_artifact_field(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = (
                "--hidden-size", "16", "--num-layers", "1", "--num-heads", "2",
                "--max-seq-len", "96", "--seed", "13", "--batch-size", "2",
                "--max-steps", "2", "--validation-fraction", "0.25",
            )
            pretrain = run_cli(
                "pretrain", "--data", ROOT / "data/pretrain.jsonl",
                "--output-dir", root / "pretrain", *common,
            )
            self.assertEqual(pretrain.returncode, 0, pretrain.stderr)
            pretrained = Path(json.loads(pretrain.stdout)["checkpoint"])
            self.assertEqual(pretrained, root / "pretrain/pretrain.pt")

            sft = run_cli(
                "sft", "--data", ROOT / "data/sft.jsonl", "--pretrained", pretrained,
                "--output-dir", root / "sft", *common,
            )
            self.assertEqual(sft.returncode, 0, sft.stderr)
            tuned = Path(json.loads(sft.stdout)["checkpoint"])
            self.assertEqual(load_checkpoint(tuned)["metadata"]["parent_sha256"], sha256_file(pretrained))
            for stage_path in (pretrained, tuned):
                loaded = load_checkpoint(stage_path)
                self.assertEqual(loaded["training_state"]["global_step"], 2)
                stage = loaded["metadata"]["stage"]
                for step in (1, 2):
                    step_path = stage_path.parent / "steps" / f"{stage}-{step:08d}.pt"
                    step_loaded = load_checkpoint(step_path)
                    self.assertEqual(step_loaded["metadata"]["stage"], stage)
                    self.assertEqual(step_loaded["training_state"]["global_step"], step)
                metrics = [json.loads(line) for line in (stage_path.parent / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(metrics), 2)

            report_path = root / "evaluation.json"
            evaluated = run_cli(
                "evaluate", "--checkpoint", tuned, "--data", ROOT / "data/sft.jsonl",
                "--stage", "sft", "--output", report_path,
            )
            self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(set(report), REQUIRED_REPORT_FIELDS)
            self.assertEqual(report["checkpoint_sha256"], sha256_file(tuned))
            self.assertEqual(report["data_sha256"], {"sft": sha256_file(ROOT / "data/sft.jsonl")})
            self.assertGreater(report["metrics"]["document_count"], 0)
            self.assertGreater(report["metrics"]["token_count"], 0)
            self.assertEqual(json.loads(evaluated.stdout), report)

            generations = []
            for index in range(2):
                generated = run_cli(
                    "generate", "--checkpoint", tuned,
                    "--prompt", "user\nWhat color is the sky?\nassistant\n",
                    "--max-new-tokens", "4",
                )
                self.assertEqual(generated.returncode, 0, generated.stderr)
                generations.append(json.loads(generated.stdout))
            self.assertEqual(generations[0]["token_ids"], generations[1]["token_ids"])
            self.assertEqual(generations[0]["settings"], {"max_new_tokens": 4, "strategy": "greedy"})
            self.assertLessEqual(len(generations[0]["token_ids"]), 4)
            self.assertTrue(all(type(token) is int for token in generations[0]["token_ids"]))
            self.assertIsInstance(generations[0]["text"], str)


class SmokeScriptTests(unittest.TestCase):
    def test_smoke_denies_network_validates_artifacts_and_cleans_outputs(self):
        env = os.environ.copy()
        env["PYTHON"] = sys.executable
        env["OMP_NUM_THREADS"] = "2"
        result = subprocess.run(
            ["bash", str(ROOT / "scripts/smoke.sh")],
            cwd=ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        summary = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["network"], "disabled")
        self.assertEqual(summary["pretrain_steps"], 2)
        self.assertEqual(summary["sft_steps"], 2)
        self.assertEqual(
            summary["validated_step_checkpoints"],
            ["pretrain:1", "pretrain:2", "sft:1", "sft:2"],
        )
        self.assertGreater(summary["held_out_documents"], 0)
        self.assertGreater(summary["held_out_tokens"], 0)
        self.assertFalse(Path(summary["output_dir"]).exists())


if __name__ == "__main__":
    unittest.main()
