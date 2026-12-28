use safetensors::{SafeTensors, serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use toy_slm::artifact::{canonical_json_bytes, load_checkpoint};
use toy_slm::model::ModelConfig;
use toy_slm::train::{TrainConfig, train_pretrain, train_sft};

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "toy-slm-workflow-{}-{sequence}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_toy-slm")
}

fn invoke(arguments: &[&str]) -> Output {
    Command::new(binary())
        .args(arguments)
        .env("OMP_NUM_THREADS", "2")
        .output()
        .unwrap()
}

fn run(output: &Path, steps: u64) -> Value {
    let result = invoke(&[
        "run",
        "--output",
        output.to_str().unwrap(),
        "--steps",
        &steps.to_string(),
    ]);
    assert!(
        result.status.success(),
        "run failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn add_optional_checkpoint_metadata(path: &Path) {
    let bytes = fs::read(path).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let mut file_metadata = SafeTensors::read_metadata(&bytes)
        .unwrap()
        .1
        .metadata()
        .clone()
        .unwrap();
    let mut state: Value = serde_json::from_str(&file_metadata["checkpoint"]).unwrap();
    state["metadata"]["run_id"] = json!("resume-with-optional-metadata");
    state["metadata"]["notes"] = json!("compatible optional note");
    state["metadata"]["environment"] = json!({"device": "cpu", "network": "disabled"});
    file_metadata.insert(
        "checkpoint".into(),
        String::from_utf8(canonical_json_bytes(&state).unwrap()).unwrap(),
    );
    let views = tensors.tensors();
    fs::write(path, serialize(views, Some(file_metadata)).unwrap()).unwrap();
}

fn assert_finite(value: &Value) -> f64 {
    let number = value.as_f64().unwrap();
    assert!(number.is_finite());
    number
}

fn assert_no_temporary_files(directory: &Path) {
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        assert!(
            !path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with(".tmp"),
            "temporary file remains: {}",
            path.display()
        );
        if path.is_dir() {
            assert_no_temporary_files(&path);
        }
    }
}

fn assert_valid_evaluation(output: &Path) -> Value {
    let evaluation = read_json(output.join("evaluation.json"));
    assert_eq!(evaluation["schema_version"], 1);
    assert_eq!(evaluation["artifact_kind"], "evaluation");
    assert_eq!(evaluation["metrics"]["stage"], "sft");
    assert_eq!(evaluation["metrics"]["split"], "held-out");
    assert_eq!(evaluation["metrics"]["document_count"], 4);
    assert_eq!(evaluation["metrics"]["token_count"], 110);
    assert!(assert_finite(&evaluation["metrics"]["loss"]) > 0.0);
    let perplexity = &evaluation["metrics"]["perplexity"];
    assert_eq!(
        evaluation["metrics"]["perplexity_overflow"],
        perplexity.is_null()
    );
    if !perplexity.is_null() {
        assert!(assert_finite(perplexity) > 0.0);
    }
    assert_eq!(evaluation["environment"]["device"], "cpu");
    assert!(
        !evaluation["environment"]["cpu"]
            .as_str()
            .unwrap()
            .is_empty()
    );
    assert!(evaluation["peak_memory_bytes"].as_u64().unwrap() > 0);
    assert_eq!(evaluation["generations"].as_array().unwrap().len(), 2);
    for generation in evaluation["generations"].as_array().unwrap() {
        assert_eq!(generation["settings"]["strategy"], "greedy");
        assert_eq!(generation["settings"]["max_new_tokens"], 8);
        assert!(generation["token_ids"].as_array().unwrap().len() <= 8);
    }
    evaluation
}

#[test]
fn run_writes_atomic_artifacts_and_deterministic_evaluation() {
    let directory = TempDir::new();
    let first_output = directory.join("first");
    let second_output = directory.join("second");
    fs::create_dir_all(&first_output).unwrap();
    let first = run(&first_output, 2);
    let second = run(&second_output, 2);

    for (output, summary) in [(&first_output, &first), (&second_output, &second)] {
        for name in [
            "pretrain.safetensors",
            "sft.safetensors",
            "evaluation.json",
            "summary.json",
        ] {
            assert!(output.join(name).is_file(), "missing {name}");
        }
        assert_eq!(&read_json(output.join("summary.json")), summary);
        assert_eq!(first["schema_version"], 1);
        assert_eq!(first["artifact_kind"], "workflow-summary");
        assert_eq!(first["status"], "ok");
        assert_eq!(first["steps"], 2);
        assert_eq!(first["environment"]["device"], "cpu");
        assert!(first["peak_memory_bytes"].as_u64().unwrap() > 0);
        for stage in ["pretrain", "sft", "evaluation", "generation"] {
            assert!(assert_finite(&first["stages"][stage]["elapsed_seconds"]) >= 0.0);
        }
        assert!(assert_finite(&first["stages"]["generation"]["tokens_per_second"]) > 0.0);
        for stage in ["pretrain", "sft"] {
            let artifact = &summary["artifacts"][stage];
            assert_eq!(
                artifact["bytes"].as_u64().unwrap(),
                output
                    .join(artifact["path"].as_str().unwrap())
                    .metadata()
                    .unwrap()
                    .len()
            );
        }
        assert_no_temporary_files(output);
    }

    let first_evaluation = assert_valid_evaluation(&first_output);
    let second_evaluation = assert_valid_evaluation(&second_output);
    assert_eq!(first_evaluation["metrics"], second_evaluation["metrics"]);
    assert_eq!(
        first_evaluation["generations"],
        second_evaluation["generations"]
    );
    assert_eq!(first["metrics"], first_evaluation["metrics"]);
    assert_eq!(second["metrics"], second_evaluation["metrics"]);
}

#[test]
fn fresh_run_rejects_every_nonempty_output_without_touching_user_data() {
    for relative in [
        "pretrain/sentinel.bin",
        "sft/nested/sentinel.bin",
        "unrelated/keep.txt",
        "notes.txt",
    ] {
        let directory = TempDir::new();
        let output = directory.join("out");
        let sentinel = output.join(relative);
        fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
        let contents = format!("unrelated user bytes: {relative}\0").into_bytes();
        fs::write(&sentinel, &contents).unwrap();
        let result = invoke(&["run", "--output", output.to_str().unwrap(), "--steps", "1"]);
        assert_eq!(result.status.code(), Some(2), "{relative}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.contains("must be empty"), "{stderr}");
        assert_eq!(fs::read(&sentinel).unwrap(), contents, "{relative}");
        assert!(!output.join("pretrain.safetensors").exists());
        assert!(!output.join("sft.safetensors").exists());
    }

    let directory = TempDir::new();
    let output = directory.join("out");
    let empty_but_unowned = output.join("unrelated-empty");
    fs::create_dir_all(&empty_but_unowned).unwrap();
    let result = invoke(&["run", "--output", output.to_str().unwrap(), "--steps", "1"]);
    assert_eq!(result.status.code(), Some(2));
    assert!(empty_but_unowned.is_dir());
    assert_eq!(fs::read_dir(&empty_but_unowned).unwrap().count(), 0);
}

#[test]
fn resume_from_optimizer_boundary_exactly_matches_uninterrupted_sft() {
    let directory = TempDir::new();
    let output = directory.join("out");
    let pretrain_dir = directory.join("pretrain-reference");
    let sft_dir = directory.join("sft-reference");
    let config = ModelConfig {
        vocab_size: 260,
        hidden_size: 16,
        num_layers: 1,
        num_heads: 2,
        max_seq_len: 96,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
    };
    let train = TrainConfig {
        max_steps: 2,
        ..TrainConfig::default()
    };
    let pretrain = train_pretrain(
        config,
        train.clone(),
        Path::new("data/pretrain.jsonl"),
        &pretrain_dir,
        None,
    )
    .unwrap();
    fs::create_dir_all(&output).unwrap();
    fs::rename(pretrain, output.join("pretrain.safetensors")).unwrap();
    let expected = train_sft(
        config,
        train,
        Path::new("data/sft.jsonl"),
        output.join("pretrain.safetensors"),
        &sft_dir,
        None,
    )
    .unwrap();
    let resume = sft_dir.join("steps/sft-00000001.safetensors");
    add_optional_checkpoint_metadata(&resume);
    let optional = load_checkpoint(&resume).unwrap();
    let optional_json = serde_json::to_value(&optional.metadata).unwrap();
    assert_eq!(optional_json["run_id"], "resume-with-optional-metadata");
    assert_eq!(optional_json["notes"], "compatible optional note");
    assert_eq!(
        optional_json["environment"],
        json!({"device": "cpu", "network": "disabled"})
    );
    let generated = invoke(&[
        "generate",
        resume.to_str().unwrap(),
        "--prompt",
        "hello",
        "--max-new-tokens",
        "2",
    ]);
    assert!(
        generated.status.success(),
        "generation with optional metadata failed: {}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let result = invoke(&[
        "run",
        "--output",
        output.to_str().unwrap(),
        "--steps",
        "2",
        "--resume",
        resume.to_str().unwrap(),
    ]);
    assert!(
        result.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    let summary: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(summary["resumed_stage"], "sft");

    let actual = load_checkpoint(output.join("sft.safetensors")).unwrap();
    let expected = load_checkpoint(expected).unwrap();
    assert_eq!(actual.training_state, expected.training_state);
    assert_eq!(actual.optimizer_state, expected.optimizer_state);
    assert_eq!(actual.scheduler_state, expected.scheduler_state);
    assert_eq!(
        actual.metadata.parent_sha256,
        expected.metadata.parent_sha256
    );
    for (name, expected) in &expected.model_state {
        assert_eq!(
            actual.model_state[name]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            expected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            "{name}"
        );
    }
    assert_valid_evaluation(&output);
}

#[test]
fn generate_is_repeatable_and_rejects_invalid_requests() {
    let directory = TempDir::new();
    let output = directory.join("out");
    run(&output, 1);
    let checkpoint = output.join("sft.safetensors");
    let arguments = [
        "generate",
        checkpoint.to_str().unwrap(),
        "--prompt",
        "user\nWhat color is the sky?\nassistant\n",
        "--max-new-tokens",
        "4",
    ];
    let first = invoke(&arguments);
    let second = invoke(&arguments);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(first.stdout, second.stdout);
    let generation: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(
        generation["settings"],
        json!({"strategy": "greedy", "max_new_tokens": 4})
    );
    assert!(generation["token_ids"].as_array().unwrap().len() <= 4);
    assert!(generation["text"].is_string());

    for count in ["0", "-1", "not-a-number"] {
        let result = invoke(&[
            "generate",
            checkpoint.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-new-tokens",
            count,
        ]);
        assert_eq!(result.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&result.stderr).contains("max-new-tokens"));
        assert!(!String::from_utf8_lossy(&result.stderr).contains("panicked"));
    }
}

#[test]
fn malformed_flags_and_missing_inputs_exit_two_concisely() {
    let missing = Path::new("definitely-missing.safetensors");
    let cases: Vec<Vec<&str>> = vec![
        vec![],
        vec!["unknown"],
        vec!["run", "--steps", "0"],
        vec!["run", "--steps", "not-a-number"],
        vec!["run", "--unknown"],
        vec!["run", "--output"],
        vec!["run", "--resume", missing.to_str().unwrap()],
        vec!["generate"],
        vec![
            "generate",
            missing.to_str().unwrap(),
            "--prompt",
            "hello",
            "--max-new-tokens",
            "4",
        ],
    ];
    for arguments in cases {
        let result = invoke(&arguments);
        assert_eq!(result.status.code(), Some(2), "{arguments:?}");
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(stderr.starts_with("toy-slm: error:"), "{stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
        assert!(result.stdout.is_empty(), "{arguments:?}");
    }
}

#[test]
fn run_succeeds_with_network_disabled() {
    let directory = TempDir::new();
    let output = directory.join("offline");
    let direct = Command::new("unshare")
        .args(["-n", binary(), "run", "--output"])
        .arg(&output)
        .args(["--steps", "1"])
        .env("OMP_NUM_THREADS", "2")
        .output()
        .expect("network isolation is mandatory: failed to launch unshare");
    let direct_stderr = String::from_utf8_lossy(&direct.stderr);
    let result = if !direct.status.success()
        && (direct_stderr.contains("Operation not permitted")
            || direct_stderr.contains("Permission denied"))
    {
        Command::new("sudo")
            .args(["-n", "unshare", "-n", binary(), "run", "--output"])
            .arg(&output)
            .args(["--steps", "1"])
            .env("OMP_NUM_THREADS", "2")
            .output()
            .expect("network isolation is mandatory: failed to launch sudo unshare")
    } else {
        direct
    };
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        result.status.success(),
        "network isolation is mandatory; offline run failed: {stderr}"
    );
    let summary: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(summary["status"], "ok");
    assert_valid_evaluation(&output);
}
