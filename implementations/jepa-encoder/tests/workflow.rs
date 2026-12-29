#[allow(dead_code, clippy::duplicate_mod)]
mod common;

use common::TempDir;
use jepa_encoder::{
    artifact::load_checkpoint,
    data::{Compatibility, load_bundled},
};
use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_jepa-encoder")
}

fn invoke(arguments: &[&str]) -> Output {
    Command::new(binary()).args(arguments).output().unwrap()
}

fn bundled_compatibility() -> Compatibility {
    load_bundled().unwrap().2
}

#[test]
fn two_canonical_runs_match_evaluation_bytes_and_model_tensors() {
    let directory = TempDir::new();
    let first = directory.join("first");
    let second = directory.join("second");

    let first_run = invoke(&["run", "--output", first.to_str().unwrap()]);
    assert!(
        first_run.status.success(),
        "first canonical run failed: {}",
        String::from_utf8_lossy(&first_run.stderr)
    );
    let second_run = invoke(&["run", "--output", second.to_str().unwrap()]);
    assert!(
        second_run.status.success(),
        "second canonical run failed: {}",
        String::from_utf8_lossy(&second_run.stderr)
    );

    let first_evaluation = fs::read(first.join("evaluation.json")).unwrap();
    let second_evaluation = fs::read(second.join("evaluation.json")).unwrap();
    assert_eq!(first_evaluation, second_evaluation);
    let evaluation: serde_json::Value = serde_json::from_slice(&first_evaluation).unwrap();
    assert_eq!(evaluation["config"]["optimizer_steps"], 32);
    assert_eq!(evaluation["loss_records"].as_array().unwrap().len(), 32);

    let compatibility = bundled_compatibility();
    let a = load_checkpoint(first.join("jepa.safetensors"), &compatibility).unwrap();
    let b = load_checkpoint(second.join("jepa.safetensors"), &compatibility).unwrap();
    assert_eq!(a.tensors.len(), 12);
    assert_eq!(b.tensors.len(), 12);
    assert_eq!(
        a.tensors.keys().collect::<Vec<_>>(),
        b.tensors.keys().collect::<Vec<_>>()
    );
    for (name, tensor) in a.tensors {
        assert_eq!(
            tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.tensors[&name]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            "{name}"
        );
    }
}

fn read_json(path: impl AsRef<Path>) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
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
    let mut actual_output = output.clone();
    let result = if !direct.status.success()
        && (direct_stderr.contains("Operation not permitted")
            || direct_stderr.contains("Permission denied"))
    {
        actual_output = directory.join("offline-sudo");
        Command::new("sudo")
            .args(["-n", "unshare", "-n", binary(), "run", "--output"])
            .arg(&actual_output)
            .args(["--steps", "1"])
            .env("OMP_NUM_THREADS", "2")
            .output()
            .expect("network isolation is mandatory: failed to launch sudo unshare")
    } else {
        direct
    };
    assert!(
        result.status.success(),
        "network isolation is mandatory: {}",
        String::from_utf8_lossy(&result.stderr)
    );

    let evaluation: Value = read_json(actual_output.join("evaluation.json"));
    assert_eq!(evaluation["loss_records"].as_array().unwrap().len(), 1);
    assert_eq!(evaluation["parameter_counts"]["total"], 6_016);
    assert_eq!(evaluation["parameter_counts"]["trainable"], 3_096);
    assert_eq!(evaluation["config"]["optimizer_steps"], 1);

    let summary: Value = read_json(actual_output.join("summary.json"));
    assert_eq!(summary["steps"], 1);
    assert_eq!(summary["config"]["optimizer_steps"], 1);
    for name in ["jepa.safetensors", "evaluation.json", "summary.json"] {
        assert!(actual_output.join(name).is_file(), "missing {name}");
    }
}

#[test]
fn nonempty_output_is_refused_without_modification() {
    let directory = TempDir::new();
    let output = directory.join("out");
    let sentinel = output.join("nested/keep.bin");
    fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
    fs::write(&sentinel, b"owner-data\0").unwrap();

    let result = invoke(&["run", "--output", output.to_str().unwrap(), "--steps", "1"]);
    assert_eq!(result.status.code(), Some(2));
    assert_eq!(fs::read(&sentinel).unwrap(), b"owner-data\0");
    let entries = fs::read_dir(&output)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].file_name(), "nested");
    assert!(entries[0].file_type().unwrap().is_dir());
    assert!(!output.join("jepa.safetensors").exists());
    assert!(!output.join("evaluation.json").exists());
    assert!(!output.join("summary.json").exists());
}
