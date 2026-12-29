#[allow(dead_code, clippy::duplicate_mod)]
mod common;

use common::TempDir;
use jepa_encoder::{
    artifact::load_checkpoint,
    data::{Compatibility, load_bundled},
};
use std::{
    fs,
    process::{Command, Output},
};

fn invoke(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jepa-encoder"))
        .args(arguments)
        .output()
        .unwrap()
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
