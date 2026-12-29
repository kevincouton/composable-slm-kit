#[allow(dead_code, clippy::duplicate_mod)]
mod common;

use common::{TempDir, rewrite_checkpoint};
use jepa_encoder::{
    artifact::load_checkpoint,
    data::{Span, load_bundled},
};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

const USAGE: &str = "usage:\n  jepa-encoder run [--output DIR] [--steps N]\n  jepa-encoder encode CHECKPOINT --text TEXT --start N --end N\n";

fn invoke(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jepa-encoder"))
        .args(arguments)
        .output()
        .unwrap()
}

fn invoke_in(directory: &Path, arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_jepa-encoder"))
        .args(arguments)
        .current_dir(directory)
        .output()
        .unwrap()
}

fn assert_json_success(result: &Output) -> Value {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(result.stderr.is_empty());
    assert!(result.stdout.ends_with(b"\n"));
    assert_eq!(
        result.stdout.iter().filter(|&&byte| byte == b'\n').count(),
        1
    );
    let value: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(value.is_object());
    let mut compact = serde_json::to_vec(&value).unwrap();
    compact.push(b'\n');
    assert_eq!(result.stdout, compact);
    value
}

fn assert_cli_error(result: &Output, arguments: &[&str]) {
    assert_eq!(result.status.code(), Some(2), "{arguments:?}");
    assert!(result.stdout.is_empty(), "{arguments:?}");
    assert!(result.stderr.ends_with(b"\n"), "{arguments:?}");
    assert_eq!(
        result.stderr.iter().filter(|&&byte| byte == b'\n').count(),
        1
    );
    assert!(result.stderr.len() <= 512, "{arguments:?}");
    assert!(
        !String::from_utf8_lossy(&result.stderr).trim().is_empty(),
        "{arguments:?}"
    );
}

fn run_once(directory: &TempDir, steps: usize) -> PathBuf {
    let output = directory.join("run");
    let output_argument = output.to_str().unwrap();
    let steps_argument = steps.to_string();
    let result = invoke(&[
        "run",
        "--output",
        output_argument,
        "--steps",
        &steps_argument,
    ]);
    let summary = assert_json_success(&result);
    assert_eq!(summary["steps"], steps);
    assert_eq!(summary["config"]["optimizer_steps"], steps);
    output
}

#[test]
fn run_defaults_to_out_and_32_steps() {
    let directory = TempDir::new();
    let result = invoke_in(&directory.join(""), &["run"]);
    let summary = assert_json_success(&result);
    assert_eq!(summary["artifact_kind"], "jepa-summary");
    assert_eq!(summary["steps"], 32);
    assert_eq!(summary["config"]["optimizer_steps"], 32);
    for name in ["jepa.safetensors", "evaluation.json", "summary.json"] {
        assert!(directory.join("out").join(name).is_file());
    }
}

#[test]
fn run_accepts_explicit_output_and_steps_in_either_order() {
    let directory = TempDir::new();
    let output = directory.join("custom");
    let result = invoke(&["run", "--steps", "1", "--output", output.to_str().unwrap()]);
    let summary = assert_json_success(&result);
    assert_eq!(summary["steps"], 1);
    assert!(output.join("jepa.safetensors").is_file());
}

#[test]
fn encode_strictly_reloads_and_prints_requested_span() {
    let directory = TempDir::new();
    let checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    let result = invoke(&[
        "encode",
        checkpoint.to_str().unwrap(),
        "--text",
        "The berry is red.",
        "--start",
        "4",
        "--end",
        "9",
    ]);
    let output = assert_json_success(&result);
    assert_eq!(
        output.as_object().unwrap().keys().collect::<Vec<_>>(),
        vec!["dimension", "embedding"]
    );
    assert_eq!(output["dimension"], 8);
    let embedding = output["embedding"].as_array().unwrap();
    assert_eq!(embedding.len(), 8);
    assert!(
        embedding
            .iter()
            .all(|value| value.as_f64().unwrap().is_finite())
    );

    let compatibility = load_bundled().unwrap().2;
    let checkpoint = load_checkpoint(&checkpoint, &compatibility).unwrap();
    let expected = checkpoint
        .model()
        .unwrap()
        .context
        .encode(
            "The berry is red.",
            Span::new("The berry is red.", 4, 9).unwrap(),
        )
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(output["embedding"], json!(expected));
}

#[test]
fn encode_rejects_checkpoint_with_incompatible_tokenizer() {
    let directory = TempDir::new();
    let mut checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    rewrite_checkpoint(
        &mut checkpoint,
        |metadata| metadata["tokenizer_fingerprint"] = json!("0".repeat(64)),
        |_| {},
    );
    let result = invoke(&[
        "encode",
        checkpoint.to_str().unwrap(),
        "--text",
        "abc",
        "--start",
        "0",
        "--end",
        "1",
    ]);
    assert_cli_error(
        &result,
        &["encode", "incompatible checkpoint with valid span"],
    );
}

#[test]
fn top_level_help_prints_exact_usage() {
    for flag in ["-h", "--help"] {
        let result = invoke(&[flag]);
        assert!(result.status.success());
        assert!(result.stderr.is_empty());
        assert_eq!(result.stdout, USAGE.as_bytes());
    }
}

#[test]
fn invalid_cli_surface_is_concise_and_nonzero() {
    for arguments in [
        vec![],
        vec!["generate"],
        vec!["resume"],
        vec!["--help", "extra"],
        vec!["run", "--help"],
        vec!["run", "--resume", "x"],
        vec!["run", "--output"],
        vec!["run", "--output", "a", "--output", "b"],
        vec!["run", "--steps"],
        vec!["run", "--steps", "0"],
        vec!["run", "--steps", "x"],
        vec!["run", "--steps", "-1"],
        vec!["run", "--steps", "18446744073709551616"],
        vec!["run", "--steps", "1", "--steps", "2"],
        vec!["run", "--steps=1"],
        vec!["run", "--unknown"],
        vec!["run", "extra"],
        vec!["run", "--steps", "1", "extra"],
        vec!["encode"],
        vec!["encode", "--help"],
        vec!["encode", "x"],
        vec!["encode", "x", "--text", "abc", "--start", "0"],
        vec!["encode", "x", "--text", "abc", "--end", "1"],
        vec!["encode", "x", "--start", "0", "--end", "1"],
        vec!["encode", "x", "--text", "", "--start", "0", "--end", "1"],
        vec!["encode", "x", "--text", "abc", "--start", "1", "--end", "1"],
        vec!["encode", "x", "--text", "abc", "--start", "0", "--end", "4"],
        vec![
            "encode", "x", "--text", "abc", "--start", "-1", "--end", "1",
        ],
        vec!["encode", "x", "--text", "abc", "--start", "0", "--end", "x"],
        vec!["encode", "x", "--text", "abc", "--start", "0", "--end"],
        vec![
            "encode", "x", "--text", "abc", "--start", "0", "--end", "1", "--end", "1",
        ],
        vec![
            "encode", "x", "--text", "abc", "--text", "def", "--start", "0", "--end", "1",
        ],
        vec![
            "encode", "x", "--text", "abc", "--start", "0", "--start", "1", "--end", "2",
        ],
        vec![
            "encode", "x", "--text", "abc", "--start", "0", "--end", "1", "extra",
        ],
        vec![
            "encode", "x", "extra", "--text", "abc", "--start", "0", "--end", "1",
        ],
        vec![
            "encode",
            "x",
            "--text",
            "abc",
            "--start",
            "0",
            "--end",
            "1",
            "--unknown",
        ],
    ] {
        let result = invoke(&arguments);
        assert_cli_error(&result, &arguments);
    }
}

#[test]
fn operational_errors_also_have_empty_stdout_and_exit_two() {
    let directory = TempDir::new();
    let output = run_once(&directory, 1);
    let output_argument = output.to_str().unwrap();
    let result = invoke(&["run", "--output", output_argument, "--steps", "1"]);
    assert_cli_error(&result, &["run", "existing nonempty output"]);
    assert!(output.join("summary.json").is_file());
    assert_eq!(fs::read_dir(&output).unwrap().count(), 3);
}

fn assert_missing_value(result: &Output, flag: &str) {
    assert_cli_error(result, &["option-like value after", flag]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains(&format!("{flag} requires a value")),
        "{flag}: unexpected stderr: {stderr}"
    );
}

#[test]
fn run_output_rejects_duplicate_and_unknown_option_tokens_as_values() {
    let directory = TempDir::new();
    for option in ["--output", "--unknown"] {
        let result = invoke_in(
            &directory.join(""),
            &["run", "--output", option, "--steps", "1"],
        );
        assert_missing_value(&result, "--output");
    }
}

#[test]
fn run_steps_rejects_duplicate_and_unknown_option_tokens_as_values() {
    for option in ["--steps", "--unknown"] {
        let result = invoke(&["run", "--steps", option]);
        assert_missing_value(&result, "--steps");
    }
}

#[test]
fn encode_text_rejects_duplicate_and_unknown_option_tokens_as_values() {
    let directory = TempDir::new();
    let checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    for option in ["--text", "--unknown"] {
        let result = invoke(&[
            "encode",
            checkpoint.to_str().unwrap(),
            "--text",
            option,
            "--start",
            "0",
            "--end",
            "6",
        ]);
        assert_missing_value(&result, "--text");
    }
}

#[test]
fn encode_start_rejects_duplicate_and_unknown_option_tokens_as_values() {
    let directory = TempDir::new();
    let checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    for option in ["--start", "--unknown"] {
        let result = invoke(&[
            "encode",
            checkpoint.to_str().unwrap(),
            "--text",
            "abc",
            "--start",
            option,
            "--end",
            "1",
        ]);
        assert_missing_value(&result, "--start");
    }
}

#[test]
fn encode_end_rejects_duplicate_and_unknown_option_tokens_as_values() {
    let directory = TempDir::new();
    let checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    for option in ["--end", "--unknown"] {
        let result = invoke(&[
            "encode",
            checkpoint.to_str().unwrap(),
            "--text",
            "abc",
            "--start",
            "0",
            "--end",
            option,
        ]);
        assert_missing_value(&result, "--end");
    }
}
