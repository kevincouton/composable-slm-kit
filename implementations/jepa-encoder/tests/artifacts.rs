mod common;

use candle_core::{DType, Device, Tensor};
use common::{TempDir, assert_tensors_eq, rewrite_checkpoint};
use jepa_encoder::{
    Config,
    artifact::{CheckpointMetadata, load_checkpoint, save_checkpoint},
    data::Compatibility,
    model::Jepa,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
};

type MetadataMutation = fn(&mut Value);
type TensorMutation = fn(&mut BTreeMap<String, Tensor>);

fn bundled_compatibility() -> Compatibility {
    jepa_encoder::data::load_bundled().unwrap().2
}

fn valid_checkpoint(path: PathBuf) -> PathBuf {
    let mut model = Jepa::new(Config::canonical()).unwrap();
    for (index, (_, parameter)) in model.named_parameters().into_iter().enumerate() {
        let tensor = (parameter.as_tensor() + (index + 1) as f64 * 0.001).unwrap();
        parameter.set(&tensor).unwrap();
    }
    for (index, (name, tensor)) in model.target.named_tensors().into_iter().enumerate() {
        let tensor = (tensor + (index + 9) as f64 * 0.001).unwrap();
        model.target.replace(&name, tensor).unwrap();
    }
    let metadata = CheckpointMetadata::new(model.config, &bundled_compatibility(), 32).unwrap();
    save_checkpoint(&path, &model, &metadata).unwrap();
    path
}

fn assert_rejected(path: &Path, name: &str) -> String {
    let result = catch_unwind(AssertUnwindSafe(|| {
        load_checkpoint(path, &bundled_compatibility())
    }))
    .unwrap_or_else(|_| panic!("{name}: loader panicked"));
    let error = result
        .err()
        .unwrap_or_else(|| panic!("{name}: incompatible checkpoint was accepted"));
    let message = error.to_string();
    assert!(
        message.starts_with("invalid or corrupt checkpoint "),
        "{name}: unexpected error: {message}"
    );
    assert!(message.len() <= 512, "{name}: verbose error: {message}");
    message
}

fn assert_valid_control(path: &Path) {
    let loaded = load_checkpoint(path, &bundled_compatibility()).unwrap();
    assert_eq!(loaded.tensors.len(), 12);
    assert_eq!(
        loaded.metadata,
        CheckpointMetadata::new(Config::canonical(), &bundled_compatibility(), 32).unwrap()
    );
    let restored = loaded.model().unwrap();
    assert_eq!(restored.config, Config::canonical());
    assert_tensors_eq(&loaded.tensors, &restored.all_tensors());
}

#[test]
fn unknown_metadata_and_tensor_names_are_rejected() {
    let directory = TempDir::new();
    let mut unknown = valid_checkpoint(directory.join("unknown.safetensors"));
    rewrite_checkpoint(
        &mut unknown,
        |metadata| metadata["unexpected"] = json!(1),
        |_| {},
    );
    let message = assert_rejected(&unknown, "unknown metadata");
    assert!(message.contains("unknown field"), "{message}");

    let mut renamed = valid_checkpoint(directory.join("renamed.safetensors"));
    rewrite_checkpoint(
        &mut renamed,
        |_| {},
        |tensors| {
            let tensor = tensors.remove("context.projection_bias").unwrap();
            tensors.insert("context.unexpected".into(), tensor);
        },
    );
    assert_rejected(&renamed, "unknown tensor");
}

#[test]
fn strict_metadata_mutations_are_rejected() {
    let directory = TempDir::new();
    let valid = valid_checkpoint(directory.join("valid.safetensors"));
    let cases: Vec<(&str, MetadataMutation)> = vec![
        ("schema", |m| m["schema_version"] = json!(2)),
        ("kind", |m| m["artifact_kind"] = json!("other")),
        ("dimension", |m| m["config"]["embedding_dim"] = json!(9)),
        ("digest", |m| m["fixture_sha256"]["jepa"] = json!("bad")),
        ("parent", |m| m["parent_sha256"] = json!("0".repeat(64))),
        ("tokenizer", |m| {
            m["tokenizer_fingerprint"] = json!("0".repeat(64))
        }),
        ("jepa fixture", |m| {
            m["fixture_sha256"]["jepa"] = json!("0".repeat(64))
        }),
        ("retrieval fixture", |m| {
            m["fixture_sha256"]["retrieval"] = json!("0".repeat(64))
        }),
    ];
    for (name, mutate) in cases {
        let mut path = valid_checkpoint(directory.join(format!("metadata-{name}.safetensors")));
        rewrite_checkpoint(&mut path, mutate, |_| {});
        assert_rejected(&path, name);
    }
    assert_valid_control(&valid);
}

#[test]
fn strict_tensor_mutations_are_rejected() {
    let directory = TempDir::new();
    let valid = valid_checkpoint(directory.join("valid.safetensors"));
    let cases: Vec<(&str, TensorMutation)> = vec![
        ("dtype", |t| {
            let x = t["context.projection_weight"].to_dtype(DType::F64).unwrap();
            t.insert("context.projection_weight".into(), x);
        }),
        ("shape", |t| {
            t.insert(
                "context.projection_weight".into(),
                Tensor::zeros((7, 8), DType::F32, &Device::Cpu).unwrap(),
            );
        }),
        ("missing", |t| {
            t.remove("context.projection_weight");
        }),
        ("extra", |t| {
            t.insert(
                "extra".into(),
                Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap(),
            );
        }),
    ];
    for (name, mutate) in cases {
        let mut path = valid_checkpoint(directory.join(format!("tensor-{name}.safetensors")));
        rewrite_checkpoint(&mut path, |_| {}, mutate);
        assert_rejected(&path, name);
    }
    assert_valid_control(&valid);
}
