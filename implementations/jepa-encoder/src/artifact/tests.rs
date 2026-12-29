use super::{
    CheckpointMetadata, atomic_write, atomic_write_with, canonical_json_bytes, load_checkpoint,
    save_checkpoint, sha256_file, write_json_atomic,
};
use crate::{Config, data::Compatibility, model::Jepa};
use safetensors::SafeTensors;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{fs, io, io::Write};

#[path = "../../tests/common/mod.rs"]
mod common;
use common::{TempDir, assert_tensors_eq};

fn bundled_compatibility() -> Compatibility {
    crate::data::load_bundled().unwrap().2
}

#[test]
fn checkpoint_round_trip_preserves_every_tensor_and_metadata() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let compatibility = bundled_compatibility();
    let metadata = CheckpointMetadata::new(model.config, &compatibility, 32).unwrap();
    let directory = TempDir::new();
    let path = directory.join("jepa.safetensors");
    save_checkpoint(&path, &model, &metadata).unwrap();
    let loaded = load_checkpoint(&path, &compatibility).unwrap();
    assert_eq!(loaded.metadata, metadata);
    assert_eq!(loaded.tensors.len(), 12);
    assert_tensors_eq(&model.all_tensors(), &loaded.tensors);

    let restored = loaded.model().unwrap();
    assert_tensors_eq(&model.all_tensors(), &restored.all_tensors());

    let bytes = fs::read(&path).unwrap();
    let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
    let file_metadata = header.metadata().as_ref().unwrap();
    assert_eq!(file_metadata.len(), 1);
    let embedded: Value = serde_json::from_str(&file_metadata["jepa"]).unwrap();
    assert_eq!(embedded, serde_json::to_value(metadata).unwrap());
}

#[test]
fn metadata_has_exact_identity_and_denies_unknown_fields() {
    let compatibility = bundled_compatibility();
    let config = Config::canonical().with_steps(7).unwrap();
    let metadata = CheckpointMetadata::new(config, &compatibility, 7).unwrap();
    assert_eq!(metadata.schema_version, 1);
    assert_eq!(metadata.artifact_kind, "jepa-checkpoint");
    assert_eq!(metadata.implementation, "composable-slm-kit/jepa-encoder");
    assert_eq!(metadata.seed, 13);
    assert_eq!(metadata.ema, 0.99);
    assert_eq!(metadata.optimizer_step, 7);
    assert_eq!(metadata.parent_sha256, None);
    assert_eq!(metadata.config, config);
    assert_eq!(
        metadata.tokenizer_fingerprint,
        compatibility.tokenizer_fingerprint
    );
    assert_eq!(metadata.fixture_sha256, compatibility.fixture_sha256);
    assert!(CheckpointMetadata::new(config, &compatibility, 6).is_err());

    let mut value = serde_json::to_value(metadata).unwrap();
    assert_eq!(value["parent_sha256"], Value::Null);
    assert!(value.get("created_at").is_none());
    assert!(value.get("optimizer_state").is_none());
    value["unexpected"] = json!(true);
    assert!(serde_json::from_value::<CheckpointMetadata>(value).is_err());
}

#[test]
fn canonical_json_is_recursive_compact_utf8_and_rejects_nonfinite_numbers() {
    let value = json!({"z": 0, "nested": {"b": 1, "a": [true, null, "é"]}, "a": "last"});
    let expected = b"{\"a\":\"last\",\"nested\":{\"a\":[true,null,\"\xc3\xa9\"],\"b\":1},\"z\":0}";
    assert_eq!(canonical_json_bytes(&value).unwrap(), expected);
    let nonfinite: Value = serde_json::from_str("1e999").unwrap();
    assert!(canonical_json_bytes(&nonfinite).is_err());

    let directory = TempDir::new();
    let path = directory.join("canonical.json");
    write_json_atomic(&path, &value).unwrap();
    let mut expected_with_lf = expected.to_vec();
    expected_with_lf.push(10);
    assert_eq!(fs::read(&path).unwrap(), expected_with_lf);
    assert_eq!(
        sha256_file(&path).unwrap(),
        format!("{:x}", Sha256::digest(&expected_with_lf))
    );
}

#[test]
fn injected_write_sync_and_rename_faults_preserve_old_bytes_and_clean_up() {
    let directory = TempDir::new();
    let path = directory.join("jepa.safetensors");
    atomic_write(&path, b"old").unwrap();
    let original = fs::read(&path).unwrap();
    for fault in ["write", "sync", "rename"] {
        let result = atomic_write_with(
            &path,
            |file| {
                if fault == "write" {
                    Err(io::Error::other("injected write"))
                } else {
                    file.write_all(b"new")
                }
            },
            |file| {
                if fault == "sync" {
                    Err(io::Error::other("injected sync"))
                } else {
                    file.sync_all()
                }
            },
            |from, to| {
                if fault == "rename" {
                    Err(io::Error::other("injected rename"))
                } else {
                    fs::rename(from, to)
                }
            },
        );
        assert!(
            result.unwrap_err().to_string().contains("injected"),
            "{fault}"
        );
        assert_eq!(fs::read(&path).unwrap(), original, "{fault}");
        assert!(!directory.join(".jepa.safetensors.tmp").exists(), "{fault}");
    }
}
