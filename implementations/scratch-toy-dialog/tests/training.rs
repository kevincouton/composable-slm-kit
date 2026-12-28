use candle_core::{Device, Tensor};
use safetensors::{SafeTensors, serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use toy_slm::artifact::{
    CheckpointMetadata, Stage, assert_compatible, canonical_json_bytes, load_checkpoint,
    save_checkpoint, sha256_file,
};
use toy_slm::model::{ModelConfig, ToyModel};
use toy_slm::train::{
    AdamW, OwnedRng, SchedulerState, TrainConfig, TrainingState, train_pretrain, train_sft,
};
use toy_slm::{ByteTokenizer, ChatTemplate};

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "toy-slm-training-{}-{sequence}",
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

fn config(sequence: usize, hidden: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: 260,
        hidden_size: hidden,
        num_layers: 2,
        num_heads: 2,
        max_seq_len: sequence,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
    }
}

fn four_documents(directory: &TempDir) -> PathBuf {
    let source = Path::new("data/pretrain.jsonl");
    let contents = fs::read_to_string(source).unwrap();
    let path = directory.join("four.jsonl");
    fs::write(
        &path,
        contents
            .lines()
            .take(4)
            .fold(String::new(), |mut out, line| {
                out.push_str(line);
                out.push('\n');
                out
            }),
    )
    .unwrap();
    path
}

fn metadata(stage: Stage, config: ModelConfig, parent: Option<String>) -> CheckpointMetadata {
    CheckpointMetadata::new(
        stage,
        config,
        &ByteTokenizer::new(),
        parent,
        sha256_file(Path::new("data/pretrain.jsonl")).unwrap(),
        13,
    )
    .unwrap()
}

fn fixture_checkpoint(
    path: &Path,
    config: ModelConfig,
    checkpoint_metadata: CheckpointMetadata,
) -> toy_slm::Result<()> {
    let model = ToyModel::new(config, 13)?;
    let train = TrainConfig {
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let optimizer = AdamW::new(&model, train.learning_rate)?;
    let scheduler = SchedulerState::new(train.max_steps, train.learning_rate)?;
    let rng = OwnedRng::new(13);
    let state = TrainingState::new(train, "b".repeat(64), rng.state());
    save_checkpoint(
        path,
        &model,
        &optimizer,
        &scheduler,
        &state,
        &checkpoint_metadata,
    )
}

fn metrics(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn rewrite_state(path: &Path, change: impl FnOnce(&mut Value)) {
    let bytes = fs::read(path).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let mut file_metadata = SafeTensors::read_metadata(&bytes)
        .unwrap()
        .1
        .metadata()
        .clone()
        .unwrap();
    let mut state: Value = serde_json::from_str(&file_metadata["checkpoint"]).unwrap();
    change(&mut state);
    file_metadata.insert(
        "checkpoint".into(),
        String::from_utf8(canonical_json_bytes(&state).unwrap()).unwrap(),
    );
    let views = tensors.tensors();
    let output = serialize(views, Some(file_metadata)).unwrap();
    fs::write(path, output).unwrap();
}

fn assert_model_equal(expected: &BTreeMap<String, Tensor>, actual: &BTreeMap<String, Tensor>) {
    assert_eq!(
        expected.keys().collect::<Vec<_>>(),
        actual.keys().collect::<Vec<_>>()
    );
    for (name, expected) in expected {
        let actual = &actual[name];
        assert_eq!(expected.dims(), actual.dims(), "{name}");
        assert_eq!(expected.dtype(), actual.dtype(), "{name}");
        assert_eq!(
            expected.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            actual.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn optional_checkpoint_metadata_loads_round_trips_and_keeps_unknown_fields_denied() {
    let directory = TempDir::new();
    let config = config(16, 16);
    let path = directory.join("optional.safetensors");
    fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
    rewrite_state(&path, |state| {
        state["metadata"]["run_id"] = json!("review-run-42");
        state["metadata"]["notes"] = json!("optional operator note");
        state["metadata"]["environment"] = json!({"device": "cpu", "threads": 2});
    });
    let loaded = load_checkpoint(&path).unwrap();
    let serialized = serde_json::to_value(&loaded.metadata).unwrap();
    assert_eq!(serialized["run_id"], "review-run-42");
    assert_eq!(serialized["notes"], "optional operator note");
    assert_eq!(
        serialized["environment"],
        json!({"device": "cpu", "threads": 2})
    );

    let round_trip = directory.join("round-trip.safetensors");
    fixture_checkpoint(&round_trip, config, loaded.metadata.clone()).unwrap();
    let reloaded = load_checkpoint(&round_trip).unwrap();
    assert_eq!(reloaded.metadata, loaded.metadata);

    let defaults = serde_json::to_value(metadata(Stage::Pretrain, config, None)).unwrap();
    for name in ["run_id", "notes", "environment"] {
        assert!(
            defaults.get(name).is_none(),
            "{name} must be skipped when absent"
        );
    }
    rewrite_state(&round_trip, |state| {
        state["metadata"]["unexpected"] = json!(true);
    });
    assert!(load_checkpoint(&round_trip).is_err());
}

#[test]
fn canonical_metadata_and_file_digests_are_exact() {
    let value = json!({"b": 1, "a": [true, null, "é"]});
    let expected = b"{\"a\":[true,null,\"\xc3\xa9\"],\"b\":1}";
    assert_eq!(canonical_json_bytes(&value).unwrap(), expected);
    assert_eq!(
        format!("{:x}", Sha256::digest(expected)),
        "17c8c6f7f948ee1c9b93b1bc35f6edc29cbaf3022bff7d076d1c4831dd8a44a2"
    );
    let directory = TempDir::new();
    let path = directory.join("bytes.bin");
    fs::write(&path, b"\x00exact\nbytes\xff").unwrap();
    assert_eq!(
        sha256_file(&path).unwrap(),
        format!("{:x}", Sha256::digest(b"\x00exact\nbytes\xff"))
    );
}

#[test]
fn checkpoint_round_trip_preserves_model_optimizer_rng_and_cursors() {
    let directory = TempDir::new();
    let path = directory.join("checkpoint.safetensors");
    let config = config(16, 16);
    fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
    let loaded = load_checkpoint(&path).unwrap();
    assert_eq!(loaded.metadata.stage, Stage::Pretrain);
    assert_eq!(loaded.metadata.parent_sha256, None);
    assert_eq!(loaded.training_state.global_step, 0);
    assert_eq!(loaded.training_state.rng, OwnedRng::new(13).state());
    assert_eq!(
        loaded.optimizer_state,
        AdamW::new(&ToyModel::new(config, 13).unwrap(), 0.003)
            .unwrap()
            .state
    );
    assert_eq!(loaded.scheduler_state.last_step, 0);
    let model = loaded.model().unwrap();
    let expected = ToyModel::new(config, 13).unwrap();
    assert_model_equal(
        &expected
            .named_parameters()
            .into_iter()
            .map(|(name, var)| (name, var.as_detached_tensor()))
            .collect(),
        &model
            .named_parameters()
            .into_iter()
            .map(|(name, var)| (name, var.as_detached_tensor()))
            .collect(),
    );
}

#[test]
fn parent_rules_and_compatibility_are_strict() {
    let directory = TempDir::new();
    let config = config(16, 16);
    let path = directory.join("parent.safetensors");
    fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
    let parent = load_checkpoint(&path).unwrap();
    assert_compatible(
        &parent,
        &config,
        &ByteTokenizer::new(),
        ChatTemplate::VERSION,
    )
    .unwrap();

    let mut other = config;
    other.hidden_size = 32;
    assert!(
        assert_compatible(
            &parent,
            &other,
            &ByteTokenizer::new(),
            ChatTemplate::VERSION
        )
        .unwrap_err()
        .to_string()
        .contains("model")
    );
    assert!(
        assert_compatible(&parent, &config, &ByteTokenizer::new(), "other-template")
            .unwrap_err()
            .to_string()
            .contains("template")
    );

    let bad_tokenizer = directory.join("tokenizer.safetensors");
    let mut wrong = metadata(Stage::Pretrain, config, None);
    wrong.tokenizer_fingerprint = "c".repeat(64);
    fixture_checkpoint(&bad_tokenizer, config, wrong).unwrap();
    assert!(
        assert_compatible(
            &load_checkpoint(&bad_tokenizer).unwrap(),
            &config,
            &ByteTokenizer::new(),
            ChatTemplate::VERSION
        )
        .unwrap_err()
        .to_string()
        .contains("tokenizer")
    );

    let null_parent = directory.join("null-parent.safetensors");
    let mut null_metadata = metadata(Stage::Pretrain, config, None);
    null_metadata.stage = Stage::Sft;
    let error = fixture_checkpoint(&null_parent, config, null_metadata).unwrap_err();
    assert!(error.to_string().contains("parent"));
    let bad_parent = directory.join("bad-parent.safetensors");
    let mut bad_metadata = metadata(Stage::Pretrain, config, None);
    bad_metadata.stage = Stage::Sft;
    bad_metadata.parent_sha256 = Some("ABC".into());
    assert!(fixture_checkpoint(&bad_parent, config, bad_metadata).is_err());

    let sft = directory.join("sft.safetensors");
    fixture_checkpoint(
        &sft,
        config,
        metadata(Stage::Sft, config, Some("d".repeat(64))),
    )
    .unwrap();
    assert!(
        assert_compatible(
            &load_checkpoint(&sft).unwrap(),
            &config,
            &ByteTokenizer::new(),
            ChatTemplate::VERSION
        )
        .unwrap_err()
        .to_string()
        .contains("pretrain")
    );
}

#[test]
fn corrupt_unknown_fields_and_wrong_shapes_are_rejected() {
    let directory = TempDir::new();
    let config = config(16, 16);
    let corrupt = directory.join("corrupt.safetensors");
    fs::write(&corrupt, b"not a safetensors checkpoint").unwrap();
    assert!(load_checkpoint(&corrupt).is_err());

    let unknown = directory.join("unknown.safetensors");
    fixture_checkpoint(&unknown, config, metadata(Stage::Pretrain, config, None)).unwrap();
    rewrite_state(&unknown, |state| {
        state["metadata"]["unexpected"] = json!(true)
    });
    assert!(
        load_checkpoint(&unknown)
            .unwrap_err()
            .to_string()
            .contains("unknown")
    );

    let unknown_state = directory.join("unknown-state.safetensors");
    fixture_checkpoint(
        &unknown_state,
        config,
        metadata(Stage::Pretrain, config, None),
    )
    .unwrap();
    rewrite_state(&unknown_state, |state| {
        state["training_state"]["unexpected"] = json!(1)
    });
    assert!(load_checkpoint(&unknown_state).is_err());

    let wrong_shape = directory.join("wrong-shape.safetensors");
    fixture_checkpoint(
        &wrong_shape,
        config,
        metadata(Stage::Pretrain, config, None),
    )
    .unwrap();
    let bytes = fs::read(&wrong_shape).unwrap();
    let file_metadata = SafeTensors::read_metadata(&bytes)
        .unwrap()
        .1
        .metadata()
        .clone()
        .unwrap();
    let mut tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu).unwrap();
    let name = "model.token_embedding.weight";
    let flattened = tensors[name].flatten_all().unwrap();
    tensors.insert(name.into(), flattened);
    fs::write(
        &wrong_shape,
        serialize(tensors, Some(file_metadata)).unwrap(),
    )
    .unwrap();
    assert!(
        load_checkpoint(&wrong_shape)
            .unwrap_err()
            .to_string()
            .contains("shape")
    );
}

#[test]
fn invalid_timestamps_and_non_tensor_optimizer_fields_are_rejected() {
    let directory = TempDir::new();
    let config = config(16, 16);
    for (name, change) in [
        ("timestamp", "timestamp"),
        ("optimizer-json-moments", "optimizer-json-moments"),
        ("unknown-optimizer", "unknown-optimizer"),
        ("invalid-beta", "invalid-beta"),
    ] {
        let path = directory.join(&format!("{name}.safetensors"));
        fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
        rewrite_state(&path, |state| match change {
            "timestamp" => state["metadata"]["created_at"] = json!("xx-xx-xxTxx:xx:xx+00:00"),
            "optimizer-json-moments" => {
                state["optimizer_state"]["first_moments"] = json!({"unexpected": [1.0]})
            }
            "unknown-optimizer" => state["optimizer_state"]["unexpected"] = json!(true),
            _ => state["optimizer_state"]["beta1"] = json!(1.5),
        });
        assert!(load_checkpoint(&path).is_err(), "{name}");
    }
}

#[test]
fn failed_atomic_writes_preserve_old_bytes_and_clean_temporary_files() {
    let directory = TempDir::new();
    let config = config(16, 16);
    let path = directory.join("checkpoint.safetensors");
    fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
    let original = fs::read(&path).unwrap();
    let temporary = directory.join(".checkpoint.safetensors.tmp");
    fs::create_dir(&temporary).unwrap();
    assert!(fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).is_err());
    assert_eq!(fs::read(&path).unwrap(), original);
    fs::remove_dir(&temporary).unwrap();
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 1);

    let blocked = directory.join("blocked.safetensors");
    fs::create_dir(&blocked).unwrap();
    fs::write(blocked.join("keep"), b"old").unwrap();
    assert!(fixture_checkpoint(&blocked, config, metadata(Stage::Pretrain, config, None)).is_err());
    assert_eq!(fs::read(blocked.join("keep")).unwrap(), b"old");
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 2);
    assert!(!directory.join(".blocked.safetensors.tmp").exists());
}

#[test]
fn fixed_thirty_step_cpu_overfit_criterion_is_met() {
    let directory = TempDir::new();
    let data = four_documents(&directory);
    let train = TrainConfig {
        seed: 13,
        batch_size: 2,
        max_steps: 30,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let checkpoint =
        train_pretrain(config(32, 32), train, &data, directory.join("run"), None).unwrap();
    let records = metrics(&directory.join("run/metrics.jsonl"));
    assert_eq!(records.len(), 30);
    for record in &records {
        let loss = record["loss"].as_f64().unwrap();
        assert!(loss.is_finite() && loss > 0.0, "invalid loss: {loss}");
    }
    let mean = |records: &[Value]| {
        records
            .iter()
            .map(|record| record["loss"].as_f64().unwrap())
            .sum::<f64>()
            / records.len() as f64
    };
    let first = mean(&records[..10]);
    let last = mean(&records[20..]);
    assert!(last < first * 0.95, "first={first}, last={last}");
    let loaded = load_checkpoint(&checkpoint).unwrap();
    assert_eq!(loaded.training_state.global_step, 30);
    assert_eq!(loaded.metadata.parent_sha256, None);
    assert_eq!(
        loaded.metadata.data_sha256["pretrain"],
        sha256_file(&data).unwrap()
    );
}

#[test]
fn cosine_schedule_accumulation_and_clipping_are_recorded() {
    let directory = TempDir::new();
    let data = four_documents(&directory);
    let train = TrainConfig {
        seed: 13,
        batch_size: 2,
        learning_rate: 0.01,
        max_steps: 4,
        gradient_accumulation: 2,
        grad_clip: 0.5,
        validation_fraction: 0.0,
    };
    let checkpoint =
        train_pretrain(config(16, 16), train, &data, directory.join("run"), None).unwrap();
    let records = metrics(&directory.join("run/metrics.jsonl"));
    assert_eq!(records.len(), 4);
    for (index, record) in records.iter().enumerate() {
        let step = index + 1;
        let expected = 0.01 * 0.5 * (1.0 + (std::f64::consts::PI * step as f64 / 4.0).cos());
        assert!((record["learning_rate"].as_f64().unwrap() - expected).abs() < 1e-12);
        assert!(record["gradient_norm"].as_f64().unwrap().is_finite());
        let loss = record["loss"].as_f64().unwrap();
        assert!(loss.is_finite() && loss > 0.0, "invalid loss: {loss}");
    }
    let loaded = load_checkpoint(&checkpoint).unwrap();
    assert_eq!(loaded.training_state.microbatch_cursor, 0);
    assert_eq!(loaded.training_state.accumulation_count, 0);
    assert_eq!(loaded.training_state.scheduler_last_step, 4);
    assert_eq!(loaded.scheduler_state.last_step, 4);
}

#[test]
fn uninterrupted_and_resumed_final_states_are_exactly_equal() {
    let directory = TempDir::new();
    let data = four_documents(&directory);
    let train = TrainConfig {
        seed: 13,
        batch_size: 2,
        max_steps: 6,
        gradient_accumulation: 2,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let full_path = train_pretrain(
        config(16, 16),
        train.clone(),
        &data,
        directory.join("full"),
        None,
    )
    .unwrap();
    let full = load_checkpoint(&full_path).unwrap();
    let partial_path = directory.join("full/steps/pretrain-00000003.safetensors");
    let resumed_path = train_pretrain(
        config(16, 16),
        train,
        &data,
        directory.join("resumed"),
        Some(&partial_path),
    )
    .unwrap();
    let resumed = load_checkpoint(&resumed_path).unwrap();
    assert_model_equal(&full.model_state, &resumed.model_state);
    assert_eq!(full.optimizer_state, resumed.optimizer_state);
    assert_eq!(full.scheduler_state, resumed.scheduler_state);
    assert_eq!(full.training_state, resumed.training_state);
    assert_eq!(resumed.training_state.global_step, 6);
    assert_eq!(
        resumed.metadata.parent_sha256,
        Some(sha256_file(&partial_path).unwrap())
    );
}

#[test]
fn resume_rejects_changed_schedule_dataset_and_model() {
    let directory = TempDir::new();
    let data = four_documents(&directory);
    let original = TrainConfig {
        max_steps: 3,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let checkpoint = train_pretrain(
        config(16, 16),
        original.clone(),
        &data,
        directory.join("original"),
        None,
    )
    .unwrap();
    let boundary = directory.join("original/steps/pretrain-00000002.safetensors");
    assert!(checkpoint.exists());
    let mut changed = original.clone();
    changed.max_steps = 4;
    assert!(
        train_pretrain(
            config(16, 16),
            changed,
            &data,
            directory.join("changed"),
            Some(&boundary)
        )
        .unwrap_err()
        .to_string()
        .contains("configuration")
    );
    assert!(!directory.join("changed").exists());

    let mut other = config(16, 16);
    other.num_layers = 1;
    assert!(
        train_pretrain(
            other,
            original.clone(),
            &data,
            directory.join("model"),
            Some(&boundary)
        )
        .unwrap_err()
        .to_string()
        .contains("model")
    );

    fs::write(
        &data,
        format!(
            "{}{{\"text\":\"Changed\"}}\n",
            fs::read_to_string(&data).unwrap()
        ),
    )
    .unwrap();
    assert!(
        train_pretrain(
            config(16, 16),
            original,
            &data,
            directory.join("data"),
            Some(&boundary)
        )
        .unwrap_err()
        .to_string()
        .contains("data")
    );
    assert!(!directory.join("data").exists());
}

#[test]
fn sft_requires_compatible_parent_and_resume_rejects_changed_parent() {
    let directory = TempDir::new();
    let pretrain_data = four_documents(&directory);
    let sft_data = Path::new("data/sft.jsonl");
    let model_config = config(72, 16);
    let one_step = TrainConfig {
        max_steps: 1,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let parent_a = train_pretrain(
        model_config,
        one_step.clone(),
        &pretrain_data,
        directory.join("parent-a"),
        None,
    )
    .unwrap();
    let train = TrainConfig {
        max_steps: 2,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let sft = train_sft(
        model_config,
        train.clone(),
        sft_data,
        &parent_a,
        directory.join("sft"),
        None,
    )
    .unwrap();
    let loaded = load_checkpoint(&sft).unwrap();
    assert_eq!(loaded.metadata.stage, Stage::Sft);
    assert_eq!(
        loaded.metadata.parent_sha256,
        Some(sha256_file(&parent_a).unwrap())
    );
    assert_eq!(
        loaded.metadata.data_sha256["sft"],
        sha256_file(sft_data).unwrap()
    );

    let parent_b = train_pretrain(
        model_config,
        TrainConfig {
            seed: 14,
            ..one_step
        },
        &pretrain_data,
        directory.join("parent-b"),
        None,
    )
    .unwrap();
    let boundary = directory.join("sft/steps/sft-00000001.safetensors");
    let output = directory.join("resumed-sft");
    assert!(
        train_sft(
            model_config,
            train,
            sft_data,
            &parent_b,
            &output,
            Some(&boundary)
        )
        .unwrap_err()
        .to_string()
        .contains("parent lineage")
    );
    assert!(!output.exists());
}

#[test]
fn review_unowned_regular_temp_sentinel_survives_create_new_collision() {
    let directory = TempDir::new();
    let config = config(16, 16);
    let path = directory.join("checkpoint.safetensors");
    fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).unwrap();
    let original = fs::read(&path).unwrap();
    let temporary = directory.join(".checkpoint.safetensors.tmp");
    fs::write(&temporary, b"unowned sentinel").unwrap();
    assert!(fixture_checkpoint(&path, config, metadata(Stage::Pretrain, config, None)).is_err());
    assert_eq!(fs::read(&path).unwrap(), original);
    assert_eq!(fs::read(&temporary).unwrap(), b"unowned sentinel");
}

#[test]
fn review_accumulation_averaging_matches_one_known_microbatch() {
    let directory = TempDir::new();
    let data = directory.join("repeated.jsonl");
    fs::write(&data, "{\"text\":\"A\"}\n{\"text\":\"A\"}\n").unwrap();
    let single = TrainConfig {
        batch_size: 1,
        max_steps: 1,
        gradient_accumulation: 1,
        grad_clip: 1e6,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let single_path = train_pretrain(
        config(16, 16),
        single.clone(),
        &data,
        directory.join("single"),
        None,
    )
    .unwrap();
    let averaged_path = train_pretrain(
        config(16, 16),
        TrainConfig {
            gradient_accumulation: 2,
            ..single
        },
        &data,
        directory.join("averaged"),
        None,
    )
    .unwrap();
    let single = load_checkpoint(&single_path).unwrap();
    let averaged = load_checkpoint(&averaged_path).unwrap();
    assert_model_equal(&single.model_state, &averaged.model_state);
    assert_eq!(single.optimizer_state, averaged.optimizer_state);
    let initial = ToyModel::new(config(16, 16), 13).unwrap();
    let initial: BTreeMap<_, _> = initial
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| (name, parameter.as_detached_tensor()))
        .collect();
    assert_ne!(
        initial["token_embedding.weight"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap(),
        single.model_state["token_embedding.weight"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    );
}

#[test]
fn review_uninterrupted_and_resumed_sft_states_and_parent_lineage_are_exact() {
    let directory = TempDir::new();
    let pretrain_data = four_documents(&directory);
    let sft_data = Path::new("data/sft.jsonl");
    let model_config = config(72, 16);
    let parent = train_pretrain(
        model_config,
        TrainConfig {
            max_steps: 1,
            validation_fraction: 0.0,
            ..TrainConfig::default()
        },
        &pretrain_data,
        directory.join("parent"),
        None,
    )
    .unwrap();
    let parent_digest = sha256_file(&parent).unwrap();
    let train = TrainConfig {
        seed: 13,
        batch_size: 2,
        max_steps: 6,
        gradient_accumulation: 2,
        validation_fraction: 0.0,
        ..TrainConfig::default()
    };
    let full_path = train_sft(
        model_config,
        train.clone(),
        sft_data,
        &parent,
        directory.join("full-sft"),
        None,
    )
    .unwrap();
    let full = load_checkpoint(&full_path).unwrap();
    let partial = directory.join("full-sft/steps/sft-00000003.safetensors");
    let resumed_path = train_sft(
        model_config,
        train,
        sft_data,
        &parent,
        directory.join("resumed-sft"),
        Some(&partial),
    )
    .unwrap();
    let resumed = load_checkpoint(&resumed_path).unwrap();
    assert_model_equal(&full.model_state, &resumed.model_state);
    assert_eq!(full.optimizer_state, resumed.optimizer_state);
    assert_eq!(full.scheduler_state, resumed.scheduler_state);
    assert_eq!(full.training_state, resumed.training_state);
    assert_eq!(resumed.training_state.global_step, 6);
    assert_eq!(full.metadata.parent_sha256, Some(parent_digest.clone()));
    assert_eq!(resumed.metadata.parent_sha256, Some(parent_digest));
    assert_ne!(
        resumed.metadata.parent_sha256,
        Some(sha256_file(&partial).unwrap())
    );
}
