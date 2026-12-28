use crate::data::try_canonical_bytes;
use crate::model::{ModelConfig, ToyModel};
use crate::train::{AdamW, OptimizerState, SchedulerState, TrainingState};
use crate::{ByteTokenizer, Error, Result};
use candle_core::{DType, Device, Tensor};
use safetensors::{SafeTensors, serialize};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Stage {
    Pretrain,
    Sft,
}

impl Stage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pretrain => "pretrain",
            Self::Sft => "sft",
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CheckpointMetadata {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub stage: Stage,
    pub model_config: ModelConfig,
    pub tokenizer_fingerprint: String,
    pub template_version: String,
    pub parent_sha256: Option<String>,
    pub data_sha256: BTreeMap<String, String>,
    pub seed: u64,
    pub created_at: String,
}

impl CheckpointMetadata {
    pub fn new(
        stage: Stage,
        model_config: ModelConfig,
        tokenizer: &ByteTokenizer,
        parent_sha256: Option<String>,
        dataset_digest: String,
        seed: u64,
    ) -> Result<Self> {
        let metadata = Self {
            schema_version: 1,
            artifact_kind: "checkpoint".into(),
            stage,
            model_config,
            tokenizer_fingerprint: tokenizer.fingerprint(),
            template_version: crate::ChatTemplate::VERSION.into(),
            parent_sha256,
            data_sha256: BTreeMap::from([(stage.as_str().into(), dataset_digest)]),
            seed,
            created_at: utc_now()?,
        };
        metadata.validate()?;
        Ok(metadata)
    }

    pub fn validate(&self) -> Result<()> {
        if self.schema_version != 1 {
            return Err(Error::new("checkpoint schema_version must be integer 1"));
        }
        if self.artifact_kind != "checkpoint" {
            return Err(Error::new("artifact_kind must be checkpoint"));
        }
        self.model_config.validate()?;
        require_digest(&self.tokenizer_fingerprint, "tokenizer fingerprint")?;
        if self.template_version.is_empty() {
            return Err(Error::new("template_version must be a non-empty string"));
        }
        match (&self.parent_sha256, self.stage) {
            (None, Stage::Sft) => {
                return Err(Error::new("parent_sha256 is required for SFT"));
            }
            (Some(parent), _) => require_digest(parent, "parent_sha256")?,
            _ => {}
        }
        if self.data_sha256.is_empty() {
            return Err(Error::new("data_sha256 must be a non-empty object"));
        }
        for (name, digest) in &self.data_sha256 {
            if name.is_empty() {
                return Err(Error::new("data logical names must be non-empty"));
            }
            require_digest(digest, "data digest")?;
        }
        validate_created_at(&self.created_at)
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub model_state: BTreeMap<String, Tensor>,
    pub optimizer_state: OptimizerState,
    pub scheduler_state: SchedulerState,
    pub training_state: TrainingState,
    pub metadata: CheckpointMetadata,
}

impl Checkpoint {
    pub fn model(&self) -> Result<ToyModel> {
        let model = ToyModel::new(self.metadata.model_config, 0)?;
        for (name, parameter) in model.named_parameters() {
            parameter.set(&self.model_state[&name])?;
        }
        Ok(model)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileState {
    metadata: CheckpointMetadata,
    optimizer_state: OptimizerState,
    scheduler_state: SchedulerState,
    training_state: TrainingState,
}

pub fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>> {
    try_canonical_bytes(value)
}

pub fn sha256_file(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let mut file =
        File::open(path).map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn require_digest(value: &str, name: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(Error::new(format!(
            "{name} must be 64 lowercase hexadecimal characters"
        )));
    }
    Ok(())
}

fn validate_created_at(value: &str) -> Result<()> {
    fn number(value: &str, digits: usize) -> Option<u32> {
        (value.len() == digits && value.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| value.parse().ok())?
    }
    let invalid = || Error::new("created_at must be a UTC ISO-8601 string");
    let body = value
        .strip_suffix("+00:00")
        .or_else(|| value.strip_suffix('Z'))
        .ok_or_else(invalid)?;
    let (date, time) = body.split_once('T').ok_or_else(invalid)?;
    let date: Vec<_> = date.split('-').collect();
    let time: Vec<_> = time.split(':').collect();
    if date.len() != 3 || time.len() != 3 {
        return Err(invalid());
    }
    let year = number(date[0], 4).ok_or_else(invalid)?;
    let month = number(date[1], 2).ok_or_else(invalid)?;
    let day = number(date[2], 2).ok_or_else(invalid)?;
    let hour = number(time[0], 2).ok_or_else(invalid)?;
    let minute = number(time[1], 2).ok_or_else(invalid)?;
    let second_parts: Vec<_> = time[2].split('.').collect();
    if second_parts.len() > 2
        || second_parts.get(1).is_some_and(|fraction| {
            fraction.is_empty() || !fraction.bytes().all(|byte| byte.is_ascii_digit())
        })
    {
        return Err(invalid());
    }
    let second = number(second_parts[0], 2).ok_or_else(invalid)?;
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return Err(invalid()),
    };
    if year == 0 || day == 0 || day > days || hour >= 24 || minute >= 60 || second >= 60 {
        return Err(invalid());
    }
    Ok(())
}

fn utc_now() -> Result<String> {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| Error::new(error.to_string()))?;
    let seconds = duration.as_secs() as i64;
    let days = seconds.div_euclid(86400);
    let second_of_day = seconds.rem_euclid(86400);
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let mut year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    if month <= 2 {
        year += 1;
    }
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}+00:00",
        second_of_day / 3600,
        second_of_day % 3600 / 60,
        second_of_day % 60,
        duration.subsec_micros()
    ))
}

fn expected_tensors(config: ModelConfig) -> Result<BTreeMap<String, Tensor>> {
    Ok(ToyModel::new(config, 0)?
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| (name, parameter.as_detached_tensor()))
        .collect())
}

fn validate_model_state(config: ModelConfig, state: &BTreeMap<String, Tensor>) -> Result<()> {
    let expected = expected_tensors(config)?;
    if state.len() != expected.len() || state.keys().ne(expected.keys()) {
        return Err(Error::new("checkpoint model tensor keys are invalid"));
    }
    for (name, expected) in expected {
        let actual = &state[&name];
        if actual.dtype() != DType::F32 || actual.dims() != expected.dims() {
            return Err(Error::new(format!(
                "model tensor {name} has an invalid shape or dtype"
            )));
        }
    }
    Ok(())
}

fn validate_state(
    config: ModelConfig,
    optimizer: &OptimizerState,
    scheduler: &SchedulerState,
    training: &TrainingState,
) -> Result<()> {
    training.validate()?;
    scheduler.validate()?;
    if !(0.0..1.0).contains(&optimizer.beta1)
        || !(0.0..1.0).contains(&optimizer.beta2)
        || !optimizer.epsilon.is_finite()
        || optimizer.epsilon <= 0.0
        || !optimizer.weight_decay.is_finite()
        || optimizer.weight_decay < 0.0
        || !optimizer.learning_rate.is_finite()
        || optimizer.learning_rate < 0.0
    {
        return Err(Error::new("checkpoint AdamW hyperparameters are invalid"));
    }
    if training.scheduler_last_step != training.global_step
        || scheduler.last_step != training.global_step
        || optimizer.step != training.global_step
    {
        return Err(Error::new(
            "checkpoint optimizer and scheduler steps disagree",
        ));
    }
    if scheduler.max_steps != training.train_config.max_steps
        || scheduler.base_learning_rate != training.train_config.learning_rate
        || optimizer.learning_rate != scheduler.learning_rate()
    {
        return Err(Error::new("checkpoint learning-rate state is inconsistent"));
    }
    let expected = expected_tensors(config)?;
    for (name, parameter) in &expected {
        for moments in [&optimizer.first_moments, &optimizer.second_moments] {
            let values = moments
                .get(name)
                .ok_or_else(|| Error::new(format!("optimizer moment missing for {name}")))?;
            if values.len() != parameter.elem_count() {
                return Err(Error::new(format!(
                    "optimizer moment shape mismatch for {name}"
                )));
            }
        }
    }
    if optimizer.first_moments.len() != expected.len()
        || optimizer.second_moments.len() != expected.len()
    {
        return Err(Error::new("checkpoint optimizer tensor keys are invalid"));
    }
    Ok(())
}

pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model: &ToyModel,
    optimizer: &AdamW,
    scheduler: &SchedulerState,
    training_state: &TrainingState,
    metadata: &CheckpointMetadata,
) -> Result<()> {
    metadata.validate()?;
    if metadata.model_config != *model.config() {
        return Err(Error::new(
            "metadata model configuration does not match model",
        ));
    }
    validate_state(*model.config(), &optimizer.state, scheduler, training_state)?;
    let model_state: BTreeMap<_, _> = model
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| (name, parameter.as_detached_tensor()))
        .collect();
    validate_model_state(*model.config(), &model_state)?;
    let state = FileState {
        metadata: metadata.clone(),
        optimizer_state: optimizer.state.clone(),
        scheduler_state: scheduler.clone(),
        training_state: training_state.clone(),
    };
    let state = String::from_utf8(canonical_json_bytes(&serde_json::to_value(state)?)?)
        .map_err(|error| Error::new(error.to_string()))?;
    let file_metadata = HashMap::from([("checkpoint".to_owned(), state)]);
    let mut tensors = HashMap::new();
    for (name, tensor) in model_state {
        tensors.insert(format!("model.{name}"), tensor);
    }
    for (prefix, moments) in [
        ("first", &optimizer.state.first_moments),
        ("second", &optimizer.state.second_moments),
    ] {
        for (name, parameter) in model.named_parameters() {
            tensors.insert(
                format!("optimizer.{prefix}.{name}"),
                Tensor::from_vec(
                    moments[&name].clone(),
                    parameter.shape().clone(),
                    &Device::Cpu,
                )?,
            );
        }
    }
    let bytes =
        serialize(tensors, Some(file_metadata)).map_err(|error| Error::new(error.to_string()))?;
    atomic_write(path.as_ref(), &bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    atomic_write_with(
        path,
        bytes,
        |file| file.write_all(bytes),
        |file| file.sync_all(),
        |from, to| fs::rename(from, to),
    )
}

fn atomic_write_with<W, S, R>(
    path: &Path,
    _bytes: &[u8],
    write: W,
    sync: S,
    rename: R,
) -> Result<()>
where
    W: FnOnce(&mut File) -> std::io::Result<()>,
    S: FnOnce(&File) -> std::io::Result<()>,
    R: FnOnce(&Path, &Path) -> std::io::Result<()>,
{
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| Error::new("checkpoint path must name a UTF-8 file"))?;
    let temporary = parent.join(format!(".{name}.tmp"));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        write(&mut file)?;
        sync(&file)?;
        drop(file);
        rename(&temporary, path)?;
        if let Ok(directory) = File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Checkpoint> {
    let path = path.as_ref();
    let invalid = |error: &dyn std::fmt::Display| {
        Error::new(format!(
            "invalid or corrupt checkpoint {}: {error}",
            path.display()
        ))
    };
    let bytes = fs::read(path).map_err(|error| invalid(&error))?;
    let (_, header) = SafeTensors::read_metadata(&bytes).map_err(|error| invalid(&error))?;
    let file_metadata = header
        .metadata()
        .as_ref()
        .ok_or_else(|| invalid(&"SafeTensors metadata is missing"))?;
    if file_metadata.len() != 1 || !file_metadata.contains_key("checkpoint") {
        return Err(invalid(&"SafeTensors metadata keys are invalid"));
    }
    let state_value: Value =
        serde_json::from_str(&file_metadata["checkpoint"]).map_err(|error| invalid(&error))?;
    let state: FileState = serde_json::from_value(state_value).map_err(|error| invalid(&error))?;
    state.metadata.validate().map_err(|error| invalid(&error))?;
    let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)
        .map_err(|error| invalid(&error))?;
    let expected =
        expected_tensors(state.metadata.model_config).map_err(|error| invalid(&error))?;
    if tensors.len() != expected.len() * 3 {
        return Err(invalid(&"checkpoint tensor keys are invalid"));
    }
    let mut model_state = BTreeMap::new();
    let mut optimizer_state = state.optimizer_state;
    for (name, parameter) in &expected {
        let model_name = format!("model.{name}");
        let tensor = tensors
            .get(&model_name)
            .ok_or_else(|| invalid(&format!("missing tensor {model_name}")))?;
        if tensor.dtype() != DType::F32 || tensor.dims() != parameter.dims() {
            return Err(invalid(&format!(
                "model tensor {name} has invalid shape or dtype"
            )));
        }
        model_state.insert(name.clone(), tensor.clone());
        for (prefix, moments) in [
            ("first", &mut optimizer_state.first_moments),
            ("second", &mut optimizer_state.second_moments),
        ] {
            let moment_name = format!("optimizer.{prefix}.{name}");
            let moment = tensors
                .get(&moment_name)
                .ok_or_else(|| invalid(&format!("missing tensor {moment_name}")))?;
            if moment.dtype() != DType::F32 || moment.dims() != parameter.dims() {
                return Err(invalid(&format!(
                    "optimizer tensor {name} has invalid shape"
                )));
            }
            moments.insert(
                name.clone(),
                moment
                    .flatten_all()
                    .and_then(|tensor| tensor.to_vec1::<f32>())
                    .map_err(|error| invalid(&error))?,
            );
        }
    }
    validate_model_state(state.metadata.model_config, &model_state)
        .map_err(|error| invalid(&error))?;
    validate_state(
        state.metadata.model_config,
        &optimizer_state,
        &state.scheduler_state,
        &state.training_state,
    )
    .map_err(|error| invalid(&error))?;
    Ok(Checkpoint {
        model_state,
        optimizer_state,
        scheduler_state: state.scheduler_state,
        training_state: state.training_state,
        metadata: state.metadata,
    })
}

pub fn assert_compatible(
    parent: &Checkpoint,
    config: &ModelConfig,
    tokenizer: &ByteTokenizer,
    template_version: &str,
) -> Result<()> {
    parent.metadata.validate()?;
    if parent.metadata.stage != Stage::Pretrain {
        return Err(Error::new("SFT parent must be a pretrain checkpoint"));
    }
    if parent.metadata.model_config != *config {
        return Err(Error::new(
            "model configuration mismatch with parent checkpoint",
        ));
    }
    if parent.metadata.tokenizer_fingerprint != tokenizer.fingerprint() {
        return Err(Error::new(
            "tokenizer fingerprint mismatch with parent checkpoint",
        ));
    }
    if parent.metadata.template_version != template_version {
        return Err(Error::new(
            "template version mismatch with parent checkpoint",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn injected_write_sync_and_rename_faults_preserve_old_bytes_and_clean_up() {
        let root =
            std::env::temp_dir().join(format!("toy-slm-artifact-faults-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let path = root.join("checkpoint.safetensors");
        atomic_write(&path, b"old").unwrap();
        let original = fs::read(&path).unwrap();
        for fault in ["write", "sync", "rename"] {
            let result = atomic_write_with(
                &path,
                b"new",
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
            assert!(
                !root.join(".checkpoint.safetensors.tmp").exists(),
                "{fault}"
            );
        }
        fs::remove_dir_all(root).unwrap();
    }
}
