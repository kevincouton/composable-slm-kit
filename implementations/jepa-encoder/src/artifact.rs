use crate::{
    Config, Error, Result,
    data::Compatibility,
    model::{Jepa, ensure_finite},
};
use candle_core::{DType, Device, Tensor};
use safetensors::{SafeTensors, serialize};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointMetadata {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub config: Config,
    pub tokenizer_fingerprint: String,
    pub fixture_sha256: BTreeMap<String, String>,
    pub seed: u64,
    pub ema: f64,
    pub optimizer_step: usize,
    pub implementation: String,
    pub parent_sha256: Option<String>,
}

impl CheckpointMetadata {
    pub fn new(
        config: Config,
        compatibility: &Compatibility,
        optimizer_step: usize,
    ) -> Result<Self> {
        let metadata = Self {
            schema_version: 1,
            artifact_kind: "jepa-checkpoint".into(),
            config,
            tokenizer_fingerprint: compatibility.tokenizer_fingerprint.clone(),
            fixture_sha256: compatibility.fixture_sha256.clone(),
            seed: config.seed,
            ema: config.ema,
            optimizer_step,
            implementation: "composable-slm-kit/jepa-encoder".into(),
            parent_sha256: None,
        };
        metadata.validate()?;
        Ok(metadata)
    }

    pub fn validate(&self) -> Result<()> {
        self.config.validate()?;
        if self.schema_version != 1 {
            return Err(Error::new("checkpoint schema_version must be 1"));
        }
        if self.artifact_kind != "jepa-checkpoint" {
            return Err(Error::new("artifact_kind must be jepa-checkpoint"));
        }
        if self.implementation != "composable-slm-kit/jepa-encoder" {
            return Err(Error::new("checkpoint implementation identity is invalid"));
        }
        if self.seed != 13 || self.seed != self.config.seed {
            return Err(Error::new("checkpoint seed must match canonical seed 13"));
        }
        if self.ema != 0.99 || self.ema != self.config.ema {
            return Err(Error::new("checkpoint EMA must match canonical value 0.99"));
        }
        if self.optimizer_step != self.config.optimizer_steps {
            return Err(Error::new(
                "checkpoint optimizer_step must equal configured optimizer steps",
            ));
        }
        if self.parent_sha256.is_some() {
            return Err(Error::new("JEPA checkpoint parent_sha256 must be null"));
        }
        require_digest(&self.tokenizer_fingerprint, "tokenizer fingerprint")?;
        let keys = self
            .fixture_sha256
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>();
        if keys != ["jepa", "retrieval"] {
            return Err(Error::new(
                "fixture_sha256 keys must be exactly jepa and retrieval",
            ));
        }
        for digest in self.fixture_sha256.values() {
            require_digest(digest, "fixture digest")?;
        }
        Ok(())
    }

    fn validate_compatibility(&self, compatibility: &Compatibility) -> Result<()> {
        if self.tokenizer_fingerprint != compatibility.tokenizer_fingerprint {
            return Err(Error::new(
                "checkpoint tokenizer fingerprint is incompatible",
            ));
        }
        if self.fixture_sha256 != compatibility.fixture_sha256 {
            return Err(Error::new("checkpoint fixture digests are incompatible"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    pub metadata: CheckpointMetadata,
    pub tensors: BTreeMap<String, Tensor>,
}

impl Checkpoint {
    pub fn model(&self) -> Result<Jepa> {
        self.metadata.validate()?;
        validate_tensors(&self.tensors, self.metadata.config)?;
        let mut model = Jepa::new_with_seed(self.metadata.config, 0)?;
        for (name, parameter) in model.named_parameters() {
            let tensor = self
                .tensors
                .get(&name)
                .ok_or_else(|| Error::new(format!("missing checkpoint tensor {name}")))?;
            parameter.set(tensor)?;
        }
        for name in [
            "target.token_embedding",
            "target.position_embedding",
            "target.projection_weight",
            "target.projection_bias",
        ] {
            let tensor = self
                .tensors
                .get(name)
                .ok_or_else(|| Error::new(format!("missing checkpoint tensor {name}")))?;
            model.target.replace(name, tensor.copy()?.detach())?;
        }
        Ok(model)
    }
}

impl Jepa {
    pub fn all_tensors(&self) -> BTreeMap<String, Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(name, parameter)| (name, parameter.as_detached_tensor()))
            .chain(self.target.named_tensors())
            .collect()
    }
}

fn require_digest(value: &str, name: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (97..=102).contains(&byte))
    {
        return Err(Error::new(format!(
            "{name} must be 64 lowercase hexadecimal characters"
        )));
    }
    Ok(())
}

fn canonical_value(value: &Value) -> Result<Value> {
    match value {
        Value::Number(number) => {
            if number.as_f64().is_none()
                && number
                    .as_str()
                    .bytes()
                    .any(|byte| matches!(byte, 46 | 69 | 101))
            {
                return Err(Error::new("canonical JSON rejects non-finite numbers"));
            }
            Ok(value.clone())
        }
        Value::Array(values) => Ok(Value::Array(
            values.iter().map(canonical_value).collect::<Result<_>>()?,
        )),
        Value::Object(values) => {
            let sorted = values
                .iter()
                .map(|(key, value)| Ok((key.clone(), canonical_value(value)?)))
                .collect::<Result<BTreeMap<_, _>>>()?;
            Ok(serde_json::to_value(sorted)?)
        }
        _ => Ok(value.clone()),
    }
}

pub fn canonical_json_bytes(value: &Value) -> Result<Vec<u8>> {
    Ok(serde_json::to_vec(&canonical_value(value)?)?)
}

pub fn write_json_atomic(path: impl AsRef<Path>, value: &Value) -> Result<()> {
    let mut bytes = canonical_json_bytes(value)?;
    bytes.push(10);
    atomic_write(path.as_ref(), &bytes)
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

fn expected_shapes(config: Config) -> BTreeMap<String, Vec<usize>> {
    let mut shapes = BTreeMap::new();
    for prefix in ["context", "target"] {
        shapes.insert(
            format!("{prefix}.token_embedding"),
            vec![config.vocab_size, config.embedding_dim],
        );
        shapes.insert(
            format!("{prefix}.position_embedding"),
            vec![config.max_text_bytes, config.embedding_dim],
        );
        shapes.insert(
            format!("{prefix}.projection_weight"),
            vec![config.embedding_dim, config.embedding_dim],
        );
        shapes.insert(
            format!("{prefix}.projection_bias"),
            vec![config.embedding_dim],
        );
    }
    shapes.insert(
        "predictor.hidden_weight".into(),
        vec![config.embedding_dim, config.embedding_dim + 4],
    );
    shapes.insert("predictor.hidden_bias".into(), vec![config.embedding_dim]);
    shapes.insert(
        "predictor.output_weight".into(),
        vec![config.embedding_dim, config.embedding_dim],
    );
    shapes.insert("predictor.output_bias".into(), vec![config.embedding_dim]);
    shapes
}

fn validate_tensors(tensors: &BTreeMap<String, Tensor>, config: Config) -> Result<()> {
    let expected = expected_shapes(config);
    if tensors.len() != expected.len() {
        return Err(Error::new("checkpoint tensor keys are invalid"));
    }
    for (name, shape) in expected {
        let tensor = tensors
            .get(&name)
            .ok_or_else(|| Error::new(format!("missing checkpoint tensor {name}")))?;
        if tensor.dtype() != DType::F32 || tensor.dims() != shape {
            return Err(Error::new(format!(
                "checkpoint tensor {name} has wrong shape or dtype"
            )));
        }
        if !matches!(tensor.device(), Device::Cpu) {
            return Err(Error::new(format!(
                "checkpoint tensor {name} is not on CPU"
            )));
        }
        ensure_finite(tensor, &format!("checkpoint tensor {name}"))?;
    }
    Ok(())
}

pub fn save_checkpoint(
    path: impl AsRef<Path>,
    model: &Jepa,
    metadata: &CheckpointMetadata,
) -> Result<()> {
    metadata.validate()?;
    if metadata.config != model.config {
        return Err(Error::new(
            "metadata config does not match checkpoint model",
        ));
    }
    let tensors = model.all_tensors();
    validate_tensors(&tensors, model.config)?;
    let metadata = String::from_utf8(canonical_json_bytes(&serde_json::to_value(metadata)?)?)
        .map_err(|error| Error::new(error.to_string()))?;
    let file_metadata = HashMap::from([("jepa".to_owned(), metadata)]);
    let bytes =
        serialize(tensors, Some(file_metadata)).map_err(|error| Error::new(error.to_string()))?;
    atomic_write(path.as_ref(), &bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    atomic_write_with(
        path,
        |file| file.write_all(bytes),
        |file| file.sync_all(),
        |from, to| fs::rename(from, to),
    )
}

fn atomic_write_with<W, S, R>(path: &Path, write: W, sync: S, rename: R) -> Result<()>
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
    let mut owned = false;
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        owned = true;
        write(&mut file)?;
        sync(&file)?;
        drop(file);
        rename(&temporary, path)?;
        if let Ok(directory) = File::open(parent) {
            let _ = directory.sync_all();
        }
        Ok(())
    })();
    if result.is_err() && owned {
        let _ = fs::remove_file(&temporary);
    }
    result
}

pub fn load_checkpoint(
    path: impl AsRef<Path>,
    compatibility: &Compatibility,
) -> Result<Checkpoint> {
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
    if file_metadata.len() != 1 || !file_metadata.contains_key("jepa") {
        return Err(invalid(&"SafeTensors metadata keys are invalid"));
    }
    let metadata: CheckpointMetadata =
        serde_json::from_str(&file_metadata["jepa"]).map_err(|error| invalid(&error))?;
    metadata.validate().map_err(|error| invalid(&error))?;
    metadata
        .validate_compatibility(compatibility)
        .map_err(|error| invalid(&error))?;
    let tensors = candle_core::safetensors::load_buffer(&bytes, &Device::Cpu)
        .map_err(|error| invalid(&error))?;
    let tensors = tensors.into_iter().collect::<BTreeMap<_, _>>();
    validate_tensors(&tensors, metadata.config).map_err(|error| invalid(&error))?;
    Ok(Checkpoint { metadata, tensors })
}

#[cfg(test)]
mod tests;
