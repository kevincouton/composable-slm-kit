use crate::artifact::{
    Checkpoint, CheckpointMetadata, Stage, assert_compatible, canonical_json_bytes,
    load_checkpoint, save_checkpoint, sha256_file,
};
use crate::data::{pretrain_batch, read_jsonl, sft_batch, split_documents};
use crate::model::{ModelConfig, ToyModel};
use crate::{ByteTokenizer, ChatTemplate, Error, Result};
use candle_core::{DType, Device, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TrainConfig {
    pub seed: u64,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub max_steps: u64,
    pub gradient_accumulation: usize,
    pub grad_clip: f64,
    pub validation_fraction: f64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            seed: 13,
            batch_size: 2,
            learning_rate: 0.003,
            max_steps: 30,
            gradient_accumulation: 1,
            grad_clip: 1.0,
            validation_fraction: 0.25,
        }
    }
}

impl TrainConfig {
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 || self.max_steps == 0 || self.gradient_accumulation == 0 {
            return Err(Error::new(
                "batch_size, max_steps, and gradient_accumulation must be positive",
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(Error::new("learning_rate must be finite and positive"));
        }
        if !self.grad_clip.is_finite() || self.grad_clip <= 0.0 {
            return Err(Error::new("grad_clip must be finite and positive"));
        }
        if !self.validation_fraction.is_finite() || !(0.0..1.0).contains(&self.validation_fraction)
        {
            return Err(Error::new("validation_fraction must be in [0, 1)"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct RngState {
    pub state: u64,
    pub position: u64,
}

#[derive(Clone, Debug)]
pub struct OwnedRng {
    state: RngState,
}

impl OwnedRng {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: RngState {
                state: seed,
                position: 0,
            },
        }
    }

    pub const fn from_state(state: RngState) -> Self {
        Self { state }
    }

    pub const fn state(&self) -> RngState {
        self.state
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state.state = self.state.state.wrapping_add(0x9e3779b97f4a7c15);
        self.state.position += 1;
        let mut value = self.state.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn shuffle(&mut self, values: &mut [usize]) {
        for index in (1..values.len()).rev() {
            let other = self.next_u64() as usize % (index + 1);
            values.swap(index, other);
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TrainingState {
    pub global_step: u64,
    pub epoch: u64,
    pub next_document_cursor: usize,
    pub microbatch_cursor: usize,
    pub accumulation_count: usize,
    pub data_order_sha256: String,
    pub scheduler_last_step: u64,
    pub rng: RngState,
    pub train_config: TrainConfig,
}

impl TrainingState {
    pub fn new(train_config: TrainConfig, data_order_sha256: String, rng: RngState) -> Self {
        Self {
            global_step: 0,
            epoch: 0,
            next_document_cursor: 0,
            microbatch_cursor: 0,
            accumulation_count: 0,
            data_order_sha256,
            scheduler_last_step: 0,
            rng,
            train_config,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.train_config.validate()?;
        if self.microbatch_cursor != 0 || self.accumulation_count != 0 {
            return Err(Error::new(
                "checkpoints are valid only at optimizer boundaries",
            ));
        }
        if self.scheduler_last_step != self.global_step {
            return Err(Error::new(
                "scheduler last step must equal global optimizer step",
            ));
        }
        if self.data_order_sha256.len() != 64
            || !self
                .data_order_sha256
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
        {
            return Err(Error::new("data_order_sha256 must be a lowercase SHA-256"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OptimizerState {
    pub step: u64,
    pub learning_rate: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
    pub weight_decay: f64,
    #[serde(skip, default)]
    pub first_moments: BTreeMap<String, Vec<f32>>,
    #[serde(skip, default)]
    pub second_moments: BTreeMap<String, Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct AdamW {
    pub state: OptimizerState,
}

impl AdamW {
    pub fn new(model: &ToyModel, learning_rate: f64) -> Result<Self> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(Error::new("learning_rate must be finite and positive"));
        }
        let mut first_moments = BTreeMap::new();
        let mut second_moments = BTreeMap::new();
        for (name, parameter) in model.named_parameters() {
            first_moments.insert(name.clone(), vec![0.0; parameter.elem_count()]);
            second_moments.insert(name, vec![0.0; parameter.elem_count()]);
        }
        Ok(Self {
            state: OptimizerState {
                step: 0,
                learning_rate,
                beta1: 0.9,
                beta2: 0.999,
                epsilon: 1e-8,
                weight_decay: 0.01,
                first_moments,
                second_moments,
            },
        })
    }

    fn step(
        &mut self,
        model: &ToyModel,
        gradients: &BTreeMap<String, Tensor>,
        grad_clip: f64,
    ) -> Result<f64> {
        if !grad_clip.is_finite() || grad_clip <= 0.0 {
            return Err(Error::new("grad_clip must be finite and positive"));
        }
        let mut norm_squared = 0.0f64;
        for gradient in gradients.values() {
            for value in gradient.flatten_all()?.to_vec1::<f32>()? {
                norm_squared += f64::from(value) * f64::from(value);
            }
        }
        let norm = norm_squared.sqrt();
        if !norm.is_finite() {
            return Err(Error::new("non-finite gradient norm"));
        }
        let scale = if norm > grad_clip {
            (grad_clip / (norm + 1e-6)) as f32
        } else {
            1.0
        };
        self.state.step += 1;
        let correction1 = 1.0 - self.state.beta1.powi(self.state.step as i32);
        let correction2 = 1.0 - self.state.beta2.powi(self.state.step as i32);
        for (name, parameter) in model.named_parameters() {
            let gradient = gradients
                .get(&name)
                .ok_or_else(|| Error::new(format!("missing gradient for {name}")))?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let mut values = parameter.flatten_all()?.to_vec1::<f32>()?;
            let first = self
                .state
                .first_moments
                .get_mut(&name)
                .expect("validated moment");
            let second = self
                .state
                .second_moments
                .get_mut(&name)
                .expect("validated moment");
            if gradient.len() != values.len()
                || first.len() != values.len()
                || second.len() != values.len()
            {
                return Err(Error::new(format!(
                    "gradient or optimizer shape mismatch for {name}"
                )));
            }
            for index in 0..values.len() {
                let gradient = gradient[index] * scale;
                first[index] = (self.state.beta1 as f32)
                    .mul_add(first[index], (1.0 - self.state.beta1) as f32 * gradient);
                second[index] = (self.state.beta2 as f32).mul_add(
                    second[index],
                    (1.0 - self.state.beta2) as f32 * gradient * gradient,
                );
                let first_hat = f64::from(first[index]) / correction1;
                let second_hat = f64::from(second[index]) / correction2;
                let update = first_hat / (second_hat.sqrt() + self.state.epsilon)
                    + self.state.weight_decay * f64::from(values[index]);
                values[index] =
                    (f64::from(values[index]) - self.state.learning_rate * update) as f32;
            }
            parameter.set(&Tensor::from_vec(
                values,
                parameter.shape().clone(),
                &Device::Cpu,
            )?)?;
        }
        Ok(norm)
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SchedulerState {
    pub max_steps: u64,
    pub last_step: u64,
    pub base_learning_rate: f64,
}

impl SchedulerState {
    pub fn new(max_steps: u64, base_learning_rate: f64) -> Result<Self> {
        if max_steps == 0 || !base_learning_rate.is_finite() || base_learning_rate <= 0.0 {
            return Err(Error::new("invalid cosine scheduler configuration"));
        }
        Ok(Self {
            max_steps,
            last_step: 0,
            base_learning_rate,
        })
    }

    pub fn validate(&self) -> Result<()> {
        Self::new(self.max_steps, self.base_learning_rate)?;
        if self.last_step > self.max_steps {
            return Err(Error::new("scheduler step exceeds max_steps"));
        }
        Ok(())
    }

    pub fn learning_rate(&self) -> f64 {
        self.base_learning_rate
            * 0.5
            * (1.0 + (std::f64::consts::PI * self.last_step as f64 / self.max_steps as f64).cos())
    }

    fn advance(&mut self) {
        self.last_step += 1;
    }
}

fn data_order(
    rows: &[Value],
    seed: u64,
    dataset_digest: &str,
) -> Result<(Vec<usize>, String, RngState)> {
    let material = canonical_json_bytes(&json!({"data_sha256": dataset_digest, "seed": seed}))?;
    let digest = Sha256::digest(material);
    let mut rng = OwnedRng::new(u64::from_le_bytes(
        digest[..8].try_into().expect("eight bytes"),
    ));
    let mut order: Vec<usize> = (0..rows.len()).collect();
    rng.shuffle(&mut order);
    let order_digest = format!("{:x}", Sha256::digest(canonical_json_bytes(&json!(order))?));
    Ok((order, order_digest, rng.state()))
}

fn supervised_loss(logits: &Tensor, labels: &Tensor) -> Result<Tensor> {
    let (batch, sequence, vocabulary) = logits.dims3()?;
    if labels.dims() != [batch, sequence] || labels.dtype() != DType::I64 {
        return Err(Error::new(
            "training labels have an incompatible shape or dtype",
        ));
    }
    let flat_labels = labels.flatten_all()?.to_vec1::<i64>()?;
    let supervised = flat_labels.iter().filter(|&&label| label != -100).count();
    if supervised == 0 {
        return Err(Error::new(
            "microbatch contains no supervised target tokens",
        ));
    }
    if flat_labels
        .iter()
        .any(|&label| label < -100 || label >= vocabulary as i64)
    {
        return Err(Error::new("training label is outside the model vocabulary"));
    }
    let safe_labels: Vec<u32> = flat_labels
        .iter()
        .map(|&label| if label == -100 { 0 } else { label as u32 })
        .collect();
    let indices = Tensor::from_vec(safe_labels, (batch, sequence, 1), &Device::Cpu)?;
    let maximum = logits.max_keepdim(2)?;
    let shifted = logits.broadcast_sub(&maximum)?;
    let normalizer = (shifted.exp()?.sum_keepdim(2)?.log()? + maximum)?;
    let selected = normalizer
        .broadcast_sub(logits)?
        .gather(&indices, 2)?
        .squeeze(2)?;
    let mask = labels.ne(-100)?.to_dtype(DType::F32)?;
    Ok((selected.broadcast_mul(&mask)?.sum_all()? / supervised as f64)?)
}

struct Prepared {
    model: ToyModel,
    optimizer: AdamW,
    scheduler: SchedulerState,
    state: TrainingState,
    rows: Vec<Value>,
    order: Vec<usize>,
    dataset_digest: String,
    parent_sha256: Option<String>,
}

#[allow(clippy::too_many_arguments)]
fn check_resume(
    checkpoint: &Checkpoint,
    stage: Stage,
    config: &ModelConfig,
    train: &TrainConfig,
    tokenizer: &ByteTokenizer,
    dataset_digest: &str,
    order_digest: &str,
    parent_sha256: &Option<String>,
) -> Result<()> {
    let metadata = &checkpoint.metadata;
    if metadata.stage != stage {
        return Err(Error::new(format!(
            "resume checkpoint stage must be {}",
            stage.as_str()
        )));
    }
    if metadata.model_config != *config {
        return Err(Error::new("resume model configuration mismatch"));
    }
    if metadata.tokenizer_fingerprint != tokenizer.fingerprint() {
        return Err(Error::new("resume tokenizer mismatch"));
    }
    if metadata.template_version != ChatTemplate::VERSION {
        return Err(Error::new("resume template mismatch"));
    }
    if metadata.data_sha256 != BTreeMap::from([(stage.as_str().into(), dataset_digest.into())]) {
        return Err(Error::new("resume data digest mismatch"));
    }
    if metadata.seed != train.seed {
        return Err(Error::new("resume seed mismatch"));
    }
    if stage == Stage::Sft && &metadata.parent_sha256 != parent_sha256 {
        return Err(Error::new("resume parent lineage mismatch"));
    }
    if checkpoint.training_state.data_order_sha256 != order_digest {
        return Err(Error::new("resume data order mismatch"));
    }
    if checkpoint.training_state.train_config != *train {
        return Err(Error::new("resume training configuration mismatch"));
    }
    if checkpoint.training_state.global_step >= train.max_steps {
        return Err(Error::new(
            "resume max_steps must exceed the checkpoint global step",
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare(
    stage: Stage,
    config: ModelConfig,
    train: TrainConfig,
    data_path: &Path,
    pretrained: Option<&Path>,
    resume_from: Option<&Path>,
) -> Result<Prepared> {
    config.validate()?;
    train.validate()?;
    let tokenizer = ByteTokenizer::new();
    if config.vocab_size != tokenizer.vocab_size() {
        return Err(Error::new("model vocabulary does not match tokenizer"));
    }
    let parent = match stage {
        Stage::Sft => {
            let path = pretrained
                .ok_or_else(|| Error::new("SFT requires a pretrained parent checkpoint"))?;
            let checkpoint = load_checkpoint(path)?;
            assert_compatible(&checkpoint, &config, &tokenizer, ChatTemplate::VERSION)?;
            Some((checkpoint, sha256_file(path)?))
        }
        Stage::Pretrain => None,
    };
    let dataset_digest = sha256_file(data_path)?;
    let rows = read_jsonl(data_path, stage.as_str())?;
    let (rows, _) = split_documents(&rows, train.validation_fraction)?;
    if rows.is_empty() {
        return Err(Error::new("training split is empty"));
    }
    let (order, order_digest, rng) = data_order(&rows, train.seed, &dataset_digest)?;
    let resumed = resume_from.map(load_checkpoint).transpose()?;
    let parent_sha256 = match stage {
        Stage::Sft => parent.as_ref().map(|(_, digest)| digest.clone()),
        Stage::Pretrain => resume_from.map(sha256_file).transpose()?,
    };
    if let Some(checkpoint) = &resumed {
        check_resume(
            checkpoint,
            stage,
            &config,
            &train,
            &tokenizer,
            &dataset_digest,
            &order_digest,
            &parent_sha256,
        )?;
        if checkpoint.training_state.next_document_cursor > order.len() {
            return Err(Error::new(
                "resume document cursor is outside the data order",
            ));
        }
    }
    let model = if let Some(checkpoint) = &resumed {
        checkpoint.model()?
    } else if let Some((checkpoint, _)) = &parent {
        checkpoint.model()?
    } else {
        ToyModel::new(config, train.seed)?
    };
    let (optimizer, scheduler, state) = if let Some(checkpoint) = resumed {
        (
            AdamW {
                state: checkpoint.optimizer_state,
            },
            checkpoint.scheduler_state,
            checkpoint.training_state,
        )
    } else {
        (
            AdamW::new(&model, train.learning_rate)?,
            SchedulerState::new(train.max_steps, train.learning_rate)?,
            TrainingState::new(train, order_digest, rng),
        )
    };
    Ok(Prepared {
        model,
        optimizer,
        scheduler,
        state,
        rows,
        order,
        dataset_digest,
        parent_sha256,
    })
}

fn run_training(
    stage: Stage,
    config: ModelConfig,
    train: TrainConfig,
    data_path: &Path,
    output_dir: &Path,
    pretrained: Option<&Path>,
    resume_from: Option<&Path>,
) -> Result<PathBuf> {
    let max_steps = train.max_steps;
    let accumulation = train.gradient_accumulation;
    let grad_clip = train.grad_clip;
    let mut prepared = prepare(stage, config, train, data_path, pretrained, resume_from)?;
    fs::create_dir_all(output_dir)?;
    let metrics_path = output_dir.join("metrics.jsonl");
    let mut metrics = OpenOptions::new()
        .create(true)
        .append(true)
        .open(metrics_path)?;
    let tokenizer = ByteTokenizer::new();
    let template = ChatTemplate::new();
    let checkpoint_path = output_dir.join(format!("{}.safetensors", stage.as_str()));
    while prepared.state.global_step < max_steps {
        let mut gradients: Option<BTreeMap<String, Tensor>> = None;
        let mut losses = Vec::with_capacity(accumulation);
        for microbatch in 0..accumulation {
            prepared.state.microbatch_cursor = microbatch;
            prepared.state.accumulation_count = microbatch;
            let mut indices = Vec::with_capacity(prepared.state.train_config.batch_size);
            for _ in 0..prepared.state.train_config.batch_size {
                if prepared.state.next_document_cursor == prepared.order.len() {
                    prepared.state.next_document_cursor = 0;
                    prepared.state.epoch += 1;
                }
                indices.push(prepared.order[prepared.state.next_document_cursor]);
                prepared.state.next_document_cursor += 1;
            }
            let batch = match stage {
                Stage::Pretrain => {
                    pretrain_batch(&prepared.rows, &tokenizer, config.max_seq_len, &indices)?
                }
                Stage::Sft => sft_batch(
                    &prepared.rows,
                    &tokenizer,
                    &template,
                    config.max_seq_len,
                    &indices,
                )?,
            };
            let logits = prepared.model.forward(&batch.input_ids)?;
            let loss = supervised_loss(&logits, &batch.labels)?;
            let loss_value = f64::from(loss.to_scalar::<f32>()?);
            if !loss_value.is_finite() {
                return Err(Error::new("non-finite training loss"));
            }
            let backward = (loss / accumulation as f64)?.backward()?;
            let current = prepared
                .model
                .named_parameters()
                .into_iter()
                .map(|(name, parameter)| {
                    let gradient = backward
                        .get(parameter.as_tensor())
                        .ok_or_else(|| Error::new(format!("missing gradient for {name}")))?
                        .detach();
                    Ok((name, gradient))
                })
                .collect::<Result<BTreeMap<_, _>>>()?;
            if let Some(accumulated) = &mut gradients {
                for (name, gradient) in current {
                    let previous = &accumulated[&name];
                    accumulated.insert(name, (previous + gradient)?);
                }
            } else {
                gradients = Some(current);
            }
            losses.push(loss_value);
        }
        let norm = prepared.optimizer.step(
            &prepared.model,
            gradients.as_ref().expect("one or more microbatches"),
            grad_clip,
        )?;
        prepared.scheduler.advance();
        prepared.optimizer.state.learning_rate = prepared.scheduler.learning_rate();
        prepared.state.global_step += 1;
        prepared.state.scheduler_last_step = prepared.scheduler.last_step;
        prepared.state.microbatch_cursor = 0;
        prepared.state.accumulation_count = 0;
        if prepared.state.next_document_cursor == prepared.order.len() {
            prepared.state.next_document_cursor = 0;
            prepared.state.epoch += 1;
        }
        let learning_rate = prepared.optimizer.state.learning_rate;
        let record = json!({
            "stage": stage,
            "global_step": prepared.state.global_step,
            "epoch": prepared.state.epoch,
            "next_document_cursor": prepared.state.next_document_cursor,
            "loss": losses.iter().sum::<f64>() / losses.len() as f64,
            "learning_rate": learning_rate,
            "gradient_norm": norm,
        });
        metrics.write_all(canonical_json_bytes(&record)?.as_slice())?;
        metrics.write_all(b"\n")?;
        metrics.flush()?;
        let metadata = CheckpointMetadata::new(
            stage,
            config,
            &tokenizer,
            prepared.parent_sha256.clone(),
            prepared.dataset_digest.clone(),
            prepared.state.train_config.seed,
        )?;
        save_checkpoint(
            output_dir.join("steps").join(format!(
                "{}-{:08}.safetensors",
                stage.as_str(),
                prepared.state.global_step
            )),
            &prepared.model,
            &prepared.optimizer,
            &prepared.scheduler,
            &prepared.state,
            &metadata,
        )?;
        save_checkpoint(
            &checkpoint_path,
            &prepared.model,
            &prepared.optimizer,
            &prepared.scheduler,
            &prepared.state,
            &metadata,
        )?;
    }
    Ok(checkpoint_path)
}

pub fn train_pretrain(
    config: ModelConfig,
    train: TrainConfig,
    data_path: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    resume_from: Option<&Path>,
) -> Result<PathBuf> {
    run_training(
        Stage::Pretrain,
        config,
        train,
        data_path.as_ref(),
        output_dir.as_ref(),
        None,
        resume_from,
    )
}

pub fn train_sft(
    config: ModelConfig,
    train: TrainConfig,
    data_path: impl AsRef<Path>,
    pretrained: impl AsRef<Path>,
    output_dir: impl AsRef<Path>,
    resume_from: Option<&Path>,
) -> Result<PathBuf> {
    run_training(
        Stage::Sft,
        config,
        train,
        data_path.as_ref(),
        output_dir.as_ref(),
        Some(pretrained.as_ref()),
        resume_from,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_model(initial: &[f32]) -> ToyModel {
        let model = ToyModel::new(
            ModelConfig {
                vocab_size: 260,
                hidden_size: 2,
                num_layers: 1,
                num_heads: 1,
                max_seq_len: 4,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-5,
            },
            13,
        )
        .unwrap();
        for (_, parameter) in model.named_parameters() {
            parameter
                .set(&Tensor::zeros(parameter.shape().clone(), DType::F32, &Device::Cpu).unwrap())
                .unwrap();
        }
        let mut embedding = vec![0.0; model.token_embedding().elem_count()];
        embedding[..initial.len()].copy_from_slice(initial);
        model
            .token_embedding()
            .set(
                &Tensor::from_vec(
                    embedding,
                    model.token_embedding().shape().clone(),
                    &Device::Cpu,
                )
                .unwrap(),
            )
            .unwrap();
        model
    }

    fn gradients(model: &ToyModel, target: &[f32]) -> BTreeMap<String, Tensor> {
        model
            .named_parameters()
            .into_iter()
            .map(|(name, parameter)| {
                let mut values = vec![0.0; parameter.elem_count()];
                if name == "token_embedding.weight" {
                    values[..target.len()].copy_from_slice(target);
                }
                (
                    name,
                    Tensor::from_vec(values, parameter.shape().clone(), &Device::Cpu).unwrap(),
                )
            })
            .collect()
    }

    fn embedding_value(model: &ToyModel, index: usize) -> f32 {
        model
            .token_embedding()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()[index]
    }

    fn assert_close(actual: f32, expected: f64) {
        assert!(
            (f64::from(actual) - expected).abs() < 2e-6,
            "actual={actual}, expected={expected}"
        );
    }

    #[test]
    fn supervised_cross_entropy_has_an_independent_positive_known_answer() {
        let logits = Tensor::from_vec(
            vec![0.0f32, 0.0, 2.0, 0.0, 100.0, -100.0],
            (1, 3, 2),
            &Device::Cpu,
        )
        .unwrap();
        let labels = Tensor::from_vec(vec![0i64, 0, -100], (1, 3), &Device::Cpu).unwrap();
        let loss = supervised_loss(&logits, &labels)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let expected = (std::f64::consts::LN_2 + (1.0 + 2.0f64.exp()).ln() - 2.0) / 2.0;
        assert!(loss.is_finite() && loss > 0.0);
        assert_close(loss, expected);
    }

    #[test]
    fn cross_entropy_gradient_step_decreases_the_training_objective() {
        let model = ToyModel::new(
            ModelConfig {
                vocab_size: 260,
                hidden_size: 2,
                num_layers: 1,
                num_heads: 1,
                max_seq_len: 4,
                rope_theta: 10_000.0,
                rms_norm_eps: 1e-5,
            },
            13,
        )
        .unwrap();
        let input = Tensor::from_vec(vec![1u32, 2, 3, 4], (1, 4), &Device::Cpu).unwrap();
        let labels = Tensor::from_vec(vec![-100i64, 2, 3, 4], (1, 4), &Device::Cpu).unwrap();
        let initial = supervised_loss(&model.forward(&input).unwrap(), &labels).unwrap();
        let initial_value = initial.to_scalar::<f32>().unwrap();
        assert!(initial_value.is_finite() && initial_value > 0.0);
        let backward = initial.backward().unwrap();
        let gradients = model
            .named_parameters()
            .into_iter()
            .map(|(name, parameter)| (name, backward.get(parameter.as_tensor()).unwrap().detach()))
            .collect::<BTreeMap<_, _>>();
        let mut optimizer = AdamW::new(&model, 0.003).unwrap();
        optimizer.step(&model, &gradients, 1e6).unwrap();
        let updated = supervised_loss(&model.forward(&input).unwrap(), &labels)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(updated.is_finite() && updated > 0.0);
        assert!(
            updated < initial_value,
            "cross-entropy must decrease after descending its gradient: initial={initial_value}, updated={updated}"
        );
    }

    #[test]
    fn review_global_clipping_has_known_moment_answers() {
        let model = scalar_model(&[1.0, 1.0]);
        let mut optimizer = AdamW::new(&model, 0.1).unwrap();
        let norm = optimizer
            .step(&model, &gradients(&model, &[3.0, 4.0]), 1.0)
            .unwrap();
        assert_eq!(norm, 5.0);
        let scale = 1.0 / (5.0 + 1e-6);
        assert_close(
            optimizer.state.first_moments["token_embedding.weight"][0],
            0.3 * scale,
        );
        assert_close(
            optimizer.state.first_moments["token_embedding.weight"][1],
            0.4 * scale,
        );
        assert_close(
            optimizer.state.second_moments["token_embedding.weight"][0],
            0.009 * scale * scale,
        );
        assert_close(
            optimizer.state.second_moments["token_embedding.weight"][1],
            0.016 * scale * scale,
        );
    }

    #[test]
    fn review_adamw_known_answers_cover_bias_correction_and_decoupled_decay() {
        let model = scalar_model(&[1.0]);
        let mut optimizer = AdamW::new(&model, 0.1).unwrap();
        optimizer
            .step(&model, &gradients(&model, &[2.0]), 1000.0)
            .unwrap();
        assert_eq!(optimizer.state.step, 1);
        assert_close(
            optimizer.state.first_moments["token_embedding.weight"][0],
            0.2,
        );
        assert_close(
            optimizer.state.second_moments["token_embedding.weight"][0],
            0.004,
        );
        assert_close(embedding_value(&model, 0), 0.8990000005);

        optimizer
            .step(&model, &gradients(&model, &[-4.0]), 1000.0)
            .unwrap();
        assert_eq!(optimizer.state.step, 2);
        assert_close(
            optimizer.state.first_moments["token_embedding.weight"][0],
            -0.22,
        );
        assert_close(
            optimizer.state.second_moments["token_embedding.weight"][0],
            0.019996,
        );
        assert_close(embedding_value(&model, 0), 0.9347113530873296);

        let decay_model = scalar_model(&[1.0]);
        let mut decay_optimizer = AdamW::new(&decay_model, 0.1).unwrap();
        decay_optimizer
            .step(&decay_model, &gradients(&decay_model, &[0.0]), 1000.0)
            .unwrap();
        assert_close(embedding_value(&decay_model, 0), 0.999);
        assert_eq!(
            decay_optimizer.state.first_moments["token_embedding.weight"][0],
            0.0
        );
        assert_eq!(
            decay_optimizer.state.second_moments["token_embedding.weight"][0],
            0.0
        );
    }
}
