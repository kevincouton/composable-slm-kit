use crate::{ByteTokenizer, Error, Result};
use candle_core::{DType, Device, Tensor, Var};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub max_seq_len: usize,
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("vocab_size", self.vocab_size),
            ("hidden_size", self.hidden_size),
            ("num_layers", self.num_layers),
            ("num_heads", self.num_heads),
            ("max_seq_len", self.max_seq_len),
        ] {
            if value == 0 {
                return Err(Error::new(format!("{name} must be positive")));
            }
        }
        if !self.hidden_size.is_multiple_of(self.num_heads) {
            return Err(Error::new("hidden_size must be divisible by num_heads"));
        }
        if !(self.hidden_size / self.num_heads).is_multiple_of(2) {
            return Err(Error::new("attention head dimension must be even for RoPE"));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(Error::new("rope_theta must be finite and positive"));
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(Error::new("rms_norm_eps must be finite and positive"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationMode {
    Cached,
    Uncached,
}

impl FromStr for GenerationMode {
    type Err = Error;

    fn from_str(mode: &str) -> Result<Self> {
        match mode {
            "cached" => Ok(Self::Cached),
            "uncached" => Ok(Self::Uncached),
            _ => Err(Error::new(format!("unknown generation mode: {mode:?}"))),
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    fn normal(&mut self) -> f32 {
        let u1 = self.unit().max(f64::MIN_POSITIVE);
        let u2 = self.unit();
        ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
    }
}

fn project(input: &Tensor, weight: &Var) -> Result<Tensor> {
    let mut output_shape = input.dims().to_vec();
    let input_size = *output_shape
        .last()
        .ok_or_else(|| Error::new("projection input must have a dimension"))?;
    let output_size = weight.dim(0)?;
    let rows = input.elem_count() / input_size;
    let input = input.reshape((rows, input_size))?;
    let weight = weight.t()?;
    let output = (0..rows)
        .map(|row| input.narrow(0, row, 1)?.matmul(&weight))
        .collect::<candle_core::Result<Vec<_>>>()?;
    let output = Tensor::cat(&output, 0)?;
    *output_shape.last_mut().expect("nonempty shape") = output_size;
    Ok(output.reshape(output_shape)?)
}

#[derive(Debug)]
struct Linear {
    weight: Var,
}

impl Linear {
    fn new(input: usize, output: usize, rng: &mut Rng) -> Result<Self> {
        let bound = 1.0 / (input as f64).sqrt();
        let weights = (0..input * output)
            .map(|_| ((rng.unit() * 2.0 - 1.0) * bound) as f32)
            .collect();
        Ok(Self {
            weight: Var::from_vec(weights, (output, input), &Device::Cpu)?,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        project(input, &self.weight)
    }
}

#[derive(Debug)]
struct RmsNorm {
    weight: Var,
    epsilon: f64,
}

impl RmsNorm {
    fn new(hidden_size: usize, epsilon: f64) -> Result<Self> {
        Ok(Self {
            weight: Var::ones(hidden_size, DType::F32, &Device::Cpu)?,
            epsilon,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let inverse_rms = (input.sqr()?.mean_keepdim(input.rank() - 1)? + self.epsilon)?
            .sqrt()?
            .recip()?;
        Ok(input
            .broadcast_mul(&inverse_rms)?
            .broadcast_mul(self.weight.as_tensor())?)
    }
}

#[derive(Debug)]
struct Rotary {
    cosine: Vec<f32>,
    sine: Vec<f32>,
    head_size: usize,
}

impl Rotary {
    fn new(head_size: usize, max_seq_len: usize, theta: f64) -> Self {
        let mut cosine = Vec::with_capacity(max_seq_len * head_size);
        let mut sine = Vec::with_capacity(max_seq_len * head_size);
        for position in 0..max_seq_len {
            for pair in 0..head_size / 2 {
                let frequency =
                    theta.powf(-((2 * pair) as f64) / head_size as f64) * position as f64;
                for _ in 0..2 {
                    cosine.push(frequency.cos() as f32);
                    sine.push(frequency.sin() as f32);
                }
            }
        }
        Self {
            cosine,
            sine,
            head_size,
        }
    }

    fn apply(&self, input: &Tensor, position: usize) -> Result<Tensor> {
        let (batch, heads, sequence, _) = input.dims4()?;
        let start = position * self.head_size;
        let end = start + sequence * self.head_size;
        let shape = (1, 1, sequence, self.head_size);
        let cosine = Tensor::from_vec(self.cosine[start..end].to_vec(), shape, &Device::Cpu)?;
        let sine = Tensor::from_vec(self.sine[start..end].to_vec(), shape, &Device::Cpu)?;
        let pairs = input.reshape((batch, heads, sequence, self.head_size / 2, 2))?;
        let even = pairs.narrow(4, 0, 1)?.squeeze(4)?;
        let odd = pairs.narrow(4, 1, 1)?.squeeze(4)?;
        let rotated = Tensor::stack(&[&odd.neg()?, &even], 4)?.reshape((
            batch,
            heads,
            sequence,
            self.head_size,
        ))?;
        Ok((input.broadcast_mul(&cosine)? + rotated.broadcast_mul(&sine)?)?)
    }
}

#[derive(Clone, Debug, Default)]
struct LayerCache {
    key: Option<Tensor>,
    value: Option<Tensor>,
}

#[derive(Debug)]
struct Attention {
    qkv: Linear,
    output: Linear,
    rotary: Rotary,
    num_heads: usize,
    head_size: usize,
}

impl Attention {
    fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        let hidden = config.hidden_size;
        let head_size = hidden / config.num_heads;
        Ok(Self {
            qkv: Linear::new(hidden, 3 * hidden, rng)?,
            output: Linear::new(hidden, hidden, rng)?,
            rotary: Rotary::new(head_size, config.max_seq_len, config.rope_theta),
            num_heads: config.num_heads,
            head_size,
        })
    }

    fn forward(
        &self,
        input: &Tensor,
        position: usize,
        past: &LayerCache,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (batch, sequence, hidden) = input.dims3()?;
        let qkv = self.qkv.forward(input)?.reshape((
            batch,
            sequence,
            3,
            self.num_heads,
            self.head_size,
        ))?;
        let split = |index| -> Result<Tensor> {
            Ok(qkv
                .narrow(2, index, 1)?
                .squeeze(2)?
                .permute((0, 2, 1, 3))?
                .contiguous()?)
        };
        let query = self.rotary.apply(&split(0)?, position)?;
        let key = self.rotary.apply(&split(1)?, position)?;
        let value = split(2)?;
        let (key, value) = match (&past.key, &past.value) {
            (Some(past_key), Some(past_value)) => (
                Tensor::cat(&[past_key, &key], 2)?,
                Tensor::cat(&[past_value, &value], 2)?,
            ),
            _ => (key, value),
        };
        let total = position + sequence;
        let scale = 1.0 / (self.head_size as f64).sqrt();
        let scores = (query.matmul(&key.transpose(2, 3)?)? * scale)?;
        let mask = (0..sequence * total)
            .map(|index| {
                let query_position = position + index / total;
                if index % total > query_position {
                    f32::NEG_INFINITY
                } else {
                    0.0
                }
            })
            .collect::<Vec<_>>();
        let mask = Tensor::from_vec(mask, (1, 1, sequence, total), &Device::Cpu)?;
        let scores = scores.broadcast_add(&mask)?;
        let probabilities = scores.broadcast_sub(&scores.max_keepdim(3)?)?.exp()?;
        let probabilities = probabilities.broadcast_div(&probabilities.sum_keepdim(3)?)?;
        let attended = probabilities
            .matmul(&value)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, sequence, hidden))?;
        Ok((self.output.forward(&attended)?, key, value))
    }
}

#[derive(Debug)]
struct FeedForward {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn new(hidden: usize, rng: &mut Rng) -> Result<Self> {
        Ok(Self {
            gate: Linear::new(hidden, 4 * hidden, rng)?,
            up: Linear::new(hidden, 4 * hidden, rng)?,
            down: Linear::new(4 * hidden, hidden, rng)?,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.down.forward(
            &self
                .gate
                .forward(input)?
                .silu()?
                .broadcast_mul(&self.up.forward(input)?)?,
        )
    }
}

#[derive(Debug)]
struct Block {
    attention_norm: RmsNorm,
    attention: Attention,
    feed_forward_norm: RmsNorm,
    feed_forward: FeedForward,
}

impl Block {
    fn new(config: &ModelConfig, rng: &mut Rng) -> Result<Self> {
        Ok(Self {
            attention_norm: RmsNorm::new(config.hidden_size, config.rms_norm_eps)?,
            attention: Attention::new(config, rng)?,
            feed_forward_norm: RmsNorm::new(config.hidden_size, config.rms_norm_eps)?,
            feed_forward: FeedForward::new(config.hidden_size, rng)?,
        })
    }

    fn forward(
        &self,
        input: &Tensor,
        position: usize,
        past: &LayerCache,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let (attended, key, value) =
            self.attention
                .forward(&self.attention_norm.forward(input)?, position, past)?;
        let hidden = (input + attended)?;
        let output = (hidden.clone()
            + self
                .feed_forward
                .forward(&self.feed_forward_norm.forward(&hidden)?)?)?;
        Ok((output, key, value))
    }
}

#[derive(Debug)]
pub struct ToyModel {
    config: ModelConfig,
    token_embedding: Var,
    blocks: Vec<Block>,
    final_norm: RmsNorm,
}

impl ToyModel {
    pub fn new(config: ModelConfig, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = Rng(seed);
        let embeddings = (0..config.vocab_size * config.hidden_size)
            .map(|_| rng.normal())
            .collect();
        let token_embedding = Var::from_vec(
            embeddings,
            (config.vocab_size, config.hidden_size),
            &Device::Cpu,
        )?;
        let blocks = (0..config.num_layers)
            .map(|_| Block::new(&config, &mut rng))
            .collect::<Result<Vec<_>>>()?;
        let final_norm = RmsNorm::new(config.hidden_size, config.rms_norm_eps)?;
        Ok(Self {
            config,
            token_embedding,
            blocks,
            final_norm,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn token_embedding(&self) -> &Var {
        &self.token_embedding
    }

    pub fn output_weight(&self) -> &Var {
        &self.token_embedding
    }

    pub fn named_parameters(&self) -> Vec<(String, Var)> {
        let mut parameters = vec![(
            "token_embedding.weight".into(),
            self.token_embedding.clone(),
        )];
        for (index, block) in self.blocks.iter().enumerate() {
            let prefix = format!("blocks.{index}");
            for (name, variable) in [
                ("attention_norm.weight", &block.attention_norm.weight),
                ("attention.qkv.weight", &block.attention.qkv.weight),
                ("attention.output.weight", &block.attention.output.weight),
                ("feed_forward_norm.weight", &block.feed_forward_norm.weight),
                ("feed_forward.gate.weight", &block.feed_forward.gate.weight),
                ("feed_forward.up.weight", &block.feed_forward.up.weight),
                ("feed_forward.down.weight", &block.feed_forward.down.weight),
            ] {
                parameters.push((format!("{prefix}.{name}"), variable.clone()));
            }
        }
        parameters.push(("final_norm.weight".into(), self.final_norm.weight.clone()));
        parameters
    }

    pub fn parameter_count(&self) -> usize {
        self.named_parameters()
            .iter()
            .map(|(_, parameter)| parameter.elem_count())
            .sum()
    }

    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut cache = vec![LayerCache::default(); self.config.num_layers];
        self.forward_cached(input_ids, &mut cache)
    }

    fn forward_cached(&self, input_ids: &Tensor, cache: &mut [LayerCache]) -> Result<Tensor> {
        if input_ids.dtype() != DType::U32 {
            return Err(Error::new("input_ids must have dtype u32"));
        }
        if !input_ids.device().same_device(&Device::Cpu) {
            return Err(Error::new("only CPU inference is supported"));
        }
        let (batch, sequence) = input_ids.dims2()?;
        if batch == 0 || sequence == 0 {
            return Err(Error::new("input_ids batch and sequence must be nonempty"));
        }
        if cache.len() != self.blocks.len() {
            return Err(Error::new("KV cache layer count does not match model"));
        }
        let position = cache
            .first()
            .and_then(|layer| layer.key.as_ref())
            .map_or(Ok(0), |key| key.dim(2))?;
        let total = position + sequence;
        if total > self.config.max_seq_len {
            return Err(Error::new(format!(
                "sequence length {total} exceeds model max_seq_len {}",
                self.config.max_seq_len
            )));
        }
        let mut hidden = self
            .token_embedding
            .embedding(&input_ids.flatten_all()?)?
            .reshape((batch, sequence, self.config.hidden_size))?;
        for (index, block) in self.blocks.iter().enumerate() {
            let (next, key, value) = block.forward(&hidden, position, &cache[index])?;
            hidden = next;
            cache[index].key = Some(key.detach());
            cache[index].value = Some(value.detach());
        }
        project(&self.final_norm.forward(&hidden)?, &self.token_embedding)
    }

    pub fn generate(
        &self,
        tokenizer: &ByteTokenizer,
        prompt: &str,
        max_new_tokens: usize,
        mode: GenerationMode,
    ) -> Result<Vec<i64>> {
        let mut context = tokenizer.encode(prompt, true, false);
        let mut generated = Vec::new();
        let mut cache = vec![LayerCache::default(); self.config.num_layers];
        for _ in 0..max_new_tokens {
            if context.len() > self.config.max_seq_len {
                return Err(Error::new(format!(
                    "sequence length {} exceeds model max_seq_len {}",
                    context.len(),
                    self.config.max_seq_len
                )));
            }
            let step_ids = match mode {
                GenerationMode::Uncached => &context,
                GenerationMode::Cached if cache[0].key.is_none() => &context,
                GenerationMode::Cached => {
                    std::slice::from_ref(context.last().expect("BOS is always present"))
                }
            };
            let input = Tensor::from_vec(
                step_ids.iter().map(|&id| id as u32).collect::<Vec<_>>(),
                (1, step_ids.len()),
                &Device::Cpu,
            )?;
            let logits = match mode {
                GenerationMode::Cached => self.forward_cached(&input, &mut cache)?,
                GenerationMode::Uncached => self.forward(&input)?,
            };
            let next = logits
                .narrow(1, step_ids.len() - 1, 1)?
                .reshape(self.config.vocab_size)?
                .argmax(0)?
                .to_scalar::<u32>()? as i64;
            generated.push(next);
            context.push(next);
            if next == tokenizer.eos_id() {
                break;
            }
        }
        Ok(generated)
    }
}

#[cfg(test)]
mod tests;
