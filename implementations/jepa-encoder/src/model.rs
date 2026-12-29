use crate::{
    Config, Error, Result,
    data::{JepaRecord, Span},
};
use candle_core::{DType, Device, Tensor, Var};
use std::collections::BTreeMap;

pub struct OwnedRng(u64);

impl OwnedRng {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn uniform(rows: usize, columns: usize, rng: &mut OwnedRng) -> Result<Var> {
    let bound = 1.0 / (columns as f64).sqrt();
    let values = (0..rows * columns)
        .map(|_| ((rng.unit() * 2.0 - 1.0) * bound) as f32)
        .collect::<Vec<_>>();
    Ok(Var::from_vec(values, (rows, columns), &Device::Cpu)?)
}

pub struct Encoder {
    token_embedding: Var,
    position_embedding: Var,
    projection_weight: Var,
    projection_bias: Var,
}

impl Encoder {
    pub fn new(rng: &mut OwnedRng) -> Result<Self> {
        Ok(Self {
            token_embedding: uniform(260, 8, rng)?,
            position_embedding: uniform(96, 8, rng)?,
            projection_weight: uniform(8, 8, rng)?,
            projection_bias: Var::zeros(8, DType::F32, &Device::Cpu)?,
        })
    }

    pub fn encode(&self, text: &str, span: Span) -> Result<Tensor> {
        encode(
            text,
            span,
            self.token_embedding.as_tensor(),
            self.position_embedding.as_tensor(),
            self.projection_weight.as_tensor(),
            self.projection_bias.as_tensor(),
        )
    }

    pub fn named_parameters(&self) -> BTreeMap<String, Var> {
        BTreeMap::from([
            ("position_embedding".into(), self.position_embedding.clone()),
            ("projection_bias".into(), self.projection_bias.clone()),
            ("projection_weight".into(), self.projection_weight.clone()),
            ("token_embedding".into(), self.token_embedding.clone()),
        ])
    }
}

pub struct Predictor {
    hidden_weight: Var,
    hidden_bias: Var,
    output_weight: Var,
    output_bias: Var,
}

impl Predictor {
    pub fn new(rng: &mut OwnedRng) -> Result<Self> {
        Ok(Self {
            hidden_weight: uniform(8, 12, rng)?,
            hidden_bias: Var::zeros(8, DType::F32, &Device::Cpu)?,
            output_weight: uniform(8, 8, rng)?,
            output_bias: Var::zeros(8, DType::F32, &Device::Cpu)?,
        })
    }

    pub fn forward(&self, context: &Tensor, target: Span, context_length: usize) -> Result<Tensor> {
        if context.dims() != [8] {
            return Err(Error::new("predictor context must have shape [8]"));
        }
        if target.start >= target.end || target.end > 96 {
            return Err(Error::new(
                "predictor target must be nonempty and within 96 bytes",
            ));
        }
        let scale = 96.0_f32;
        let features = vec![
            target.start as f32 / scale,
            target.end as f32 / scale,
            (target.end - target.start) as f32 / scale,
            context_length as f32 / scale,
        ];
        let conditioning = Tensor::from_vec(features, 4, &Device::Cpu)?;
        let input = Tensor::cat(&[context, &conditioning], 0)?;
        let hidden = linear(
            &input,
            self.hidden_weight.as_tensor(),
            self.hidden_bias.as_tensor(),
        )?
        .tanh()?;
        let output = linear(
            &hidden,
            self.output_weight.as_tensor(),
            self.output_bias.as_tensor(),
        )?;
        ensure_finite(&output, "prediction")?;
        Ok(output)
    }

    pub fn named_parameters(&self) -> BTreeMap<String, Var> {
        BTreeMap::from([
            ("hidden_bias".into(), self.hidden_bias.clone()),
            ("hidden_weight".into(), self.hidden_weight.clone()),
            ("output_bias".into(), self.output_bias.clone()),
            ("output_weight".into(), self.output_weight.clone()),
        ])
    }
}

pub struct TargetEncoder {
    token_embedding: Tensor,
    position_embedding: Tensor,
    projection_weight: Tensor,
    projection_bias: Tensor,
}

impl TargetEncoder {
    fn from_encoder(encoder: &Encoder) -> Result<Self> {
        Ok(Self {
            token_embedding: encoder.token_embedding.as_tensor().copy()?.detach(),
            position_embedding: encoder.position_embedding.as_tensor().copy()?.detach(),
            projection_weight: encoder.projection_weight.as_tensor().copy()?.detach(),
            projection_bias: encoder.projection_bias.as_tensor().copy()?.detach(),
        })
    }

    pub fn encode(&self, text: &str, span: Span) -> Result<Tensor> {
        encode(
            text,
            span,
            &self.token_embedding,
            &self.position_embedding,
            &self.projection_weight,
            &self.projection_bias,
        )
    }

    pub fn replace(&mut self, name: &str, value: Tensor) -> Result<()> {
        match name {
            "target.token_embedding" => self.token_embedding = value,
            "target.position_embedding" => self.position_embedding = value,
            "target.projection_weight" => self.projection_weight = value,
            "target.projection_bias" => self.projection_bias = value,
            _ => return Err(Error::new(format!("unknown target tensor {name}"))),
        }
        Ok(())
    }

    pub fn named_tensors(&self) -> BTreeMap<String, Tensor> {
        BTreeMap::from([
            (
                "target.position_embedding".into(),
                self.position_embedding.clone(),
            ),
            (
                "target.projection_bias".into(),
                self.projection_bias.clone(),
            ),
            (
                "target.projection_weight".into(),
                self.projection_weight.clone(),
            ),
            (
                "target.token_embedding".into(),
                self.token_embedding.clone(),
            ),
        ])
    }
}

pub struct Jepa {
    pub config: Config,
    pub context: Encoder,
    pub predictor: Predictor,
    pub target: TargetEncoder,
}

pub struct ForwardPass {
    pub context: Tensor,
    pub predictions: Vec<Tensor>,
    pub targets: Vec<Tensor>,
}

impl Jepa {
    pub fn new(config: Config) -> Result<Self> {
        Self::new_with_seed(config, config.seed)
    }

    pub(crate) fn new_with_seed(config: Config, seed: u64) -> Result<Self> {
        config.validate()?;
        let mut rng = OwnedRng::new(seed);
        let context = Encoder::new(&mut rng)?;
        let predictor = Predictor::new(&mut rng)?;
        let target = TargetEncoder::from_encoder(&context)?;
        Ok(Self {
            config,
            context,
            predictor,
            target,
        })
    }

    pub fn named_parameters(&self) -> BTreeMap<String, Var> {
        self.context
            .named_parameters()
            .into_iter()
            .map(|(name, parameter)| (format!("context.{name}"), parameter))
            .chain(
                self.predictor
                    .named_parameters()
                    .into_iter()
                    .map(|(name, parameter)| (format!("predictor.{name}"), parameter)),
            )
            .collect()
    }

    pub fn forward_record(&self, record: &JepaRecord) -> Result<ForwardPass> {
        if record.context_spans.is_empty() || record.target_spans.is_empty() {
            return Err(Error::new(
                "context_spans and target_spans must both be nonempty",
            ));
        }
        let mut pooled_context = None;
        let mut context_length = 0;
        for span in &record.context_spans {
            let embedding = self.context.encode(&record.text, *span)?;
            pooled_context = Some(match pooled_context {
                Some(sum) => (sum + embedding)?,
                None => embedding,
            });
            context_length += span.end - span.start;
        }
        let context = (pooled_context.unwrap() / record.context_spans.len() as f64)?;
        ensure_finite(&context, "pooled context")?;
        let mut predictions = Vec::with_capacity(record.target_spans.len());
        let mut targets = Vec::with_capacity(record.target_spans.len());
        for span in &record.target_spans {
            predictions.push(self.predictor.forward(&context, *span, context_length)?);
            targets.push(self.target.encode(&record.text, *span)?.detach());
        }
        Ok(ForwardPass {
            context,
            predictions,
            targets,
        })
    }
}

pub fn linear(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let input_size = input.elem_count();
    let output_size = weight.dim(0)?;
    let product = input.reshape((1, input_size))?.matmul(&weight.t()?)?;
    Ok(product.broadcast_add(bias)?.reshape(output_size)?)
}

fn encode(
    text: &str,
    span: Span,
    token_embedding: &Tensor,
    position_embedding: &Tensor,
    projection_weight: &Tensor,
    projection_bias: &Tensor,
) -> Result<Tensor> {
    let span = Span::new(text, span.start, span.end)?;
    let length = span.end - span.start;
    let token_ids = text.as_bytes()[span.start..span.end]
        .iter()
        .map(|byte| u32::from(*byte))
        .collect::<Vec<_>>();
    let position_ids = (span.start..span.end)
        .map(|position| position as u32)
        .collect::<Vec<_>>();
    let tokens = Tensor::from_vec(token_ids, length, &Device::Cpu)?;
    let positions = Tensor::from_vec(position_ids, length, &Device::Cpu)?;
    let tokens = token_embedding.embedding(&tokens)?;
    let positions = position_embedding.embedding(&positions)?;
    let output = linear(
        &pooled(&tokens, &positions, length)?,
        projection_weight,
        projection_bias,
    )?
    .tanh()?;
    ensure_finite(&output, "encoder embedding")?;
    Ok(output)
}

pub(crate) fn ensure_finite(tensor: &Tensor, name: &str) -> Result<()> {
    if tensor
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .all(|value| value.is_finite())
    {
        Ok(())
    } else {
        Err(Error::new(format!("{name} contains a non-finite value")))
    }
}

fn pooled(tokens: &Tensor, positions: &Tensor, length: usize) -> Result<Tensor> {
    Ok(((tokens + positions)?.sum(0)? / length as f64)?)
}

#[cfg(test)]
mod tests;
