use crate::{Error, Result, data::Span};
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
        let tokens = self.token_embedding.embedding(&tokens)?;
        let positions = self.position_embedding.embedding(&positions)?;
        let output = linear(
            &pooled(&tokens, &positions, length)?,
            self.projection_weight.as_tensor(),
            self.projection_bias.as_tensor(),
        )?
        .tanh()?;
        if output
            .to_vec1::<f32>()?
            .iter()
            .all(|value| value.is_finite())
        {
            Ok(output)
        } else {
            Err(Error::new("encoder produced a non-finite embedding"))
        }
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

pub fn linear(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let input_size = input.elem_count();
    let output_size = weight.dim(0)?;
    let product = input.reshape((1, input_size))?.matmul(&weight.t()?)?;
    Ok(product.broadcast_add(bias)?.reshape(output_size)?)
}

fn pooled(tokens: &Tensor, positions: &Tensor, length: usize) -> Result<Tensor> {
    Ok(((tokens + positions)?.sum(0)? / length as f64)?)
}

#[cfg(test)]
mod tests;
