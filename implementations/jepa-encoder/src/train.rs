use crate::{
    Error, Result,
    model::Jepa,
    model::ensure_finite,
    model::{Encoder, TargetEncoder},
};
use candle_core::{DType, Device, Tensor};
use std::collections::BTreeMap;

pub fn mse(prediction: &Tensor, detached_target: &Tensor) -> Result<Tensor> {
    if prediction.dims() != detached_target.dims()
        || prediction.dtype() != DType::F32
        || detached_target.dtype() != DType::F32
    {
        return Err(Error::new("MSE operands must have identical F32 shapes"));
    }
    let loss = prediction.sub(detached_target)?.sqr()?.mean_all()?;
    ensure_finite(&loss, "MSE")?;
    Ok(loss)
}

pub fn update_target(context: &Encoder, target: &mut TargetEncoder, ema: f64) -> Result<()> {
    for (name, variable) in context.named_parameters() {
        let target_name = format!("target.{name}");
        let previous = target.named_tensors().get(&target_name).unwrap().detach();
        let updated = variable.as_tensor().detach();
        let mixed = ((&previous * ema)? + (&updated * (1.0 - ema))?)?;
        ensure_finite(&mixed, "EMA target")?;
        target.replace(&target_name, mixed)?;
    }
    Ok(())
}

pub struct AdamW {
    step: u64,
    learning_rate: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    weight_decay: f64,
    first_moments: BTreeMap<String, Vec<f32>>,
    second_moments: BTreeMap<String, Vec<f32>>,
}

impl AdamW {
    pub fn new(model: &Jepa, learning_rate: f64) -> Result<Self> {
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
            step: 0,
            learning_rate,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
            first_moments,
            second_moments,
        })
    }

    pub fn step(
        &mut self,
        model: &Jepa,
        gradients: &BTreeMap<String, Tensor>,
        clip: f64,
    ) -> Result<f64> {
        let (norm, scale) = global_norm_and_scale(gradients, clip)?;
        self.step += 1;
        let correction1 = 1.0 - self.beta1.powi(self.step as i32);
        let correction2 = 1.0 - self.beta2.powi(self.step as i32);
        for (name, parameter) in model.named_parameters() {
            let gradient = gradients
                .get(&name)
                .ok_or_else(|| Error::new(format!("missing gradient for {name}")))?;
            if gradient.dims() != parameter.dims() {
                return Err(Error::new(format!("gradient shape mismatch for {name}")));
            }
            let gradient = gradient.flatten_all()?.to_vec1::<f32>()?;
            let mut values = parameter.flatten_all()?.to_vec1::<f32>()?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(Error::new(format!("non-finite parameter for {name}")));
            }
            let first = self.first_moments.get_mut(&name).expect("validated moment");
            let second = self
                .second_moments
                .get_mut(&name)
                .expect("validated moment");
            for index in 0..values.len() {
                let gradient = gradient[index] * scale;
                first[index] =
                    (self.beta1 as f32).mul_add(first[index], (1.0 - self.beta1) as f32 * gradient);
                second[index] = (self.beta2 as f32).mul_add(
                    second[index],
                    (1.0 - self.beta2) as f32 * gradient * gradient,
                );
                let first_hat = f64::from(first[index]) / correction1;
                let second_hat = f64::from(second[index]) / correction2;
                let update = first_hat / (second_hat.sqrt() + self.epsilon)
                    + self.weight_decay * f64::from(values[index]);
                values[index] = (f64::from(values[index]) - self.learning_rate * update) as f32;
                if !values[index].is_finite() {
                    return Err(Error::new(format!("non-finite update for {name}")));
                }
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

pub(crate) fn global_norm_and_scale(
    gradients: &BTreeMap<String, Tensor>,
    clip: f64,
) -> Result<(f64, f32)> {
    if !clip.is_finite() || clip <= 0.0 {
        return Err(Error::new("clip must be finite and positive"));
    }
    let mut norm_squared = 0.0_f64;
    for gradient in gradients.values() {
        for value in gradient.flatten_all()?.to_vec1::<f32>()? {
            norm_squared += f64::from(value) * f64::from(value);
        }
    }
    let norm = norm_squared.sqrt();
    if !norm.is_finite() {
        return Err(Error::new("non-finite gradient norm"));
    }
    let scale = if norm > clip {
        (clip / (norm + 1e-6)) as f32
    } else {
        1.0
    };
    Ok((norm, scale))
}

#[cfg(test)]
mod tests;
