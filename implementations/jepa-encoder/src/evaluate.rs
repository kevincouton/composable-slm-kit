use crate::{
    Error, Result,
    data::{JepaRecord, Split},
    model::Jepa,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct FamilyDiagnostics {
    pub variance_per_dimension: Vec<f64>,
    pub mean_variance: f64,
    pub min_variance: f64,
    pub mean_l2_norm: f64,
    pub min_l2_norm: f64,
    pub finite: bool,
    pub unique_count: usize,
}

impl FamilyDiagnostics {
    pub fn passes(&self) -> bool {
        self.finite
            && self.mean_variance > 1e-6
            && self.mean_l2_norm > 1e-3
            && self.unique_count >= 2
    }
}

pub fn diagnose(values: &[Vec<f32>]) -> Result<FamilyDiagnostics> {
    let count = values.len();
    if count == 0 {
        return Err(Error::new("cannot diagnose an empty embedding family"));
    }
    let dimensions = values[0].len();
    if dimensions == 0 || values.iter().any(|row| row.len() != dimensions) {
        return Err(Error::new(
            "embedding family must be nonempty and rectangular",
        ));
    }

    let variance_per_dimension = (0..dimensions)
        .map(|dimension| {
            let mean = values
                .iter()
                .map(|row| f64::from(row[dimension]))
                .sum::<f64>()
                / count as f64;
            values
                .iter()
                .map(|row| {
                    let delta = f64::from(row[dimension]) - mean;
                    delta * delta
                })
                .sum::<f64>()
                / count as f64
        })
        .collect::<Vec<_>>();
    let norms = values
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| {
                    let value = f64::from(*value);
                    value * value
                })
                .sum::<f64>()
                .sqrt()
        })
        .collect::<Vec<_>>();
    let unique = values
        .iter()
        .map(|row| {
            row.iter()
                .map(|value| format!("{value:.6}"))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect::<BTreeSet<_>>()
        .len();

    Ok(FamilyDiagnostics {
        mean_variance: variance_per_dimension.iter().sum::<f64>() / dimensions as f64,
        min_variance: variance_per_dimension
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min),
        mean_l2_norm: norms.iter().sum::<f64>() / count as f64,
        min_l2_norm: norms.iter().copied().fold(f64::INFINITY, f64::min),
        finite: values.iter().flatten().all(|value| value.is_finite()),
        unique_count: unique,
        variance_per_dimension,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct HoldoutFamilies {
    pub context: Vec<Vec<f32>>,
    pub target: Vec<Vec<f32>>,
    pub predicted: Vec<Vec<f32>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HoldoutDiagnostics {
    pub context: FamilyDiagnostics,
    pub target: FamilyDiagnostics,
    pub predicted: FamilyDiagnostics,
}

pub fn collect_holdout(model: &Jepa, records: &[JepaRecord]) -> Result<HoldoutFamilies> {
    let mut families = HoldoutFamilies {
        context: Vec::new(),
        target: Vec::new(),
        predicted: Vec::new(),
    };
    for record in records
        .iter()
        .filter(|record| record.split == Split::Holdout)
    {
        let pass = model.forward_record(record)?;
        let context = pass.context.detach().to_vec1::<f32>()?;
        for (target, prediction) in pass.targets.iter().zip(&pass.predictions) {
            families.context.push(context.clone());
            families.target.push(target.detach().to_vec1::<f32>()?);
            families
                .predicted
                .push(prediction.detach().to_vec1::<f32>()?);
        }
    }
    Ok(families)
}

pub fn evaluate_families(families: &HoldoutFamilies) -> Result<HoldoutDiagnostics> {
    let diagnostics = HoldoutDiagnostics {
        context: diagnose(&families.context)?,
        target: diagnose(&families.target)?,
        predicted: diagnose(&families.predicted)?,
    };
    for (name, family) in [
        ("context", &diagnostics.context),
        ("target", &diagnostics.target),
        ("predicted", &diagnostics.predicted),
    ] {
        if !family.passes() {
            return Err(Error::new(format!(
                "held-out {name} family failed the predeclared collapse gates"
            )));
        }
    }
    Ok(diagnostics)
}

pub fn evaluate_holdout(model: &Jepa, records: &[JepaRecord]) -> Result<HoldoutDiagnostics> {
    evaluate_families(&collect_holdout(model, records)?)
}

#[cfg(test)]
mod tests;
