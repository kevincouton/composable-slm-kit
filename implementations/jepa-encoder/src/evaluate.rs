use crate::{
    Error, Result,
    data::{JepaRecord, RetrievalRecord, RetrievalSplit, Split, validate_partitions},
    model::Jepa,
};
use std::collections::BTreeSet;

#[derive(Clone, Debug, PartialEq)]
pub struct LabeledEmbedding {
    pub id: String,
    pub label: String,
    pub embedding: Vec<f32>,
}

pub fn cosine(left: &[f32], right: &[f32]) -> Result<f32> {
    if left.is_empty() || left.len() != right.len() {
        return Err(Error::new(
            "cosine operands must be nonempty and have equal dimensions",
        ));
    }
    if left.iter().chain(right).any(|value| !value.is_finite()) {
        return Err(Error::new("cosine operands must be finite"));
    }
    let dot = left
        .iter()
        .zip(right)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>();
    let left_norm = left
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    let right_norm = right
        .iter()
        .map(|value| {
            let value = f64::from(*value);
            value * value
        })
        .sum::<f64>()
        .sqrt();
    if left_norm == 0.0 || right_norm == 0.0 {
        return Err(Error::new("cosine operands must have nonzero norms"));
    }
    let similarity = dot / (left_norm * right_norm);
    if !similarity.is_finite() {
        return Err(Error::new("cosine similarity must be finite"));
    }
    Ok(similarity as f32)
}

pub fn nearest<'a>(support: &'a [LabeledEmbedding], query: &[f32]) -> Result<&'a LabeledEmbedding> {
    let mut best: Option<(&LabeledEmbedding, f32)> = None;
    for candidate in support {
        let score = cosine(&candidate.embedding, query)?;
        if best.as_ref().is_none_or(|(_, current)| score > *current) {
            best = Some((candidate, score));
        }
    }
    Ok(best
        .ok_or_else(|| Error::new("retrieval support is empty"))?
        .0)
}

#[derive(Clone, Debug, PartialEq)]
pub struct RetrievalReport {
    pub query_count: usize,
    pub correct_count: usize,
    pub top1_accuracy: f64,
}

fn retrieval_embedding(model: &Jepa, record: &RetrievalRecord) -> Result<Vec<f32>> {
    Ok(model
        .context
        .encode(&record.text, record.span)?
        .detach()
        .to_vec1::<f32>()?)
}

pub fn evaluate_retrieval(model: &Jepa, records: &[RetrievalRecord]) -> Result<RetrievalReport> {
    validate_partitions(&[], records)?;
    let support = records
        .iter()
        .filter(|record| record.split == RetrievalSplit::Support)
        .map(|record| {
            Ok(LabeledEmbedding {
                id: record.text.clone(),
                label: record.label.clone(),
                embedding: retrieval_embedding(model, record)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut query_count = 0;
    let mut correct_count = 0;
    for query in records
        .iter()
        .filter(|record| record.split == RetrievalSplit::Query)
    {
        let embedding = retrieval_embedding(model, query)?;
        if nearest(&support, &embedding)?.label == query.label {
            correct_count += 1;
        }
        query_count += 1;
    }
    Ok(RetrievalReport {
        query_count,
        correct_count,
        top1_accuracy: correct_count as f64 / query_count as f64,
    })
}

pub fn chance_accuracy(records: &[RetrievalRecord]) -> Result<f64> {
    let labels = records
        .iter()
        .filter(|record| record.split == RetrievalSplit::Support)
        .map(|record| record.label.as_str())
        .collect::<BTreeSet<_>>();
    if labels.is_empty() {
        return Err(Error::new("chance accuracy requires support labels"));
    }
    Ok(1.0 / labels.len() as f64)
}

#[derive(Clone, Debug, PartialEq)]
pub struct AcceptanceReport {
    pub accepted: bool,
    pub trained_vs_random: String,
    pub trained_vs_chance: String,
}

fn comparison(trained: f64, baseline: f64) -> String {
    if trained == baseline {
        "equal"
    } else if trained > baseline {
        "higher"
    } else {
        "lower"
    }
    .into()
}

pub fn acceptance(trained: f64, random: f64, chance: f64) -> AcceptanceReport {
    AcceptanceReport {
        accepted: trained >= random && trained >= chance,
        trained_vs_random: comparison(trained, random),
        trained_vs_chance: comparison(trained, chance),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Evaluation {
    pub holdout: HoldoutDiagnostics,
    pub trained: RetrievalReport,
    pub random: RetrievalReport,
    pub chance: f64,
    pub accepted: bool,
    pub trained_vs_random: String,
    pub trained_vs_chance: String,
}

pub fn evaluate(
    initial: &Jepa,
    trained: &Jepa,
    jepa: &[JepaRecord],
    retrieval: &[RetrievalRecord],
) -> Result<Evaluation> {
    validate_partitions(jepa, retrieval)?;
    let holdout = evaluate_holdout(trained, jepa)?;
    let random = evaluate_retrieval(initial, retrieval)?;
    let trained_report = evaluate_retrieval(trained, retrieval)?;
    let chance = chance_accuracy(retrieval)?;
    let acceptance = acceptance(trained_report.top1_accuracy, random.top1_accuracy, chance);
    Ok(Evaluation {
        holdout,
        trained: trained_report,
        random,
        chance,
        accepted: acceptance.accepted,
        trained_vs_random: acceptance.trained_vs_random,
        trained_vs_chance: acceptance.trained_vs_chance,
    })
}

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
