use crate::{
    Config, Error, Result,
    artifact::{
        CheckpointMetadata, load_checkpoint, save_checkpoint, sha256_file, write_json_atomic,
    },
    data::{Compatibility, Split, load_bundled},
    evaluate::{Evaluation as ProtocolEvaluation, FamilyDiagnostics, RetrievalReport, evaluate},
    model::Jepa,
    train::{LossRecord, train},
};
use candle_core::Tensor;
use serde_json::{Value, json};
use std::{fs, path::Path, time::Instant};

const CHECKPOINT_NAME: &str = "jepa.safetensors";
const EVALUATION_NAME: &str = "evaluation.json";
const SUMMARY_NAME: &str = "summary.json";

fn prepare_output(output: &Path) -> Result<()> {
    match fs::read_dir(output) {
        Ok(mut entries) => {
            if entries.next().transpose()?.is_some() {
                return Err(Error::new(format!(
                    "output directory must be missing or empty: {}",
                    output.display()
                )));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(output).map_err(Into::into)
        }
        Err(error) => Err(Error::new(format!("{}: {error}", output.display()))),
    }
}

fn family_json(family: &FamilyDiagnostics) -> Value {
    json!({
        "finite": family.finite,
        "mean_l2_norm": family.mean_l2_norm,
        "mean_variance": family.mean_variance,
        "min_l2_norm": family.min_l2_norm,
        "min_variance": family.min_variance,
        "passes": family.passes(),
        "unique_count": family.unique_count,
        "variance_per_dimension": family.variance_per_dimension,
    })
}

fn retrieval_json(report: &RetrievalReport) -> Value {
    json!({
        "correct_count": report.correct_count,
        "query_count": report.query_count,
        "top1_accuracy": report.top1_accuracy,
    })
}

fn loss_json(record: &LossRecord) -> Value {
    json!({
        "gradient_norm": record.gradient_norm,
        "loss": record.loss,
        "step": record.step,
    })
}

fn evaluation_json(
    config: Config,
    compatibility: &Compatibility,
    checkpoint_sha256: &str,
    loss_records: &[LossRecord],
    evaluation: &ProtocolEvaluation,
) -> Value {
    let (total, trainable) = config.parameter_counts();
    json!({
        "schema_version": 1,
        "artifact_kind": "jepa-evaluation",
        "protocol": "jepa-holdout-retrieval-v1",
        "config": config,
        "tokenizer_fingerprint": compatibility.tokenizer_fingerprint,
        "fixture_sha256": compatibility.fixture_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "loss_records": loss_records.iter().map(loss_json).collect::<Vec<_>>(),
        "collapse": {
            "context": family_json(&evaluation.holdout.context),
            "target": family_json(&evaluation.holdout.target),
            "predicted": family_json(&evaluation.holdout.predicted),
        },
        "retrieval": {
            "accepted": evaluation.accepted,
            "chance": evaluation.chance,
            "random": retrieval_json(&evaluation.random),
            "trained": retrieval_json(&evaluation.trained),
            "trained_vs_chance": evaluation.trained_vs_chance,
            "trained_vs_random": evaluation.trained_vs_random,
        },
        "parameter_counts": {"total": total, "trainable": trainable},
    })
}

fn read_proc_value(path: &Path, prefix: &str) -> Option<String> {
    fs::read_to_string(path)
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix(prefix))
        .map(|value| {
            value
                .trim()
                .trim_start_matches([':', '='])
                .trim()
                .trim_matches('"')
                .to_owned()
        })
        .filter(|value| !value.is_empty())
}

fn environment() -> Value {
    let cpu = read_proc_value(Path::new("/proc/cpuinfo"), "model name")
        .or_else(|| read_proc_value(Path::new("/proc/cpuinfo"), "Hardware"))
        .unwrap_or_else(|| std::env::consts::ARCH.into());
    let os = read_proc_value(Path::new("/etc/os-release"), "PRETTY_NAME=")
        .unwrap_or_else(|| std::env::consts::OS.into());
    json!({
        "device": "cpu",
        "dtype": "f32",
        "runtime": "rust",
        "candle_core": "0.11.1",
        "os": os,
        "arch": std::env::consts::ARCH,
        "cpu": cpu,
        "omp_num_threads": std::env::var("OMP_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
    })
}

fn peak_rss_bytes() -> Option<u64> {
    fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

fn artifact_summary(output: &Path, name: &str) -> Result<Value> {
    let path = output.join(name);
    Ok(json!({
        "path": name,
        "bytes": fs::metadata(&path)?.len(),
        "sha256": sha256_file(&path)?,
    }))
}

fn assert_max_abs(expected: &Tensor, actual: &Tensor, tolerance: f64) -> Result<()> {
    let maximum = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
    if !maximum.is_finite() || f64::from(maximum) > tolerance {
        return Err(Error::new(format!(
            "reloaded embedding differs: max abs {maximum}"
        )));
    }
    Ok(())
}

pub fn run(output: impl AsRef<Path>, steps: usize) -> Result<Value> {
    let started = Instant::now();
    let config = Config::canonical().with_steps(steps)?;
    let output = output.as_ref();
    prepare_output(output)?;

    let (jepa, retrieval, compatibility) = load_bundled()?;
    let initial = Jepa::new(config)?;
    let mut model = Jepa::new(config)?;
    let loss_records = train(&mut model, &jepa, config)?;
    let evaluation = evaluate(&initial, &model, &jepa, &retrieval)?;
    let collapse_passed = [
        &evaluation.holdout.context,
        &evaluation.holdout.target,
        &evaluation.holdout.predicted,
    ]
    .into_iter()
    .all(|family| family.passes());
    if !evaluation.accepted || !collapse_passed {
        return Err(Error::new("JEPA toy acceptance gates failed"));
    }

    let known = jepa
        .iter()
        .find(|record| record.split == Split::Holdout)
        .ok_or_else(|| Error::new("holdout is empty"))?;
    let checkpoint_path = output.join(CHECKPOINT_NAME);
    let evaluation_path = output.join(EVALUATION_NAME);
    let summary_path = output.join(SUMMARY_NAME);
    let metadata = CheckpointMetadata::new(config, &compatibility, steps)?;
    save_checkpoint(&checkpoint_path, &model, &metadata)?;
    let evaluation = evaluation_json(
        config,
        &compatibility,
        &sha256_file(&checkpoint_path)?,
        &loss_records,
        &evaluation,
    );
    write_json_atomic(&evaluation_path, &evaluation)?;

    let reloaded = load_checkpoint(&checkpoint_path, &compatibility)?;
    let expected = model.context.encode(&known.text, known.context_spans[0])?;
    let actual = reloaded
        .model()?
        .context
        .encode(&known.text, known.context_spans[0])?;
    assert_max_abs(&expected, &actual, 1e-6)?;

    let summary = json!({
        "schema_version": 1,
        "artifact_kind": "jepa-summary",
        "status": "ok",
        "steps": steps,
        "config": config,
        "artifacts": {
            "checkpoint": artifact_summary(output, CHECKPOINT_NAME)?,
            "evaluation": artifact_summary(output, EVALUATION_NAME)?,
        },
        "elapsed_seconds": started.elapsed().as_secs_f64(),
        "environment": environment(),
        "peak_rss_bytes": peak_rss_bytes(),
    });
    write_json_atomic(&summary_path, &summary)?;
    Ok(summary)
}

#[cfg(test)]
#[allow(dead_code, clippy::duplicate_mod)]
#[path = "../tests/common/mod.rs"]
mod test_common;

#[cfg(test)]
mod tests {
    use super::{run, test_common::TempDir};
    use serde_json::Value;
    use std::{fs, path::Path};

    fn read_json(path: impl AsRef<Path>) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn workflow_writes_exact_artifacts_and_reloads_known_embedding() {
        let directory = TempDir::new();
        let output = directory.join("out");
        let summary = run(&output, 1).unwrap();
        assert_eq!(summary["artifact_kind"], "jepa-summary");
        assert_eq!(summary["steps"], 1);
        assert_eq!(summary["config"]["embedding_dim"], 8);
        for name in ["jepa.safetensors", "evaluation.json", "summary.json"] {
            assert!(output.join(name).is_file());
        }
        let evaluation: Value = read_json(output.join("evaluation.json"));
        assert_eq!(evaluation["parameter_counts"]["total"], 6_016);
        assert_eq!(evaluation["parameter_counts"]["trainable"], 3_096);
        assert_eq!(evaluation["protocol"], "jepa-holdout-retrieval-v1");
        assert!(evaluation["retrieval"]["accepted"].as_bool().unwrap());
        assert!(summary["peak_rss_bytes"].as_u64().unwrap() > 0);

        let mut names = fs::read_dir(&output)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect::<Vec<_>>();
        names.sort();
        assert_eq!(
            names,
            ["evaluation.json", "jepa.safetensors", "summary.json"]
        );
        assert_eq!(read_json(output.join("summary.json")), summary);
        assert_eq!(evaluation["schema_version"], 1);
        assert_eq!(evaluation["artifact_kind"], "jepa-evaluation");
        assert_eq!(evaluation["loss_records"].as_array().unwrap().len(), 1);
        assert!(evaluation.get("environment").is_none());
        assert!(evaluation.get("elapsed_seconds").is_none());
        assert!(summary["artifacts"].get("summary").is_none());
        assert!(summary.get("summary_sha256").is_none());

        let mut canonical = crate::artifact::canonical_json_bytes(&evaluation).unwrap();
        canonical.push(10);
        assert_eq!(fs::read(output.join("evaluation.json")).unwrap(), canonical);
        for (key, name) in [
            ("checkpoint", "jepa.safetensors"),
            ("evaluation", "evaluation.json"),
        ] {
            let artifact = &summary["artifacts"][key];
            assert_eq!(artifact["path"], name);
            assert_eq!(
                artifact["bytes"].as_u64().unwrap(),
                fs::metadata(output.join(name)).unwrap().len()
            );
            assert_eq!(
                artifact["sha256"].as_str().unwrap(),
                crate::artifact::sha256_file(output.join(name)).unwrap()
            );
        }
    }

    #[test]
    fn workflow_refuses_nonempty_output_without_touching_contents() {
        let directory = TempDir::new();
        let output = directory.join("out");
        fs::create_dir(&output).unwrap();
        let sentinel = output.join("keep.txt");
        fs::write(&sentinel, b"do not delete").unwrap();

        let error = run(&output, 1).unwrap_err().to_string();
        assert!(error.contains("missing or empty"), "{error}");
        assert_eq!(fs::read(&sentinel).unwrap(), b"do not delete");
        let entries = fs::read_dir(&output)
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].file_name(), "keep.txt");
    }

    #[test]
    fn workflow_accepts_empty_output_and_is_deterministic() {
        let directory = TempDir::new();
        let first = directory.join("first");
        let second = directory.join("second");
        fs::create_dir(&first).unwrap();
        let first_summary = run(&first, 1).unwrap();
        let second_summary = run(&second, 1).unwrap();

        for name in ["jepa.safetensors", "evaluation.json"] {
            assert_eq!(
                fs::read(first.join(name)).unwrap(),
                fs::read(second.join(name)).unwrap()
            );
        }
        assert_eq!(first_summary["config"], second_summary["config"]);
        assert_eq!(first_summary["artifacts"], second_summary["artifacts"]);
        assert_eq!(first_summary["environment"]["device"], "cpu");
        assert_eq!(first_summary["environment"]["dtype"], "f32");
        assert_eq!(first_summary["environment"]["candle_core"], "0.11.1");
        assert_eq!(
            first_summary["environment"]["arch"].as_str().unwrap(),
            std::env::consts::ARCH
        );
        assert!(
            first_summary["elapsed_seconds"]
                .as_f64()
                .unwrap()
                .is_finite()
        );
    }

    #[test]
    fn canonical_workflow_records_every_loss_and_all_acceptance_labels() {
        let directory = TempDir::new();
        let output = directory.join("out");
        let summary = run(&output, 32).unwrap();
        let evaluation = read_json(output.join("evaluation.json"));
        let losses = evaluation["loss_records"].as_array().unwrap();
        assert_eq!(summary["steps"], 32);
        assert_eq!(evaluation["config"]["optimizer_steps"], 32);
        assert_eq!(losses.len(), 32);
        for (index, loss) in losses.iter().enumerate() {
            assert_eq!(loss["step"], index + 1);
            assert!(loss["loss"].as_f64().unwrap().is_finite());
            assert!(loss["gradient_norm"].as_f64().unwrap().is_finite());
        }
        for family in ["context", "target", "predicted"] {
            assert!(evaluation["collapse"][family]["finite"].as_bool().unwrap());
            assert!(evaluation["collapse"][family]["passes"].as_bool().unwrap());
            assert!(
                evaluation["collapse"][family]["unique_count"]
                    .as_u64()
                    .unwrap()
                    >= 2
            );
        }
        assert_eq!(evaluation["retrieval"]["chance"], 0.5);
        assert_eq!(evaluation["retrieval"]["trained"]["query_count"], 4);
        assert_eq!(evaluation["retrieval"]["random"]["query_count"], 4);
        assert_eq!(evaluation["retrieval"]["trained_vs_random"], "equal");
        assert_eq!(evaluation["retrieval"]["trained_vs_chance"], "equal");
        assert_eq!(evaluation["fixture_sha256"].as_object().unwrap().len(), 2);
        assert_eq!(evaluation["checkpoint_sha256"].as_str().unwrap().len(), 64);
    }

    #[test]
    fn reload_comparison_enforces_the_tight_tolerance_and_finite_values() {
        let expected =
            candle_core::Tensor::from_vec(vec![1.0f32, 2.0], 2, &candle_core::Device::Cpu).unwrap();
        let close = candle_core::Tensor::from_vec(
            vec![1.0f32 + 0.0000005, 2.0 - 0.0000005],
            2,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        assert!(super::assert_max_abs(&expected, &close, 1e-6).is_ok());
        let different = candle_core::Tensor::from_vec(
            vec![1.0f32 + 0.000002, 2.0],
            2,
            &candle_core::Device::Cpu,
        )
        .unwrap();
        assert!(super::assert_max_abs(&expected, &different, 1e-6).is_err());
        let nonfinite =
            candle_core::Tensor::from_vec(vec![f32::NAN, 2.0], 2, &candle_core::Device::Cpu)
                .unwrap();
        assert!(super::assert_max_abs(&expected, &nonfinite, 1e-6).is_err());
    }
}
