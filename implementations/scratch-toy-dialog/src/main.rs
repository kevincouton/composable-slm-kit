use serde_json::{Value, json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use toy_slm::artifact::{Stage, load_checkpoint, sha256_file};
use toy_slm::data::{read_jsonl, sft_batch, split_documents};
use toy_slm::model::{GenerationMode, ModelConfig};
use toy_slm::train::{TrainConfig, train_pretrain, train_sft};
use toy_slm::{ByteTokenizer, ChatTemplate, Error, Result};

const USAGE: &str = "usage:\n  toy-slm run [--output DIR] [--steps N] [--resume CHECKPOINT]\n  toy-slm generate CHECKPOINT --prompt TEXT [--max-new-tokens N]";

#[derive(Debug)]
struct RunOptions {
    output: PathBuf,
    steps: u64,
    resume: Option<PathBuf>,
}

#[derive(Debug)]
struct GenerateOptions {
    checkpoint: PathBuf,
    prompt: String,
    max_new_tokens: usize,
}

fn canonical_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 260,
        hidden_size: 16,
        num_layers: 1,
        num_heads: 2,
        max_seq_len: 96,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
    }
}

fn flag_value(arguments: &[String], index: &mut usize, flag: &str) -> Result<String> {
    *index += 1;
    arguments
        .get(*index)
        .cloned()
        .ok_or_else(|| Error::new(format!("{flag} requires a value\n{USAGE}")))
}

fn parse_steps(value: String) -> Result<u64> {
    let steps = value
        .parse::<u64>()
        .map_err(|_| Error::new("steps must be a positive integer"))?;
    if steps == 0 {
        return Err(Error::new("steps must be a positive integer"));
    }
    Ok(steps)
}

fn parse_run(arguments: &[String]) -> Result<RunOptions> {
    let mut options = RunOptions {
        output: PathBuf::from("out"),
        steps: 2,
        resume: None,
    };
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--output" => {
                options.output = PathBuf::from(flag_value(arguments, &mut index, "--output")?)
            }
            "--steps" => {
                options.steps = parse_steps(flag_value(arguments, &mut index, "--steps")?)?
            }
            "--resume" => {
                options.resume = Some(PathBuf::from(flag_value(
                    arguments, &mut index, "--resume",
                )?))
            }
            flag => return Err(Error::new(format!("unknown run argument: {flag}\n{USAGE}"))),
        }
        index += 1;
    }
    Ok(options)
}

fn parse_token_count(value: String) -> Result<usize> {
    let count = value
        .parse::<usize>()
        .map_err(|_| Error::new("max-new-tokens must be a positive integer"))?;
    if count == 0 {
        return Err(Error::new("max-new-tokens must be a positive integer"));
    }
    Ok(count)
}

fn parse_generate(arguments: &[String]) -> Result<GenerateOptions> {
    let checkpoint = arguments
        .first()
        .filter(|value| !value.starts_with('-'))
        .ok_or_else(|| Error::new(format!("generate requires CHECKPOINT\n{USAGE}")))?;
    let mut prompt = None;
    let mut max_new_tokens = 8;
    let mut index = 1;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--prompt" => prompt = Some(flag_value(arguments, &mut index, "--prompt")?),
            "--max-new-tokens" => {
                max_new_tokens =
                    parse_token_count(flag_value(arguments, &mut index, "--max-new-tokens")?)?;
            }
            flag => {
                return Err(Error::new(format!(
                    "unknown generate argument: {flag}\n{USAGE}"
                )));
            }
        }
        index += 1;
    }
    Ok(GenerateOptions {
        checkpoint: PathBuf::from(checkpoint),
        prompt: prompt.ok_or_else(|| Error::new("generate requires --prompt TEXT"))?,
        max_new_tokens,
    })
}

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(name)
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64()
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
        "platform": std::env::consts::OS,
        "machine": std::env::consts::ARCH,
        "cpu": cpu,
        "omp_num_threads": std::env::var("OMP_NUM_THREADS").unwrap_or_else(|_| "unset".into()),
    })
}

fn peak_memory_bytes() -> Option<u64> {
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

fn write_json_atomic(path: &Path, value: &Value) -> Result<()> {
    toy_slm::artifact::write_json_atomic(path, value)
}

fn emit(value: &Value) -> Result<()> {
    let bytes = toy_slm::artifact::canonical_json_bytes(value)?;
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(&bytes)?;
    stdout.write_all(b"\n")?;
    stdout.flush()?;
    Ok(())
}

fn generate(options: GenerateOptions) -> Result<Value> {
    let checkpoint = load_checkpoint(&options.checkpoint)?;
    let tokenizer = ByteTokenizer::new();
    if checkpoint.metadata.tokenizer_fingerprint != tokenizer.fingerprint() {
        return Err(Error::new("tokenizer fingerprint mismatch with checkpoint"));
    }
    if checkpoint.metadata.template_version != ChatTemplate::VERSION {
        return Err(Error::new("template version mismatch with checkpoint"));
    }
    let token_ids = checkpoint.model()?.generate(
        &tokenizer,
        &options.prompt,
        options.max_new_tokens,
        GenerationMode::Cached,
    )?;
    Ok(json!({
        "prompt": options.prompt,
        "settings": {"strategy": "greedy", "max_new_tokens": options.max_new_tokens},
        "token_ids": token_ids,
        "text": tokenizer.decode(&token_ids, true),
    }))
}

fn weighted_loss(batches: &[(f64, usize)]) -> Result<f64> {
    let mut total = 0.0;
    let mut tokens = 0usize;
    for &(batch_loss, count) in batches {
        if !batch_loss.is_finite() || batch_loss < 0.0 || count == 0 {
            return Err(Error::new(
                "held-out batches need finite non-negative loss and supervised tokens",
            ));
        }
        total += batch_loss * count as f64;
        tokens = tokens
            .checked_add(count)
            .ok_or_else(|| Error::new("held-out token count overflow"))?;
    }
    if tokens == 0 {
        return Err(Error::new(
            "held-out evaluation contains no supervised tokens",
        ));
    }
    let loss = total / tokens as f64;
    if !loss.is_finite() || loss < 0.0 {
        return Err(Error::new("held-out loss must be finite and non-negative"));
    }
    Ok(loss)
}

fn safe_perplexity(loss: f64) -> Result<Option<f64>> {
    if !loss.is_finite() || loss < 0.0 {
        return Err(Error::new("held-out loss must be finite and non-negative"));
    }
    let perplexity = loss.exp();
    Ok(perplexity.is_finite().then_some(perplexity))
}

fn batch_loss(logits: &candle_core::Tensor, labels: &candle_core::Tensor) -> Result<(f64, usize)> {
    let (_, _, vocabulary) = logits.dims3()?;
    let logits = logits.flatten_all()?.to_vec1::<f32>()?;
    let labels = labels.flatten_all()?.to_vec1::<i64>()?;
    if labels.len() * vocabulary != logits.len() {
        return Err(Error::new(
            "evaluation logits and labels have incompatible shapes",
        ));
    }
    let mut total = 0.0f64;
    let mut count = 0usize;
    for (position, &label) in labels.iter().enumerate() {
        if label == -100 {
            continue;
        }
        if label < 0 || label >= vocabulary as i64 {
            return Err(Error::new(
                "evaluation label is outside the model vocabulary",
            ));
        }
        let row = &logits[position * vocabulary..(position + 1) * vocabulary];
        let maximum = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let normalizer = row
            .iter()
            .map(|&value| f64::from(value - maximum).exp())
            .sum::<f64>()
            .ln()
            + f64::from(maximum);
        total += normalizer - f64::from(row[label as usize]);
        count += 1;
    }
    if count == 0 || !total.is_finite() || total < 0.0 {
        return Err(Error::new(
            "held-out batch contains no finite non-negative supervised loss",
        ));
    }
    Ok((total / count as f64, count))
}

struct Evaluation {
    report: Value,
    generation_seconds: f64,
    generated_tokens: usize,
}

fn evaluate(checkpoint_path: &Path, data_path: &Path, output: &Path) -> Result<Evaluation> {
    let started = Instant::now();
    let checkpoint = load_checkpoint(checkpoint_path)?;
    if checkpoint.metadata.stage != Stage::Sft {
        return Err(Error::new("run evaluation requires an SFT checkpoint"));
    }
    let tokenizer = ByteTokenizer::new();
    let template = ChatTemplate::new();
    if checkpoint.metadata.tokenizer_fingerprint != tokenizer.fingerprint() {
        return Err(Error::new("tokenizer fingerprint mismatch with checkpoint"));
    }
    if checkpoint.metadata.template_version != ChatTemplate::VERSION {
        return Err(Error::new("template version mismatch with checkpoint"));
    }
    let data_digest = sha256_file(data_path)?;
    if checkpoint.metadata.data_sha256.get("sft") != Some(&data_digest) {
        return Err(Error::new(
            "evaluation data digest mismatch with checkpoint",
        ));
    }
    let config = checkpoint.metadata.model_config;
    let model = checkpoint.model()?;
    let rows = read_jsonl(data_path, "sft")?;
    let (_, held_out) = split_documents(
        &rows,
        checkpoint.training_state.train_config.validation_fraction,
    )?;
    if held_out.is_empty() {
        return Err(Error::new("held-out evaluation split is empty"));
    }
    let batch_size = checkpoint.training_state.train_config.batch_size;
    let mut batches = Vec::new();
    for start in (0..held_out.len()).step_by(batch_size) {
        let indices: Vec<usize> = (start..(start + batch_size).min(held_out.len())).collect();
        let batch = sft_batch(
            &held_out,
            &tokenizer,
            &template,
            config.max_seq_len,
            &indices,
        )?;
        batches.push(batch_loss(
            &model.forward(&batch.input_ids)?,
            &batch.labels,
        )?);
    }
    let token_count: usize = batches.iter().map(|batch| batch.1).sum();
    let loss = weighted_loss(&batches)?;
    let perplexity = safe_perplexity(loss)?;

    let prompts = [
        "user\nWhat color is the sky?\nassistant\n",
        "user\nWhat color are fresh leaves?\nassistant\n",
    ];
    let generation_started = Instant::now();
    let mut generated_tokens = 0;
    let mut generations = Vec::new();
    for prompt in prompts {
        let token_ids = model.generate(&tokenizer, prompt, 8, GenerationMode::Cached)?;
        generated_tokens += token_ids.len();
        generations.push(json!({
            "prompt": prompt,
            "settings": {"strategy": "greedy", "max_new_tokens": 8},
            "token_ids": token_ids,
            "text": tokenizer.decode(&token_ids, true),
        }));
    }
    let generation_seconds = elapsed(generation_started);
    let report = json!({
        "schema_version": 1,
        "artifact_kind": "evaluation",
        "checkpoint_sha256": sha256_file(checkpoint_path)?,
        "data_sha256": {"sft": data_digest},
        "tokenizer_fingerprint": tokenizer.fingerprint(),
        "model_config": config,
        "seed": checkpoint.metadata.seed,
        "parameter_count": model.parameter_count(),
        "metrics": {
            "stage": "sft",
            "split": "held-out",
            "document_count": held_out.len(),
            "token_count": token_count,
            "loss": loss,
            "perplexity": perplexity,
            "perplexity_overflow": perplexity.is_none(),
        },
        "generations": generations,
        "elapsed_seconds": elapsed(started),
        "environment": environment(),
        "peak_memory_bytes": peak_memory_bytes(),
    });
    write_json_atomic(output, &report)?;
    Ok(Evaluation {
        report,
        generation_seconds,
        generated_tokens,
    })
}

fn artifact(output: &Path, name: &str) -> Result<Value> {
    Ok(json!({"path": name, "bytes": fs::metadata(output.join(name))?.len()}))
}

fn train_stage(
    stage: Stage,
    config: ModelConfig,
    train: TrainConfig,
    output: &Path,
    resume: Option<&Path>,
    fresh: bool,
) -> Result<Duration> {
    let started = Instant::now();
    let directory = output.join(stage.as_str());
    if fresh && directory.exists() {
        fs::remove_dir_all(&directory)?;
    }
    let produced = match stage {
        Stage::Pretrain => {
            train_pretrain(config, train, fixture("pretrain.jsonl"), &directory, resume)?
        }
        Stage::Sft => train_sft(
            config,
            train,
            fixture("sft.jsonl"),
            output.join("pretrain.safetensors"),
            &directory,
            resume,
        )?,
    };
    fs::rename(
        produced,
        output.join(format!("{}.safetensors", stage.as_str())),
    )?;
    let snapshots = directory.join("steps");
    if snapshots.exists() {
        fs::remove_dir_all(snapshots)?;
    }
    Ok(started.elapsed())
}

fn run(options: RunOptions) -> Result<Value> {
    let started = Instant::now();
    let resumed_stage = options
        .resume
        .as_ref()
        .map(|path| load_checkpoint(path).map(|checkpoint| checkpoint.metadata.stage))
        .transpose()?;
    if options.resume.is_none() && options.output.exists() {
        let mut entries = fs::read_dir(&options.output)?;
        if entries.next().transpose()?.is_some() {
            return Err(Error::new(
                "output directory must be empty for a fresh run; use a new directory or --resume",
            ));
        }
    }
    fs::create_dir_all(&options.output)?;
    if resumed_stage == Some(Stage::Sft) && !options.output.join("pretrain.safetensors").is_file() {
        return Err(Error::new(
            "SFT resume requires OUTPUT/pretrain.safetensors",
        ));
    }
    let config = canonical_config();
    let train = TrainConfig {
        max_steps: options.steps,
        ..TrainConfig::default()
    };
    let mut pretrain_time = Duration::ZERO;
    if resumed_stage != Some(Stage::Sft) {
        pretrain_time = train_stage(
            Stage::Pretrain,
            config,
            train.clone(),
            &options.output,
            options.resume.as_deref(),
            options.resume.is_none(),
        )?;
    }
    let sft_time = train_stage(
        Stage::Sft,
        config,
        train,
        &options.output,
        options
            .resume
            .as_deref()
            .filter(|_| resumed_stage == Some(Stage::Sft)),
        resumed_stage != Some(Stage::Sft),
    )?;
    let evaluation_started = Instant::now();
    let evaluation = evaluate(
        &options.output.join("sft.safetensors"),
        &fixture("sft.jsonl"),
        &options.output.join("evaluation.json"),
    )?;
    let evaluation_time = evaluation_started.elapsed();
    let generation_seconds = evaluation.generation_seconds;
    let tokens_per_second = if generation_seconds > 0.0 {
        evaluation.generated_tokens as f64 / generation_seconds
    } else {
        0.0
    };
    let summary = json!({
        "schema_version": 1,
        "artifact_kind": "workflow-summary",
        "status": "ok",
        "steps": options.steps,
        "resumed_stage": resumed_stage.map(|stage| stage.as_str()),
        "artifacts": {
            "pretrain": artifact(&options.output, "pretrain.safetensors")?,
            "sft": artifact(&options.output, "sft.safetensors")?,
            "evaluation": artifact(&options.output, "evaluation.json")?,
        },
        "metrics": evaluation.report["metrics"].clone(),
        "stages": {
            "pretrain": {"elapsed_seconds": pretrain_time.as_secs_f64()},
            "sft": {"elapsed_seconds": sft_time.as_secs_f64()},
            "evaluation": {"elapsed_seconds": evaluation_time.as_secs_f64()},
            "generation": {
                "elapsed_seconds": generation_seconds,
                "tokens": evaluation.generated_tokens,
                "tokens_per_second": tokens_per_second,
            },
        },
        "elapsed_seconds": elapsed(started),
        "environment": environment(),
        "peak_memory_bytes": peak_memory_bytes(),
    });
    write_json_atomic(&options.output.join("summary.json"), &summary)?;
    Ok(summary)
}

fn try_main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if matches!(arguments.first().map(String::as_str), Some("--help" | "-h")) {
        println!("{USAGE}");
        return Ok(());
    }
    match arguments.first().map(String::as_str) {
        Some("run") => emit(&run(parse_run(&arguments[1..])?)?),
        Some("generate") => emit(&generate(parse_generate(&arguments[1..])?)?),
        _ => Err(Error::new(format!("a command is required\n{USAGE}"))),
    }
}

fn main() {
    if let Err(error) = try_main() {
        eprintln!("toy-slm: error: {error}");
        std::process::exit(2);
    }
}

#[cfg(test)]
mod tests {
    use super::{safe_perplexity, weighted_loss};

    #[test]
    fn held_out_loss_is_weighted_by_tokens_not_batches() {
        let loss = weighted_loss(&[(2.0, 2), (8.0, 1)]).unwrap();
        assert_eq!(loss, 4.0);
        assert!(weighted_loss(&[]).is_err());
        assert!(weighted_loss(&[(1.0, 0)]).is_err());
        assert!(weighted_loss(&[(f64::NAN, 1)]).is_err());
        assert!(weighted_loss(&[(-1.0, 1)]).is_err());
    }

    #[test]
    fn perplexity_is_finite_or_explicitly_overflowed() {
        assert_eq!(safe_perplexity(0.0).unwrap(), Some(1.0));
        let value = safe_perplexity(1.0).unwrap().unwrap();
        assert!((value - std::f64::consts::E).abs() < 1e-12);
        assert_eq!(safe_perplexity(1_000.0).unwrap(), None);
        assert!(safe_perplexity(f64::INFINITY).is_err());
        assert!(safe_perplexity(f64::NAN).is_err());
    }
}
