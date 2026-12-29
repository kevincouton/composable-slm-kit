use jepa_encoder::{
    Error, Result,
    artifact::load_checkpoint,
    data::{Compatibility, Span, load_bundled},
    workflow,
};
use serde_json::{Value, json};
use std::{
    io::{Write, stdout},
    path::PathBuf,
};

const USAGE: &str = "usage:\n  jepa-encoder run [--output DIR] [--steps N]\n  jepa-encoder encode CHECKPOINT --text TEXT --start N --end N";

struct RunOptions {
    output: PathBuf,
    steps: usize,
}

struct EncodeOptions {
    checkpoint: PathBuf,
    text: String,
    start: usize,
    end: usize,
}

enum Action {
    Help,
    Run(RunOptions),
    Encode(EncodeOptions),
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(format!("invalid arguments: {}", message.into()))
}

fn value<'a>(arguments: &'a [String], index: usize, flag: &str) -> Result<&'a str> {
    let value = arguments
        .get(index + 1)
        .map(String::as_str)
        .ok_or_else(|| invalid(format!("{flag} requires a value")))?;
    if value.starts_with('-') {
        return Err(invalid(format!("{flag} requires a value")));
    }
    Ok(value)
}

fn positive_integer(raw: &str, flag: &str) -> Result<usize> {
    let value = raw
        .parse::<usize>()
        .map_err(|_| invalid(format!("{flag} requires a positive integer")))?;
    if value == 0 {
        return Err(invalid(format!("{flag} requires a positive integer")));
    }
    Ok(value)
}

fn offset(raw: &str, flag: &str) -> Result<usize> {
    raw.parse::<usize>()
        .map_err(|_| invalid(format!("{flag} requires a nonnegative integer")))
}

fn parse_run(arguments: &[String]) -> Result<Action> {
    let mut options = RunOptions {
        output: PathBuf::from("out"),
        steps: 32,
    };
    let mut output_seen = false;
    let mut steps_seen = false;
    let mut index = 0;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--output" => {
                if output_seen {
                    return Err(invalid("--output was provided more than once"));
                }
                output_seen = true;
                let raw = value(arguments, index, "--output")?;
                if raw.is_empty() {
                    return Err(invalid("--output requires a nonempty directory"));
                }
                options.output = PathBuf::from(raw);
                index += 2;
            }
            "--steps" => {
                if steps_seen {
                    return Err(invalid("--steps was provided more than once"));
                }
                steps_seen = true;
                options.steps = positive_integer(value(arguments, index, "--steps")?, "--steps")?;
                index += 2;
            }
            argument => return Err(invalid(format!("unknown run argument {argument:?}"))),
        }
    }
    Ok(Action::Run(options))
}

fn parse_encode(arguments: &[String]) -> Result<Action> {
    let checkpoint = arguments
        .first()
        .ok_or_else(|| invalid("encode requires CHECKPOINT"))?;
    if checkpoint.starts_with('-') {
        return Err(invalid("encode requires CHECKPOINT before its options"));
    }
    let mut text = None;
    let mut start = None;
    let mut end = None;
    let mut index = 1;
    while index < arguments.len() {
        match arguments[index].as_str() {
            "--text" => {
                if text.is_some() {
                    return Err(invalid("--text was provided more than once"));
                }
                text = Some(value(arguments, index, "--text")?.to_owned());
                index += 2;
            }
            "--start" => {
                if start.is_some() {
                    return Err(invalid("--start was provided more than once"));
                }
                start = Some(offset(value(arguments, index, "--start")?, "--start")?);
                index += 2;
            }
            "--end" => {
                if end.is_some() {
                    return Err(invalid("--end was provided more than once"));
                }
                end = Some(offset(value(arguments, index, "--end")?, "--end")?);
                index += 2;
            }
            argument => return Err(invalid(format!("unknown encode argument {argument:?}"))),
        }
    }
    Ok(Action::Encode(EncodeOptions {
        checkpoint: PathBuf::from(checkpoint),
        text: text.ok_or_else(|| invalid("encode requires --text TEXT"))?,
        start: start.ok_or_else(|| invalid("encode requires --start N"))?,
        end: end.ok_or_else(|| invalid("encode requires --end N"))?,
    }))
}

fn parse_arguments() -> Result<Action> {
    let arguments = std::env::args().skip(1).collect::<Vec<_>>();
    match arguments.split_first() {
        None => Err(invalid("missing command; use --help for usage")),
        Some((flag, [])) if flag == "-h" || flag == "--help" => Ok(Action::Help),
        Some((command, rest)) if command == "run" => parse_run(rest),
        Some((command, rest)) if command == "encode" => parse_encode(rest),
        Some((command, _)) => Err(invalid(format!(
            "unknown command {command:?}; use --help for usage"
        ))),
    }
}

fn bundled_compatibility() -> Result<Compatibility> {
    Ok(load_bundled()?.2)
}

fn encode(options: EncodeOptions) -> Result<Value> {
    let span = Span::new(&options.text, options.start, options.end)?;
    let compatibility = bundled_compatibility()?;
    let checkpoint = load_checkpoint(&options.checkpoint, &compatibility)?;
    let embedding = checkpoint
        .model()?
        .context
        .encode(&options.text, span)?
        .to_vec1::<f32>()?;
    Ok(json!({"dimension": embedding.len(), "embedding": embedding}))
}

fn write_stdout(bytes: &[u8]) -> Result<()> {
    stdout().lock().write_all(bytes).map_err(Into::into)
}

fn print_json(value: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    write_stdout(&bytes)
}

fn try_main() -> Result<()> {
    match parse_arguments()? {
        Action::Help => write_stdout(format!("{USAGE}\n").as_bytes()),
        Action::Run(options) => print_json(&workflow::run(options.output, options.steps)?),
        Action::Encode(options) => print_json(&encode(options)?),
    }
}

fn main() {
    if let Err(error) = try_main() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
