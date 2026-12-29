use crate::{Error, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const fn new() -> Self {
        Self
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }

    pub const fn vocab_size(&self) -> usize {
        260
    }

    pub fn fingerprint(&self) -> String {
        format!(
            "{:x}",
            Sha256::digest(
                b"composable-slm-kit/byte-tokenizer/v1\0vocab=260\0max_bytes=96\0ids=identity;reserved=256..259",
            )
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(text: &str, start: usize, end: usize) -> Result<Self> {
        if text.is_empty() || text.len() > 96 {
            return Err(Error::new("text must contain 1 to 96 UTF-8 bytes"));
        }
        if start >= end || end > text.len() {
            return Err(Error::new("span must be nonempty, ordered, and in bounds"));
        }
        if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            return Err(Error::new(
                "span offsets must lie on UTF-8 codepoint boundaries",
            ));
        }
        Ok(Self { start, end })
    }
}

impl Serialize for Span {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        [self.start, self.end].serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Span {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let [start, end] = <[usize; 2]>::deserialize(deserializer)?;
        Ok(Self { start, end })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Train,
    Holdout,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RetrievalSplit {
    Support,
    Query,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JepaRecord {
    pub text: String,
    pub context_spans: Vec<Span>,
    pub target_spans: Vec<Span>,
    pub split: Split,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetrievalRecord {
    pub text: String,
    pub span: Span,
    pub label: String,
    pub split: RetrievalSplit,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Compatibility {
    pub tokenizer_fingerprint: String,
    pub fixture_sha256: BTreeMap<String, String>,
}

fn line_error(path: &Path, line: usize, error: impl std::fmt::Display) -> Error {
    Error::new(format!("{}:{line}: {error}", path.display()))
}

fn validate_jepa_record(record: &JepaRecord) -> Result<()> {
    if record.text.is_empty() || record.text.len() > 96 {
        return Err(Error::new("text must contain 1 to 96 UTF-8 bytes"));
    }
    if record.context_spans.is_empty() || record.target_spans.is_empty() {
        return Err(Error::new(
            "context_spans and target_spans must both be nonempty",
        ));
    }
    for span in record.context_spans.iter().chain(&record.target_spans) {
        Span::new(&record.text, span.start, span.end)?;
    }
    for context in &record.context_spans {
        for target in &record.target_spans {
            if context.start < target.end && target.start < context.end {
                return Err(Error::new(
                    "every target span must be disjoint from every context span",
                ));
            }
        }
    }
    Ok(())
}

fn validate_retrieval_record(record: &RetrievalRecord) -> Result<()> {
    Span::new(&record.text, record.span.start, record.span.end)?;
    if record.label.is_empty() {
        return Err(Error::new("label must be nonempty"));
    }
    Ok(())
}

fn sanitize_json_error(error: &serde_json::Error) -> &'static str {
    let message = error.to_string();
    if message.starts_with("unknown field") {
        "unknown field"
    } else if message.starts_with("unknown variant") {
        "unknown variant"
    } else {
        "invalid record"
    }
}

fn parse_jepa_line(path: &Path, line: usize, json: &str) -> Result<JepaRecord> {
    let record = serde_json::from_str(json)
        .map_err(|error| line_error(path, line, sanitize_json_error(&error)))?;
    validate_jepa_record(&record).map_err(|error| line_error(path, line, error))?;
    Ok(record)
}

fn parse_retrieval_line(path: &Path, line: usize, json: &str) -> Result<RetrievalRecord> {
    let record = serde_json::from_str(json)
        .map_err(|error| line_error(path, line, sanitize_json_error(&error)))?;
    validate_retrieval_record(&record).map_err(|error| line_error(path, line, error))?;
    Ok(record)
}

fn jsonl_lines<'a>(path: &Path, bytes: &'a [u8]) -> Result<Vec<(usize, &'a str)>> {
    let mut lines = Vec::new();
    let mut parts = bytes.split(|byte| *byte == b'\n').enumerate().peekable();
    while let Some((index, raw)) = parts.next() {
        if raw.is_empty() && parts.peek().is_none() && bytes.ends_with(b"\n") {
            break;
        }
        let line_number = index + 1;
        let line =
            std::str::from_utf8(raw).map_err(|error| line_error(path, line_number, error))?;
        if line.trim().is_empty() {
            return Err(line_error(path, line_number, "blank lines are not allowed"));
        }
        lines.push((line_number, line));
    }
    Ok(lines)
}

fn parse_jepa_bytes(path: &Path, bytes: &[u8]) -> Result<Vec<JepaRecord>> {
    jsonl_lines(path, bytes)?
        .into_iter()
        .map(|(line, json)| parse_jepa_line(path, line, json))
        .collect()
}

fn parse_retrieval_bytes(path: &Path, bytes: &[u8]) -> Result<Vec<RetrievalRecord>> {
    jsonl_lines(path, bytes)?
        .into_iter()
        .map(|(line, json)| parse_retrieval_line(path, line, json))
        .collect()
}

pub fn load_jepa(path: &Path) -> Result<Vec<JepaRecord>> {
    let bytes =
        fs::read(path).map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    parse_jepa_bytes(path, &bytes)
}

pub fn load_retrieval(path: &Path) -> Result<Vec<RetrievalRecord>> {
    let bytes =
        fs::read(path).map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    parse_retrieval_bytes(path, &bytes)
}

pub fn validate_partitions(jepa: &[JepaRecord], retrieval: &[RetrievalRecord]) -> Result<()> {
    if !jepa.is_empty()
        && (!jepa.iter().any(|record| record.split == Split::Train)
            || !jepa.iter().any(|record| record.split == Split::Holdout))
    {
        return Err(Error::new("JEPA train and holdout splits must be nonempty"));
    }

    let support = retrieval
        .iter()
        .filter(|record| record.split == RetrievalSplit::Support)
        .collect::<Vec<_>>();
    let queries = retrieval
        .iter()
        .filter(|record| record.split == RetrievalSplit::Query)
        .collect::<Vec<_>>();
    if support.is_empty() || queries.is_empty() {
        return Err(Error::new(
            "retrieval support and query splits must be nonempty",
        ));
    }
    let support_labels = support
        .iter()
        .map(|record| record.label.as_str())
        .collect::<BTreeSet<_>>();
    let query_labels = queries
        .iter()
        .map(|record| record.label.as_str())
        .collect::<BTreeSet<_>>();
    if support_labels.len() < 2 || query_labels.len() < 2 {
        return Err(Error::new(
            "retrieval support and query splits must each contain at least two labels",
        ));
    }
    if !query_labels.is_subset(&support_labels) {
        return Err(Error::new("query labels must be present in support"));
    }

    let training = jepa
        .iter()
        .filter(|record| record.split == Split::Train)
        .collect::<Vec<_>>();
    for query in queries {
        let duplicated_in_training = training.iter().any(|record| {
            record.text == query.text
                && record
                    .context_spans
                    .iter()
                    .chain(&record.target_spans)
                    .any(|span| *span == query.span)
        });
        let duplicated_in_support = support
            .iter()
            .any(|record| record.text == query.text && record.span == query.span);
        if duplicated_in_training || duplicated_in_support {
            return Err(Error::new(
                "query (text, span) identity must be held out from JEPA training and retrieval support",
            ));
        }
    }
    Ok(())
}

pub fn load_bundled() -> Result<(Vec<JepaRecord>, Vec<RetrievalRecord>, Compatibility)> {
    const JEPA: &[u8] = include_bytes!("../data/jepa.jsonl");
    const RETRIEVAL: &[u8] = include_bytes!("../data/retrieval.jsonl");

    let jepa = parse_jepa_bytes(Path::new("data/jepa.jsonl"), JEPA)?;
    let retrieval = parse_retrieval_bytes(Path::new("data/retrieval.jsonl"), RETRIEVAL)?;
    validate_partitions(&jepa, &retrieval)?;
    let compatibility = Compatibility {
        tokenizer_fingerprint: ByteTokenizer::new().fingerprint(),
        fixture_sha256: BTreeMap::from([
            ("jepa".into(), format!("{:x}", Sha256::digest(JEPA))),
            (
                "retrieval".into(),
                format!("{:x}", Sha256::digest(RETRIEVAL)),
            ),
        ]),
    };
    Ok((jepa, retrieval, compatibility))
}

#[cfg(test)]
mod tests;
