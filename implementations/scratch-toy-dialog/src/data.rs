use crate::{Error, Result};
use candle_core::{Device, Tensor};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default)]
pub struct ByteTokenizer;

impl ByteTokenizer {
    pub const fn new() -> Self {
        Self
    }

    pub const fn vocab_size(&self) -> usize {
        260
    }
    pub const fn unk_id(&self) -> i64 {
        256
    }
    pub const fn pad_id(&self) -> i64 {
        257
    }
    pub const fn bos_id(&self) -> i64 {
        258
    }
    pub const fn eos_id(&self) -> i64 {
        259
    }

    pub fn encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<i64> {
        let mut ids = Vec::with_capacity(text.len() + 2);
        if add_bos {
            ids.push(self.bos_id());
        }
        ids.extend(text.as_bytes().iter().map(|&byte| i64::from(byte)));
        if add_eos {
            ids.push(self.eos_id());
        }
        ids
    }

    pub fn decode(&self, ids: &[i64], skip_special: bool) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            match id {
                0..=255 => bytes.push(id as u8),
                256..=259 => {
                    if !skip_special {
                        let token = match id {
                            256 => "<unk>",
                            257 => "<pad>",
                            258 => "<bos>",
                            _ => "<eos>",
                        };
                        bytes.extend_from_slice(token.as_bytes());
                    }
                }
                _ => bytes.extend_from_slice("\u{fffd}".as_bytes()),
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn fingerprint(&self) -> String {
        let definitions = json!({
            "schema_version": 1,
            "byte_tokens": (0..256).map(|id| json!({"id": id, "value": id})).collect::<Vec<_>>(),
            "special_tokens": [
                {"id": 256, "token": "<unk>"},
                {"id": 257, "token": "<pad>"},
                {"id": 258, "token": "<bos>"},
                {"id": 259, "token": "<eos>"},
            ],
        });
        format!("{:x}", Sha256::digest(canonical_bytes(&definitions)))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Turn {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChatTemplate;

impl ChatTemplate {
    pub const VERSION: &'static str = "toy-chat-v1";

    pub const fn new() -> Self {
        Self
    }

    pub fn encode(
        &self,
        conversations: &[Turn],
        tokenizer: &ByteTokenizer,
    ) -> Result<(Vec<i64>, Vec<i64>)> {
        validate_conversation(conversations)?;
        let mut ids = vec![tokenizer.bos_id()];
        let mut supervised = BTreeSet::new();
        for turn in conversations {
            ids.extend(tokenizer.encode(&format!("{}\n", turn.role), false, false));
            let start = ids.len();
            let content = tokenizer.encode(&turn.content, false, false);
            ids.extend(&content);
            if turn.role == "assistant" {
                supervised.extend(start..start + content.len());
            }
            ids.extend(tokenizer.encode("\n", false, false));
        }
        ids.push(tokenizer.eos_id());
        supervised.insert(ids.len() - 1);
        let labels = (0..ids.len())
            .map(|index| {
                if supervised.contains(&(index + 1)) {
                    ids[index + 1]
                } else {
                    -100
                }
            })
            .collect();
        Ok((ids, labels))
    }
}

fn validate_conversation(conversations: &[Turn]) -> Result<()> {
    if conversations.is_empty() {
        return Err(Error::new("conversations must be a non-empty list"));
    }
    let offset = usize::from(conversations[0].role == "system");
    for (index, turn) in conversations.iter().enumerate() {
        if !matches!(turn.role.as_str(), "system" | "user" | "assistant") {
            return Err(Error::new(format!(
                "unknown role at turn {index}: {:?}",
                turn.role
            )));
        }
        if turn.content.trim().is_empty() {
            return Err(Error::new(format!("empty content at turn {index}")));
        }
        if turn.role == "system" {
            if index != 0 {
                return Err(Error::new("system is allowed only as the first turn"));
            }
        } else {
            let expected = if (index - offset) % 2 == 0 {
                "user"
            } else {
                "assistant"
            };
            if turn.role != expected {
                return Err(Error::new(format!(
                    "turn {index} must have role {expected}"
                )));
            }
        }
    }
    let dialog_turns = conversations.len() - offset;
    if dialog_turns < 2 || !dialog_turns.is_multiple_of(2) {
        return Err(Error::new(
            "conversation must contain complete user/assistant pairs",
        ));
    }
    Ok(())
}

fn canonical_bytes(value: &Value) -> Vec<u8> {
    try_canonical_bytes(value).expect("tokenizer definitions are canonical JSON")
}

pub(crate) fn try_canonical_bytes(value: &Value) -> Result<Vec<u8>> {
    fn write(value: &Value, output: &mut Vec<u8>) -> Result<()> {
        match value {
            Value::Null => output.extend_from_slice(b"null"),
            Value::Bool(value) => output.extend_from_slice(if *value { b"true" } else { b"false" }),
            Value::Number(number) => {
                let raw = number.to_string();
                if raw.contains(['.', 'e', 'E']) {
                    let value: f64 = raw.parse().map_err(|_| Error::new("invalid JSON float"))?;
                    if !value.is_finite() {
                        return Err(Error::new("non-finite float cannot be canonical JSON"));
                    }
                    let shortest = serde_json::Number::from_f64(value)
                        .expect("finite float")
                        .to_string();
                    if let Some(index) = shortest.find(['e', 'E']) {
                        let exponent: i32 = shortest[index + 1..]
                            .parse()
                            .expect("shortest-float exponent is numeric");
                        output.extend_from_slice(
                            format!("{}e{exponent:+03}", &shortest[..index]).as_bytes(),
                        );
                    } else if value != 0.0 && value.abs() < 0.0001 {
                        let (sign, digits) = shortest
                            .strip_prefix('-')
                            .map_or(("", shortest.as_str()), |v| ("-", v));
                        let first = digits
                            .find(|c| c != '0' && c != '.')
                            .expect("nonzero float");
                        let mantissa = digits[first..].trim_end_matches('0');
                        let exponent = 1 - first as i32;
                        let (leading, trailing) = mantissa.split_at(1);
                        let mantissa = if trailing.is_empty() {
                            leading.to_owned()
                        } else {
                            format!("{leading}.{trailing}")
                        };
                        output.extend_from_slice(
                            format!("{sign}{mantissa}e{exponent:+03}").as_bytes(),
                        );
                    } else {
                        output.extend_from_slice(shortest.as_bytes());
                    }
                } else if raw == "-0" {
                    output.push(b'0');
                } else {
                    output.extend_from_slice(raw.as_bytes());
                }
            }
            Value::String(value) => serde_json::to_writer(output, value)?,
            Value::Array(values) => {
                output.push(b'[');
                for (index, value) in values.iter().enumerate() {
                    if index != 0 {
                        output.push(b',');
                    }
                    write(value, output)?;
                }
                output.push(b']');
            }
            Value::Object(values) => {
                output.push(b'{');
                for (index, (key, value)) in values.iter().enumerate() {
                    if index != 0 {
                        output.push(b',');
                    }
                    serde_json::to_writer(&mut *output, key)?;
                    output.push(b':');
                    write(value, output)?;
                }
                output.push(b'}');
            }
        }
        Ok(())
    }
    let mut output = Vec::new();
    write(value, &mut output)?;
    Ok(output)
}

fn contextual(path: &Path, line: usize, detail: impl std::fmt::Display) -> Error {
    Error::new(format!("{}:{line}: {detail}", path.display()))
}

pub fn read_jsonl(path: impl AsRef<Path>, kind: &str) -> Result<Vec<Value>> {
    if !matches!(kind, "pretrain" | "sft") {
        return Err(Error::new(format!("unknown JSONL kind: {kind:?}")));
    }
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line_number = index + 1;
        if line.trim().is_empty() {
            return Err(contextual(path, line_number, "blank JSONL line"));
        }
        let row: Value = serde_json::from_str(line)
            .map_err(|error| contextual(path, line_number, format!("malformed JSON: {error}")))?;
        let validation = match kind {
            "pretrain" => match row.get("text") {
                Some(Value::String(text)) if !text.trim().is_empty() => Ok(()),
                _ => Err(Error::new("pretrain text must be a non-empty string")),
            },
            _ => match row.get("conversations") {
                Some(value) => serde_json::from_value::<Vec<Turn>>(value.clone())
                    .map_err(Error::from)
                    .and_then(|turns| validate_conversation(&turns)),
                None => Err(Error::new("conversations must be a non-empty list")),
            },
        };
        validation.map_err(|error| contextual(path, line_number, error))?;
        rows.push(row);
    }
    Ok(rows)
}

pub fn split_documents(
    rows: &[Value],
    validation_fraction: f64,
) -> Result<(Vec<Value>, Vec<Value>)> {
    if !validation_fraction.is_finite() || !(0.0..=1.0).contains(&validation_fraction) {
        return Err(Error::new("validation_fraction must be in [0, 1]"));
    }
    let mut train = Vec::new();
    let mut validation = Vec::new();
    for row in rows {
        if !row.is_object() {
            return Err(Error::new("record must be a JSON object"));
        }
        let digest = Sha256::digest(try_canonical_bytes(row)?);
        let fraction = digest
            .iter()
            .rev()
            .fold(0.0, |value, &byte| (value + f64::from(byte)) / 256.0);
        if fraction < validation_fraction {
            validation.push(row.clone());
        } else {
            train.push(row.clone());
        }
    }
    Ok((train, validation))
}

#[derive(Debug)]
pub struct Batch {
    pub input_ids: Tensor,
    pub labels: Tensor,
    pub attention_mask: Tensor,
}

fn conversations(row: &Value) -> Result<Vec<Turn>> {
    serde_json::from_value(row.get("conversations").cloned().unwrap_or(Value::Null))
        .map_err(Error::from)
}

fn validate_batch(rows: &[Value], max_seq_len: usize, indices: &[usize]) -> Result<()> {
    if max_seq_len == 0 {
        return Err(Error::new("max_seq_len must be positive"));
    }
    if indices.is_empty() {
        return Err(Error::new("indices must not be empty"));
    }
    for &index in indices {
        if index >= rows.len() {
            return Err(Error::new(format!("batch index out of range: {index}")));
        }
    }
    Ok(())
}

fn make_batch(encoded: Vec<(Vec<i64>, Vec<i64>)>, max_seq_len: usize) -> Result<Batch> {
    let mut inputs = Vec::new();
    let mut labels: Vec<i64> = Vec::new();
    let mut masks = Vec::new();
    for (mut ids, mut targets) in encoded {
        ids.truncate(max_seq_len + 1);
        targets.truncate(max_seq_len + 1);
        let real_length = ids.len().min(max_seq_len);
        ids.resize(max_seq_len + 1, 257);
        targets.resize(max_seq_len + 1, -100);
        inputs.extend(ids[..max_seq_len].iter().map(|&id| id as u32));
        labels.extend(&targets[..max_seq_len]);
        masks.extend((0..max_seq_len).map(|index| u32::from(index < real_length)));
    }
    let batch_size = inputs.len() / max_seq_len;
    Ok(Batch {
        input_ids: Tensor::from_vec(inputs, (batch_size, max_seq_len), &Device::Cpu)?,
        labels: Tensor::from_vec(labels, (batch_size, max_seq_len), &Device::Cpu)?,
        attention_mask: Tensor::from_vec(masks, (batch_size, max_seq_len), &Device::Cpu)?,
    })
}

pub fn pretrain_batch(
    rows: &[Value],
    tokenizer: &ByteTokenizer,
    max_seq_len: usize,
    indices: &[usize],
) -> Result<Batch> {
    validate_batch(rows, max_seq_len, indices)?;
    let mut encoded = Vec::new();
    for &index in indices {
        let text = rows[index]
            .get("text")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| Error::new("pretrain text must be a non-empty string"))?;
        let ids = tokenizer.encode(text, true, true);
        let labels = ids.iter().skip(1).copied().chain([-100]).collect();
        encoded.push((ids, labels));
    }
    make_batch(encoded, max_seq_len)
}

pub fn sft_batch(
    rows: &[Value],
    tokenizer: &ByteTokenizer,
    template: &ChatTemplate,
    max_seq_len: usize,
    indices: &[usize],
) -> Result<Batch> {
    validate_batch(rows, max_seq_len, indices)?;
    let encoded = indices
        .iter()
        .map(|&index| {
            let turns = conversations(&rows[index])?;
            template.encode(&turns, tokenizer)
        })
        .collect::<Result<Vec<_>>>()?;
    make_batch(encoded, max_seq_len)
}

#[cfg(test)]
mod tests;
