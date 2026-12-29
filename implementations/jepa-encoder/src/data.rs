use crate::{Error, Result};
use sha2::{Digest, Sha256};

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

#[cfg(test)]
mod tests;
