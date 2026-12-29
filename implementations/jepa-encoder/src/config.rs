#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub vocab_size: usize,
    pub max_text_bytes: usize,
    pub embedding_dim: usize,
    pub batch_size: usize,
    pub optimizer_steps: usize,
    pub seed: u64,
    pub learning_rate: f64,
    pub ema: f64,
    pub gradient_clip: f64,
}

impl Config {
    pub const fn canonical() -> Self {
        Self {
            vocab_size: 260,
            max_text_bytes: 96,
            embedding_dim: 8,
            batch_size: 4,
            optimizer_steps: 32,
            seed: 13,
            learning_rate: 0.003,
            ema: 0.99,
            gradient_clip: 1.0,
        }
    }
    pub fn with_steps(mut self, steps: usize) -> crate::Result<Self> {
        if steps == 0 {
            return Err(crate::Error::new("steps must be a positive integer"));
        }
        self.optimizer_steps = steps;
        self.validate()?;
        Ok(self)
    }
    pub fn validate(&self) -> crate::Result<()> {
        if self.vocab_size != 260
            || self.max_text_bytes != 96
            || self.embedding_dim != 8
            || self.batch_size != 4
            || self.seed != 13
            || self.learning_rate != 0.003
            || self.ema != 0.99
            || self.gradient_clip != 1.0
            || self.optimizer_steps == 0
        {
            return Err(crate::Error::new("invalid canonical JEPA configuration"));
        }
        Ok(())
    }
    pub const fn parameter_counts(&self) -> (usize, usize) {
        let encoder = self.vocab_size * self.embedding_dim
            + self.max_text_bytes * self.embedding_dim
            + self.embedding_dim * self.embedding_dim
            + self.embedding_dim;
        let predictor = (self.embedding_dim + 4) * self.embedding_dim
            + self.embedding_dim
            + self.embedding_dim * self.embedding_dim
            + self.embedding_dim;
        (2 * encoder + predictor, encoder + predictor)
    }
}
