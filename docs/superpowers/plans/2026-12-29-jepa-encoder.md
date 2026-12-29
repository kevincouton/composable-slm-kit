# Tiny Native JEPA Encoder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. The owner has selected subagent-driven execution: dispatch a fresh implementation agent per task, then independent specification and quality reviewers, with the controller rerunning each task's gates. Do not offer an execution-choice prompt.

**Goal:** Build and independently prove `implementations/jepa-encoder`, a five-dependency stable-Rust CPU/f32 span-level JEPA with 6,016 total and 3,096 trainable parameters, exact `run`/`encode` commands, deterministic fixtures and evaluation, strict safe artifacts, network-isolated tests, exact-commit performance evidence, and a fully integrated proven catalog/Pages release.

**Architecture:** A focused independent Candle Core crate separates byte fixtures, the absolute-position encoder and conditioned predictor, AdamW/EMA training, collapse/retrieval evaluation, strict SafeTensors artifacts, workflow orchestration, and CLI parsing. Only context-encoder and predictor `Var`s enter backpropagation; the target encoder is a plain detached tensor map updated after each optimizer step. Repository integration uses data-driven per-variant PERF contracts so scratch keeps six metrics while JEPA has five applicable metrics and no generation measurement.

**Tech Stack:** Stable Rust, Candle Core 0.11.1 CPU/f32, SafeTensors 0.8.0, serde/serde_json, SHA-256, Python 3.12 standard library, Bash, GNU time, Linux `unshare -n`, GitHub Actions, and the existing deterministic GitHub Pages generator/browser.

## Global Constraints

Every task implicitly includes all of these verbatim requirements from the approved specification:

- "Add `implementations/jepa-encoder` as the kit's second proven implementation."
- "It is an original, minimal Joint-Embedding Predictive Architecture experiment for text spans, written in stable Rust with Candle Core 0.11.1."
- "It learns representations; it is not an autoregressive generator and does not replace `scratch-toy-dialog`."
- "It must not claim general representation quality, sample efficiency, safety, production readiness, or superiority to an existing encoder."
- "All downstream results apply only to the bundled original toy fixture and fixed evaluation protocol."
- "Create an independent crate with binary name `jepa-encoder` and only the five already-pinned direct runtime dependencies used by the flagship: `candle-core`, `safetensors`, `serde`, `serde_json`, and `sha2`."
- "Commit `Cargo.lock`; use CPU/f32, stable Rust, `--locked`, and offline execution after dependency fetching."
- "Expose exactly two subcommands: `jepa-encoder run [--output DIR] [--steps N]` and `jepa-encoder encode CHECKPOINT --text TEXT --start N --end N`."
- "`run` defaults to `out` and 32 optimizer steps."
- "There is no generation or resume command."
- "All fixtures are original repository content. Record file SHA-256 digests and the versioned byte-tokenizer fingerprint in checkpoint metadata."
- "| Vocabulary | 260 byte IDs |"
- "| Maximum text length | 96 bytes |"
- "| Hidden/embedding dimension | 8 |"
- "| Batch size | 4 records |"
- "| Optimizer steps | 32 |"
- "| Seed | 13 |"
- "| Learning rate | 0.003 |"
- "| EMA coefficient | 0.99 |"
- "| Gradient clip | 1.0 |"
- "Combined parameters are exactly 6,016: 2,920 per encoder and 176 in the predictor. Only the 3,096 context-encoder and predictor parameters receive gradients."
- "Target embeddings are detached before loss construction. Target parameters are plain tensors, not trainable variables, and are updated only after each optimizer step: `target = 0.99 × previous_target + 0.01 × updated_context`."
- "Use deterministic data order, owned seeded initialization, AdamW, and gradient clipping. Persist no optimizer state because resume is intentionally unsupported."
- "Any non-finite loss, gradient, parameter, or embedding is an error."
- "`run` refuses an existing nonempty output directory and never deletes its contents."
- "Write files atomically in the destination directory."
- "The checkpoint loader rejects unknown fields, wrong tensor names/shapes/dtypes, wrong schema/artifact kind, invalid configuration, invalid digests, and tokenizer or fixture incompatibility."
- "Generated outputs stay outside version control."
- "Predeclared non-collapse gates are: all values finite; mean per-dimension variance greater than `1e-6`; mean L2 norm greater than `1e-3`; and at least two unique embeddings in each family. Latent loss alone never satisfies this evaluation."
- "The toy acceptance gate is trained accuracy greater than or equal to both baselines. Equality is reported as equality, not improvement. No natural-language quality claim is inferred."
- "Run repository tests with Python sockets disabled. Run native tests with `cargo test --locked --offline -- --test-threads=1`; run both native smoke suites in fresh `unshare -n` namespaces and fail explicitly if namespace isolation is unavailable."
- "After correctness is established, build the release binary from a clean exact commit. Record its SHA-256 and execute one warmup plus ten measured canonical runs under `OMP_NUM_THREADS=2`, `CARGO_BUILD_JOBS=2`, fresh output directories, GNU time, and network isolation."
- "Design budgets are canonical median no greater than 5 seconds, worst RSS no greater than 64 MiB, release binary no greater than 32 MiB, no more than eight direct runtime crates, and no more than 1,500 non-test Rust LOC. Report each pass or miss; never remove correctness or tests to chase size."
- "All correctness, evaluation, and exact-commit evidence gates are mandatory before changing the JEPA blueprint and manifest from planned to implemented/proven. Following the flagship precedent, a disclosed miss limited to non-test Rust LOC is allowed; every other design-budget miss blocks promotion. Report every performance pass or miss without hiding or relabeling it."
- "Keep planned blueprints at null evidence and regenerate `docs/data.json` deterministically."
- "Use an isolated feature worktree and independent implementation, test, and review agents where their work is separable. The controller inspects and reruns all merged results."
- "Publish only after hosted tests and Pages succeed and the live site shows JEPA as proven with exact-commit evidence. Remove merged temporary worktrees and leave `/root/composable-slm-kit` clean on `main`."

Interpretations fixed before implementation, because the approved spec does not define them:

1. Multiple context lengths are summed for the predictor's `context_length / 96` feature; context embeddings are still mean-pooled per span.
2. Per-target MSE means over eight dimensions, then batch loss means over every target span in the batch, not over records.
3. AdamW uses the flagship's already-tested constants `beta1=0.9`, `beta2=0.999`, `epsilon=1e-8`, and decoupled `weight_decay=0.01`; no scheduler or optimizer state is persisted.
4. Byte IDs 0–255 are identity mappings, IDs 256–259 are reserved and never emitted, and no BOS/EOS is inserted.
5. Query holdout identity is the exact `(text, span)` record; bundled fixtures additionally keep query texts wholly out of JEPA training and support.
6. Population variance divides by the embedding count. Cosine ties retain the first support record in file order.
7. `kit_version` moves from `0.1.0` to `0.2.0` for the backward-compatible second-implementation feature; no catalog component dependency is presented as an actual runtime dependency.

---

## File map and shared interfaces

Create the worktree at `/root/composable-slm-kit/.worktrees/jepa-encoder`; every command below starts there unless a different directory is shown. The canonical checkout stays on `main` until final publication.

**New native crate:**

- `implementations/jepa-encoder/Cargo.toml`: binary/package identity, exactly five pinned direct dependencies, release optimization; no dev dependencies.
- `implementations/jepa-encoder/Cargo.lock`: committed exact transitive resolution.
- `implementations/jepa-encoder/src/lib.rs`: `Error`, `Result<T>`, conversions, and module exports only.
- `implementations/jepa-encoder/src/config.rs`: canonical `Config`, validation, and exact parameter counts.
- `implementations/jepa-encoder/src/data.rs`: `ByteTokenizer`, `Span`, strict JSONL records, raw-file digests, partition validation, and `Compatibility`.
- `implementations/jepa-encoder/src/model.rs`: owned SplitMix64 initialization, `Encoder`, `Predictor`, plain-tensor `TargetEncoder`, `Jepa`, `ForwardPass`, and named parameters/tensors.
- `implementations/jepa-encoder/src/train.rs`: known-answer MSE, deterministic target-weighted batching, global clipping, AdamW, post-step EMA, finite checks, and `LossRecord`.
- `implementations/jepa-encoder/src/evaluate.rs`: collapse family statistics/gates, frozen cosine retrieval, random/chance baselines, and acceptance.
- `implementations/jepa-encoder/src/artifact.rs`: canonical JSON, atomic writes, strict metadata, 12-tensor save/load, and artifact digests.
- `implementations/jepa-encoder/src/workflow.rs`: output safety, 32-step orchestration, pre-training baseline, evaluation, checkpoint reload/known-embedding check, and summary.
- `implementations/jepa-encoder/src/main.rs`: exact two-command parser, strict `encode`, compact JSON stdout, and exit code 2 on concise errors.
- `implementations/jepa-encoder/src/{data,model,train,evaluate,artifact}/tests.rs`: inline unit behavior, excluded from non-test LOC by the `#[cfg(test)]` boundary.
- `implementations/jepa-encoder/tests/common/mod.rs`: process, temporary-directory, tensor-comparison, and checkpoint-mutation helpers.
- `implementations/jepa-encoder/tests/{cli,workflow,artifacts}.rs`: real binary/artifact integration contracts.
- `implementations/jepa-encoder/data/{jepa,retrieval}.jsonl`: exact original predeclared fixtures in Task 3.
- `implementations/jepa-encoder/data/PROVENANCE.md`: originality, CC0 dedication, two-label partition, and toy-only scope.
- `implementations/jepa-encoder/scripts/smoke.sh`: mandatory fresh-namespace standalone workflow/artifact/encode smoke.
- `implementations/jepa-encoder/scripts/benchmark.py`: standard-library exact-commit warmup + ten-run GNU-time harness and observed PERF renderer; committed before measurement.
- `implementations/jepa-encoder/README.md`: only exercised commands, errors, protocol, artifacts, and limitations.
- `implementations/jepa-encoder/docs/PERF.md`: generated observed exact-commit evidence, created only by Task 22.

**Repository integration:**

- `.gitignore`: JEPA `target/` and default `out/` only.
- `.github/workflows/tests.yml`: locked native matrix for scratch and JEPA, offline tests, mandatory isolated smoke, Python socket denial.
- `tools/generate_site.py`: per-variant evidence specifications, strict outcomes, all-proven join, deterministic output.
- `docs/index.html`: render every proven evidence record with its own exact-commit link and applicable rows.
- `tests/test_site.py`, `tests/test_documentation.py`, `tests/test_slmcompose.py`: parser/renderer/CI/docs and real JEPA smoke-dispatch contracts.
- `blueprints/archetypes.json`, `implementations/manifest.json`, `README.md`, `implementations/README.md`: synchronized promotion only after mandatory correctness, evaluation, evidence, and blocking performance gates pass; a disclosed miss solely on non-test Rust LOC is allowed.
- `catalog/components.json`, `docs/{evaluation-and-reproducibility.md,llms.txt,data.json}`, `implementations/QUALITY.md`, `cli/slmcompose.py`: version/provenance docs, generated valid JEPA fixture surface, and deterministic catalog data.

Shared public signatures used across tasks:

```rust
pub fn load_bundled() -> Result<(Vec<JepaRecord>, Vec<RetrievalRecord>, Compatibility)>;
pub fn forward_record(&self, record: &JepaRecord) -> Result<ForwardPass>;
pub fn train(model: &mut Jepa, records: &[JepaRecord], config: Config) -> Result<Vec<LossRecord>>;
pub fn evaluate(model: &Jepa, initial: &Jepa, holdout: &[JepaRecord], retrieval: &[RetrievalRecord]) -> Result<Evaluation>;
pub fn save_checkpoint(path: &Path, model: &Jepa, metadata: &CheckpointMetadata) -> Result<()>;
pub fn load_checkpoint(path: &Path, expected: &Compatibility) -> Result<Checkpoint>;
pub fn run(output: &Path, steps: usize) -> Result<serde_json::Value>;
```

### Task 1: Isolated worktree, five-dependency crate, and canonical counts

**Files:**
- Create: `implementations/jepa-encoder/{Cargo.toml,Cargo.lock,src/lib.rs,src/config.rs,tests/config.rs}`
- Modify: `.gitignore`

**Interfaces:** Produces `Config::canonical() -> Config`, `Config::with_steps(usize) -> Result<Config>`, `Config::parameter_counts() -> (usize, usize)`, `Error`, and `Result<T>`.

- [ ] **Step 1: Create the isolated worktree and failing count test**

```bash
cd /root/composable-slm-kit
git fetch origin
git worktree add .worktrees/jepa-encoder -b feat/jepa-encoder origin/main
cd .worktrees/jepa-encoder
mkdir -p implementations/jepa-encoder/tests
cat > implementations/jepa-encoder/tests/config.rs <<'RS'
use jepa_encoder::Config;

#[test]
fn canonical_counts_and_overrides_are_exact() {
    let config = Config::canonical();
    assert_eq!(config.vocab_size, 260);
    assert_eq!(config.max_text_bytes, 96);
    assert_eq!(config.embedding_dim, 8);
    assert_eq!(config.batch_size, 4);
    assert_eq!(config.optimizer_steps, 32);
    assert_eq!(config.seed, 13);
    assert_eq!(config.learning_rate, 0.003);
    assert_eq!(config.ema, 0.99);
    assert_eq!(config.gradient_clip, 1.0);
    assert_eq!(config.parameter_counts(), (6_016, 3_096));
    assert_eq!(config.with_steps(1).unwrap().optimizer_steps, 1);
    assert!(config.with_steps(0).is_err());
}
RS
```

- [ ] **Step 2: Observe red**

Run: `cd /root/composable-slm-kit/.worktrees/jepa-encoder && cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test config`
Expected: FAIL because the manifest does not exist.

- [ ] **Step 3: Add the minimal crate and configuration**

```toml
[package]
name = "jepa-encoder"
version = "0.1.0"
edition = "2024"
publish = false

[[bin]]
name = "jepa-encoder"
path = "src/main.rs"

[dependencies]
candle-core = { version = "=0.11.1", default-features = false }
safetensors = "=0.8.0"
serde = { version = "1", features = ["derive"] }
serde_json = { version = "1", features = ["arbitrary_precision"] }
sha2 = "0.10.9"

[profile.release]
lto = "thin"
codegen-units = 1
strip = true
```

```rust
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
        Self { vocab_size: 260, max_text_bytes: 96, embedding_dim: 8,
            batch_size: 4, optimizer_steps: 32, seed: 13,
            learning_rate: 0.003, ema: 0.99, gradient_clip: 1.0 }
    }
    pub fn with_steps(mut self, steps: usize) -> crate::Result<Self> {
        if steps == 0 { return Err(crate::Error::new("steps must be a positive integer")); }
        self.optimizer_steps = steps;
        self.validate()?;
        Ok(self)
    }
    pub fn validate(&self) -> crate::Result<()> {
        if self.vocab_size != 260 || self.max_text_bytes != 96 || self.embedding_dim != 8
            || self.batch_size != 4 || self.seed != 13 || self.learning_rate != 0.003
            || self.ema != 0.99 || self.gradient_clip != 1.0 || self.optimizer_steps == 0 {
            return Err(crate::Error::new("invalid canonical JEPA configuration"));
        }
        Ok(())
    }
    pub const fn parameter_counts(&self) -> (usize, usize) {
        let encoder = self.vocab_size * self.embedding_dim
            + self.max_text_bytes * self.embedding_dim
            + self.embedding_dim * self.embedding_dim + self.embedding_dim;
        let predictor = (self.embedding_dim + 4) * self.embedding_dim + self.embedding_dim
            + self.embedding_dim * self.embedding_dim + self.embedding_dim;
        (2 * encoder + predictor, encoder + predictor)
    }
}
```

Use this complete initial `lib.rs` error surface, adding `pub mod config; pub use config::Config;`:

```rust
#[derive(Debug)]
pub struct Error(String);
impl Error { pub fn new(message: impl Into<String>) -> Self { Self(message.into()) } }
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for Error {}
impl From<candle_core::Error> for Error { fn from(e: candle_core::Error) -> Self { Self(e.to_string()) } }
impl From<serde_json::Error> for Error { fn from(e: serde_json::Error) -> Self { Self(e.to_string()) } }
impl From<std::io::Error> for Error { fn from(e: std::io::Error) -> Self { Self(e.to_string()) } }
pub type Result<T> = std::result::Result<T, Error>;
```

The initial `src/main.rs` is `fn main() {}` solely so the library count test compiles; Task 14 replaces it. Ignore `/implementations/jepa-encoder/target/` plus `/implementations/jepa-encoder/out/`. Do not suppress Clippy warnings.

- [ ] **Step 4: Fetch once, lock, and observe green**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder/implementations/jepa-encoder
cargo generate-lockfile
cargo fetch --locked
CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline --test config -- --test-threads=1
python3 -c 'import tomllib; d=tomllib.load(open("Cargo.toml","rb")); assert len(d["dependencies"]) == 5; print(sorted(d["dependencies"]))'
```
Expected: count test PASS; dependency list is exactly `candle-core`, `safetensors`, `serde`, `serde_json`, `sha2`.

- [ ] **Step 5: Commit**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder
git add .gitignore implementations/jepa-encoder
git commit -m "feat: scaffold canonical JEPA encoder crate"
```

### Task 2: Identity byte tokenizer and UTF-8 byte spans

**Files:**
- Create: `implementations/jepa-encoder/src/data.rs`, `implementations/jepa-encoder/src/data/tests.rs`

**Interfaces:** Produces `ByteTokenizer::{encode,fingerprint,vocab_size}`, `Span { start, end }`, and `Span::new(text, start, end) -> Result<Span>`.

- [ ] **Step 1: Write failing tokenizer/span tests**

```rust
#[test]
fn tokenizer_is_versioned_identity_without_markers() {
    let tokenizer = ByteTokenizer::new();
    assert_eq!(tokenizer.encode("Aé"), vec![65, 195, 169]);
    assert_eq!(tokenizer.vocab_size(), 260);
    assert_eq!(tokenizer.fingerprint(), "9828b0dca92105e5a72ebf383c3d9c14c43cb89345841f7f4fea5adb12495e40");
}

#[test]
fn spans_are_ordered_bounded_nonempty_utf8_byte_ranges() {
    assert_eq!(Span::new("aé", 1, 3).unwrap(), Span { start: 1, end: 3 });
    for (start, end) in [(0, 0), (2, 1), (0, 4), (1, 3)] {
        assert!(Span::new("aé", start, end).is_err(), "{start}..{end}");
    }
    assert!(Span::new(&"x".repeat(97), 0, 97).is_err());
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml data::tests -- --test-threads=1`
Expected: FAIL with unresolved `data` module/types.

- [ ] **Step 3: Implement exact validation and fingerprint material**

```rust
impl Span {
    pub fn new(text: &str, start: usize, end: usize) -> Result<Self> {
        if text.is_empty() || text.len() > 96 { return Err(Error::new("text must contain 1 to 96 UTF-8 bytes")); }
        if start >= end || end > text.len() { return Err(Error::new("span must be nonempty, ordered, and in bounds")); }
        if !text.is_char_boundary(start) || !text.is_char_boundary(end) {
            return Err(Error::new("span offsets must lie on UTF-8 codepoint boundaries"));
        }
        Ok(Self { start, end })
    }
}

impl ByteTokenizer {
    pub fn encode(&self, text: &str) -> Vec<u32> { text.bytes().map(u32::from).collect() }
    pub const fn vocab_size(&self) -> usize { 260 }
    pub fn fingerprint(&self) -> String {
        format!("{:x}", Sha256::digest(b"composable-slm-kit/byte-tokenizer/v1\0vocab=260\0max_bytes=96\0ids=identity;reserved=256..259"))
    }
}
```

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml data::tests --locked --offline -- --test-threads=1`
Expected: both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/data.rs implementations/jepa-encoder/src/data/tests.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: add versioned byte spans and tokenizer"
```

### Task 3: Strict fixtures, original data, and holdout partitions

**Files:**
- Create: `implementations/jepa-encoder/data/{jepa.jsonl,retrieval.jsonl,PROVENANCE.md}`
- Modify: `implementations/jepa-encoder/src/{data.rs,data/tests.rs}`

**Interfaces:** Produces strict serde records with `deny_unknown_fields`, `Split`, `RetrievalSplit`, `load_jepa`, `load_retrieval`, `validate_partitions`, `load_bundled`, and `Compatibility { tokenizer_fingerprint, fixture_sha256 }`.

- [ ] **Step 1: Write failing malformed-input and partition tests**

```rust
#[test]
fn malformed_records_have_file_line_without_record_echo() {
    let secret = "do-not-echo-this-record";
    let error = parse_jepa_line(Path::new("fixture.jsonl"), 7,
        &format!("{{\"text\":\"{secret}\",\"context_spans\":[],\"target_spans\":[],\"split\":\"train\",\"extra\":1}}"))
        .unwrap_err().to_string();
    assert!(error.contains("fixture.jsonl:7"));
    assert!(error.contains("unknown field"));
    assert!(!error.contains(secret));
}

#[test]
fn spans_overlap_and_retrieval_holdout_are_enforced() {
    let overlap = r#"{"text":"abcd","context_spans":[[0,2]],"target_spans":[[1,3]],"split":"train"}"#;
    assert!(parse_jepa_line(Path::new("x.jsonl"), 1, overlap).is_err());
    let train = JepaRecord { text: "abcd".into(), context_spans: vec![Span { start: 0, end: 1 }],
        target_spans: vec![Span { start: 2, end: 3 }], split: Split::Train };
    let query = RetrievalRecord { text: "abcd".into(), span: Span { start: 0, end: 1 },
        label: "warm".into(), split: RetrievalSplit::Query };
    let retrieval = vec![
        retrieval_record("berry", "warm", RetrievalSplit::Support),
        retrieval_record("sky", "cool", RetrievalSplit::Support),
        query,
        retrieval_record("ocean", "cool", RetrievalSplit::Query),
    ];
    assert!(validate_partitions(&[train], &retrieval).is_err());
}
```

Add this concrete malformed-input table and retrieval validation:

```rust
#[test]
fn malformed_json_contracts_are_rejected() {
    let path = Path::new("fixture.jsonl");
    let jepa_cases = [
        r#"{"text":"","context_spans":[[0,1]],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[[0,1]],"target_spans":[],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[[0,1]],"target_spans":[[1,2]],"split":"test"}"#,
    ];
    for json in jepa_cases { assert!(parse_jepa_line(path, 2, json).is_err(), "{json}"); }
    let empty_label = r#"{"text":"ab","span":[0,1],"label":"","split":"support"}"#;
    assert!(parse_retrieval_line(path, 3, empty_label).is_err());

    let support = vec![
        retrieval_record("a", "warm", RetrievalSplit::Support),
        retrieval_record("b", "cool", RetrievalSplit::Support),
    ];
    let query = vec![
        retrieval_record("c", "warm", RetrievalSplit::Query),
        retrieval_record("d", "cool", RetrievalSplit::Query),
    ];
    validate_partitions(&[], &[support.clone(), query.clone()].concat()).unwrap();
    let mut unknown = query.clone(); unknown[0].label = "other".into();
    assert!(validate_partitions(&[], &[support.clone(), unknown].concat()).is_err());
    assert!(validate_partitions(&[], &[support[..1].to_vec(), query[..1].to_vec()].concat()).is_err());
}
```

`retrieval_record(text, label, split)` constructs a one-byte span `0..1` with the supplied owned strings. `validate_partitions` checks both support and query nonempty/two-label rules, query labels subset, and query holdout identity.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml data::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing strict loaders and partition validation.

- [ ] **Step 3: Add strict loaders and these exact original fixtures**

Every JSONL line below is complete content; spans were checked against ASCII byte offsets.

```jsonl
{"text":"The berry is red.","context_spans":[[4,9]],"target_spans":[[13,16]],"split":"train"}
{"text":"The leaf is green.","context_spans":[[4,8]],"target_spans":[[12,17]],"split":"train"}
{"text":"The sky is blue.","context_spans":[[4,7]],"target_spans":[[11,15]],"split":"train"}
{"text":"The sun is yellow.","context_spans":[[4,7]],"target_spans":[[11,17]],"split":"train"}
{"text":"A ripe tomato is red.","context_spans":[[7,13]],"target_spans":[[17,20]],"split":"train"}
{"text":"A fresh leaf is green.","context_spans":[[8,12]],"target_spans":[[16,21]],"split":"train"}
{"text":"A clear sky is blue.","context_spans":[[8,11]],"target_spans":[[15,19]],"split":"train"}
{"text":"Red and blue make purple.","context_spans":[[0,3],[8,12]],"target_spans":[[18,24]],"split":"train"}
{"text":"The cherry is red.","context_spans":[[4,10]],"target_spans":[[14,17]],"split":"holdout"}
{"text":"The grass is green.","context_spans":[[4,9]],"target_spans":[[13,18]],"split":"holdout"}
{"text":"The ocean is blue.","context_spans":[[4,9]],"target_spans":[[13,17]],"split":"holdout"}
{"text":"The corn is yellow.","context_spans":[[4,8]],"target_spans":[[12,18]],"split":"holdout"}
```

```jsonl
{"text":"Berry pigment is warm.","span":[0,5],"label":"warm","split":"support"}
{"text":"Sun pigment is warm.","span":[0,3],"label":"warm","split":"support"}
{"text":"Leaf pigment is cool.","span":[0,4],"label":"cool","split":"support"}
{"text":"Sky pigment is cool.","span":[0,3],"label":"cool","split":"support"}
{"text":"Tomato pigment is warm.","span":[0,6],"label":"warm","split":"query"}
{"text":"Cherry pigment is warm.","span":[0,6],"label":"warm","split":"query"}
{"text":"Grass pigment is cool.","span":[0,5],"label":"cool","split":"query"}
{"text":"Ocean pigment is cool.","span":[0,5],"label":"cool","split":"query"}
```

`PROVENANCE.md` must state verbatim that these are original 2026-12-29 toy texts, CC0 1.0 dedicated, that retrieval is a fixed two-label warm/cool toy task, that queries are held out from JEPA training and retrieval support, and that no quality claim is made. Deserialize spans as two-element arrays, reject blank lines and unknown fields, hash raw file bytes, require both JEPA splits, and reject exact query `(text, span)` duplicates in training or support.

- [ ] **Step 4: Observe green and inspect fixture semantics**

```bash
cargo test --manifest-path implementations/jepa-encoder/Cargo.toml data::tests --locked --offline -- --test-threads=1
python3 - <<'PY'
import json
from pathlib import Path
root = Path('implementations/jepa-encoder/data')
rows = [json.loads(x) for x in (root/'jepa.jsonl').read_text().splitlines()]
assert len(rows) == 12
assert sum(r['split'] == 'train' for r in rows) == 8
assert sum(r['split'] == 'holdout' for r in rows) == 4
retrieval = [json.loads(x) for x in (root/'retrieval.jsonl').read_text().splitlines()]
assert len(retrieval) == 8
assert {r['label'] for r in retrieval} == {'warm', 'cool'}
PY
```
Expected: all parser tests PASS; counts print no assertion error.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/data implementations/jepa-encoder/src/data.rs implementations/jepa-encoder/src/data/tests.rs
git commit -m "feat: add strict original JEPA fixtures"
```

### Task 4: Seeded absolute-position encoder

**Files:**
- Create: `implementations/jepa-encoder/src/{model.rs,model/tests.rs}`

**Interfaces:** Produces `OwnedRng`, `Encoder::new(&mut OwnedRng)`, `Encoder::encode(text, span)`, `Encoder::named_parameters()`, and `linear(input, weight, bias)`.

- [ ] **Step 1: Write failing shape/count/position tests**

```rust
#[test]
fn encoder_has_2920_parameters_and_absolute_positions() {
    let mut rng = OwnedRng::new(13);
    let encoder = Encoder::new(&mut rng).unwrap();
    assert_eq!(encoder.named_parameters().values().map(|v| v.elem_count()).sum::<usize>(), 2_920);
    let first = encoder.encode("aa", Span::new("aa", 0, 1).unwrap()).unwrap().to_vec1::<f32>().unwrap();
    let second = encoder.encode("aa", Span::new("aa", 1, 2).unwrap()).unwrap().to_vec1::<f32>().unwrap();
    assert_ne!(first, second, "absolute position must affect identical bytes");
}

#[test]
fn seeded_initialization_is_owned_and_repeatable() {
    let a = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    let b = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    for (name, parameter) in a.named_parameters() {
        assert_eq!(parameter.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.named_parameters()[&name].flatten_all().unwrap().to_vec1::<f32>().unwrap());
    }
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml model::tests --locked --offline -- --test-threads=1`
Expected: FAIL because `model` and encoder types are absent.

- [ ] **Step 3: Implement deterministic initialization and mean pooling**

Use the flagship's SplitMix64 `next_u64` and uniform fan-in initialization, not thread RNG. Store `token_embedding (260,8)`, `position_embedding (96,8)`, `projection_weight (8,8)`, and `projection_bias (8)` as `Var`. Build U32 byte and absolute-position IDs, embedding-sum them, divide by span byte length, apply biased matrix projection, then `tanh`.

```rust
fn linear(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let input_size = input.elem_count();
    let output_size = weight.dim(0)?;
    let product = input.reshape((1, input_size))?.matmul(&weight.t()?)?;
    Ok(product.broadcast_add(bias)?.reshape(output_size)?)
}

fn pooled(tokens: &Tensor, positions: &Tensor, length: usize) -> Result<Tensor> {
    Ok(((tokens + positions)?.sum(0)? / length as f64)?)
}
```

Return a rank-one eight-element F32 CPU tensor and reject any non-finite output.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml model::tests --locked --offline -- --test-threads=1`
Expected: all encoder tests PASS; parameter count is 2,920.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/model.rs implementations/jepa-encoder/src/model/tests.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: add seeded absolute-position encoder"
```

### Task 5: Conditioned predictor and identical EMA target initialization

**Files:**
- Modify: `implementations/jepa-encoder/src/{model.rs,model/tests.rs}`

**Interfaces:** Produces `Predictor::forward(context, target, context_length)`, `TargetEncoder` plain tensors, `Jepa::{new,named_parameters}`, and `ForwardPass { context, predictions, targets }`.

- [ ] **Step 1: Write failing positional/context/identity tests**

```rust
#[test]
fn target_position_and_context_change_predictions() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let context = Tensor::from_vec(vec![0.1; 8], 8, &Device::Cpu).unwrap();
    let other = Tensor::from_vec(vec![0.2; 8], 8, &Device::Cpu).unwrap();
    let first = model.predictor.forward(&context, Span { start: 2, end: 5 }, 4).unwrap();
    let shifted = model.predictor.forward(&context, Span { start: 4, end: 7 }, 4).unwrap();
    let changed = model.predictor.forward(&other, Span { start: 2, end: 5 }, 4).unwrap();
    assert_ne!(first.to_vec1::<f32>().unwrap(), shifted.to_vec1::<f32>().unwrap());
    assert_ne!(first.to_vec1::<f32>().unwrap(), changed.to_vec1::<f32>().unwrap());
}

#[test]
fn target_starts_identical_and_combined_counts_are_exact() {
    let model = Jepa::new(Config::canonical()).unwrap();
    assert_eq!(model.named_parameters().values().map(|v| v.elem_count()).sum::<usize>(), 3_096);
    for (name, target) in model.target.named_tensors() {
        let context_name = name.strip_prefix("target.").unwrap();
        assert_eq!(target.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            model.context.named_parameters()[context_name].as_tensor().flatten_all().unwrap().to_vec1::<f32>().unwrap());
    }
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml model::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing predictor/JEPA/target types.

- [ ] **Step 3: Implement exact 12-to-8-to-8 conditioning**

```rust
pub fn forward(&self, context: &Tensor, target: Span, context_length: usize) -> Result<Tensor> {
    let scale = 96.0f32;
    let features = vec![target.start as f32 / scale, target.end as f32 / scale,
        (target.end - target.start) as f32 / scale, context_length as f32 / scale];
    let conditioning = Tensor::from_vec(features, 4, &Device::Cpu)?;
    let input = Tensor::cat(&[context, &conditioning], 0)?;
    let hidden = linear(&input, self.hidden_weight.as_tensor(), self.hidden_bias.as_tensor())?.tanh()?;
    let output = linear(&hidden, self.output_weight.as_tensor(), self.output_bias.as_tensor())?;
    ensure_finite(&output, "prediction")?;
    Ok(output)
}
```

`Jepa::new` initializes context and predictor from one owned RNG stream, then clones detached context tensors into target without consuming more randomness. `forward_record` averages per-context-span embeddings, sums context lengths, encodes each target with target tensors, calls `detach()` before storing targets, and predicts each requested target. Only eight context/predictor names prefixed `context.`/`predictor.` appear in `named_parameters`; target names never do.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml model::tests --locked --offline -- --test-threads=1`
Expected: all tests PASS; trainable count is 3,096 and combined count remains 6,016.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/model.rs implementations/jepa-encoder/src/model/tests.rs
git commit -m "feat: add conditioned JEPA predictor and target"
```

### Task 6: MSE sign, real gradient descent, and AdamW clipping

**Files:**
- Create: `implementations/jepa-encoder/src/{train.rs,train/tests.rs}`

**Interfaces:** Produces `mse(prediction, detached_target)`, `AdamW::new(&Jepa, learning_rate)`, and `AdamW::step(&Jepa, gradients, clip) -> Result<f64>`.

- [ ] **Step 1: Write failing known-answer and descent tests**

```rust
#[test]
fn mse_has_an_independent_known_answer() {
    let prediction = Tensor::from_vec(vec![1.0f32, -1.0, 2.0], 3, &Device::Cpu).unwrap();
    let target = Tensor::from_vec(vec![0.0f32, 1.0, 4.0], 3, &Device::Cpu).unwrap().detach();
    assert_eq!(mse(&prediction, &target).unwrap().to_scalar::<f32>().unwrap(), 3.0);
}

#[test]
fn real_mse_gradient_step_decreases_objective() {
    let mut model = Jepa::new(Config::canonical()).unwrap();
    let record = JepaRecord { text: "The berry is red.".into(),
        context_spans: vec![Span { start: 4, end: 9 }], target_spans: vec![Span { start: 13, end: 16 }],
        split: Split::Train };
    let initial_pass = model.forward_record(&record).unwrap();
    let initial = mse(&initial_pass.predictions[0], &initial_pass.targets[0]).unwrap();
    let before = initial.to_scalar::<f32>().unwrap();
    let backward = initial.backward().unwrap();
    let gradients = model.named_parameters().into_iter().map(|(name, parameter)| {
        (name, backward.get(parameter.as_tensor()).unwrap().detach())
    }).collect();
    let mut optimizer = AdamW::new(&model, 0.003).unwrap();
    optimizer.step(&model, &gradients, 1.0).unwrap();
    let updated = model.forward_record(&record).unwrap();
    let after = mse(&updated.predictions[0], &updated.targets[0]).unwrap().to_scalar::<f32>().unwrap();
    assert!(after < before, "MSE must descend: before={before}, after={after}");
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing `train` module/MSE/optimizer.

- [ ] **Step 3: Implement positive MSE and real AdamW**

```rust
pub fn mse(prediction: &Tensor, detached_target: &Tensor) -> Result<Tensor> {
    if prediction.dims() != detached_target.dims() || prediction.dtype() != DType::F32 {
        return Err(Error::new("MSE operands must have identical F32 shapes"));
    }
    Ok(prediction.sub(detached_target)?.sqr()?.mean_all()?)
}
```

Implement first/second moments in `BTreeMap<String, Vec<f32>>`, global norm over every trainable gradient, scale `1.0` at or below clip and `clip / (norm + 1e-6)` above it, bias corrections, epsilon `1e-8`, and decoupled weight decay `0.01`. Set updated values back through each `Var`; never create target moments.

```rust
let update = first_hat / (second_hat.sqrt() + self.epsilon)
    + self.weight_decay * f64::from(values[index]);
values[index] = (f64::from(values[index]) - self.learning_rate * update) as f32;
```

Add this concrete global-clip test and expose `global_norm_and_scale` only within the crate:

```rust
#[test]
fn global_gradient_clip_has_known_answer() {
    let gradients = BTreeMap::from([("context.projection_bias".into(),
        Tensor::from_vec(vec![3.0f32, 4.0], 2, &Device::Cpu).unwrap())]);
    let (norm, scale) = global_norm_and_scale(&gradients, 1.0).unwrap();
    assert_eq!(norm, 5.0);
    assert!((scale - 1.0 / (5.0 + 1e-6) as f32).abs() < 1e-8);
}
```

`global_norm_and_scale(gradients: &BTreeMap<String, Tensor>, clip: f64) -> Result<(f64, f32)>` sums all squared values in F64 and rejects non-finite norms.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests --locked --offline -- --test-threads=1`
Expected: known MSE `3.0`, clipping answers, and strict objective decrease PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/train.rs implementations/jepa-encoder/src/train/tests.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: add JEPA MSE and clipped AdamW"
```

### Task 7: Stop-gradient target and post-step EMA boundaries

**Files:**
- Modify: `implementations/jepa-encoder/src/{train.rs,train/tests.rs,model.rs}`

**Interfaces:** Produces `update_target(context, target, ema) -> Result<()>`; training calls it only after `AdamW::step`.

- [ ] **Step 1: Write failing no-gradient and EMA endpoint tests**

```rust
#[test]
fn target_has_no_gradient_and_ema_endpoints_are_exact() {
    for ema in [1.0, 0.0] {
        let mut model = Jepa::new(Config::canonical()).unwrap();
        let record = train_record();
        let pass = model.forward_record(&record).unwrap();
        let loss = mse(&pass.predictions[0], &pass.targets[0]).unwrap();
        let backward = loss.backward().unwrap();
        for tensor in model.target.named_tensors().values() {
            assert!(backward.get(tensor).is_none(), "target received a gradient");
        }
        let before = tensor_map(&model.target);
        let gradients = trainable_gradients(&model, &backward);
        AdamW::new(&model, 0.003).unwrap().step(&model, &gradients, 1.0).unwrap();
        update_target(&model.context, &mut model.target, ema).unwrap();
        for (name, target) in model.target.named_tensors() {
            let context_name = name.strip_prefix("target.").unwrap();
            let old = &before[&name];
            let context = model.context.named_parameters()[context_name].as_tensor();
            let expected = if ema == 1.0 { old } else { context };
            assert_eq!(target.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap());
        }
    }
}
```

Define the helpers exactly as follows:

```rust
fn train_record() -> JepaRecord {
    JepaRecord { text: "The berry is red.".into(),
        context_spans: vec![Span { start: 4, end: 9 }],
        target_spans: vec![Span { start: 13, end: 16 }], split: Split::Train }
}
fn tensor_map(target: &TargetEncoder) -> BTreeMap<String, Tensor> { target.named_tensors() }
fn trainable_gradients(model: &Jepa, backward: &GradStore) -> BTreeMap<String, Tensor> {
    model.named_parameters().into_iter().map(|(name, parameter)| {
        (name, backward.get(parameter.as_tensor()).unwrap().detach())
    }).collect()
}
```

Import `candle_core::backprop::GradStore`, which is the verified Candle 0.11.1 return type of `Tensor::backward()`. Do not introduce a gradient-free fake optimizer.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests::target_has_no_gradient --locked --offline -- --test-threads=1`
Expected: FAIL because `update_target` is absent.

- [ ] **Step 3: Implement detached EMA replacement**

```rust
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
```

Target storage remains `BTreeMap<String, Tensor>`; no `Var`, backward graph, optimizer moment, or gradient lookup is introduced.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests --locked --offline -- --test-threads=1`
Expected: no target gradients; EMA 1.0 exact old values; EMA 0.0 exact post-step context values.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/train.rs implementations/jepa-encoder/src/train/tests.rs implementations/jepa-encoder/src/model.rs
git commit -m "feat: enforce stop-gradient EMA target updates"
```

### Task 8: Deterministic 32-step training and finite guards

**Files:**
- Modify: `implementations/jepa-encoder/src/{train.rs,train/tests.rs}`

**Interfaces:** Produces `LossRecord { step, loss, gradient_norm }`, target-weighted `batch_loss`, and `train`; only `Split::Train` records are consumed.

- [ ] **Step 1: Write failing order/weighting/holdout/finite tests**

```rust
#[test]
fn holdout_bytes_cannot_change_training() {
    let mut records = bundled_jepa();
    let config = Config::canonical().with_steps(2).unwrap();
    let mut first = Jepa::new(config).unwrap();
    let baseline = train(&mut first, &records, config).unwrap();
    records.last_mut().unwrap().text = "A wholly changed holdout record.".into();
    records.last_mut().unwrap().context_spans = vec![Span { start: 2, end: 8 }];
    records.last_mut().unwrap().target_spans = vec![Span { start: 13, end: 19 }];
    let mut second = Jepa::new(config).unwrap();
    let changed = train(&mut second, &records, config).unwrap();
    assert_eq!(baseline, changed);
}

#[test]
fn canonical_training_has_32_finite_ordered_records() {
    let mut model = Jepa::new(Config::canonical()).unwrap();
    let losses = train(&mut model, &bundled_jepa(), Config::canonical()).unwrap();
    assert_eq!(losses.len(), 32);
    assert_eq!(losses.first().unwrap().step, 1);
    assert_eq!(losses.last().unwrap().step, 32);
    assert!(losses.iter().all(|x| x.loss.is_finite() && x.loss >= 0.0 && x.gradient_norm.is_finite()));
}
```

Add these two concrete contracts:

```rust
#[test]
fn batch_loss_means_targets_not_records() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let first = JepaRecord { text: "Red and blue make purple.".into(),
        context_spans: vec![Span { start: 0, end: 3 }, Span { start: 8, end: 12 }],
        target_spans: vec![Span { start: 13, end: 17 }, Span { start: 18, end: 24 }], split: Split::Train };
    let second = train_record();
    let pass_a = model.forward_record(&first).unwrap();
    let pass_b = model.forward_record(&second).unwrap();
    let mut expected = 0.0;
    for pass in [&pass_a, &pass_b] {
        for (prediction, target) in pass.predictions.iter().zip(&pass.targets) {
            expected += mse(prediction, target).unwrap().to_scalar::<f32>().unwrap();
        }
    }
    expected /= 3.0;
    let actual = batch_loss(&model, &[first, second]).unwrap().to_scalar::<f32>().unwrap();
    assert!((actual - expected).abs() < 1e-7);
}

#[test]
fn nan_parameter_is_a_training_error() {
    let config = Config::canonical().with_steps(1).unwrap();
    let mut model = Jepa::new(config).unwrap();
    let parameter = model.context.named_parameters().remove("token_embedding").unwrap();
    parameter.set(&Tensor::from_vec(vec![f32::NAN; parameter.elem_count()],
        parameter.shape().clone(), &Device::Cpu).unwrap()).unwrap();
    assert!(train(&mut model, &bundled_jepa(), config).unwrap_err().to_string().contains("non-finite"));
}
```

The first record targets `make` and `purple`, both disjoint from both context spans; its two targets plus the second record's one target prove target weighting.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing training loop and loss records.

- [ ] **Step 3: Implement deterministic target-mean batches**

```rust
pub fn batch_loss(model: &Jepa, batch: &[JepaRecord]) -> Result<Tensor> {
    let mut losses = Vec::new();
    for record in batch {
        let pass = model.forward_record(record)?;
        for (prediction, target) in pass.predictions.iter().zip(&pass.targets) {
            losses.push(mse(prediction, target)?);
        }
    }
    if losses.is_empty() { return Err(Error::new("batch contains no target spans")); }
    Ok(Tensor::stack(&losses, 0)?.mean_all()?)
}
```

Use an owned seed-derived Fisher–Yates order each epoch, draw batches of four with a final partial batch only if needed, call backward once per batch, check every loss/gradient/parameter, clip/update once, then EMA-update once. Increment the recorded step after EMA. Do not shuffle holdout or query rows, write optimizer state, or add resume logic.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml train::tests --locked --offline -- --test-threads=1`
Expected: 32 finite records, holdout independence, target weighting, and non-finite rejection PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/train.rs implementations/jepa-encoder/src/train/tests.rs
git commit -m "feat: add deterministic finite JEPA training"
```

### Task 9: Collapse diagnostics and predeclared gates

**Files:**
- Create: `implementations/jepa-encoder/src/{evaluate.rs,evaluate/tests.rs}`

**Interfaces:** Produces `FamilyDiagnostics`, `diagnose(&[Vec<f32>])`, and holdout collection for `context`, `target`, and `predicted` families.

- [ ] **Step 1: Write failing known collapse fixtures**

```rust
#[test]
fn nonzero_diverse_embeddings_pass_and_degenerate_families_fail() {
    let pass = diagnose(&[vec![1.0, 2.0], vec![3.0, 5.0]]).unwrap();
    assert_eq!(pass.variance_per_dimension, vec![1.0, 2.25]);
    assert!(pass.mean_variance > 1e-6 && pass.mean_l2_norm > 1e-3);
    assert_eq!(pass.unique_count, 2);
    assert!(pass.passes());

    let constant = diagnose(&[vec![1.0, 1.0], vec![1.0, 1.0]]).unwrap();
    assert_eq!(constant.mean_variance, 0.0);
    assert_eq!(constant.unique_count, 1);
    assert!(!constant.passes());
    let zero = diagnose(&[vec![0.0, 0.0], vec![0.0, 0.0]]).unwrap();
    assert_eq!(zero.mean_l2_norm, 0.0);
    assert!(!zero.passes());
    let nonfinite = diagnose(&[vec![f32::NAN, 0.0], vec![1.0, 2.0]]).unwrap();
    assert!(!nonfinite.finite && !nonfinite.passes());
}
```

Add this exact rounding assertion:

```rust
let rounded = diagnose(&[vec![0.0], vec![0.0000001]]).unwrap();
assert_eq!(rounded.unique_count, 1);
assert!(!rounded.passes());
```


- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml evaluate::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing diagnostics module.

- [ ] **Step 3: Implement population statistics, norms, uniqueness, and gates**

```rust
let mean = values.iter().map(|row| f64::from(row[dimension])).sum::<f64>() / count as f64;
let variance = values.iter().map(|row| {
    let delta = f64::from(row[dimension]) - mean;
    delta * delta
}).sum::<f64>() / count as f64;
let unique = values.iter().map(|row| {
    row.iter().map(|value| format!("{value:.6}")).collect::<Vec<_>>().join(",")
}).collect::<BTreeSet<_>>().len();
```

Record per-dimension variance, mean/min variance, mean/min L2 norm, finite status, and unique count. A non-finite family has `finite=false` and fails before any report serialization; workflow converts it to an error. Gates use strict `>` for variance/norm and `>=2` uniqueness. For every holdout target, append the record's pooled context once, its detached target once, and its prediction once.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml evaluate::tests --locked --offline -- --test-threads=1`
Expected: known variances, six-decimal uniqueness, constant/zero/non-finite failures PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/evaluate.rs implementations/jepa-encoder/src/evaluate/tests.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: add held-out JEPA collapse gates"
```

### Task 10: Frozen retrieval, tie order, and baselines

**Files:**
- Modify: `implementations/jepa-encoder/src/{evaluate.rs,evaluate/tests.rs}`

**Interfaces:** Produces `cosine`, `RetrievalReport`, `evaluate_retrieval`, and `Evaluation` containing trained/random/chance results and acceptance comparison labels.

- [ ] **Step 1: Write failing known-answer retrieval tests**

```rust
#[test]
fn cosine_retrieval_and_ties_use_support_file_order() {
    let support = vec![labeled("first", "x", &[1.0, 0.0]), labeled("second", "y", &[0.0, 1.0])];
    let query = vec![0.9f32, 0.1];
    assert_eq!(nearest(&support, &query).unwrap().label, "x");
    assert_eq!(nearest(&support, &[1.0, 1.0]).unwrap().id, "first");
    assert!((cosine(&[1.0, 0.0], &[1.0, 1.0]).unwrap() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
}

#[test]
fn baselines_and_acceptance_preserve_equality() {
    let report = acceptance(0.5, 0.5, 0.5);
    assert!(report.accepted);
    assert_eq!(report.trained_vs_random, "equal");
    assert_eq!(report.trained_vs_chance, "equal");
    assert!(!acceptance(0.25, 0.5, 0.5).accepted);
}
```

Construct retrieval fixtures and edge assertions explicitly:

```rust
fn labeled(id: &str, label: &str, embedding: &[f32]) -> LabeledEmbedding {
    LabeledEmbedding { id: id.into(), label: label.into(), embedding: embedding.to_vec() }
}

#[test]
fn zero_norm_and_chance_are_deterministic() {
    assert!(cosine(&[0.0, 0.0], &[1.0, 0.0]).is_err());
    assert_eq!(chance_accuracy(&bundled_retrieval()).unwrap(), 0.5);
    assert!(validate_partitions(&[], &bundled_retrieval()).is_ok());
}
```

`chance_accuracy(records: &[RetrievalRecord]) -> Result<f64>` counts distinct support labels. Unknown-label rejection is executed by Task 3's `unknown` query mutation.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml evaluate::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing retrieval functions.

- [ ] **Step 3: Implement frozen mean-pooled cosine retrieval**

```rust
pub fn nearest<'a>(support: &'a [LabeledEmbedding], query: &[f32]) -> Result<&'a LabeledEmbedding> {
    let mut best: Option<(&LabeledEmbedding, f32)> = None;
    for candidate in support {
        let score = cosine(&candidate.embedding, query)?;
        if best.as_ref().is_none_or(|(_, current)| score > *current) {
            best = Some((candidate, score));
        }
    }
    Ok(best.ok_or_else(|| Error::new("retrieval support is empty"))?.0)
}
```

Do not replace on equality. Mean-pool each explicit retrieval span with the frozen context encoder, never train on support/query, report query/correct counts and top-1 accuracy, and compute chance as `1.0 / distinct_support_labels`. Evaluate the untouched seed-13 initial context before any step and the trained context with identical row order. Acceptance is `trained >= random && trained >= chance`; textual comparisons are `equal`, `higher`, or `lower`, never “improved” on equality.

- [ ] **Step 4: Observe green and run bundled protocol test**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml evaluate::tests --locked --offline -- --test-threads=1`
Expected: known cosine, first-support tie, chance `0.5`, equality, and partition rejection PASS. If bundled trained acceptance fails, leave status planned and correct fixture/model mechanics under review without weakening the gate.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/evaluate.rs implementations/jepa-encoder/src/evaluate/tests.rs
git commit -m "feat: add frozen retrieval baselines"
```

### Task 11: Canonical atomic artifacts and exact save/reload

**Files:**
- Create: `implementations/jepa-encoder/src/{artifact.rs,artifact/tests.rs}`, `implementations/jepa-encoder/tests/common/mod.rs`

**Interfaces:** Produces `CheckpointMetadata`, `Checkpoint`, `canonical_json_bytes`, `write_json_atomic`, `sha256_file`, `save_checkpoint`, and `load_checkpoint`.

- [ ] **Step 1: Write failing exact round-trip and atomic-fault tests**

```rust
#[test]
fn checkpoint_round_trip_preserves_every_tensor_and_metadata() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let compatibility = bundled_compatibility();
    let metadata = CheckpointMetadata::new(model.config, &compatibility, 32).unwrap();
    let directory = TempDir::new();
    let path = directory.join("jepa.safetensors");
    save_checkpoint(&path, &model, &metadata).unwrap();
    let loaded = load_checkpoint(&path, &compatibility).unwrap();
    assert_eq!(loaded.metadata, metadata);
    for (name, tensor) in loaded.tensors {
        assert_eq!(tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            model.all_tensors()[&name].flatten_all().unwrap().to_vec1::<f32>().unwrap());
    }
}
```

Inject write, sync, and rename failures into an internal `atomic_write_with`; assert old destination bytes remain and `.tmp` is removed. Include `TempDir` with an owned unique path and `Drop` cleanup in `tests/common/mod.rs`, plus tensor comparison helpers used by integration tests.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml artifact::tests --locked --offline -- --test-threads=1`
Expected: FAIL for missing artifact module.

- [ ] **Step 3: Implement strict metadata, 12 tensors, and atomic destination writes**

```rust
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointMetadata {
    pub schema_version: u32,
    pub artifact_kind: String,
    pub config: Config,
    pub tokenizer_fingerprint: String,
    pub fixture_sha256: BTreeMap<String, String>,
    pub seed: u64,
    pub ema: f64,
    pub optimizer_step: usize,
    pub implementation: String,
    pub parent_sha256: Option<String>,
}
```

Require schema `1`, kind `jepa-checkpoint`, implementation `composable-slm-kit/jepa-encoder`, seed `13`, EMA `0.99`, null parent, lowercase 64-character digests, exact fixture keys `jepa`/`retrieval`, and the current compatibility values. Serialize exactly four context, four predictor, and four target F32 tensors under those prefixes, with one SafeTensors metadata key `jepa`. Do not persist optimizer moments or timestamps. Canonical JSON recursively sorts object keys, rejects non-finite numbers, uses compact UTF-8, and atomic JSON appends one LF. Atomic writes use `create_new` temporary files in the destination, `sync_all`, rename, best-effort directory sync, and temporary cleanup on error.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml artifact::tests --locked --offline -- --test-threads=1`
Expected: exact state/metadata round-trip and all three atomic fault paths PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/artifact.rs implementations/jepa-encoder/src/artifact/tests.rs implementations/jepa-encoder/tests/common/mod.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: add strict atomic JEPA checkpoints"
```

### Task 12: Strict corruption, tensor, tokenizer, and fixture rejection

**Files:**
- Create: `implementations/jepa-encoder/tests/artifacts.rs`
- Modify: `implementations/jepa-encoder/src/{artifact.rs,artifact/tests.rs}`, `implementations/jepa-encoder/tests/common/mod.rs`

**Interfaces:** `load_checkpoint` rejects all incompatible bytes before model use; test helper `rewrite_checkpoint(path, mutate_metadata, mutate_tensors)` produces real mutated SafeTensors files.

- [ ] **Step 1: Write failing strict-loader integration cases**

```rust
#[test]
fn unknown_metadata_and_tensor_names_are_rejected() {
    let directory = TempDir::new();
    let mut unknown = valid_checkpoint(directory.join("unknown.safetensors"));
    rewrite_checkpoint(&mut unknown, |metadata| metadata["unexpected"] = json!(1), |tensors| tensors);
    assert!(load_checkpoint(&unknown, &bundled_compatibility()).unwrap_err().to_string().contains("unknown field"));

    let mut renamed = valid_checkpoint(directory.join("renamed.safetensors"));
    rewrite_checkpoint(&mut renamed, |_| {}, |tensors| {
        let tensor = tensors.remove("context.projection_bias").unwrap();
        tensors.insert("context.unexpected".into(), tensor);
    });
    assert!(load_checkpoint(&renamed, &bundled_compatibility()).is_err());
}
```

Use these real-file mutation tables; every noncapturing closure has the shown function-pointer type:

```rust
#[test]
fn strict_metadata_mutations_are_rejected() {
    let directory = TempDir::new();
    let valid = valid_checkpoint(directory.join("valid.safetensors"));
    let cases: Vec<(&str, fn(&mut Value))> = vec![
        ("schema", |m| m["schema_version"] = json!(2)),
        ("kind", |m| m["artifact_kind"] = json!("other")),
        ("dimension", |m| m["config"]["embedding_dim"] = json!(9)),
        ("digest", |m| m["fixture_sha256"]["jepa"] = json!("bad")),
        ("parent", |m| m["parent_sha256"] = json!("0".repeat(64))),
        ("tokenizer", |m| m["tokenizer_fingerprint"] = json!("0".repeat(64))),
        ("jepa fixture", |m| m["fixture_sha256"]["jepa"] = json!("0".repeat(64))),
        ("retrieval fixture", |m| m["fixture_sha256"]["retrieval"] = json!("0".repeat(64))),
    ];
    for (name, mutate) in cases {
        let mut path = valid_checkpoint(directory.join(format!("metadata-{name}.safetensors")));
        rewrite_checkpoint(&mut path, mutate, |tensors| tensors);
        assert!(load_checkpoint(&path, &bundled_compatibility()).is_err(), "{name}");
    }
    assert!(load_checkpoint(&valid, &bundled_compatibility()).is_ok());
}

#[test]
fn strict_tensor_mutations_are_rejected() {
    let directory = TempDir::new();
    let valid = valid_checkpoint(directory.join("valid.safetensors"));
    let cases: Vec<(&str, fn(&mut BTreeMap<String, Tensor>))> = vec![
        ("dtype", |t| { let x = t["context.projection_weight"].to_dtype(DType::F64).unwrap(); t.insert("context.projection_weight".into(), x); }),
        ("shape", |t| { t.insert("context.projection_weight".into(), Tensor::zeros((7, 8), DType::F32, &Device::Cpu).unwrap()); }),
        ("missing", |t| { t.remove("context.projection_weight"); }),
        ("extra", |t| { t.insert("extra".into(), Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap()); }),
    ];
    for (name, mutate) in cases {
        let mut path = valid_checkpoint(directory.join(format!("tensor-{name}.safetensors")));
        rewrite_checkpoint(&mut path, |_| {}, mutate);
        assert!(load_checkpoint(&path, &bundled_compatibility()).is_err(), "{name}");
    }
    assert!(load_checkpoint(&valid, &bundled_compatibility()).is_ok());
}
```

Each case must return a concise error and no panic; the valid control still reloads exactly.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test artifacts --locked --offline -- --test-threads=1`
Expected: at least unknown-field/tensor/key/compatibility cases FAIL before loader hardening.

- [ ] **Step 3: Implement exact tensor/schema compatibility checks**

```rust
let expected = model.tensor_shapes();
if tensors.len() != expected.len() { return Err(invalid("checkpoint tensor keys are invalid")); }
for (name, shape) in expected {
    let tensor = tensors.get(&name).ok_or_else(|| invalid(&format!("missing tensor {name}")))?;
    if tensor.dtype() != DType::F32 || tensor.dims() != shape {
        return Err(invalid(&format!("tensor {name} has wrong shape or dtype")));
    }
    ensure_finite(tensor, "checkpoint tensor")?;
}
```

Validate metadata through serde `deny_unknown_fields`, exact scalar/schema/config/digest checks, exact metadata key count, current tokenizer fingerprint, and both current raw-fixture digests. `Checkpoint::model()` initializes with zero seed only as allocation, then sets all 12 loaded tensors; it never silently substitutes missing values.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test artifacts --locked --offline -- --test-threads=1`
Expected: every real corrupted/incompatible checkpoint is rejected; valid control still reloads exactly.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/artifact.rs implementations/jepa-encoder/src/artifact/tests.rs implementations/jepa-encoder/tests
git commit -m "test: reject incompatible JEPA artifacts"
```

### Task 13: Canonical run workflow, evaluation JSON, summary, and reload check

**Files:**
- Create: `implementations/jepa-encoder/src/workflow.rs`
- Modify: `implementations/jepa-encoder/src/lib.rs`

**Interfaces:** Produces `run(output, steps) -> Result<Value>` and deterministic `Evaluation`; artifact filenames are exactly `jepa.safetensors`, `evaluation.json`, and `summary.json`.

- [ ] **Step 1: Write failing direct-workflow contract**

```rust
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
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml workflow --locked --offline -- --test-threads=1`
Expected: FAIL because workflow is absent.

- [ ] **Step 3: Implement ordered run orchestration and deterministic report shape**

```rust
let mut model = Jepa::new(config)?;
let initial = Jepa::new(config)?;
let loss_records = train(&mut model, &jepa, config)?;
let evaluation = evaluate(&model, &initial, &holdout, &retrieval)?;
if !evaluation.retrieval.accepted || !evaluation.collapse.all_pass() {
    return Err(Error::new("JEPA toy acceptance gates failed"));
}
let known = holdout.first().ok_or_else(|| Error::new("holdout is empty"))?;
save_checkpoint(&checkpoint_path, &model, &metadata)?;
write_json_atomic(&evaluation_path, &evaluation.to_json()?)?;
let reloaded = load_checkpoint(&checkpoint_path, &compatibility)?;
let expected = model.context.encode(&known.text, known.context_spans[0])?;
let actual = reloaded.model()?.context.encode(&known.text, known.context_spans[0])?;
assert_max_abs(&expected, &actual, 1e-6)?;
```

Use this concrete workflow helper so the reload check compares every scalar without assuming a rank-one input elsewhere:

```rust
fn assert_max_abs(expected: &Tensor, actual: &Tensor, tolerance: f64) -> Result<()> {
    let maximum = (expected - actual)?.abs()?.max_all()?.to_scalar::<f32>()?;
    if !maximum.is_finite() || f64::from(maximum) > tolerance {
        return Err(Error::new(format!("reloaded embedding differs: max abs {maximum}")));
    }
    Ok(())
}
```

Refuse any existing directory with at least one entry before training; never call `remove_dir_all` or delete user content. Create only missing/empty output. `evaluation.json` contains sorted compact keys for schema/kind/protocol, config, fixture digests, checkpoint digest, all 32 loss records, three collapse families, trained/random/chance retrieval, acceptance/comparison labels, and parameter counts; it contains no wall time or environment. `summary.json` contains config, exact bytes/SHA-256 for checkpoint and evaluation, environment (`cpu`, `f32`, OS/arch/CPU/Candle), `OMP_NUM_THREADS`, measured elapsed seconds, optional `/proc/self/status` VmHWM converted to bytes, and no self-digest. Write checkpoint, evaluation, then summary atomically; print summary only through the CLI.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml workflow --locked --offline -- --test-threads=1`
Expected: all three artifacts, exact counts/protocol, acceptance, digest fields, RSS, and tight reload check PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/workflow.rs implementations/jepa-encoder/src/lib.rs
git commit -m "feat: orchestrate safe deterministic JEPA runs"
```

### Task 14: Exact `run`/`encode` CLI and compact JSON

**Files:**
- Create: `implementations/jepa-encoder/tests/cli.rs`
- Modify: `implementations/jepa-encoder/src/main.rs`

**Interfaces:** Binary accepts only the approved grammar; errors exit 2, stdout success is one compact JSON object plus LF.

- [ ] **Step 1: Write failing subprocess CLI tests**

```rust
#[test]
fn encode_strictly_reloads_and_prints_requested_span() {
    let directory = TempDir::new();
    let checkpoint = run_once(&directory, 1).join("jepa.safetensors");
    let result = invoke(&["encode", checkpoint.to_str().unwrap(), "--text", "The berry is red.", "--start", "4", "--end", "9"]);
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let output: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(output.as_object().unwrap().keys().collect::<Vec<_>>(), vec!["dimension", "embedding"]);
    assert_eq!(output["dimension"], 8);
    assert_eq!(output["embedding"].as_array().unwrap().len(), 8);
    assert_eq!(result.stdout.iter().filter(|&&byte| byte == b'\n').count(), 1);
}

#[test]
fn invalid_cli_surface_is_concise_and_nonzero() {
    for arguments in [
        vec![], vec!["generate"], vec!["run", "--resume", "x"], vec!["run", "--steps"],
        vec!["run", "--steps", "0"], vec!["run", "--steps", "x"], vec!["run", "extra"],
        vec!["encode"], vec!["encode", "x", "--text", "", "--start", "0", "--end", "1"],
        vec!["encode", "x", "--text", "abc", "--start", "1", "--end", "1"],
        vec!["encode", "x", "--text", "abc", "--start", "0", "--end", "4"],
    ] {
        let result = invoke(&arguments);
        assert_eq!(result.status.code(), Some(2), "{arguments:?}");
        assert!(result.stdout.is_empty());
        assert!(!String::from_utf8_lossy(&result.stderr).trim().is_empty());
    }
}
```

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test cli --locked --offline -- --test-threads=1`
Expected: FAIL for missing command implementation.

- [ ] **Step 3: Implement explicit parsers without a CLI dependency**

```rust
const USAGE: &str = "usage:\n  jepa-encoder run [--output DIR] [--steps N]\n  jepa-encoder encode CHECKPOINT --text TEXT --start N --end N";

fn encode(options: EncodeOptions) -> Result<Value> {
    let span = Span::new(&options.text, options.start, options.end)?;
    let compatibility = bundled_compatibility()?;
    let checkpoint = load_checkpoint(&options.checkpoint, &compatibility)?;
    let embedding = checkpoint.model()?.context.encode(&options.text, span)?.to_vec1::<f32>()?;
    Ok(json!({"dimension": embedding.len(), "embedding": embedding}))
}
```

Parse `--output`/`--steps` only for run and required checkpoint/`--text`/`--start`/`--end` only for encode. Reject duplicate flags, missing values, invalid integers, unknown arguments, and extra positionals. Top-level `-h`/`--help` prints usage without adding a subcommand. Encode loads current fixture compatibility before emitting; no generation/resume path exists.

- [ ] **Step 4: Observe green**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test cli --locked --offline -- --test-threads=1`
Expected: compact dimension/embedding output and every invalid invocation exit 2 PASS.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/src/main.rs implementations/jepa-encoder/tests/cli.rs
git commit -m "feat: expose strict JEPA run and encode commands"
```

### Task 15: Canonical determinism and nonempty-output preservation

**Files:**
- Create: `implementations/jepa-encoder/tests/workflow.rs`

**Interfaces:** Exercises the real binary twice at 32 steps and proves deterministic model/evaluation without comparing timing fields.

- [ ] **Step 1: Write failing determinism and safety tests**

```rust
#[test]
fn two_canonical_runs_match_evaluation_bytes_and_model_tensors() {
    let directory = TempDir::new();
    let first = directory.join("first");
    let second = directory.join("second");
    assert!(invoke(&["run", "--output", first.to_str().unwrap()]).status.success());
    assert!(invoke(&["run", "--output", second.to_str().unwrap()]).status.success());
    assert_eq!(fs::read(first.join("evaluation.json")).unwrap(), fs::read(second.join("evaluation.json")).unwrap());
    let compatibility = bundled_compatibility();
    let a = load_checkpoint(&first.join("jepa.safetensors"), &compatibility).unwrap();
    let b = load_checkpoint(&second.join("jepa.safetensors"), &compatibility).unwrap();
    for (name, tensor) in a.tensors {
        assert_eq!(tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.tensors[&name].flatten_all().unwrap().to_vec1::<f32>().unwrap(), "{name}");
    }
}

#[test]
fn nonempty_output_is_refused_without_modification() {
    let directory = TempDir::new();
    let output = directory.join("out");
    let sentinel = output.join("nested/keep.bin");
    fs::create_dir_all(sentinel.parent().unwrap()).unwrap();
    fs::write(&sentinel, b"owner-data\0").unwrap();
    let result = invoke(&["run", "--output", output.to_str().unwrap(), "--steps", "1"]);
    assert_eq!(result.status.code(), Some(2));
    assert_eq!(fs::read(&sentinel).unwrap(), b"owner-data\0");
    assert_eq!(fs::read_dir(output).unwrap().count(), 1);
    assert!(!output.join("jepa.safetensors").exists());
    assert!(!output.join("evaluation.json").exists());
    assert!(!output.join("summary.json").exists());
}
```

The sole directory entry is the preexisting `nested` directory. The test must not delete or overwrite the sentinel.

- [ ] **Step 2: Observe red**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test workflow --locked --offline -- --test-threads=1`
Expected: FAIL on the first pre-implementation execution because the binary/default workflow is absent. After earlier tasks, this test is the final regression gate and must PASS; never manufacture a failure or weaken its assertions.

- [ ] **Step 3: Correct only discovered deterministic/safety defects**

Remove timestamps/random state from digest-covered evaluation, sort all maps, preserve file order where required, and perform output refusal before creation/writes. Keep wall time and peak RSS only in summary. No test expectation may be relaxed to hide a difference.

- [ ] **Step 4: Observe green and artifact cleanliness**

```bash
cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test workflow --locked --offline -- --test-threads=1
git diff --check
```
Expected: byte-identical evaluation, all 12 model tensors equal, sentinel unchanged, no leftover temporary output.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/tests/workflow.rs implementations/jepa-encoder/src
git commit -m "test: prove canonical JEPA determinism and safety"
```

### Task 16: Real subprocess workflow in a fresh network namespace

**Files:**
- Modify: `implementations/jepa-encoder/tests/workflow.rs`

**Interfaces:** Adds `run_succeeds_with_network_disabled`; direct `unshare` then noninteractive sudo fallback, never an unisolated fallback.

- [ ] **Step 1: Write failing mandatory-isolation test**

```rust
#[test]
fn run_succeeds_with_network_disabled() {
    let directory = TempDir::new();
    let output = directory.join("offline");
    let direct = Command::new("unshare")
        .args(["-n", binary(), "run", "--output"]).arg(&output)
        .args(["--steps", "1"]).env("OMP_NUM_THREADS", "2").output()
        .expect("network isolation is mandatory: failed to launch unshare");
    let direct_stderr = String::from_utf8_lossy(&direct.stderr);
    let mut actual_output = output.clone();
    let result = if !direct.status.success()
        && (direct_stderr.contains("Operation not permitted") || direct_stderr.contains("Permission denied")) {
        actual_output = directory.join("offline-sudo");
        Command::new("sudo").args(["-n", "unshare", "-n", binary(), "run", "--output"])
            .arg(&actual_output).args(["--steps", "1"]).env("OMP_NUM_THREADS", "2").output()
            .expect("network isolation is mandatory: failed to launch sudo unshare")
    } else { direct };
    assert!(result.status.success(), "network isolation is mandatory: {}", String::from_utf8_lossy(&result.stderr));
    let evaluation: Value = read_json(actual_output.join("evaluation.json"));
    assert_eq!(evaluation["loss_records"].as_array().unwrap().len(), 1);
    assert_eq!(evaluation["parameter_counts"]["total"], 6_016);
}
```

- [ ] **Step 2: Observe red or fail explicitly if unavailable**

Run: `cargo test --manifest-path implementations/jepa-encoder/Cargo.toml --test workflow run_succeeds_with_network_disabled --locked --offline -- --test-threads=1`
Expected: isolated run PASS. `unshare` absent, denied directly and through sudo, or unchanged isolation is a hard FAIL, never a skip.

- [ ] **Step 3: Fix subprocess/environment defects only**

Pass only the binary/output/steps and two-thread environment, use fresh output for any fallback so the first failed attempt cannot cause nonempty refusal, and do not bypass isolation with environment flags.

- [ ] **Step 4: Observe green**

Run the same command. Expected: exit 0, one loss record, complete artifacts, and no network access.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/tests/workflow.rs
git commit -m "test: require isolated JEPA subprocess workflow"
```

### Task 17: Standalone network-isolated smoke and namespace failure tests

**Files:**
- Create: `implementations/jepa-encoder/scripts/smoke.sh`, `tests/test_jepa_smoke.py`
- Modify: `tests/test_documentation.py`

**Interfaces:** Supports `JEPA_ENCODER_UNSHARE_SUDO=1`, validates parent/current namespace identities and denied socket before offline build/run, then checks artifacts and encode.

- [ ] **Step 1: Write failing namespace-denial Python tests**

```python
def test_jepa_smoke_fails_explicitly_when_namespace_is_unavailable(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        fake = Path(directory) / "unshare"
        fake.write_text("#!/bin/sh\necho 'injected JEPA namespace denial' >&2\nexit 42\n", encoding="utf-8")
        fake.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{directory}:{env['PATH']}"
        env.pop("JEPA_NETWORK_NAMESPACE", None)
        env.pop("JEPA_ENCODER_UNSHARE_SUDO", None)
        result = subprocess.run(["bash", "scripts/smoke.sh"], cwd=ROOT / "implementations/jepa-encoder",
            env=env, text=True, capture_output=True, timeout=10, check=False)
    self.assertEqual(result.returncode, 42)
    self.assertIn("injected JEPA namespace denial", result.stderr)
    self.assertIn("failed to establish native network isolation", result.stderr)
```

Add this concrete marker-rejection test:

```python
def test_jepa_smoke_rejects_missing_or_unchanged_namespace(self) -> None:
    current = os.readlink("/proc/self/ns/net")
    for parent, diagnostic in ((None, "parent network namespace identity"),
            (current, "network namespace identity did not change")):
        with self.subTest(parent=parent), tempfile.TemporaryDirectory() as directory:
            fake_cargo = Path(directory) / "cargo"
            fake_cargo.write_text("#!/bin/sh\nexit 97\n", encoding="utf-8")
            fake_cargo.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{directory}:{env['PATH']}"
            env["JEPA_NETWORK_NAMESPACE"] = "1"
            env.pop("JEPA_PARENT_NETNS", None)
            if parent is not None: env["JEPA_PARENT_NETNS"] = parent
            result = subprocess.run(["bash", "scripts/smoke.sh"], cwd=ROOT / "implementations/jepa-encoder",
                env=env, text=True, capture_output=True, timeout=10, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertNotEqual(result.returncode, 97)
            self.assertIn(diagnostic, result.stderr)
```


- [ ] **Step 2: Observe red**

Run: `PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_jepa_smoke -v`
Expected: FAIL because smoke is absent.

- [ ] **Step 3: Implement the standalone smoke**

The shell wrapper mirrors the proven fail-closed structure with JEPA-specific variables, then executes:

```bash
cargo build --manifest-path "$ROOT/Cargo.toml" --locked --offline
BINARY="${JEPA_BIN:-$ROOT/target/debug/jepa-encoder}"
OUTPUT_DIR="$(mktemp -d "${TMPDIR:-/var/tmp}/jepa-encoder-smoke.XXXXXX")"
trap 'rm -rf "$OUTPUT_DIR"' EXIT
"$BINARY" run --output "$OUTPUT_DIR/out" > "$OUTPUT_DIR/run-command.json"
"$BINARY" encode "$OUTPUT_DIR/out/jepa.safetensors" --text "The berry is red." --start 4 --end 9 > "$OUTPUT_DIR/encode.json"
python3 - "$OUTPUT_DIR" <<'PY'
import hashlib, json, math
from pathlib import Path
import sys
root = Path(sys.argv[1]); out = root / "out"
summary = json.loads((out / "summary.json").read_text())
report = json.loads((out / "evaluation.json").read_text())
encoded = json.loads((root / "encode.json").read_text())
assert json.loads((root / "run-command.json").read_text()) == summary
assert summary["steps"] == 32 and summary["environment"]["device"] == "cpu"
assert report["parameter_counts"] == {"total": 6016, "trainable": 3096, "target": 2920}
assert len(report["loss_records"]) == 32
assert report["retrieval"]["accepted"] is True
assert report["retrieval"]["chance_accuracy"] == 0.5
assert all(report["collapse"][name]["passes"] for name in ("context", "target", "predicted"))
assert summary["artifacts"]["jepa"]["sha256"] == hashlib.sha256((out / "jepa.safetensors").read_bytes()).hexdigest()
assert summary["artifacts"]["evaluation"]["sha256"] == hashlib.sha256((out / "evaluation.json").read_bytes()).hexdigest()
assert encoded["dimension"] == 8 and len(encoded["embedding"]) == 8
assert all(math.isfinite(x) for x in encoded["embedding"])
assert not list(out.rglob("*.tmp"))
PY
```

Before this block, re-execute through direct or `sudo -n unshare -n`, require changed `/proc/self/ns/net`, and require an outbound socket probe to fail. Never fall back to an unisolated run.

- [ ] **Step 4: Observe both native suites green**

```bash
bash implementations/jepa-encoder/scripts/smoke.sh
PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_jepa_smoke -v
```
Expected: real 32-step isolated smoke PASS and injected namespace failures return their explicit errors.

- [ ] **Step 5: Commit**

```bash
git add implementations/jepa-encoder/scripts/smoke.sh tests/test_jepa_smoke.py tests/test_documentation.py
git commit -m "test: add fail-closed JEPA native smoke"
```

### Task 18: Native documentation and committed benchmark harness

**Files:**
- Create: `implementations/jepa-encoder/{README.md,scripts/benchmark.py}`

**Interfaces:** `python3 scripts/benchmark.py` writes raw evidence under `/var/tmp/composable-slm-jepa-$(git rev-parse HEAD)` and renders `docs/PERF.md` entirely from observed values.

- [ ] **Step 1: Write failing harness contract tests**

Add Python tests in `tests/test_jepa_smoke.py` that import the harness and feed captured GNU-time text:

```python
from importlib.util import module_from_spec, spec_from_file_location
spec = spec_from_file_location("jepa_benchmark", ROOT / "implementations/jepa-encoder/scripts/benchmark.py")
module = module_from_spec(spec); spec.loader.exec_module(module)
self.assertEqual(module.parse_elapsed("0:01.25"), 1.25)
self.assertEqual(module.parse_elapsed("1:02:03.50"), 3723.5)
self.assertEqual(module.parse_time(b"Elapsed (wall clock) time (h:mm:ss or m:ss): 0:01.25\nMaximum resident set size (kbytes): 17000\n"), (1.25, 17000))
```

Assert the metric specification has exactly five labels and excludes `Four-token generation median`.

- [ ] **Step 2: Observe red**

Run: `PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_jepa_smoke -v`
Expected: FAIL because benchmark module is absent.

- [ ] **Step 3: Implement exact runner, raw record, and dynamic PERF renderer**

```python
def measured_command(binary: Path, output: Path, timing: Path) -> list[str]:
    command = [str(binary.resolve()), "run", "--output", str(output), "--steps", "32"]
    isolated = ["unshare", "-n", "env", "OMP_NUM_THREADS=2", *command]
    return ["/usr/bin/time", "-v", "-o", str(timing), *isolated]

records = []
for index in range(11):
    name = "warmup" if index == 0 else f"run-{index:02d}"
    fresh = raw_root / name
    fresh.mkdir(parents=True)
    timing = fresh / "time.txt"
    result = subprocess.run(measured_command(binary, fresh / "out", timing),
        cwd=crate, env={**os.environ, "OMP_NUM_THREADS": "2", "CARGO_BUILD_JOBS": "2"},
        text=True, capture_output=True, check=False)
    wall, rss_kib = parse_time(timing.read_bytes())
    records.append({"name": name, "exit_code": result.returncode,
        "wall_seconds": wall, "maximum_rss_kib": rss_kib,
        "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(result.stderr.encode()).hexdigest()})
    if result.returncode != 0:
        raise RuntimeError(f"canonical run {name} failed: {result.stderr.strip()}")
```

After the clean-HEAD check, the harness itself runs `CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo build --release --locked --offline --message-format=json-render-diagnostics` with controlled `CARGO_TARGET_DIR`, removes inherited `CARGO_BUILD_TARGET`, and measures only the actual executable selected from Cargo JSON artifact messages; no arbitrary binary argument or conventional-path sentinel is trusted, and rendered diagnostics are retained on failure. If direct namespace creation is denied, probe `sudo -n unshare -n true` once and use `sudo -n unshare`; if both fail, abort before timing. The harness records exact `git rev-parse HEAD`, clean-tree check result, binary SHA-256/size, `rustc --version`, OS/CPU, all 11 wall/RSS values, measured-only median/range, worst RSS, five direct crates from `tomllib`, and physical non-test Rust lines before each `#[cfg(test)]` boundary. It reads fixture digests/config/loss/collapse/retrieval from generated artifacts and emits every value into `performance.json` and `docs/PERF.md`; it never carries scratch generation metrics forward. The raw JSON keys are exactly `source_commit`, `release_binary_sha256`, `release_binary_bytes`, `warmup`, `measured`, `median_wall_seconds`, `worst_rss_mib`, `direct_runtime_crates`, and `non_test_rust_loc`, plus environment/fixtures/evaluation/artifact-size records.

README documents only `run`, `encode`, default `out`/32, strict errors, offline fetch/test commands, `JEPA_ENCODER_UNSHARE_SUDO=1`, artifact schema, no generation/resume, toy partition/protocol, and claim limits.

- [ ] **Step 4: Observe harness unit tests and static gates green without benchmarking**

```bash
PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_jepa_smoke -v
(cd implementations/jepa-encoder && cargo fmt --all -- --check && cargo clippy --locked --offline --all-targets -- -D warnings)
git diff --check
```
Expected: parser/metric tests PASS; no benchmark or status promotion has occurred.

- [ ] **Step 5: Commit native source and harness before measurement**

```bash
git add implementations/jepa-encoder/README.md implementations/jepa-encoder/scripts/benchmark.py tests/test_jepa_smoke.py implementations/jepa-encoder/src
git commit -m "test: add reproducible JEPA benchmark harness"
```

### Task 19: CI native matrix and socket-denied repository tests

**Files:**
- Modify: `.github/workflows/tests.yml`, `tests/test_documentation.py`

**Interfaces:** Matrix IDs `scratch-toy-dialog` and `jepa-encoder`; repository fetches both locks; native tests remain locked/offline/single-threaded.

- [ ] **Step 1: Write failing matrix contract**

```python
def test_native_matrix_covers_both_locked_crates_and_isolation(self) -> None:
    workflow = read(".github/workflows/tests.yml")
    self.assertIn("implementation: [scratch-toy-dialog, jepa-encoder]", workflow)
    self.assertIn("working-directory: implementations/${{ matrix.implementation }}", workflow)
    self.assertEqual(workflow.count('TOY_SLM_UNSHARE_SUDO: "1"'), 2)
    self.assertEqual(workflow.count('JEPA_ENCODER_UNSHARE_SUDO: "1"'), 2)
    self.assertIn("cargo fetch --manifest-path implementations/${{ matrix.implementation }}/Cargo.toml --locked", workflow)
    self.assertIn("cargo test --locked --offline -- --test-threads=1", workflow)
```

- [ ] **Step 2: Observe red**

Run: `unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_documentation.ContinuousIntegrationTests -v`
Expected: new matrix test FAIL.

- [ ] **Step 3: Replace the single native job with the exact matrix**

```yaml
  native:
    name: Stable Rust locked offline native tests and smoke (${{ matrix.implementation }})
    runs-on: ubuntu-latest
    strategy:
      fail-fast: false
      matrix:
        implementation: [scratch-toy-dialog, jepa-encoder]
    env:
      OMP_NUM_THREADS: "2"
      CARGO_BUILD_JOBS: "2"
      TOY_SLM_UNSHARE_SUDO: "1"
      JEPA_ENCODER_UNSHARE_SUDO: "1"
    steps:
      - uses: actions/checkout@v4
      - uses: dtolnay/rust-toolchain@stable
      - name: Fetch locked native dependencies
        run: cargo fetch --manifest-path implementations/${{ matrix.implementation }}/Cargo.toml --locked
      - name: Run native tests offline
        working-directory: implementations/${{ matrix.implementation }}
        run: cargo test --locked --offline -- --test-threads=1
      - name: Run native smoke in fresh network namespace
        working-directory: implementations/${{ matrix.implementation }}
        run: bash scripts/smoke.sh
```

Add a repository-job JEPA `cargo fetch --manifest-path implementations/jepa-encoder/Cargo.toml --locked` step and `JEPA_ENCODER_UNSHARE_SUDO: "1"`; keep Python `PYTHONPATH` socket denial and scratch dispatch unchanged.

- [ ] **Step 4: Observe green locally**

Run the Step 2 command plus both native test suites and both smoke scripts. Expected: all matrix-equivalent local commands PASS while JEPA manifest/blueprint remain planned.

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/tests.yml tests/test_documentation.py
git commit -m "ci: test both native implementations in isolation"
```

### Task 20: Generalized per-variant PERF parsing

**Files:**
- Modify: `tools/generate_site.py`, `tests/test_site.py`

**Interfaces:** `parse_perf(text, document, implementation_id)` returns `implementation_id`, source/date/commit/binary, `measurements`, and `outcomes`; scratch requires six rows, JEPA requires five and forbids generation inheritance.

- [ ] **Step 1: Add failing two-variant parser fixtures**

Use this complete JEPA parser fixture:

```python
VALID_JEPA_PERF = f"""# Observed JEPA evidence

Date: 2026-12-29. Toy mechanics only.
- **Benchmark source commit:** `{COMMIT}` (`fixture commit`). Clean worktree.
- **Release binary SHA-256:** `{BINARY_SHA256}`.

| Measurement | Observed | Target | Result |
| --- | ---: | ---: | --- |
| Canonical run median | 0.42 s | ≤5 s | pass |
| Worst canonical-run RSS | 15.25 MiB | ≤64 MiB | pass |
| Release binary | 4,100,000 bytes (3.91 MiB) | ≤32 MiB | pass |
| Direct runtime crates | 5 | ≤8 | pass |
| Non-test Rust LOC | 900 | ≤1,500 | pass |
"""
```


```python
def test_jepa_perf_has_five_applicable_metrics_without_generation(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        make_repository(root)
        perf = root / "implementations/jepa-encoder/docs/PERF.md"
        perf.parent.mkdir(parents=True)
        perf.write_text(VALID_JEPA_PERF, encoding="utf-8")
        evidence = generate_site.parse_perf(VALID_JEPA_PERF,
            "implementations/jepa-encoder/docs/PERF.md", "jepa-encoder")
        self.assertEqual(len(evidence["measurements"]), 5)
        self.assertNotIn("four_token_generation_median_seconds", evidence["measurements"])
        self.assertEqual(evidence["outcomes"]["canonical_run_median_seconds"], "pass")

def test_two_proven_variants_keep_independent_evidence(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        make_two_proven_repository(root, VALID_PERF, VALID_JEPA_PERF)
        data = generate_site.build_data(root)
        evidence = {row["id"]: row["evidence"] for row in data["blueprints"]}
        self.assertEqual(len(evidence["scratch-toy-dialog"]["measurements"]), 6)
        self.assertEqual(len(evidence["jepa-encoder"]["measurements"]), 5)
```

Define the two-proven fixture helper concretely:

```python
def make_two_proven_repository(root: Path, scratch_perf: str, jepa_perf: str) -> None:
    make_repository(root, scratch_perf)
    for relative, collection in (("blueprints/archetypes.json", "archetypes"),
            ("implementations/manifest.json", "implementations")):
        path = root / relative
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = next(row for row in payload[collection] if row["id" if collection == "archetypes" else "archetype"] == "jepa-encoder")
        row["implementation_status" if collection == "archetypes" else "status"] = "implemented" if collection == "archetypes" else "proven"
        path.write_text(json.dumps(payload), encoding="utf-8")
    perf = root / "implementations/jepa-encoder/docs/PERF.md"
    perf.parent.mkdir(parents=True)
    perf.write_text(jepa_perf, encoding="utf-8")
```

Run the existing anchored-label, duplicate/malformed/missing-row cases against each variant by passing its fixture and implementation ID; no JEPA case adds a generation row.

- [ ] **Step 2: Observe red**

Run: `PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_site.SiteDataTests -v`
Expected: FAIL because the existing two-argument parser requires scratch's generation row and has no variant dispatch.

- [ ] **Step 3: Implement data-driven metric specifications**

```python
COMMON_METRICS = (
    ("canonical_run_median_seconds", "Canonical run median", rf"{DECIMAL} s", _decimal),
    ("worst_canonical_run_rss_mib", "Worst canonical-run RSS", rf"{DECIMAL} MiB", _decimal),
    ("release_binary_bytes", "Release binary", rf"{INTEGER_PATTERN} bytes \({DECIMAL} MiB\)",
        lambda value: _integer(value.split(" ", 1)[0])),
    ("direct_runtime_crates", "Direct runtime crates", INTEGER_PATTERN, _integer),
    ("non_test_rust_loc", "Non-test Rust LOC", INTEGER_PATTERN, _integer),
)
SCRATCH_METRICS = COMMON_METRICS[:1] + ((
    "four_token_generation_median_seconds", "Four-token generation median", rf"{DECIMAL} s", _decimal,
),) + COMMON_METRICS[1:]
VARIANT_METRICS = {"scratch-toy-dialog": SCRATCH_METRICS, "jepa-encoder": COMMON_METRICS}
```

Define `DECIMAL` once at module scope. Parse the exact result column into lowercase `pass`/`miss`, reject other outcome words, and return outcomes keyed like measurements. `build_data` calls `parse_perf(text, document, blueprint["id"])`; planned stays `None`; an unknown proven variant or a JEPA generation row is an error. Existing scratch parsed values and six keys remain unchanged.

- [ ] **Step 4: Observe green and deterministic formatting**

```bash
PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_site.SiteDataTests -v
python3 tools/generate_site.py
sha256sum docs/data.json > /var/tmp/jepa-data-first.sha256
python3 tools/generate_site.py
sha256sum -c /var/tmp/jepa-data-first.sha256
```
Expected: both variants parse independently, planned evidence remains null, second data generation is byte-identical. While JEPA is planned, committed real `docs/data.json` should not change.

- [ ] **Step 5: Commit**

```bash
git add tools/generate_site.py tests/test_site.py docs/data.json
git commit -m "feat: parse variant-specific native evidence"
```

### Task 21: Render every proven record with applicable metrics

**Files:**
- Modify: `docs/index.html`, `tests/test_site.py`

**Interfaces:** Pure `evidenceRows(evidence)` supplies variant rows; `renderEvidence(blueprints)` creates `article#evidence-ID` for every proven blueprint with a table and exact-commit source.

- [ ] **Step 1: Write failing Node renderer-contract tests**

```python
def test_evidence_rows_are_variant_specific(self) -> None:
    base = {"canonical_run_median_seconds": 1.0, "worst_canonical_run_rss_mib": 20.0,
        "release_binary_bytes": 1000, "direct_runtime_crates": 5, "non_test_rust_loc": 900}
    expression = f"""({{
        jepa: evidenceRows({{implementation_id: 'jepa-encoder', measurements: {json.dumps(base)}}}).map(row => row[0]),
        scratch: evidenceRows({{implementation_id: 'scratch-toy-dialog', measurements: {{
            ...{json.dumps(base)}, four_token_generation_median_seconds: 0.05
        }}}}).map(row => row[0])
    }})"""
    result = self.run_javascript(expression)
    self.assertEqual(len(result["jepa"]), 5)
    self.assertNotIn("Four-token generation median", result["jepa"])
    self.assertEqual(len(result["scratch"]), 6)
```

Add this exact source assertion and retain the existing row-header/focus tests:

```python
def test_renderer_iterates_every_proven_record(self) -> None:
    renderer = self.script.split("function renderEvidence", 1)[1].split("function populateFilters", 1)[0]
    self.assertIn("blueprints.filter((blueprint) => blueprint.evidence)", renderer)
    self.assertIn("for (const blueprint of proven)", renderer)
    self.assertNotIn("blueprints.find", renderer)
    self.assertIn('article.id = `evidence-${blueprint.id}`', renderer)
```


- [ ] **Step 2: Observe red**

Run: `PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_site.StaticPageTests -v`
Expected: new row/loop tests FAIL.

- [ ] **Step 3: Implement all-proven rendering and scoped rows**

```javascript
    function evidenceRows(evidence) {
      const m = evidence.measurements;
      const rows = [
        ["Canonical run median", `${m.canonical_run_median_seconds} s`, "10 runs after warmup"],
        ["Worst canonical-run RSS", `${m.worst_canonical_run_rss_mib} MiB`, "recorded host"],
        ["Release binary", `${m.release_binary_bytes.toLocaleString("en-US")} bytes`, "recorded source commit"],
        ["Direct runtime crates", String(m.direct_runtime_crates), "release dependency count"],
        ["Non-test Rust LOC", m.non_test_rust_loc.toLocaleString("en-US"), evidence.outcomes.non_test_rust_loc],
      ];
      if (evidence.implementation_id === "scratch-toy-dialog") {
        rows.splice(1, 0, ["Four-token generation median", `${m.four_token_generation_median_seconds} s`, "startup included"]);
      }
      return rows;
    }
```

`renderEvidence` filters all proven records, clears `evidence-table`, creates one labeled article per record with `id = evidence-${blueprint.id}`, an H3, recorded date, exact `evidenceSourceUrl` link, and its own table. Reuse the existing scoped `th` row logic. Do not index a missing generation value for JEPA or overwrite earlier evidence with later evidence.

- [ ] **Step 4: Observe static/Node tests and generation green**

```bash
PYTHONPATH="$PWD/tests" python3 -m unittest tests.test_site -v
node --check <(python3 -c 'import re; print(re.search(r"<script>(.*?)</script>", open("docs/index.html").read(), re.S).group(1))')
python3 tools/generate_site.py
git diff --check
```
Expected: scratch has six rows, JEPA helper has five, every proven source is independent, JS syntax and deterministic site generation PASS.

- [ ] **Step 5: Commit**

```bash
git add docs/index.html tests/test_site.py docs/data.json
git commit -m "feat: render all proven implementation evidence"
```

### Task 22: Clean exact-commit release benchmark and observed PERF

**Files:**
- Create: `implementations/jepa-encoder/docs/PERF.md`
- No native source, fixture, lock, smoke, or benchmark-harness edits are allowed after the benchmark source commit without discarding and rerunning all measurements.

**Interfaces:** Produces raw `/var/tmp/composable-slm-jepa-$(git rev-parse HEAD)/performance.json` and fully observed `docs/PERF.md`; status remains planned in this task.

- [ ] **Step 1: Run the complete prebenchmark controller gate and freeze native source**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder
python3 scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v
(cd implementations/scratch-toy-dialog && cargo fmt --all -- --check && cargo clippy --locked --offline --all-targets -- -D warnings && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
(cd implementations/jepa-encoder && cargo fmt --all -- --check && cargo clippy --locked --offline --all-targets -- -D warnings && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
bash implementations/scratch-toy-dialog/scripts/smoke.sh
bash implementations/jepa-encoder/scripts/smoke.sh
git diff --check
test -z "$(git status --porcelain)"
git rev-parse HEAD
```
Expected: every gate PASS and empty status. Independent spec/quality reviewers must approve the frozen native commit. Any fix receives a new commit and this entire gate reruns.

- [ ] **Step 2: Build the clean exact commit and record its identity before timing**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder/implementations/jepa-encoder
python3 scripts/benchmark.py
```
Expected: the harness verifies clean HEAD, performs the controlled locked/offline release build, and prints canonical binary identity before 11 runs; it performs one warmup then ten fresh 32-step network-isolated GNU-time runs and writes every wall time and maximum RSS. Raw path includes the printed 40-character commit.

- [ ] **Step 3: Validate every raw measurement and enforce blocking design budgets**

```bash
COMMIT="$(git rev-parse HEAD)"
python3 - "$COMMIT" <<'PY_VALIDATE'
import hashlib, json, math, subprocess, sys
from pathlib import Path
commit = sys.argv[1]
root = Path('/var/tmp') / f'composable-slm-jepa-{commit}'
performance = json.loads((root / 'performance.json').read_text())
assert performance['source_commit'] == commit
assert performance['warmup']['exit_code'] == 0
assert len(performance['measured']) == 10
for run in [performance['warmup'], *performance['measured']]:
    assert run['exit_code'] == 0
    assert math.isfinite(run['wall_seconds']) and run['wall_seconds'] > 0
    assert type(run['maximum_rss_kib']) is int and run['maximum_rss_kib'] > 0
binary = Path(performance['environment']['release_binary'])
assert performance['release_binary_sha256'] == hashlib.sha256(binary.read_bytes()).hexdigest()
assert performance['release_binary_bytes'] == binary.stat().st_size
assert performance['median_wall_seconds'] <= 5.0
assert performance['worst_rss_mib'] <= 64.0
assert performance['release_binary_bytes'] <= 32 * 1024 * 1024
assert len(performance['direct_runtime_crates']) == 5
assert performance['direct_runtime_crates'] == ['candle-core', 'safetensors', 'serde', 'serde_json', 'sha2']
outcomes = {
    'canonical_run_median_seconds': 'pass',
    'worst_canonical_run_rss_mib': 'pass',
    'release_binary_bytes': 'pass',
    'direct_runtime_crates': 'pass',
    'non_test_rust_loc': 'pass' if performance['non_test_rust_loc'] <= 1500 else 'miss',
}
print(json.dumps({'status': 'performance-evidence-validated', 'runs': 10,
    'source_commit': commit, 'outcomes': outcomes}, sort_keys=True))
PY_VALIDATE
```

Execute validation before the PERF commit. The harness stores one `warmup` object and a ten-element `measured` array, with every exit code, wall time, and maximum RSS. Require measured canonical median `<=5 s`, worst measured RSS `<=64 MiB`, binary `<=32 MiB`, and direct crates `<=8` (and exactly five); these budgets remain blocking. Record non-test Rust LOC against `<=1500` as `pass` or `miss`. Following the flagship precedent, a disclosed miss on LOC alone permits promotion, while any other budget miss blocks promotion/publication. Never hide or relabel a performance outcome, and never remove tests or correctness to chase size.

- [ ] **Step 4: Review observed PERF and verify native source did not change**

Read all of `docs/PERF.md`; it must contain exact commit/hash, environment/commands, warmup and ten rows, median/range/worst, both parameter counts, both fixture digests, all loss/collapse/retrieval values, binary bytes, five crates, LOC, artifact sizes, and toy-only limits. Append the actually observed test counts from saved gate logs, not estimated numbers.

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder
COMMIT="$(git rev-parse HEAD)"
git diff --exit-code "$COMMIT" -- implementations/jepa-encoder/src implementations/jepa-encoder/data implementations/jepa-encoder/Cargo.toml implementations/jepa-encoder/Cargo.lock implementations/jepa-encoder/scripts
git diff --check
```
Expected: no frozen-source diff. If any changed, delete the new PERF and rerun from Step 1 at the new commit.

- [ ] **Step 5: Commit only observed evidence**

```bash
git add implementations/jepa-encoder/docs/PERF.md
git commit -m "docs: record exact-commit JEPA performance evidence"
```
Expected: blueprint/manifest still planned; the benchmark source commit is the parent native-source commit recorded in PERF.

### Task 23: Promotion, repository documentation, generated fixtures, and deterministic data

**Files:**
- Modify: `blueprints/archetypes.json`, `implementations/manifest.json`, `README.md`, `implementations/README.md`, `implementations/QUALITY.md`, `docs/evaluation-and-reproducibility.md`, `docs/llms.txt`, `catalog/components.json`, `cli/slmcompose.py`, `tests/{test_documentation.py,test_slmcompose.py,test_site.py}`, `docs/data.json`

**Interfaces:** JEPA becomes `implemented`/`proven`; every other planned blueprint remains planned/null; generated JEPA projects include structurally valid `jepa.jsonl` and `retrieval.jsonl` and dispatch to real native smoke.

- [ ] **Step 1: Write failing promotion and real dispatch tests**

```python
def test_implemented_jepa_smoke_dispatches_to_native_script(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
        project = Path(directory) / "project"
        scaffold = run_cli("scaffold", "--archetype", "jepa-encoder", "--name", "my-jepa", "--output", str(project))
        self.assertEqual(scaffold.returncode, 0, scaffold.stderr)
        result = run_cli("verify", str(project), "--smoke", timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "verified")
        self.assertEqual(payload["archetype"], "jepa-encoder")
        self.assertEqual(payload["smoke"], "passed")
```

Update status-table expectations to implemented/proven, required release files to include JEPA README/PERF/PROVENANCE, native docs checks to require `JEPA_ENCODER_UNSHARE_SUDO=1`, planned evidence count to four, and browser-data assertions to require both proven evidence objects. Keep all scratch six-metric assertions.

- [ ] **Step 2: Observe red**

Run: `unshare -n env OMP_NUM_THREADS=2 JEPA_ENCODER_UNSHARE_SUDO=1 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v`
Expected: promotion/dispatch/evidence tests FAIL while statuses are planned.

- [ ] **Step 3: Apply synchronized promotion and accurate prose**

Make only these status changes: blueprint `jepa-encoder.implementation_status = "implemented"` and manifest status `"proven"`; both README rows match. Add `data/retrieval.jsonl` to required fixtures and change blueprint span wording from token spans to raw UTF-8 byte spans. Update root/README prose to two proven implementations, add exercised 32-step run and encode commands, remove JEPA from unimplemented exclusions, retain no-generation and claim limits, and link its observed PERF.

Update QUALITY/evaluation/llms documentation with MSE, target stop-gradient/post-step EMA, exact collapse thresholds, frozen support/query retrieval, equality semantics, deterministic evaluation vs timed summary, both native gate commands, and exact-commit evidence discipline. Bump catalog `kit_version` to `0.2.0` without representing catalog components as crate dependencies.

Promotion requires every correctness, evaluation, and exact-commit evidence gate plus the median, RSS, binary-size, and direct-crate budgets. Following the flagship precedent, a disclosed miss confined to non-test Rust LOC does not block promotion; PERF, catalog/Pages evidence, and release notes must retain the observed value and explicit `miss`. Any other performance-budget miss blocks promotion. Never hide or relabel any pass/miss.

Replace the generated JEPA fixture entry with valid disjoint split-bearing spans and add two-label support/query retrieval records:

```python
"jepa-encoder": {
    "data/jepa.jsonl": [{
        "text": "The sky is blue.", "context_spans": [[4, 7]],
        "target_spans": [[11, 15]], "split": "train",
    }],
    "data/retrieval.jsonl": [
        {"text": "Berry pigment is warm.", "span": [0, 5], "label": "warm", "split": "support"},
        {"text": "Sky pigment is cool.", "span": [0, 3], "label": "cool", "split": "support"},
        {"text": "Tomato pigment is warm.", "span": [0, 6], "label": "warm", "split": "query"},
        {"text": "Ocean pigment is cool.", "span": [0, 5], "label": "cool", "split": "query"},
    ],
},
```

Run `python3 tools/generate_site.py` once after all sources are updated. Verify four planned records still have `evidence: null` and JEPA evidence has no generation key.

- [ ] **Step 4: Observe full local release gate green**

```bash
python3 scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 JEPA_ENCODER_UNSHARE_SUDO=1 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v
python3 tools/generate_site.py
git diff --exit-code -- docs/data.json
git diff --check
```
Expected: quality `{"status": "verified"}`, all Python tests including real JEPA dispatch PASS, generator produces no drift, both matrices synchronized.

- [ ] **Step 5: Commit promotion**

```bash
git add blueprints/archetypes.json implementations/manifest.json README.md implementations/README.md implementations/QUALITY.md docs/evaluation-and-reproducibility.md docs/llms.txt catalog/components.json cli/slmcompose.py tests docs/data.json
git commit -m "feat: promote proven native JEPA encoder"
```

### Task 24: Independent review, controller gates, hosted proof, browser acceptance, GitHub release, cleanup

**Files:**
- Review all changed files; no scope expansion. Any code/fixture/script change after Task 22 invalidates benchmark evidence and returns to Task 22.

**Interfaces:** Produces a reviewed public `main`, green hosted matrix/Pages, live two-variant evidence, an actual `v0.2.0` GitHub release with checksum-verified measured-binary assets, and a clean canonical checkout with the temporary worktree removed.

- [ ] **Step 1: Obtain independent final reviews and address findings**

Dispatch one fresh specification reviewer against `docs/superpowers/specs/2026-12-29-jepa-encoder-design.md` and one fresh code-quality/security reviewer against the complete diff. Require explicit review of MSE descent, no target gradients, EMA ordering/endpoints, positional features, collapse/retrieval gates, strict loader, output refusal, determinism, namespace fail-closed behavior, exact benchmark commit/hash/timings, and absence of generation claims/metrics. Controller reproduces every finding before fixing; documentation-only fixes do not change benchmark source, while native/fixture/script fixes require a new benchmark.

- [ ] **Step 2: Run final controller gates and root quick starts**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder
python3 scripts/quality_gate.py
unshare -n env OMP_NUM_THREADS=2 JEPA_ENCODER_UNSHARE_SUDO=1 PYTHONPATH="$PWD/tests" python3 -m unittest discover -s tests -v
for crate in scratch-toy-dialog jepa-encoder; do
  (cd "implementations/$crate" && cargo fmt --all -- --check && cargo clippy --locked --offline --all-targets -- -D warnings && CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 cargo test --locked --offline -- --test-threads=1)
done
bash implementations/scratch-toy-dialog/scripts/smoke.sh
bash implementations/jepa-encoder/scripts/smoke.sh
python3 tools/generate_site.py
git diff --exit-code -- docs/data.json
git diff --check
```

Execute documented diagnose/catalog/blueprint/scaffold/verify commands for scratch and JEPA, direct default `jepa-encoder run`, and strict `encode`. Confirm generated outputs are ignored/untracked and `git status --porcelain` is empty after committing any review-only documentation corrections.

- [ ] **Step 3: Perform local browser acceptance before push**

Serve `docs/` on localhost with a temporary `python3 -m http.server`, open it in the in-app browser, and stop the server afterward. Verify two `article` records (`evidence-scratch-toy-dialog`, `evidence-jepa-encoder`), six scratch rows, five JEPA rows, no `Four-token generation median` inside JEPA, `proven` status, four planned null-evidence records, and distinct exact-commit PERF links. Execute this browser assertion and require `errors` empty:

```javascript
(() => {
  const errors = [];
  const scratch = document.querySelector('#evidence-scratch-toy-dialog');
  const jepa = document.querySelector('#evidence-jepa-encoder');
  if (!scratch || !jepa) errors.push('missing proven evidence article');
  if (scratch && !scratch.textContent.includes('Four-token generation median')) errors.push('scratch generation metric missing');
  if (jepa && jepa.textContent.includes('Four-token generation median')) errors.push('JEPA inherited generation metric');
  if (jepa && !jepa.querySelector('a').href.match(/\/blob\/[0-9a-f]{40}\//)) errors.push('JEPA exact commit link missing');
  return { errors, scratchRows: scratch?.querySelectorAll('tbody tr').length, jepaRows: jepa?.querySelectorAll('tbody tr').length };
})()
```

Expected counts are 6 and 5.

- [ ] **Step 4: Integrate without invalidating evidence, then publish owner-approved release**

```bash
cd /root/composable-slm-kit/.worktrees/jepa-encoder
git fetch origin
git rebase origin/main
```

If rebase changes any commit, the recorded benchmark commit is no longer in the resulting lineage in its tested form: rerun Task 22 and subsequent gates before continuing. When no rewrite is needed, inspect `git log --oneline --decorate origin/main..HEAD` and `git diff --stat origin/main...HEAD`.

```bash
cd /root/composable-slm-kit
git switch main
test -z "$(git status --porcelain)"
git merge --ff-only feat/jepa-encoder
git push origin main
```

The owner has already approved implementation and release; do not request another approval. Never force-push.

- [ ] **Step 5: Require hosted CI and Pages, then verify the live browser site**

```bash
cd /root/composable-slm-kit
PUBLISHED_COMMIT="$(git rev-parse HEAD)"
RUN_ID="$(gh run list --repo kevincouton/composable-slm-kit --workflow tests.yml --branch main --commit "$PUBLISHED_COMMIT" --limit 1 --json databaseId --jq '.[0].databaseId')"
test -n "$RUN_ID"
gh run watch --repo kevincouton/composable-slm-kit --exit-status "$RUN_ID"
gh api repos/kevincouton/composable-slm-kit/pages/builds/latest --jq '{status, commit}'
```

Poll Pages at 30-second intervals until its latest build has `status == "built"` and `commit == "$PUBLISHED_COMMIT"`; a failed, stale, or timed-out build blocks the GitHub release and all release claims. Open `https://kevincouton.github.io/composable-slm-kit/` in the in-app browser and rerun Step 3 assertions against fetched live `data.json`; confirm JEPA's exact source commit and binary SHA match `implementations/jepa-encoder/docs/PERF.md`. Do not create the release or remove the worktree until every hosted, Pages, and live-browser check succeeds.

- [ ] **Step 6: Create and independently verify the actual `v0.2.0` GitHub release**

Use server-side `gh` from the canonical checkout. Derive the benchmark source commit from observed PERF, load that commit's raw `performance.json`, and verify that the still-present measured binary in the feature worktree matches both raw evidence and PERF before packaging. The non-test-Rust-LOC result is computed and disclosed as `pass` or `miss`; all other performance budgets remain mandatory.

```bash
cd /root/composable-slm-kit
PUBLISHED_COMMIT="$(git rev-parse HEAD)"
BENCHMARK_SOURCE_COMMIT="$(python3 - <<'PY_SOURCE'
import re
from pathlib import Path
text = Path('implementations/jepa-encoder/docs/PERF.md').read_text(encoding='utf-8')
match = re.search(r'\*\*Benchmark source commit:\*\* `([0-9a-f]{40})`', text)
if not match:
    raise SystemExit('benchmark source commit missing from PERF')
print(match.group(1))
PY_SOURCE
)"
RAW_PERFORMANCE="/var/tmp/composable-slm-jepa-${BENCHMARK_SOURCE_COMMIT}/performance.json"
BINARY="$(python3 - "$RAW_PERFORMANCE" <<'PY_BINARY'
import json
import sys
print(json.load(open(sys.argv[1]))['environment']['release_binary'])
PY_BINARY
)"
test -f "$RAW_PERFORMANCE"
test -x "$BINARY"
RELEASE_WORK="$(mktemp -d /var/tmp/jepa-encoder-v0.2.0-package.XXXXXX)"
PACKAGE_INPUT="$RELEASE_WORK/input"
RELEASE_ASSETS="$RELEASE_WORK/assets"
mkdir -p "$PACKAGE_INPUT" "$RELEASE_ASSETS"
python3 - "$RAW_PERFORMANCE" "$PUBLISHED_COMMIT" "$BENCHMARK_SOURCE_COMMIT" "$BINARY" "$RELEASE_WORK/release-notes.md" <<'PY_RELEASE'
import hashlib
import json
import re
import sys
from pathlib import Path
raw_path, published, source, binary_name, notes_name = sys.argv[1:]
binary = Path(binary_name)
performance = json.loads(Path(raw_path).read_text(encoding='utf-8'))
perf = Path('implementations/jepa-encoder/docs/PERF.md').read_text(encoding='utf-8')
assert performance['source_commit'] == source
assert len(performance['measured']) == 10
assert all(run['exit_code'] == 0 for run in performance['measured'])
assert performance['median_wall_seconds'] <= 5.0
assert performance['worst_rss_mib'] <= 64.0
assert performance['release_binary_bytes'] <= 32 * 1024 * 1024
assert len(performance['direct_runtime_crates']) == 5
assert performance['direct_runtime_crates'] == ['candle-core', 'safetensors', 'serde', 'serde_json', 'sha2']
binary_sha = hashlib.sha256(binary.read_bytes()).hexdigest()
assert binary_sha == performance['release_binary_sha256']
assert binary.stat().st_size == performance['release_binary_bytes']
assert re.search(rf'\*\*Release binary SHA-256:\*\* `{re.escape(binary_sha)}`', perf)
loc = performance['non_test_rust_loc']
loc_outcome = 'pass' if loc <= 1500 else 'miss'
evidence_url = f'https://github.com/kevincouton/composable-slm-kit/blob/{published}/implementations/jepa-encoder/docs/PERF.md'
notes = f'''# Tiny native JEPA encoder

Observed toy-fixture mechanics only; no general model-quality, sample-efficiency, superiority, production-readiness, or other-architecture claim is made.

- **Benchmark source commit:** `{source}`.
- **Final published commit:** `{published}`.
- **Release binary SHA-256:** `{binary_sha}`.
- **Canonical run median:** {performance['median_wall_seconds']} seconds across ten measured runs after one warmup.
- **Worst canonical-run RSS:** {performance['worst_rss_mib']} MiB across those measured runs.
- **Non-test Rust LOC:** {loc}; budget result: **{loc_outcome}** (budget 1,500).
- **Exact-commit evidence:** {evidence_url} (records benchmark source `{source}`).
'''
Path(notes_name).write_text(notes, encoding='utf-8')
PY_RELEASE
install -m 0755 "$BINARY" "$PACKAGE_INPUT/jepa-encoder"
printf '%s\n' "$BENCHMARK_SOURCE_COMMIT" > "$PACKAGE_INPUT/BENCHMARK-SOURCE-COMMIT"
ARCHIVE="jepa-encoder-v0.2.0-x86_64-unknown-linux-gnu.tar.gz"
tar -C "$PACKAGE_INPUT" -czf "$RELEASE_ASSETS/$ARCHIVE" jepa-encoder BENCHMARK-SOURCE-COMMIT
(cd "$RELEASE_ASSETS" && sha256sum "$ARCHIVE" > "$ARCHIVE.sha256")
gh release create v0.2.0 --repo kevincouton/composable-slm-kit --target "$PUBLISHED_COMMIT" --title "v0.2.0" --notes-file "$RELEASE_WORK/release-notes.md" "$RELEASE_ASSETS/$ARCHIVE" "$RELEASE_ASSETS/$ARCHIVE.sha256"
TAG_COMMIT="$(gh api repos/kevincouton/composable-slm-kit/commits/v0.2.0 --jq .sha)"
test "$TAG_COMMIT" = "$PUBLISHED_COMMIT"
VERIFY_DIR="$(mktemp -d /var/tmp/jepa-encoder-v0.2.0-download.XXXXXX)"
curl --fail --location "https://github.com/kevincouton/composable-slm-kit/releases/download/v0.2.0/$ARCHIVE" --output "$VERIFY_DIR/$ARCHIVE"
curl --fail --location "https://github.com/kevincouton/composable-slm-kit/releases/download/v0.2.0/$ARCHIVE.sha256" --output "$VERIFY_DIR/$ARCHIVE.sha256"
(cd "$VERIFY_DIR" && sha256sum -c "$ARCHIVE.sha256")
```

Expected: the real `v0.2.0` release targets the final published `main` commit; notes contain only observed values and the exact-commit evidence link; the archive contains the measured binary plus its exact benchmark-source-commit record; both assets download without authentication and the checksum verifies. Keep the release/download/package directories for audit until the controller has inspected them.

- [ ] **Step 7: Remove the merged temporary worktree and confirm final state**

```bash
cd /root/composable-slm-kit
git worktree remove /root/composable-slm-kit/.worktrees/jepa-encoder
git branch -d feat/jepa-encoder
git status --short --branch
git rev-parse HEAD
```
Expected: hosted Python plus both native matrix jobs green, Pages built, live JEPA proven with exact evidence, `v0.2.0` and both verified assets published at the final commit, canonical `main` clean at that same commit, and no temporary worktree. Never delete the tracked plan. Retain raw benchmark evidence under `/var/tmp` for audit; remove only harness-created temporary output directories after their audit use ends.

---

## Plan self-review

- **Spec coverage and budget fidelity:** Tasks 1–8 implement canonical architecture/counts/dependencies/32 steps/MSE/descent/AdamW/clip/stop-gradient/EMA; Tasks 2–3 cover strict fixtures and UTF-8 partitions; Tasks 9–10 cover collapse/retrieval/baselines; Tasks 11–15 cover strict artifacts, run/encode, determinism, and output safety; Tasks 16–19 cover both isolated suites, Python sockets, smoke, and CI matrix; Tasks 20–21 cover variant-specific evidence and all-proven rendering; Task 22 covers clean exact-commit one-plus-ten GNU-time/RSS/binary evidence and every budget outcome; Task 23 covers synchronized promotion/catalog/docs/data. Correctness, evaluation, evidence, median, RSS, binary-size, and direct-crate gates always block on failure, while the flagship precedent expressly permits a disclosed miss confined to non-test Rust LOC; no performance pass/miss may be hidden. Task 24 covers independent review, publication, hosted CI/Pages/live-browser proof, the actual `v0.2.0` GitHub release with measured-binary archive/source-commit record/SHA-256 asset, unauthenticated download and checksum verification, and only then cleanup.
- **Placeholder scan:** Every implementation action names exact files/interfaces/commands and critical Rust/Python/JS content. Observed benchmark values are produced by the committed harness from real runs rather than invented plan values.
- **Type consistency:** `Config`, `Span`, `JepaRecord`, `RetrievalRecord`, `Compatibility`, `Jepa`, `ForwardPass`, `LossRecord`, `Evaluation`, `CheckpointMetadata`, `Checkpoint`, and all shared function names are introduced before downstream use. The 12 tensor names are shared by save/load/tests. Evaluation timing is excluded while summary timing remains measured.
- **Evidence invariant:** Any native/fixture/script rewrite or history rewrite after measurement invalidates the binary/source evidence and forces Task 22 again; a PERF-only commit does not pretend its own new HEAD was the benchmarked source.
