use candle_core::{DType, Device, Tensor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use toy_slm::data::{Batch, pretrain_batch, read_jsonl, sft_batch, split_documents};
use toy_slm::model::{GenerationMode, ModelConfig, ToyModel};
use toy_slm::{ByteTokenizer, ChatTemplate, Turn};

static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "toy-slm-data-model-{}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, contents: &str) -> PathBuf {
        let path = self.0.join("records.jsonl");
        fs::write(&path, contents).unwrap();
        path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn turn(role: &str, content: &str) -> Turn {
    Turn {
        role: role.into(),
        content: content.into(),
    }
}

fn tiny_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 260,
        hidden_size: 16,
        num_layers: 2,
        num_heads: 2,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        rms_norm_eps: 1e-5,
    }
}

fn tensor_ids(ids: &[u32]) -> Tensor {
    Tensor::from_vec(ids.to_vec(), (1, ids.len()), &Device::Cpu).unwrap()
}

fn force_next_token(model: &ToyModel, token: i64) {
    for (name, parameter) in model.named_parameters() {
        let value = if name.ends_with("norm.weight") {
            Tensor::ones(parameter.shape().clone(), DType::F32, &Device::Cpu)
        } else {
            Tensor::zeros(parameter.shape().clone(), DType::F32, &Device::Cpu)
        }
        .unwrap();
        parameter.set(&value).unwrap();
    }
    let config = model.config();
    let mut weights = vec![0.0f32; config.vocab_size * config.hidden_size];
    for token in 0..config.vocab_size {
        weights[token * config.hidden_size] = 1.0;
    }
    weights[token as usize * config.hidden_size] = 2.0;
    let value = Tensor::from_vec(
        weights,
        (config.vocab_size, config.hidden_size),
        &Device::Cpu,
    )
    .unwrap();
    model.token_embedding().set(&value).unwrap();
}

fn texts(rows: &[Value]) -> Vec<&str> {
    rows.iter()
        .map(|row| row["text"].as_str().unwrap())
        .collect()
}

#[test]
fn tokenizer_preserves_byte_special_ids_and_reference_fingerprint() {
    let tokenizer = ByteTokenizer::new();
    assert_eq!(tokenizer.vocab_size(), 260);
    assert_eq!(tokenizer.unk_id(), 256);
    assert_eq!(tokenizer.pad_id(), 257);
    assert_eq!(tokenizer.bos_id(), 258);
    assert_eq!(tokenizer.eos_id(), 259);
    let text = "Hello, 世界! 👋🏽\n café Ελληνικά";
    assert_eq!(
        tokenizer.encode(text, false, false),
        text.as_bytes()
            .iter()
            .map(|&b| i64::from(b))
            .collect::<Vec<_>>()
    );
    assert_eq!(tokenizer.encode("A", true, true), [258, 65, 259]);
    assert_eq!(
        tokenizer.decode(&tokenizer.encode(text, false, false), true),
        text
    );
    assert_eq!(
        tokenizer.fingerprint(),
        "35d53a380a3dd2ebb160e601c170b28518dc7cc15ffbeef4d87f2868d75ce16a"
    );

    let decoded = tokenizer.decode(&(0i64..256).collect::<Vec<_>>(), true);
    assert_eq!(
        format!("{:x}", Sha256::digest(decoded.as_bytes())),
        "0f1a0d9c96b61c6dd842f73714f9e10c01c40383217f0a095c08145ef36b081b"
    );
}

#[test]
fn tokenizer_matches_special_and_arbitrary_id_decoding() {
    let tokenizer = ByteTokenizer::new();
    assert_eq!(tokenizer.decode(&[258, 65, 256, 259], true), "A");
    assert_eq!(
        tokenizer.decode(&[258, 65, 256, 259], false),
        "<bos>A<unk><eos>"
    );
    assert_eq!(
        tokenizer.decode(&[-1, 260, 999], true),
        "\u{fffd}\u{fffd}\u{fffd}"
    );
    assert_eq!(tokenizer.decode(&[0xff, 0xfe], true), "\u{fffd}\u{fffd}");
}

#[test]
fn chat_template_renders_and_masks_only_assistant_targets() {
    let tokenizer = ByteTokenizer::new();
    let template = ChatTemplate::new();
    let conversations = vec![
        turn("system", "Be brief."),
        turn("user", "One?"),
        turn("assistant", "1"),
        turn("user", "Two?"),
        turn("assistant", "2"),
    ];
    let (ids, labels) = template.encode(&conversations, &tokenizer).unwrap();
    let rendered = "system\nBe brief.\nuser\nOne?\nassistant\n1\nuser\nTwo?\nassistant\n2\n";
    let mut expected_ids = vec![tokenizer.bos_id()];
    expected_ids.extend(tokenizer.encode(rendered, false, false));
    expected_ids.push(tokenizer.eos_id());
    assert_eq!(ids, expected_ids);
    assert_eq!(ChatTemplate::VERSION, "toy-chat-v1");

    let mut supervised = std::collections::BTreeSet::new();
    let mut cursor = 1;
    for turn in &conversations {
        let prefix = tokenizer.encode(&format!("{}\n", turn.role), false, false);
        let content = tokenizer.encode(&turn.content, false, false);
        cursor += prefix.len();
        if turn.role == "assistant" {
            supervised.extend(cursor..cursor + content.len());
        }
        cursor += content.len() + 1;
    }
    supervised.insert(ids.len() - 1);
    let expected_labels: Vec<i64> = (0..ids.len())
        .map(|index| {
            if supervised.contains(&(index + 1)) {
                ids[index + 1]
            } else {
                -100
            }
        })
        .collect();
    assert_eq!(labels, expected_labels);
    assert_eq!(labels.last(), Some(&-100));
}

#[test]
fn chat_template_rejects_invalid_role_content_and_order() {
    let tokenizer = ByteTokenizer::new();
    let template = ChatTemplate::new();
    let invalid = vec![
        vec![],
        vec![turn("user", "missing answer")],
        vec![turn("assistant", "no question"), turn("user", "late")],
        vec![turn("user", "Q"), turn("narrator", "A")],
        vec![turn("user", "Q"), turn("assistant", " ")],
        vec![
            turn("user", "Q1"),
            turn("user", "Q2"),
            turn("assistant", "A"),
        ],
        vec![
            turn("system", "S"),
            turn("system", "S2"),
            turn("user", "Q"),
            turn("assistant", "A"),
        ],
    ];
    for conversation in invalid {
        assert!(
            template.encode(&conversation, &tokenizer).is_err(),
            "{conversation:?}"
        );
    }
}

#[test]
fn jsonl_reader_is_strict_and_adds_path_and_line_context() {
    let directory = TempDir::new();
    let valid = directory.write("{\"text\":\"Blue\"}\n");
    assert_eq!(
        read_jsonl(&valid, "pretrain").unwrap(),
        [json!({"text": "Blue"})]
    );

    for (line, expected) in [
        ("{\"text\":broken}\n", ":1"),
        ("{\"text\":\"valid\"}\n\n", ":2"),
        ("{\"text\":\"\"}\n", ":1"),
        ("[1,2]\n", ":1"),
        ("{\"text\":NaN}\n", ":1"),
        ("{\"text\":Infinity}\n", ":1"),
        ("{\"text\":-Infinity}\n", ":1"),
    ] {
        let path = directory.write(line);
        let error = read_jsonl(&path, "pretrain").unwrap_err().to_string();
        assert!(error.contains(path.to_str().unwrap()), "{error}");
        assert!(error.contains(expected), "{error}");
    }
    assert!(read_jsonl(&valid, "unknown").is_err());

    let bad_role = directory.write(
        "{\"conversations\":[{\"role\":\"user\",\"content\":\"Q\"},{\"role\":\"wizard\",\"content\":\"A\"}]}\n",
    );
    let error = read_jsonl(&bad_role, "sft").unwrap_err().to_string();
    assert!(
        error.contains(bad_role.to_str().unwrap()) && error.contains(":1"),
        "{error}"
    );
}

#[test]
fn sha256_document_split_matches_reference_and_is_order_independent() {
    let rows: Vec<Value> = (0..12)
        .map(|index| json!({"text": format!("Document {index}")}))
        .collect();
    let (train, validation) = split_documents(&rows, 0.25).unwrap();
    assert_eq!(
        texts(&train),
        [
            "Document 1",
            "Document 2",
            "Document 4",
            "Document 5",
            "Document 6",
            "Document 7",
            "Document 9",
            "Document 10",
            "Document 11"
        ]
    );
    assert_eq!(
        texts(&validation),
        ["Document 0", "Document 3", "Document 8"]
    );
    assert_eq!(
        split_documents(&rows, 0.25).unwrap(),
        (train.clone(), validation.clone())
    );

    let reversed: Vec<Value> = rows.iter().rev().cloned().collect();
    let (reverse_train, reverse_validation) = split_documents(&reversed, 0.25).unwrap();
    assert_eq!(
        texts(&reverse_train),
        texts(&train).into_iter().rev().collect::<Vec<_>>()
    );
    assert_eq!(
        texts(&reverse_validation),
        texts(&validation).into_iter().rev().collect::<Vec<_>>()
    );
    assert_eq!(split_documents(&rows, 0.0).unwrap(), (rows.clone(), vec![]));
    assert_eq!(split_documents(&rows, 1.0).unwrap(), (vec![], rows.clone()));
    for fraction in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
        assert!(split_documents(&rows, fraction).is_err());
    }
}

#[test]
fn tensor_batches_preserve_truncation_padding_and_assistant_masks() {
    let tokenizer = ByteTokenizer::new();
    let template = ChatTemplate::new();
    let rows = [json!({"text": "A"})];
    let Batch {
        input_ids,
        labels,
        attention_mask,
    } = pretrain_batch(&rows, &tokenizer, 4, &[0]).unwrap();
    assert_eq!(input_ids.to_vec2::<u32>().unwrap(), [[258, 65, 259, 257]]);
    assert_eq!(labels.to_vec2::<i64>().unwrap(), [[65, 259, -100, -100]]);
    assert_eq!(attention_mask.to_vec2::<u32>().unwrap(), [[1, 1, 1, 0]]);

    let long_rows = [json!({"text": "ABCDE"})];
    let batch = pretrain_batch(&long_rows, &tokenizer, 4, &[0]).unwrap();
    assert_eq!(
        batch.input_ids.to_vec2::<u32>().unwrap(),
        [[258, 65, 66, 67]]
    );
    assert_eq!(batch.labels.to_vec2::<i64>().unwrap(), [[65, 66, 67, 68]]);

    let row = json!({"conversations": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Yo"}]});
    let turns = vec![turn("user", "Hi"), turn("assistant", "Yo")];
    let (ids, expected_labels) = template.encode(&turns, &tokenizer).unwrap();
    let batch = sft_batch(&[row], &tokenizer, &template, ids.len() + 2, &[0]).unwrap();
    let actual_ids = batch.input_ids.to_vec2::<u32>().unwrap().remove(0);
    let actual_labels = batch.labels.to_vec2::<i64>().unwrap().remove(0);
    assert_eq!(
        actual_ids[..ids.len()],
        ids.iter().map(|&id| id as u32).collect::<Vec<_>>()
    );
    assert_eq!(
        actual_labels[..ids.len() - 1],
        expected_labels[..ids.len() - 1]
    );
    assert!(
        actual_labels[ids.len() - 1..]
            .iter()
            .all(|&label| label == -100)
    );
    assert!(pretrain_batch(&rows, &tokenizer, 0, &[0]).is_err());
    assert!(pretrain_batch(&rows, &tokenizer, 4, &[]).is_err());
    assert!(pretrain_batch(&rows, &tokenizer, 4, &[1]).is_err());
}

#[test]
fn model_config_rejects_invalid_dimensions_and_numerics() {
    tiny_config().validate().unwrap();
    let mut invalid = vec![
        ModelConfig {
            vocab_size: 0,
            ..tiny_config()
        },
        ModelConfig {
            hidden_size: 0,
            ..tiny_config()
        },
        ModelConfig {
            hidden_size: 30,
            num_heads: 4,
            ..tiny_config()
        },
        ModelConfig {
            hidden_size: 30,
            num_heads: 2,
            ..tiny_config()
        },
        ModelConfig {
            num_layers: 0,
            ..tiny_config()
        },
        ModelConfig {
            num_heads: 0,
            ..tiny_config()
        },
        ModelConfig {
            max_seq_len: 0,
            ..tiny_config()
        },
        ModelConfig {
            rope_theta: 0.0,
            ..tiny_config()
        },
        ModelConfig {
            rms_norm_eps: f64::NAN,
            ..tiny_config()
        },
    ];
    invalid.push(ModelConfig {
        rope_theta: f64::INFINITY,
        ..tiny_config()
    });
    for config in invalid {
        assert!(config.validate().is_err(), "{config:?}");
        assert!(ToyModel::new(config, 7).is_err());
    }
}

#[test]
fn model_output_is_shaped_and_output_embedding_is_tied() {
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    let input = Tensor::from_vec(
        (0..10).map(|v| v % 260).collect::<Vec<u32>>(),
        (2, 5),
        &Device::Cpu,
    )
    .unwrap();
    let logits = model.forward(&input).unwrap();
    assert_eq!(logits.dims(), &[2, 5, 260]);
    assert_eq!(logits.dtype(), DType::F32);
    assert!(std::ptr::eq(
        model.token_embedding().as_tensor(),
        model.output_weight().as_tensor()
    ));
    let config = tiny_config();
    let expected = config.vocab_size * config.hidden_size
        + config.num_layers
            * (16 * config.hidden_size * config.hidden_size + 2 * config.hidden_size)
        + config.hidden_size;
    assert_eq!(model.parameter_count(), expected);
    assert_eq!(
        model
            .named_parameters()
            .iter()
            .map(|(_, var)| var.elem_count())
            .sum::<usize>(),
        expected
    );
}

#[test]
fn future_tokens_cannot_change_earlier_logits() {
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    let original = tensor_ids(&[258, 10, 20, 30, 40, 50]);
    let changed = tensor_ids(&[258, 10, 20, 200, 201, 202]);
    let original_logits = model
        .forward(&original)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap()
        .remove(0);
    let changed_logits = model
        .forward(&changed)
        .unwrap()
        .to_vec3::<f32>()
        .unwrap()
        .remove(0);
    for position in 0..3 {
        for token in 0..260 {
            let difference =
                (original_logits[position][token] - changed_logits[position][token]).abs();
            assert!(
                difference <= 1e-6,
                "position {position}, token {token}: {difference}"
            );
        }
    }
    let later_changed = (3..6).any(|position| {
        (0..260).any(|token| {
            (original_logits[position][token] - changed_logits[position][token]).abs() > 1e-6
        })
    });
    assert!(later_changed);
}

#[test]
fn forward_reports_context_and_input_contract_errors() {
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    let too_long = tensor_ids(&[1; 33]);
    let error = model.forward(&too_long).unwrap_err().to_string();
    assert!(
        error.contains("33") && error.contains("max_seq_len 32"),
        "{error}"
    );
    let wrong_dtype = Tensor::zeros((1, 2), DType::I64, &Device::Cpu).unwrap();
    assert!(
        model
            .forward(&wrong_dtype)
            .unwrap_err()
            .to_string()
            .contains("u32")
    );
}

#[test]
fn cached_and_uncached_generation_have_token_parity() {
    let tokenizer = ByteTokenizer::new();
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    let cached = model
        .generate(&tokenizer, "hello", 4, GenerationMode::Cached)
        .unwrap();
    let uncached = model
        .generate(&tokenizer, "hello", 4, GenerationMode::Uncached)
        .unwrap();
    assert_eq!(cached, uncached);
    assert_eq!(
        cached,
        model
            .generate(&tokenizer, "hello", 4, GenerationMode::Cached)
            .unwrap()
    );
}

#[test]
fn generation_limits_new_tokens_and_stops_after_eos() {
    let tokenizer = ByteTokenizer::new();
    for mode in [GenerationMode::Cached, GenerationMode::Uncached] {
        let model = ToyModel::new(tiny_config(), 7).unwrap();
        force_next_token(&model, 65);
        assert_eq!(
            model
                .generate(&tokenizer, "A longer prompt", 4, mode)
                .unwrap(),
            [65, 65, 65, 65]
        );
        assert_eq!(
            model.generate(&tokenizer, "ignored", 0, mode).unwrap(),
            Vec::<i64>::new()
        );

        force_next_token(&model, tokenizer.eos_id());
        assert_eq!(model.generate(&tokenizer, "hello", 8, mode).unwrap(), [259]);
    }
}

#[test]
fn generation_rejects_overlength_context_and_unknown_modes() {
    let tokenizer = ByteTokenizer::new();
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    for mode in [GenerationMode::Cached, GenerationMode::Uncached] {
        let error = model
            .generate(&tokenizer, &"x".repeat(32), 1, mode)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("33") && error.contains("max_seq_len 32"),
            "{error}"
        );
    }
    assert!(
        "sample"
            .parse::<GenerationMode>()
            .unwrap_err()
            .to_string()
            .contains("generation mode")
    );
}

#[test]
fn bundled_fixtures_remain_readable() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let pretrain = read_jsonl(root.join("data/pretrain.jsonl"), "pretrain").unwrap();
    let sft = read_jsonl(root.join("data/sft.jsonl"), "sft").unwrap();
    assert!(pretrain.len() >= 32);
    assert!(sft.len() >= 16);
}
