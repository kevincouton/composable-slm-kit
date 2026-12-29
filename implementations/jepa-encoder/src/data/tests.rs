use super::{
    ByteTokenizer, JepaRecord, RetrievalRecord, RetrievalSplit, Span, Split, load_bundled,
    load_jepa, load_retrieval, parse_jepa_line, parse_retrieval_line, validate_partitions,
};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn tokenizer_is_versioned_identity_without_markers() {
    let tokenizer = ByteTokenizer::new();
    assert_eq!(tokenizer.encode("Aé"), vec![65, 195, 169]);
    assert_eq!(tokenizer.vocab_size(), 260);
    assert_eq!(
        tokenizer.fingerprint(),
        "9828b0dca92105e5a72ebf383c3d9c14c43cb89345841f7f4fea5adb12495e40"
    );
}

#[test]
fn spans_are_ordered_bounded_nonempty_utf8_byte_ranges() {
    assert_eq!(Span::new("aé", 1, 3).unwrap(), Span { start: 1, end: 3 });
    for (start, end) in [(0, 0), (2, 1), (0, 4), (1, 2)] {
        assert!(Span::new("aé", start, end).is_err(), "{start}..{end}");
    }
    assert!(Span::new(&"x".repeat(97), 0, 97).is_err());
}

fn retrieval_record(text: &str, label: &str, split: RetrievalSplit) -> RetrievalRecord {
    RetrievalRecord {
        text: text.into(),
        span: Span { start: 0, end: 1 },
        label: label.into(),
        split,
    }
}

fn jepa_record(text: &str, split: Split) -> JepaRecord {
    JepaRecord {
        text: text.into(),
        context_spans: vec![Span { start: 0, end: 1 }],
        target_spans: vec![Span { start: 2, end: 3 }],
        split,
    }
}

fn valid_partitions() -> (Vec<JepaRecord>, Vec<RetrievalRecord>) {
    (
        vec![
            jepa_record("abcd", Split::Train),
            jepa_record("wxyz", Split::Holdout),
        ],
        vec![
            retrieval_record("berry", "warm", RetrievalSplit::Support),
            retrieval_record("sky", "cool", RetrievalSplit::Support),
            retrieval_record("tomato", "warm", RetrievalSplit::Query),
            retrieval_record("ocean", "cool", RetrievalSplit::Query),
        ],
    )
}

#[test]
fn malformed_records_have_file_line_without_record_echo() {
    let secret = "do-not-echo-this-record";
    let error = parse_jepa_line(
        Path::new("fixture.jsonl"),
        7,
        &format!(
            "{{\"text\":\"{secret}\",\"context_spans\":[],\"target_spans\":[],\"split\":\"train\",\"extra\":1}}"
        ),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fixture.jsonl:7"));
    assert!(error.contains("unknown field"));
    assert!(!error.contains(secret));

    let error = parse_jepa_line(
        Path::new("fixture.jsonl"),
        8,
        &format!(
            "{{\"text\":\"{secret}\",\"context_spans\":[[0,1]],\"target_spans\":[[999,1000]],\"split\":\"train\"}}"
        ),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("fixture.jsonl:8"));
    assert!(!error.contains(secret));
}

#[test]
fn jepa_invalid_split_does_not_echo_value() {
    let secret = "jepa-split-value-7f3a9c";
    let json = format!(
        "{{\"text\":\"ab\",\"context_spans\":[[0,1]],\"target_spans\":[[1,2]],\"split\":\"{secret}\"}}"
    );
    let error = parse_jepa_line(Path::new("fixture.jsonl"), 21, &json)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fixture.jsonl:21"), "{error}");
    assert!(!error.contains(secret), "{error}");
}

#[test]
fn jepa_unknown_field_does_not_echo_name() {
    let secret = "jepa-field-name-51bd82";
    let json = format!(
        "{{\"text\":\"ab\",\"context_spans\":[[0,1]],\"target_spans\":[[1,2]],\"split\":\"train\",\"{secret}\":1}}"
    );
    let error = parse_jepa_line(Path::new("fixture.jsonl"), 22, &json)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fixture.jsonl:22"), "{error}");
    assert!(error.contains("unknown field"), "{error}");
    assert!(!error.contains(secret), "{error}");
}

#[test]
fn retrieval_invalid_split_does_not_echo_value() {
    let secret = "retrieval-split-value-64ce10";
    let json =
        format!("{{\"text\":\"ab\",\"span\":[0,1],\"label\":\"warm\",\"split\":\"{secret}\"}}");
    let error = parse_retrieval_line(Path::new("fixture.jsonl"), 23, &json)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fixture.jsonl:23"), "{error}");
    assert!(!error.contains(secret), "{error}");
}

#[test]
fn retrieval_unknown_field_does_not_echo_name() {
    let secret = "retrieval-field-name-98af47";
    let json = format!(
        "{{\"text\":\"ab\",\"span\":[0,1],\"label\":\"warm\",\"split\":\"support\",\"{secret}\":1}}"
    );
    let error = parse_retrieval_line(Path::new("fixture.jsonl"), 24, &json)
        .unwrap_err()
        .to_string();
    assert!(error.contains("fixture.jsonl:24"), "{error}");
    assert!(error.contains("unknown field"), "{error}");
    assert!(!error.contains(secret), "{error}");
}

#[test]
fn spans_overlap_and_retrieval_holdout_are_enforced() {
    let overlap =
        r#"{"text":"abcd","context_spans":[[0,2]],"target_spans":[[1,3]],"split":"train"}"#;
    assert!(parse_jepa_line(Path::new("x.jsonl"), 1, overlap).is_err());
    let train = jepa_record("abcd", Split::Train);
    let holdout = jepa_record("wxyz", Split::Holdout);
    let query = RetrievalRecord {
        text: "abcd".into(),
        span: Span { start: 0, end: 1 },
        label: "warm".into(),
        split: RetrievalSplit::Query,
    };
    let retrieval = vec![
        retrieval_record("berry", "warm", RetrievalSplit::Support),
        retrieval_record("sky", "cool", RetrievalSplit::Support),
        query.clone(),
        retrieval_record("ocean", "cool", RetrievalSplit::Query),
    ];
    assert!(validate_partitions(&[train.clone(), holdout.clone()], &retrieval).is_err());

    let mut different_span = retrieval;
    different_span[2].span = Span { start: 1, end: 2 };
    validate_partitions(&[train, holdout], &different_span).unwrap();

    let (jepa, mut support_duplicate) = valid_partitions();
    support_duplicate[0] = RetrievalRecord {
        split: RetrievalSplit::Support,
        ..support_duplicate[2].clone()
    };
    assert!(validate_partitions(&jepa, &support_duplicate).is_err());
}

#[test]
fn malformed_json_contracts_are_rejected() {
    let path = Path::new("fixture.jsonl");
    let jepa_cases = [
        r#"{"text":"","context_spans":[[0,1]],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[[0,1]],"target_spans":[],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[[0,1]],"target_spans":[[1,2]],"split":"test"}"#,
        r#"{"text":"ab","context_spans":[[0]],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[[0,1,2]],"target_spans":[[1,2]],"split":"train"}"#,
        r#"{"text":"ab","context_spans":[{"start":0,"end":1}],"target_spans":[[1,2]],"split":"train"}"#,
    ];
    for json in jepa_cases {
        assert!(parse_jepa_line(path, 2, json).is_err(), "{json}");
    }
    let empty_label = r#"{"text":"ab","span":[0,1],"label":"","split":"support"}"#;
    assert!(parse_retrieval_line(path, 3, empty_label).is_err());
    let unknown_retrieval_field =
        r#"{"text":"ab","span":[0,1],"label":"warm","split":"support","extra":1}"#;
    assert!(parse_retrieval_line(path, 3, unknown_retrieval_field).is_err());

    let support = vec![
        retrieval_record("a", "warm", RetrievalSplit::Support),
        retrieval_record("b", "cool", RetrievalSplit::Support),
    ];
    let query = vec![
        retrieval_record("c", "warm", RetrievalSplit::Query),
        retrieval_record("d", "cool", RetrievalSplit::Query),
    ];
    validate_partitions(&[], &[support.clone(), query.clone()].concat()).unwrap();
    let mut unknown = query.clone();
    unknown[0].label = "other".into();
    assert!(validate_partitions(&[], &[support.clone(), unknown].concat()).is_err());
    assert!(
        validate_partitions(&[], &[support[..1].to_vec(), query[..1].to_vec()].concat()).is_err()
    );
    assert!(validate_partitions(&[], &support).is_err());
    assert!(validate_partitions(&[], &query).is_err());

    let (_, retrieval) = valid_partitions();
    assert!(validate_partitions(&[jepa_record("abcd", Split::Train)], &retrieval).is_err());
    assert!(validate_partitions(&[jepa_record("wxyz", Split::Holdout)], &retrieval).is_err());
}

#[test]
fn bundled_fixtures_have_exact_raw_digests_and_disjoint_partitions() {
    let (jepa, retrieval, compatibility) = load_bundled().unwrap();
    assert_eq!(jepa.len(), 12);
    assert_eq!(jepa.iter().filter(|r| r.split == Split::Train).count(), 8);
    assert_eq!(jepa.iter().filter(|r| r.split == Split::Holdout).count(), 4);
    assert_eq!(jepa[0].text, "The berry is red.");
    assert_eq!(jepa[11].text, "The corn is yellow.");
    assert_eq!(retrieval.len(), 8);
    assert_eq!(
        retrieval
            .iter()
            .map(|r| r.label.as_str())
            .collect::<BTreeSet<_>>(),
        BTreeSet::from(["cool", "warm"])
    );
    assert_eq!(
        compatibility.tokenizer_fingerprint,
        ByteTokenizer::new().fingerprint()
    );
    assert_eq!(compatibility.fixture_sha256.len(), 2);
    assert_eq!(
        compatibility.fixture_sha256["jepa"],
        "c7b0625909d35b556bc2da04042a44f5a31214eb3345f184d3da1d75614144b2"
    );
    assert_eq!(
        compatibility.fixture_sha256["retrieval"],
        "2a31b37a6d8f0cb809758b36522f6c6af8f91c41aff4c34b7e4fc74023604cff"
    );

    let training_text = jepa
        .iter()
        .filter(|r| r.split == Split::Train)
        .map(|r| r.text.as_str())
        .collect::<BTreeSet<_>>();
    let support_text = retrieval
        .iter()
        .filter(|r| r.split == RetrievalSplit::Support)
        .map(|r| r.text.as_str())
        .collect::<BTreeSet<_>>();
    for query in retrieval
        .iter()
        .filter(|r| r.split == RetrievalSplit::Query)
    {
        assert!(!training_text.contains(query.text.as_str()));
        assert!(!support_text.contains(query.text.as_str()));
    }
}

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("jepa-encoder-data-{}-{nonce}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn file_loaders_reject_blank_lines_and_parse_valid_files() {
    let directory = TestDir::new();
    let jepa_path = directory.0.join("jepa.jsonl");
    let retrieval_path = directory.0.join("retrieval.jsonl");
    let train = r#"{"text":"abcd","context_spans":[[0,1]],"target_spans":[[2,3]],"split":"train"}"#;
    let holdout =
        r#"{"text":"wxyz","context_spans":[[0,1]],"target_spans":[[2,3]],"split":"holdout"}"#;
    fs::write(&jepa_path, format!("{train}\n{holdout}\n")).unwrap();
    let support_warm = r#"{"text":"a","span":[0,1],"label":"warm","split":"support"}"#;
    let support_cool = r#"{"text":"b","span":[0,1],"label":"cool","split":"support"}"#;
    let query_warm = r#"{"text":"c","span":[0,1],"label":"warm","split":"query"}"#;
    let query_cool = r#"{"text":"d","span":[0,1],"label":"cool","split":"query"}"#;
    fs::write(
        &retrieval_path,
        format!("{support_warm}\n{support_cool}\n{query_warm}\n{query_cool}\n"),
    )
    .unwrap();
    let jepa = load_jepa(&jepa_path).unwrap();
    let retrieval = load_retrieval(&retrieval_path).unwrap();
    assert_eq!(jepa.len(), 2);
    assert_eq!(retrieval.len(), 4);
    validate_partitions(&jepa, &retrieval).unwrap();

    fs::write(&jepa_path, format!("{train}\n \n{holdout}\n")).unwrap();
    let error = load_jepa(&jepa_path).unwrap_err().to_string();
    assert!(error.contains("jepa.jsonl:2"), "{error}");
    assert!(!error.contains("abcd"), "{error}");
    fs::write(
        &retrieval_path,
        format!("{support_warm}\n\n{support_cool}\n"),
    )
    .unwrap();
    let error = load_retrieval(&retrieval_path).unwrap_err().to_string();
    assert!(error.contains("retrieval.jsonl:2"), "{error}");
}
