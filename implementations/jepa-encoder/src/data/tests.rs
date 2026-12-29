use super::{ByteTokenizer, Span};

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
