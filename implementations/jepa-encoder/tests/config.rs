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
