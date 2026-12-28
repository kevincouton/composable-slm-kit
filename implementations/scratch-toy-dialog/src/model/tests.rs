use super::*;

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

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= 1e-6,
            "index {index}: {actual} != {expected}"
        );
    }
}

#[test]
fn rms_norm_matches_small_golden() {
    let norm = RmsNorm::new(2, 1e-5).unwrap();
    let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 2, 2), &Device::Cpu).unwrap();
    let actual = norm
        .forward(&input)
        .unwrap()
        .reshape(4)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_close(&actual, &[0.6324543, 1.2649086, 0.8485278, 1.1313704]);
}

#[test]
fn rotary_uses_interleaved_pairs_and_absolute_position() {
    let rotary = Rotary::new(4, 4, 10_000.0);
    let input = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &Device::Cpu).unwrap();
    let actual = rotary
        .apply(&input, 1)
        .unwrap()
        .reshape(4)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_close(&actual, &[-1.1426396, 1.9220756, 2.9598508, 4.0297995]);
    let unchanged = rotary
        .apply(&input, 0)
        .unwrap()
        .reshape(4)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_close(&unchanged, &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn swiglu_matches_small_golden() {
    let mut rng = Rng(7);
    let layer = FeedForward::new(1, &mut rng).unwrap();
    layer
        .gate
        .weight
        .set(&Tensor::from_vec(vec![1.0f32, 0.0, -1.0, 2.0], (4, 1), &Device::Cpu).unwrap())
        .unwrap();
    layer
        .up
        .weight
        .set(&Tensor::from_vec(vec![0.5f32, 1.0, 2.0, -1.0], (4, 1), &Device::Cpu).unwrap())
        .unwrap();
    layer
        .down
        .weight
        .set(&Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu).unwrap())
        .unwrap();
    let input = Tensor::from_vec(vec![1.5f32], (1, 1, 1), &Device::Cpu).unwrap();
    let actual = layer
        .forward(&input)
        .unwrap()
        .reshape(1)
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_close(&actual, &[-18.689308]);
}

#[test]
fn cached_last_logits_match_uncached_at_every_step() {
    let model = ToyModel::new(tiny_config(), 7).unwrap();
    let tokenizer = ByteTokenizer::new();
    let mut context = tokenizer.encode("hello", true, false);
    let mut cache = vec![LayerCache::default(); model.config.num_layers];
    for step in 0..4 {
        let full_ids = Tensor::from_vec(
            context.iter().map(|&id| id as u32).collect::<Vec<_>>(),
            (1, context.len()),
            &Device::Cpu,
        )
        .unwrap();
        let uncached = model.forward(&full_ids).unwrap();
        let cached_ids = if step == 0 {
            full_ids.clone()
        } else {
            Tensor::from_vec(vec![*context.last().unwrap() as u32], (1, 1), &Device::Cpu).unwrap()
        };
        let cached = model.forward_cached(&cached_ids, &mut cache).unwrap();
        let uncached_last = uncached
            .narrow(1, context.len() - 1, 1)
            .unwrap()
            .reshape(model.config.vocab_size)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let cached_last = cached
            .narrow(1, cached_ids.dim(1).unwrap() - 1, 1)
            .unwrap()
            .reshape(model.config.vocab_size)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_close(&cached_last, &uncached_last);
        let next = uncached
            .narrow(1, context.len() - 1, 1)
            .unwrap()
            .reshape(model.config.vocab_size)
            .unwrap()
            .argmax(0)
            .unwrap()
            .to_scalar::<u32>()
            .unwrap();
        context.push(i64::from(next));
        if i64::from(next) == tokenizer.eos_id() {
            break;
        }
    }
}
