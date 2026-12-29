use super::{Encoder, Jepa, OwnedRng, Predictor};
use crate::{
    Config,
    data::{JepaRecord, Span, Split},
};
use candle_core::{DType, Device, Tensor};

#[test]
fn encoder_has_2920_parameters_and_absolute_positions() {
    let mut rng = OwnedRng::new(13);
    let encoder = Encoder::new(&mut rng).unwrap();
    assert_eq!(
        encoder
            .named_parameters()
            .values()
            .map(|value| value.elem_count())
            .sum::<usize>(),
        2_920
    );
    let first = encoder
        .encode("aa", Span::new("aa", 0, 1).unwrap())
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let second = encoder
        .encode("aa", Span::new("aa", 1, 2).unwrap())
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_ne!(
        first, second,
        "absolute position must affect identical bytes"
    );
}

#[test]
fn seeded_initialization_is_owned_and_repeatable() {
    let a = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    let b = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    for (name, parameter) in a.named_parameters() {
        assert_eq!(
            parameter.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            b.named_parameters()[&name]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }
}

#[test]
fn parameters_have_exact_names_shapes_and_cpu_f32_storage() {
    let encoder = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    let parameters = encoder.named_parameters();
    assert_eq!(parameters.len(), 4);
    for (name, shape) in [
        ("token_embedding", &[260, 8][..]),
        ("position_embedding", &[96, 8][..]),
        ("projection_weight", &[8, 8][..]),
        ("projection_bias", &[8][..]),
    ] {
        let parameter = &parameters[name];
        assert_eq!(parameter.dims(), shape, "wrong shape for {name}");
        assert_eq!(parameter.dtype(), DType::F32, "wrong dtype for {name}");
        assert!(parameter.device().same_device(&Device::Cpu));
    }
}

#[test]
fn encoding_uses_span_byte_length_pooling_and_biased_tanh_projection() {
    let encoder = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    let parameters = encoder.named_parameters();
    let text = "aéb";
    let span = Span::new(text, 1, 4).unwrap();
    let output = encoder.encode(text, span).unwrap();
    let token = parameters["token_embedding"]
        .as_tensor()
        .to_vec2::<f32>()
        .unwrap();
    let position = parameters["position_embedding"]
        .as_tensor()
        .to_vec2::<f32>()
        .unwrap();
    let weight = parameters["projection_weight"]
        .as_tensor()
        .to_vec2::<f32>()
        .unwrap();
    let bias = parameters["projection_bias"]
        .as_tensor()
        .to_vec1::<f32>()
        .unwrap();
    let bytes = text.as_bytes();
    let mut pooled = [0.0_f32; 8];
    for offset in span.start..span.end {
        for (dimension, value) in pooled.iter_mut().enumerate() {
            *value += token[bytes[offset] as usize][dimension] + position[offset][dimension];
        }
    }
    for value in &mut pooled {
        *value /= (span.end - span.start) as f32;
    }
    let expected = (0..8)
        .map(|row| {
            (bias[row]
                + (0..8)
                    .map(|column| pooled[column] * weight[row][column])
                    .sum::<f32>())
            .tanh()
        })
        .collect::<Vec<_>>();
    let actual = output.to_vec1::<f32>().unwrap();
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn encoding_returns_eight_finite_f32_values() {
    let encoder = Encoder::new(&mut OwnedRng::new(13)).unwrap();
    let text = "finite";
    let output = encoder
        .encode(text, Span::new(text, 0, text.len()).unwrap())
        .unwrap();
    assert_eq!(output.dims(), &[8]);
    assert_eq!(output.rank(), 1);
    assert_eq!(output.dtype(), DType::F32);
    assert!(output.device().same_device(&Device::Cpu));
    assert!(
        output
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );
}

#[test]
fn linear_applies_row_major_weight_and_bias() {
    let input = Tensor::from_vec(vec![1.0_f32, 2.0], 2, &Device::Cpu).unwrap();
    let weight = Tensor::from_vec(vec![1.0_f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu).unwrap();
    let bias = Tensor::from_vec(vec![0.5_f32, -0.5], 2, &Device::Cpu).unwrap();
    assert_eq!(
        super::linear(&input, &weight, &bias)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap(),
        vec![5.5, 10.5]
    );
}

#[test]
fn target_position_and_context_change_predictions() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let context = Tensor::from_vec(vec![0.1_f32; 8], 8, &Device::Cpu).unwrap();
    let other = Tensor::from_vec(vec![0.2_f32; 8], 8, &Device::Cpu).unwrap();
    let first = model
        .predictor
        .forward(&context, Span { start: 2, end: 5 }, 4)
        .unwrap();
    let shifted = model
        .predictor
        .forward(&context, Span { start: 4, end: 7 }, 4)
        .unwrap();
    let changed = model
        .predictor
        .forward(&other, Span { start: 2, end: 5 }, 4)
        .unwrap();
    assert_ne!(
        first.to_vec1::<f32>().unwrap(),
        shifted.to_vec1::<f32>().unwrap()
    );
    assert_ne!(
        first.to_vec1::<f32>().unwrap(),
        changed.to_vec1::<f32>().unwrap()
    );
}

#[test]
fn predictor_conditioning_has_an_independent_known_answer() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let parameters = model.named_parameters();
    let context = (0..8)
        .map(|index| (index as f32 - 3.5) / 10.0)
        .collect::<Vec<_>>();
    let target = Span { start: 2, end: 5 };
    let context_length = 7;
    let actual = model
        .predictor
        .forward(
            &Tensor::from_vec(context.clone(), 8, &Device::Cpu).unwrap(),
            target,
            context_length,
        )
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    let input = context
        .into_iter()
        .chain([2.0 / 96.0, 5.0 / 96.0, 3.0 / 96.0, 7.0 / 96.0])
        .collect::<Vec<_>>();
    let hidden_weight = parameters["predictor.hidden_weight"]
        .as_tensor()
        .to_vec2::<f32>()
        .unwrap();
    let hidden_bias = parameters["predictor.hidden_bias"]
        .as_tensor()
        .to_vec1::<f32>()
        .unwrap();
    let output_weight = parameters["predictor.output_weight"]
        .as_tensor()
        .to_vec2::<f32>()
        .unwrap();
    let output_bias = parameters["predictor.output_bias"]
        .as_tensor()
        .to_vec1::<f32>()
        .unwrap();
    let hidden = (0..8)
        .map(|row| {
            (hidden_bias[row]
                + (0..12)
                    .map(|column| input[column] * hidden_weight[row][column])
                    .sum::<f32>())
            .tanh()
        })
        .collect::<Vec<_>>();
    let expected = (0..8)
        .map(|row| {
            output_bias[row]
                + (0..8)
                    .map(|column| hidden[column] * output_weight[row][column])
                    .sum::<f32>()
        })
        .collect::<Vec<_>>();
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-6, "{actual} != {expected}");
    }
}

#[test]
fn predictor_requires_an_eight_element_vector_context() {
    let model = Jepa::new(Config::canonical()).unwrap();
    for context in [
        Tensor::from_vec(vec![0.1; 7], 7, &Device::Cpu).unwrap(),
        Tensor::from_vec(vec![0.1; 8], (1, 8), &Device::Cpu).unwrap(),
        Tensor::from_vec(vec![0.1; 16], (2, 8), &Device::Cpu).unwrap(),
    ] {
        assert!(
            model
                .predictor
                .forward(&context, Span { start: 2, end: 5 }, 4)
                .is_err(),
            "accepted context shape {:?}",
            context.dims()
        );
    }
}

#[test]
fn target_starts_identical_and_combined_counts_are_exact() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let trainable = model.named_parameters();
    assert_eq!(
        trainable
            .values()
            .map(|value| value.elem_count())
            .sum::<usize>(),
        3_096
    );
    assert_eq!(trainable.len(), 8);
    assert_eq!(
        trainable.keys().map(String::as_str).collect::<Vec<_>>(),
        vec![
            "context.position_embedding",
            "context.projection_bias",
            "context.projection_weight",
            "context.token_embedding",
            "predictor.hidden_bias",
            "predictor.hidden_weight",
            "predictor.output_bias",
            "predictor.output_weight",
        ]
    );
    assert_eq!(
        trainable
            .iter()
            .filter(|(name, _)| name.starts_with("predictor."))
            .map(|(_, value)| value.elem_count())
            .sum::<usize>(),
        176
    );
    let target = model.target.named_tensors();
    assert_eq!(target.len(), 4);
    assert_eq!(
        trainable
            .values()
            .map(|value| value.elem_count())
            .sum::<usize>()
            + target.values().map(Tensor::elem_count).sum::<usize>(),
        6_016
    );
    for (name, target) in target {
        let context_name = name.strip_prefix("target.").unwrap();
        assert_eq!(
            target.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            model.context.named_parameters()[context_name]
                .as_tensor()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }
}

#[test]
fn jepa_initialization_uses_one_owned_repeatable_stream() {
    let mut rng = OwnedRng::new(13);
    let context = Encoder::new(&mut rng).unwrap();
    let predictor = Predictor::new(&mut rng).unwrap();
    let model = Jepa::new(Config::canonical()).unwrap();
    let parameters = model.named_parameters();
    for (name, parameter) in context.named_parameters() {
        assert_eq!(
            parameters[&format!("context.{name}")]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            parameter.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
    for (name, parameter) in predictor.named_parameters() {
        assert_eq!(
            parameters[&format!("predictor.{name}")]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            parameter.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
    }
    let repeated = Jepa::new(Config::canonical()).unwrap();
    for (name, parameter) in parameters {
        assert_eq!(
            parameter.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            repeated.named_parameters()[&name]
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        );
    }
}

fn forward_record_fixture() -> JepaRecord {
    JepaRecord {
        text: "abcdefgh".into(),
        context_spans: vec![Span { start: 0, end: 1 }, Span { start: 2, end: 4 }],
        target_spans: vec![Span { start: 4, end: 6 }, Span { start: 6, end: 8 }],
        split: Split::Train,
    }
}

#[test]
fn forward_record_mean_pools_contexts_and_sums_byte_lengths() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let record = forward_record_fixture();
    let pass = model.forward_record(&record).unwrap();
    let first = model
        .context
        .encode(&record.text, record.context_spans[0])
        .unwrap();
    let second = model
        .context
        .encode(&record.text, record.context_spans[1])
        .unwrap();
    let expected_context = ((first + second).unwrap() / 2.0).unwrap();
    assert_eq!(
        pass.context.to_vec1::<f32>().unwrap(),
        expected_context.to_vec1::<f32>().unwrap()
    );
    assert_eq!(pass.predictions.len(), 2);
    assert_eq!(pass.targets.len(), 2);
    for (index, target) in record.target_spans.iter().enumerate() {
        let expected_prediction = model
            .predictor
            .forward(&expected_context, *target, 3)
            .unwrap();
        let expected_target = model.target.encode(&record.text, *target).unwrap();
        assert_eq!(
            pass.predictions[index].to_vec1::<f32>().unwrap(),
            expected_prediction.to_vec1::<f32>().unwrap()
        );
        assert_eq!(
            pass.targets[index].to_vec1::<f32>().unwrap(),
            expected_target.to_vec1::<f32>().unwrap()
        );
    }
}

#[test]
fn forward_record_does_not_backpropagate_into_target_parameters() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let pass = model.forward_record(&forward_record_fixture()).unwrap();
    let loss = (&pass.predictions[0] - &pass.targets[0])
        .unwrap()
        .sqr()
        .unwrap()
        .mean_all()
        .unwrap();
    let backward = loss.backward().unwrap();
    for (name, target) in model.target.named_tensors() {
        assert!(
            backward.get(&target).is_none(),
            "{name} received a gradient"
        );
    }
}

#[test]
fn context_var_updates_cannot_mutate_target_storage() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let before = model
        .target
        .named_tensors()
        .into_iter()
        .map(|(name, tensor)| {
            (
                name,
                tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            )
        })
        .collect::<Vec<_>>();
    for (_, parameter) in model.context.named_parameters() {
        let updated = Tensor::ones(parameter.dims(), DType::F32, &Device::Cpu).unwrap();
        parameter.set(&updated).unwrap();
    }
    let targets = model.target.named_tensors();
    for (name, expected) in before {
        let actual = targets[&name]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(actual, expected, "context update mutated {name}");
    }
}
