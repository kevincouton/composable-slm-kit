use super::{Encoder, OwnedRng};
use crate::data::Span;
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
