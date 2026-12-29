use super::{AdamW, global_norm_and_scale, mse, update_target};
use crate::{
    Config,
    data::{JepaRecord, Span, Split},
    model::{Jepa, TargetEncoder},
};
use candle_core::{Device, Tensor, backprop::GradStore};
use std::collections::BTreeMap;

#[test]
fn mse_has_an_independent_known_answer() {
    let prediction = Tensor::from_vec(vec![1.0f32, -1.0, 2.0], 3, &Device::Cpu).unwrap();
    let target = Tensor::from_vec(vec![0.0f32, 1.0, 4.0], 3, &Device::Cpu)
        .unwrap()
        .detach();
    assert_eq!(
        mse(&prediction, &target)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap(),
        3.0
    );
}

#[test]
fn real_mse_gradient_step_decreases_objective() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let record = JepaRecord {
        text: "The berry is red.".into(),
        context_spans: vec![Span { start: 4, end: 9 }],
        target_spans: vec![Span { start: 13, end: 16 }],
        split: Split::Train,
    };
    let initial_pass = model.forward_record(&record).unwrap();
    let initial = mse(&initial_pass.predictions[0], &initial_pass.targets[0]).unwrap();
    let before = initial.to_scalar::<f32>().unwrap();
    let backward = initial.backward().unwrap();
    let gradients = model
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| (name, backward.get(parameter.as_tensor()).unwrap().detach()))
        .collect();
    let mut optimizer = AdamW::new(&model, 0.003).unwrap();
    optimizer.step(&model, &gradients, 1.0).unwrap();
    let updated = model.forward_record(&record).unwrap();
    let after = mse(&updated.predictions[0], &updated.targets[0])
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!(
        after < before,
        "MSE must descend: before={before}, after={after}"
    );
}

fn train_record() -> JepaRecord {
    JepaRecord {
        text: "The berry is red.".into(),
        context_spans: vec![Span { start: 4, end: 9 }],
        target_spans: vec![Span { start: 13, end: 16 }],
        split: Split::Train,
    }
}

fn tensor_map(target: &TargetEncoder) -> BTreeMap<String, Tensor> {
    target.named_tensors()
}

fn trainable_gradients(model: &Jepa, backward: &GradStore) -> BTreeMap<String, Tensor> {
    model
        .named_parameters()
        .into_iter()
        .map(|(name, parameter)| (name, backward.get(parameter.as_tensor()).unwrap().detach()))
        .collect()
}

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
        AdamW::new(&model, 0.003)
            .unwrap()
            .step(&model, &gradients, 1.0)
            .unwrap();
        update_target(&model.context, &mut model.target, ema).unwrap();
        let context_parameters = model.context.named_parameters();
        for (name, target) in model.target.named_tensors() {
            let context_name = name.strip_prefix("target.").unwrap();
            let old = &before[&name];
            let context = context_parameters[context_name].as_tensor();
            let expected = if ema == 1.0 { old } else { context };
            assert_eq!(
                target.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            );
        }
    }
}

#[test]
fn global_gradient_clip_has_known_answer() {
    let gradients = BTreeMap::from([(
        "context.projection_bias".into(),
        Tensor::from_vec(vec![3.0f32, 4.0], 2, &Device::Cpu).unwrap(),
    )]);
    let (norm, scale) = global_norm_and_scale(&gradients, 1.0).unwrap();
    assert_eq!(norm, 5.0);
    assert!((scale - 1.0 / (5.0 + 1e-6) as f32).abs() < 1e-8);
}
