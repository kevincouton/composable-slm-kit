use super::{AdamW, batch_loss, global_norm_and_scale, mse, train, update_target};
use crate::{
    Config,
    data::{JepaRecord, Span, Split},
    model::Jepa,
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

fn bundled_jepa() -> Vec<JepaRecord> {
    crate::data::load_bundled().unwrap().0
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
        let before: BTreeMap<String, Vec<f32>> = model
            .target
            .named_tensors()
            .into_iter()
            .map(|(name, tensor)| {
                (
                    name,
                    tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                )
            })
            .collect();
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
            let expected = if ema == 1.0 {
                old.clone()
            } else {
                context.flatten_all().unwrap().to_vec1::<f32>().unwrap()
            };
            assert_eq!(
                target.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                expected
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
    assert!(
        losses
            .iter()
            .all(|x| { x.loss.is_finite() && x.loss >= 0.0 && x.gradient_norm.is_finite() })
    );
}

#[test]
fn batch_loss_means_targets_not_records() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let first = JepaRecord {
        text: "Red and blue make purple.".into(),
        context_spans: vec![Span { start: 0, end: 3 }, Span { start: 8, end: 12 }],
        target_spans: vec![Span { start: 13, end: 17 }, Span { start: 18, end: 24 }],
        split: Split::Train,
    };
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
    let actual = batch_loss(&model, &[first, second])
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((actual - expected).abs() < 1e-7);
}

#[test]
fn nan_parameter_is_a_training_error() {
    let config = Config::canonical().with_steps(1).unwrap();
    let mut model = Jepa::new(config).unwrap();
    let parameter = model
        .context
        .named_parameters()
        .remove("token_embedding")
        .unwrap();
    parameter
        .set(
            &Tensor::from_vec(
                vec![f32::NAN; parameter.elem_count()],
                parameter.shape().clone(),
                &Device::Cpu,
            )
            .unwrap(),
        )
        .unwrap();
    assert!(
        train(&mut model, &bundled_jepa(), config)
            .unwrap_err()
            .to_string()
            .contains("non-finite")
    );
}
