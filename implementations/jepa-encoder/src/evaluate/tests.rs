use super::{HoldoutFamilies, collect_holdout, diagnose, evaluate_families, evaluate_holdout};
use crate::{
    Config,
    data::{JepaRecord, Span, Split},
    model::Jepa,
};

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

    let rounded = diagnose(&[vec![0.0], vec![0.0000001]]).unwrap();
    assert_eq!(rounded.unique_count, 1);
    assert!(!rounded.passes());
}

fn holdout_record() -> JepaRecord {
    JepaRecord {
        text: "abcdefgh".into(),
        context_spans: vec![Span { start: 0, end: 1 }, Span { start: 2, end: 4 }],
        target_spans: vec![Span { start: 4, end: 6 }, Span { start: 6, end: 8 }],
        split: Split::Holdout,
    }
}

#[test]
fn holdout_collection_appends_each_family_once_per_target() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let record = holdout_record();
    let mut training = record.clone();
    training.text = "training".into();
    training.split = Split::Train;
    let families = collect_holdout(&model, &[training, record.clone()]).unwrap();
    assert_eq!(families.context.len(), 2);
    assert_eq!(families.target.len(), 2);
    assert_eq!(families.predicted.len(), 2);

    let pass = model.forward_record(&record).unwrap();
    let context = pass.context.to_vec1::<f32>().unwrap();
    assert_eq!(families.context, vec![context.clone(), context]);
    for index in 0..2 {
        assert_eq!(
            families.target[index],
            pass.targets[index].to_vec1::<f32>().unwrap()
        );
        assert_eq!(
            families.predicted[index],
            pass.predictions[index].to_vec1::<f32>().unwrap()
        );
    }
}

#[test]
fn workflow_evaluation_applies_all_family_gates() {
    let model = Jepa::new(Config::canonical()).unwrap();
    let mut second = holdout_record();
    second.text = "ijklmnop".into();
    let diagnostics = evaluate_holdout(&model, &[holdout_record(), second]).unwrap();
    assert!(diagnostics.context.passes());
    assert!(diagnostics.target.passes());
    assert!(diagnostics.predicted.passes());

    let diverse = || vec![vec![1.0, 2.0], vec![3.0, 5.0]];
    let nonfinite = HoldoutFamilies {
        context: diverse(),
        target: vec![vec![f32::NAN, 0.0], vec![1.0, 2.0]],
        predicted: diverse(),
    };
    let error = evaluate_families(&nonfinite).unwrap_err().to_string();
    assert!(error.contains("target"), "{error}");
}
