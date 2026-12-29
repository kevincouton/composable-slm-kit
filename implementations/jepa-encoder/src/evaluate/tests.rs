use super::{
    HoldoutFamilies, LabeledEmbedding, acceptance, chance_accuracy, collect_holdout, cosine,
    diagnose, evaluate, evaluate_families, evaluate_holdout, evaluate_retrieval, nearest,
};
use crate::{
    Config,
    data::{JepaRecord, RetrievalSplit, Span, Split, load_bundled, validate_partitions},
    model::Jepa,
    train::train,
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

fn labeled(id: &str, label: &str, embedding: &[f32]) -> LabeledEmbedding {
    LabeledEmbedding {
        id: id.into(),
        label: label.into(),
        embedding: embedding.to_vec(),
    }
}

fn bundled_retrieval() -> Vec<crate::data::RetrievalRecord> {
    load_bundled().unwrap().1
}

#[test]
fn cosine_retrieval_and_ties_use_support_file_order() {
    let support = vec![
        labeled("first", "x", &[1.0, 0.0]),
        labeled("second", "y", &[0.0, 1.0]),
    ];
    let query = vec![0.9f32, 0.1];
    assert_eq!(nearest(&support, &query).unwrap().label, "x");
    assert_eq!(nearest(&support, &[1.0, 1.0]).unwrap().id, "first");
    assert!(
        (cosine(&[1.0, 0.0], &[1.0, 1.0]).unwrap() - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6
    );
}

#[test]
fn baselines_and_acceptance_preserve_equality() {
    let report = acceptance(0.5, 0.5, 0.5);
    assert!(report.accepted);
    assert_eq!(report.trained_vs_random, "equal");
    assert_eq!(report.trained_vs_chance, "equal");
    assert!(!acceptance(0.25, 0.5, 0.5).accepted);
    assert_eq!(acceptance(0.75, 0.5, 0.5).trained_vs_random, "higher");
    assert_eq!(acceptance(0.25, 0.5, 0.25).trained_vs_random, "lower");
}

#[test]
fn zero_norm_and_chance_are_deterministic() {
    assert!(cosine(&[0.0, 0.0], &[1.0, 0.0]).is_err());
    assert!(cosine(&[1.0, 0.0], &[0.0, 0.0]).is_err());
    assert!(cosine(&[1.0], &[1.0, 0.0]).is_err());
    assert_eq!(chance_accuracy(&bundled_retrieval()).unwrap(), 0.5);
    assert!(validate_partitions(&[], &bundled_retrieval()).is_ok());
}

#[test]
fn bundled_protocol_is_deterministic_and_honestly_accepted() {
    let (jepa, retrieval, _) = load_bundled().unwrap();
    let initial = Jepa::new(Config::canonical()).unwrap();
    let mut trained = Jepa::new(Config::canonical()).unwrap();
    train(&mut trained, &jepa, Config::canonical()).unwrap();

    let evaluation = evaluate(&initial, &trained, &jepa, &retrieval).unwrap();
    assert_eq!(
        evaluation,
        evaluate(&initial, &trained, &jepa, &retrieval).unwrap()
    );
    assert_eq!(evaluation.trained.query_count, 4);
    assert_eq!(evaluation.random.query_count, 4);
    assert_eq!(evaluation.trained.correct_count, 2);
    assert_eq!(evaluation.random.correct_count, 2);
    assert_eq!(evaluation.trained.top1_accuracy, 0.5);
    assert_eq!(evaluation.random.top1_accuracy, 0.5);
    assert_eq!(evaluation.chance, 0.5);
    assert_eq!(evaluation.trained_vs_random, "equal");
    assert_eq!(evaluation.trained_vs_chance, "equal");
    assert_eq!(
        evaluation.trained.top1_accuracy,
        evaluation.trained.correct_count as f64 / evaluation.trained.query_count as f64
    );
    assert_eq!(
        evaluation.random.top1_accuracy,
        evaluation.random.correct_count as f64 / evaluation.random.query_count as f64
    );
    assert!(evaluation.holdout.context.passes());
    assert!(evaluation.holdout.target.passes());
    assert!(evaluation.holdout.predicted.passes());
    assert_eq!(
        evaluation.accepted,
        evaluation.trained.top1_accuracy >= evaluation.random.top1_accuracy
            && evaluation.trained.top1_accuracy >= evaluation.chance
    );
    assert!(
        evaluation.accepted,
        "bundled acceptance failed: trained={}, random={}, chance={}",
        evaluation.trained.top1_accuracy, evaluation.random.top1_accuracy, evaluation.chance
    );

    let direct = evaluate_retrieval(&initial, &retrieval).unwrap();
    assert_eq!(direct, evaluation.random);
}

#[test]
fn retrieval_rejects_empty_support_and_queries() {
    let model = Jepa::new(Config::canonical()).unwrap();
    assert!(nearest(&[], &[1.0, 0.0]).is_err());
    assert!(evaluate_retrieval(&model, &[]).is_err());

    let support_only = bundled_retrieval()
        .into_iter()
        .filter(|record| record.split == RetrievalSplit::Support)
        .collect::<Vec<_>>();
    assert!(evaluate_retrieval(&model, &support_only).is_err());
}
