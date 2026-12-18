// SPDX-License-Identifier: Apache-2.0
use super::scoring::*;
use crate::corpus::synth::{Example, Family};
use crate::corpus::tokenizer::BOS;
use crate::model::{Layout, ModelConfig, Steps};

#[test]
fn sliding_window_scores_every_token_once() {
    let config = ModelConfig { vocab: 257, ctx: 8, d_model: 8, n_layer: 1, n_head: 2, d_ff: 16, steps: Steps::Shared };
    let layout = Layout::new(config);
    let params = layout.init(1);
    let mut scorer = ModelScorer { layout: &layout, params: &params };
    for len in [2usize, 9, 10, 31] {
        let doc: Vec<u32> = std::iter::once(BOS).chain((1..len as u32).map(|i| i % 200)).collect();
        assert_eq!(scorer.doc_bits(&[doc], 1).unwrap()[0].1, len - 1, "{len}");
        let windows = sliding_windows(config.ctx, len);
        let scored: usize = windows.iter().map(|w| w.end - w.start - w.score_from).sum();
        assert_eq!(scored, len - 1, "{len}: {windows:?}");
        assert!(windows.iter().all(|w| w.end - w.start <= config.ctx + 1 && w.score_from >= 1));
    }
    // Untrained model: close to uniform, about log2(257) bits per byte.
    let m = language(&mut scorer, &["The cat sleeps.".to_owned()], 2).unwrap();
    assert!((m.bits_per_byte - 257f64.log2()).abs() < 0.2, "{}", m.bits_per_byte);
}

#[test]
fn interface_maps_outputs_to_canonical_answers() {
    let plain = AnswerInterface { add_answer_order: DigitOrder::MostSignificantFirst, answer_after: None };
    let lsd_trace = AnswerInterface { add_answer_order: DigitOrder::LeastSignificantFirst, answer_after: Some(',') };
    assert_eq!(plain.canonical(Family::Add, "136"), "136");
    assert_eq!(lsd_trace.canonical(Family::Add, "631"), "136");
    assert_eq!(lsd_trace.canonical(Family::Chain, "c,a,7"), "7");
    assert_eq!(lsd_trace.canonical(Family::Chain, "7"), "7");
    assert_eq!(lsd_trace.canonical(Family::Reverse, "cba"), "cba");
    assert_eq!(plain.canonical(Family::Chain, "c,a,7"), "c,a,7");
}

#[test]
fn majority_and_names() {
    let ex = |a: &str| Example { family: Family::Chain, prompt: format!("chain:{a}"), answer: a.to_owned() };
    let train = vec![ex("3"), ex("3"), ex("4")];
    let m = majority(&train, &[ex("3"), ex("5")]);
    assert_eq!((m["chain"].successes, m["chain"].trials), (1, 2));
    assert_eq!(condition_names(), ["simple", "prepositional_attractor", "relative_clause_attractor"]);
}

#[test]
fn bits_per_byte_counts_text_bytes_whatever_the_tokens() {
    let config = ModelConfig { vocab: 300, ctx: 8, d_model: 8, n_layer: 1, n_head: 2, d_ff: 16, steps: Steps::Shared };
    let layout = Layout::new(config);
    let params = layout.init(3);
    let mut scorer = ModelScorer { layout: &layout, params: &params };
    // Three tokens of a larger vocabulary standing for 12 bytes of text.
    let set = TokenDocs { docs: vec![vec![BOS, 270, 299, 5]], bytes: 12 };
    let bits = scorer.doc_bits(&set.docs, 1).unwrap()[0].0;
    let m = language_tokens(&mut scorer, &set, 1).unwrap();
    assert_eq!((m.documents, m.bytes), (1, 12));
    assert!((m.bits_per_byte - bits / 12.0).abs() < 1e-12);
    let v1 = TokenDocs::bytes_v1(&["ab".to_owned(), "cde".to_owned()]);
    assert_eq!(v1.bytes, 5);
    assert_eq!(v1.docs[1], [BOS, u32::from(b'c'), u32::from(b'd'), u32::from(b'e')]);
}
