// SPDX-License-Identifier: Apache-2.0
//! One evaluation path for every scorer (trained model, random-init model,
//! n-gram), so candidate and baselines are measured identically.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{generate_greedy, sequence_nll, Layout, Workspace};
use crate::model::ngram::NGram;
use crate::compute::cpu::parallel::par_map;
use crate::evaluation::stats::Proportion;
use crate::corpus::synth::{AgreementCondition, AgreementPair, Example, Family};
use crate::corpus::tokenizer::{decode, encode, encode_document, BOS};

pub const MAX_ANSWER_TOKENS: usize = 16;

/// A language model that can score documents and decode greedily.
pub trait Scorer: Sync {
    type State: Send;
    fn state(&self) -> Self::State;
    /// Summed -log2 P over tokens `doc[1..]` given `doc[0] = BOS`.
    fn doc_bits(&self, state: &mut Self::State, doc: &[u32]) -> (f64, usize);
    /// Greedy continuation until BOS or `max_new` tokens.
    fn greedy(&self, state: &mut Self::State, prompt: &[u32], max_new: usize) -> Vec<u32>;
}

#[derive(Debug, Clone, Copy)]
pub struct ModelScorer<'a> {
    pub layout: &'a Layout,
    pub params: &'a [f32],
}

impl Scorer for ModelScorer<'_> {
    type State = Workspace;

    fn state(&self) -> Workspace {
        Workspace::new(&self.layout.config)
    }

    /// Sliding windows of the model context with half-context stride: each
    /// token is scored once, with at least half a context of history.
    fn doc_bits(&self, ws: &mut Workspace, doc: &[u32]) -> (f64, usize) {
        let span = self.layout.config.ctx + 1;
        let stride = (self.layout.config.ctx / 2).max(1);
        let (mut nats, mut count, mut scored_to, mut start) = (0.0, 0, 1, 0);
        while scored_to < doc.len() {
            let end = (start + span).min(doc.len());
            let (n, c) = sequence_nll(self.layout, self.params, ws, &doc[start..end], scored_to - start);
            nats += n;
            count += c;
            scored_to = end;
            start += stride;
        }
        (nats / std::f64::consts::LN_2, count)
    }

    fn greedy(&self, ws: &mut Workspace, prompt: &[u32], max_new: usize) -> Vec<u32> {
        generate_greedy(self.layout, self.params, ws, prompt, max_new, BOS)
    }
}

impl Scorer for NGram {
    type State = ();

    fn state(&self) {}

    fn doc_bits(&self, _: &mut (), doc: &[u32]) -> (f64, usize) {
        self.bits(doc, 1)
    }

    fn greedy(&self, _: &mut (), prompt: &[u32], max_new: usize) -> Vec<u32> {
        self.generate_greedy(prompt, max_new)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageMetrics {
    pub documents: usize,
    pub bytes: u64,
    pub bits_per_byte: f64,
}

pub fn language<S: Scorer>(scorer: &S, docs: &[String], threads: usize) -> LanguageMetrics {
    let results = par_map(docs, threads, || scorer.state(), |st, d| scorer.doc_bits(st, &encode_document(d)));
    let bits: f64 = results.iter().map(|r| r.0).sum();
    let bytes: u64 = results.iter().map(|r| r.1 as u64).sum();
    LanguageMetrics { documents: docs.len(), bytes, bits_per_byte: bits / bytes.max(1) as f64 }
}

/// Minimal-pair accuracy: the grammatical sentence must receive strictly
/// higher probability than its number-flipped twin.
pub fn agreement<S: Scorer>(scorer: &S, pairs: &[AgreementPair], threads: usize) -> BTreeMap<String, Proportion> {
    let correct = par_map(pairs, threads, || scorer.state(), |st, p| {
        let good = scorer.doc_bits(st, &encode_document(&p.grammatical)).0;
        let bad = scorer.doc_bits(st, &encode_document(&p.ungrammatical)).0;
        good < bad
    });
    let mut tally: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (p, ok) in pairs.iter().zip(correct) {
        let name = serde_json::to_value(p.condition).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default();
        for key in [name, "all".to_owned()] {
            let e = tally.entry(key).or_default();
            e.0 += u64::from(ok);
            e.1 += 1;
        }
    }
    tally.into_iter().map(|(k, (s, n))| (k, Proportion::new(s, n))).collect()
}

/// Exact-match accuracy of greedy answers, per family and overall.
pub fn reasoning<S: Scorer>(scorer: &S, examples: &[Example], threads: usize) -> BTreeMap<String, Proportion> {
    let correct = par_map(examples, threads, || scorer.state(), |st, e| {
        let mut prompt = vec![BOS];
        prompt.extend(encode(&e.prompt));
        decode(&scorer.greedy(st, &prompt, MAX_ANSWER_TOKENS)) == e.answer
    });
    tally_examples(examples, &correct)
}

/// Digit order of addition answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DigitOrder {
    MostSignificantFirst,
    LeastSignificantFirst,
}

/// How a candidate writes reasoning answers. An evaluation protocol fixes
/// it per candidate role before any scoring; the evaluator maps outputs to
/// canonical answers (addition most-significant digit first, chain value
/// alone) and compares exactly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnswerInterface {
    pub add_answer_order: DigitOrder,
    /// When set, a trace may precede the answer, which is then the text
    /// after the last occurrence of this character.
    pub answer_after: Option<char>,
}

impl AnswerInterface {
    pub fn canonical(&self, family: Family, output: &str) -> String {
        let answer = match self.answer_after {
            Some(c) => output.rsplit(c).next().unwrap_or(output),
            None => output,
        };
        if family == Family::Add && self.add_answer_order == DigitOrder::LeastSignificantFirst {
            answer.chars().rev().collect()
        } else {
            answer.to_owned()
        }
    }
}

/// Exact-match accuracy of greedy answers mapped through `interface`, per
/// family and overall. `examples` carry canonical answers.
pub fn reasoning_canonical<S: Scorer>(
    scorer: &S,
    examples: &[Example],
    interface: &AnswerInterface,
    max_answer_tokens: usize,
    threads: usize,
) -> BTreeMap<String, Proportion> {
    let correct = par_map(examples, threads, || scorer.state(), |st, e| {
        let mut prompt = vec![BOS];
        prompt.extend(encode(&e.prompt));
        interface.canonical(e.family, &decode(&scorer.greedy(st, &prompt, max_answer_tokens))) == e.answer
    });
    tally_examples(examples, &correct)
}

fn tally_examples(examples: &[Example], correct: &[bool]) -> BTreeMap<String, Proportion> {
    let mut tally: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (e, &ok) in examples.iter().zip(correct) {
        for key in [e.family.name().to_owned(), "all".to_owned()] {
            let t = tally.entry(key).or_default();
            t.0 += u64::from(ok);
            t.1 += 1;
        }
    }
    tally.into_iter().map(|(k, (s, n))| (k, Proportion::new(s, n))).collect()
}

/// Baseline that always answers the most frequent training answer of the
/// family (ties broken by the smallest string, deterministically).
pub fn majority(train: &[Example], examples: &[Example]) -> BTreeMap<String, Proportion> {
    let mut best: BTreeMap<Family, String> = BTreeMap::new();
    for family in Family::ALL {
        let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
        for e in train.iter().filter(|e| e.family == family) {
            *counts.entry(e.answer.as_str()).or_default() += 1;
        }
        if let Some((answer, _)) = counts.iter().max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0))) {
            best.insert(family, (*answer).to_owned());
        }
    }
    let correct: Vec<bool> = examples.iter().map(|e| best.get(&e.family) == Some(&e.answer)).collect();
    tally_examples(examples, &correct)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    pub english_test: LanguageMetrics,
    pub agreement: BTreeMap<String, Proportion>,
    pub reasoning_iid: BTreeMap<String, Proportion>,
    pub reasoning_ood: BTreeMap<String, Proportion>,
}

#[derive(Debug, Clone, Copy)]
pub struct ExamSplits<'a> {
    pub english_test: &'a [String],
    pub agreement: &'a [AgreementPair],
    pub reasoning_test: &'a [Example],
    pub reasoning_ood: &'a [Example],
}

pub fn evaluate<S: Scorer>(scorer: &S, exam: &ExamSplits<'_>, threads: usize) -> Metrics {
    Metrics {
        english_test: language(scorer, exam.english_test, threads),
        agreement: agreement(scorer, exam.agreement, threads),
        reasoning_iid: reasoning(scorer, exam.reasoning_test, threads),
        reasoning_ood: reasoning(scorer, exam.reasoning_ood, threads),
    }
}

/// Condition names as serialized (for report readers).
pub fn condition_names() -> Vec<String> {
    [AgreementCondition::Simple, AgreementCondition::PrepositionalAttractor, AgreementCondition::RelativeClauseAttractor]
        .iter()
        .filter_map(|c| serde_json::to_value(c).ok().and_then(|v| v.as_str().map(str::to_owned)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;

    #[test]
    fn sliding_window_scores_every_token_once() {
        let config = ModelConfig { vocab: 257, ctx: 8, d_model: 8, n_layer: 1, n_head: 2, d_ff: 16 };
        let layout = Layout::new(config);
        let params = layout.init(1);
        let scorer = ModelScorer { layout: &layout, params: &params };
        let mut ws = scorer.state();
        for len in [2usize, 9, 10, 31] {
            let doc: Vec<u32> = std::iter::once(BOS).chain((1..len as u32).map(|i| i % 200)).collect();
            assert_eq!(scorer.doc_bits(&mut ws, &doc).1, len - 1, "{len}");
        }
        // Untrained model: close to uniform, about log2(257) bits per byte.
        let m = language(&scorer, &["The cat sleeps.".to_owned()], 2);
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
}
