// SPDX-License-Identifier: Apache-2.0
//! One evaluation path for every scorer (trained model on the CPU or the
//! GPU, random-init model, n-gram), so candidate and baselines are measured
//! identically. Scorers take whole batches, so a device can score them
//! together.

use std::collections::BTreeMap;
use std::io;

use serde::{Deserialize, Serialize};

use crate::model::{generate_greedy, sequence_nll, Layout, Workspace};
use crate::model::ngram::NGram;
use crate::compute::cpu::parallel::par_map;
use crate::evaluation::stats::Proportion;
use crate::corpus::synth::{AgreementCondition, AgreementPair, Example, Family};
use crate::corpus::tokenizer::{decode, encode, encode_document, BOS};

/// A language model that scores documents and decodes greedily, a batch at
/// a time. `threads` is what a CPU scorer may use.
pub trait Scorer {
    /// Per document: summed -log2 P over tokens `doc[1..]` given
    /// `doc[0] = BOS`, and the number of tokens scored.
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>>;
    /// Per prompt: greedy continuation until BOS or `max_new` tokens.
    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>>;
}

/// One window of a document's sliding-window scoring: the model reads
/// `doc[start..end - 1]` and the predictions of `doc[start + score_from..end]`
/// are scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start: usize,
    pub end: usize,
    pub score_from: usize,
}

/// Windows of the model context `ctx` over a document of `len` tokens, with
/// half-context stride: each token after the first is scored once, with at
/// least half a context of history.
pub fn sliding_windows(ctx: usize, len: usize) -> Vec<Window> {
    let (span, stride) = (ctx + 1, (ctx / 2).max(1));
    let (mut windows, mut scored_to, mut start) = (Vec::new(), 1, 0);
    while scored_to < len {
        let end = (start + span).min(len);
        windows.push(Window { start, end, score_from: scored_to - start });
        scored_to = end;
        start += stride;
    }
    windows
}

/// The model on the CPU, in FP32: the reference every other scorer of the
/// model agrees with.
#[derive(Debug, Clone, Copy)]
pub struct ModelScorer<'a> {
    pub layout: &'a Layout,
    pub params: &'a [f32],
}

impl Scorer for ModelScorer<'_> {
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        let Self { layout, params } = *self;
        Ok(par_map(docs, threads, || Workspace::new(&layout.config), |ws, doc| {
            let (mut nats, mut count) = (0.0, 0);
            for w in sliding_windows(layout.config.ctx, doc.len()) {
                let (n, c) = sequence_nll(layout, params, ws, &doc[w.start..w.end], w.score_from);
                nats += n;
                count += c;
            }
            (nats / std::f64::consts::LN_2, count)
        }))
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        let Self { layout, params } = *self;
        Ok(par_map(prompts, threads, || Workspace::new(&layout.config), |ws, p| generate_greedy(layout, params, ws, p, max_new, BOS)))
    }
}

impl Scorer for NGram {
    fn doc_bits(&mut self, docs: &[Vec<u32>], threads: usize) -> io::Result<Vec<(f64, usize)>> {
        let model = &*self;
        Ok(par_map(docs, threads, || (), |(), doc| model.bits(doc, 1)))
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        let model = &*self;
        Ok(par_map(prompts, threads, || (), |(), p| model.generate_greedy(p, max_new)))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LanguageMetrics {
    pub documents: usize,
    pub bytes: u64,
    pub bits_per_byte: f64,
}

/// Tokenized documents (`[BOS, ...]`) and the bytes of text they encode.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TokenDocs {
    pub docs: Vec<Vec<u32>>,
    pub bytes: u64,
}

impl TokenDocs {
    /// Texts encoded with tokenizer v1, where every byte is a token.
    pub fn bytes_v1(texts: &[String]) -> Self {
        Self { docs: texts.iter().map(|t| encode_document(t)).collect(), bytes: texts.iter().map(|t| t.len() as u64).sum() }
    }
}

/// Bits per byte of text over every prediction in `set`, whatever the tokenizer.
pub fn language_tokens<S: Scorer>(scorer: &mut S, set: &TokenDocs, threads: usize) -> io::Result<LanguageMetrics> {
    let bits: f64 = scorer.doc_bits(&set.docs, threads)?.iter().map(|r| r.0).sum();
    Ok(LanguageMetrics { documents: set.docs.len(), bytes: set.bytes, bits_per_byte: bits / set.bytes.max(1) as f64 })
}

/// [`language_tokens`] of texts in tokenizer v1.
pub fn language<S: Scorer>(scorer: &mut S, docs: &[String], threads: usize) -> io::Result<LanguageMetrics> {
    language_tokens(scorer, &TokenDocs::bytes_v1(docs), threads)
}

/// Minimal-pair accuracy: the grammatical sentence must receive strictly
/// higher probability than its number-flipped twin.
pub fn agreement<S: Scorer>(scorer: &mut S, pairs: &[AgreementPair], threads: usize) -> io::Result<BTreeMap<String, Proportion>> {
    let docs: Vec<Vec<u32>> = pairs.iter().flat_map(|p| [encode_document(&p.grammatical), encode_document(&p.ungrammatical)]).collect();
    let bits = scorer.doc_bits(&docs, threads)?;
    let correct: Vec<bool> = bits.chunks(2).map(|b| b[0].0 < b[1].0).collect();
    let mut tally: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for (p, ok) in pairs.iter().zip(correct) {
        let name = serde_json::to_value(p.condition).ok().and_then(|v| v.as_str().map(str::to_owned)).unwrap_or_default();
        for key in [name, "all".to_owned()] {
            let e = tally.entry(key).or_default();
            e.0 += u64::from(ok);
            e.1 += 1;
        }
    }
    Ok(tally.into_iter().map(|(k, (s, n))| (k, Proportion::new(s, n))).collect())
}

/// Greedy outputs for the prompts of `examples` (each after BOS).
fn answers<S: Scorer>(scorer: &mut S, examples: &[Example], max_new: usize, threads: usize) -> io::Result<Vec<String>> {
    let prompts: Vec<Vec<u32>> = examples.iter().map(|e| std::iter::once(BOS).chain(encode(&e.prompt)).collect()).collect();
    Ok(scorer.greedy(&prompts, max_new, threads)?.iter().map(|out| decode(out)).collect())
}

/// Exact-match accuracy of greedy answers, per family and overall.
/// Decoding stops one token past the longest answer, so an answer that does
/// not end where it should is wrong at any answer length.
pub fn reasoning<S: Scorer>(scorer: &mut S, examples: &[Example], threads: usize) -> io::Result<BTreeMap<String, Proportion>> {
    let max_new = examples.iter().map(|e| e.answer.len()).max().unwrap_or(0) + 1;
    let outputs = answers(scorer, examples, max_new, threads)?;
    let correct: Vec<bool> = examples.iter().zip(&outputs).map(|(e, out)| *out == e.answer).collect();
    Ok(tally_examples(examples, &correct))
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
    scorer: &mut S,
    examples: &[Example],
    interface: &AnswerInterface,
    max_answer_tokens: usize,
    threads: usize,
) -> io::Result<BTreeMap<String, Proportion>> {
    let outputs = answers(scorer, examples, max_answer_tokens, threads)?;
    let correct: Vec<bool> = examples.iter().zip(&outputs).map(|(e, out)| interface.canonical(e.family, out) == e.answer).collect();
    Ok(tally_examples(examples, &correct))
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

pub fn evaluate<S: Scorer>(scorer: &mut S, exam: &ExamSplits<'_>, threads: usize) -> io::Result<Metrics> {
    Ok(Metrics {
        english_test: language(scorer, exam.english_test, threads)?,
        agreement: agreement(scorer, exam.agreement, threads)?,
        reasoning_iid: reasoning(scorer, exam.reasoning_test, threads)?,
        reasoning_ood: reasoning(scorer, exam.reasoning_ood, threads)?,
    })
}

/// Condition names as serialized (for report readers).
pub fn condition_names() -> Vec<String> {
    [AgreementCondition::Simple, AgreementCondition::PrepositionalAttractor, AgreementCondition::RelativeClauseAttractor]
        .iter()
        .filter_map(|c| serde_json::to_value(c).ok().and_then(|v| v.as_str().map(str::to_owned)))
        .collect()
}
