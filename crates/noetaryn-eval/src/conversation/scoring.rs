// SPDX-License-Identifier: Apache-2.0
//! Scoring held-out text, dialogue answers and the three authored task
//! categories. Only aggregate measurements leave the examiner's custody.

use std::collections::BTreeMap;
use std::io;

use noetaryn_learn::compute::cpu::parallel::par_map;
use noetaryn_learn::corpus::tokens::assistant_ranges;
use noetaryn_learn::evaluation::scoring::{language_tokens, LanguageMetrics, TokenDocs};
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::evaluation::windows::{dialogue_tokens, WindowScorer};
use noetaryn_text::{Body, Document};
use noetaryn_tokenizer::bpe::{Bpe, Role, ASSISTANT, BOS, END_OF_TURN, USER};
use serde::{Deserialize, Serialize};

use crate::custody::invalid;
use crate::protocol::{decide_metrics, Outcome, Value};

use super::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversationMetrics {
    pub articles: LanguageMetrics,
    pub dialogue: LanguageMetrics,
    pub factual: Proportion,
    pub format: Proportion,
    pub abstention: Proportion,
}

impl ConversationMetrics {
    fn value(&self, metric: &str) -> Option<Value> {
        match metric {
            "articles.bits_per_byte" => Some(Value::Scalar(self.articles.bits_per_byte)),
            "dialogue.bits_per_byte" => Some(Value::Scalar(self.dialogue.bits_per_byte)),
            "factual" => Some(Value::Proportion(self.factual)),
            "format" => Some(Value::Proportion(self.format)),
            "abstention" => Some(Value::Proportion(self.abstention)),
            _ => None,
        }
    }
}

pub fn conversation_decision(protocol: &ConversationProtocol, by_role: &BTreeMap<String, Vec<(String, ConversationMetrics)>>) -> Result<Outcome, String> {
    decide_metrics(&protocol.slots(), &protocol.rules, by_role, ConversationMetrics::value)
}

pub fn prompts(exam: &ConversationExam, bpe: &Bpe) -> Vec<Vec<u32>> {
    let mut enc = bpe.encoder();
    exam.tasks.iter().map(|task| {
        let mut ids = enc.dialogue([(Role::User, task.prompt().as_str())]);
        ids.push(ASSISTANT);
        ids
    }).collect()
}

fn token_docs(held: &[Document], bpe: &Bpe, threads: usize) -> io::Result<(TokenDocs, TokenDocs)> {
    let records = par_map(held, threads, || bpe.encoder(), |enc, d| -> io::Result<_> {
        d.verify().map_err(io::Error::other)?;
        match &d.body {
            Body::Article { text } => Ok((false, enc.document(text), text.len() as u64)),
            Body::Dialogue { turns } => {
                let parts: Vec<_> = turns.iter().map(|t| Ok((Role::parse(&t.role).map_err(io::Error::other)?, t.text.as_str()))).collect::<io::Result<_>>()?;
                let tokens = enc.dialogue(parts);
                let ranges = assistant_ranges(&tokens)?;
                let bytes = ranges.into_iter().map(|r| bpe.decode(&tokens[r]).map(|t| t.len() as u64).map_err(io::Error::other)).collect::<io::Result<Vec<_>>>()?.into_iter().sum();
                Ok((true, tokens, bytes))
            }
        }
    });
    let (mut articles, mut dialogues) = (TokenDocs::default(), TokenDocs::default());
    for record in records {
        let (dialogue, tokens, bytes) = record?;
        if bytes == 0 {
            continue;
        }
        let docs = if dialogue { &mut dialogues } else { &mut articles };
        docs.docs.push(tokens);
        docs.bytes += bytes;
    }
    if articles.docs.is_empty() || dialogues.docs.is_empty() {
        return Err(invalid("held-out text contains no scorable articles or assistant answers"));
    }
    Ok((articles, dialogues))
}

pub fn score_conversation(scorer: &mut impl WindowScorer, held: &[Document], exam: &ConversationExam, bpe: &Bpe, ctx: usize, max_answer_tokens: usize, threads: usize) -> io::Result<ConversationMetrics> {
    let prompts = prompts(exam, bpe);
    if prompts.iter().any(|p| p.len() + max_answer_tokens > ctx) {
        return Err(invalid("candidate context is shorter than the sealed exam requires"));
    }
    let (articles, dialogue) = token_docs(held, bpe, threads)?;
    let articles = language_tokens(scorer, &articles, threads)?;
    let dialogue = dialogue_tokens(scorer, ctx, &dialogue, threads)?;
    if !articles.bits_per_byte.is_finite() || !dialogue.bits_per_byte.is_finite() {
        return Err(invalid("candidate returned non-finite held-out likelihoods"));
    }
    let generated = scorer.greedy_until(&prompts, max_answer_tokens, END_OF_TURN, threads)?;
    if generated.len() != exam.tasks.len() {
        return Err(invalid("scorer returned an incomplete answer batch"));
    }
    let mut counts = BTreeMap::<&str, (u64, u64)>::new();
    for (task, ids) in exam.tasks.iter().zip(generated) {
        let count = counts.entry(task.category()).or_default();
        count.1 += 1;
        if ids.iter().any(|tok| [BOS, USER, ASSISTANT, END_OF_TURN].contains(tok)) {
            continue;
        }
        let Ok(bytes) = bpe.decode(&ids) else { continue };
        let Ok(response) = std::str::from_utf8(&bytes) else { continue };
        count.0 += u64::from(task.correct(response));
    }
    let proportion = |kind| {
        let (yes, total) = counts.get(kind).copied().unwrap_or_default();
        Proportion::new(yes, total)
    };
    Ok(ConversationMetrics { articles, dialogue, factual: proportion("factual"), format: proportion("format"), abstention: proportion("abstention") })
}
