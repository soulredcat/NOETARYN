// SPDX-License-Identifier: Apache-2.0
//! Authored task validation, token-target likelihoods and aggregate scoring.

use std::io;

use noetaryn_learn::evaluation::scoring::{Scorer, Window};
use noetaryn_learn::evaluation::windows::WindowScorer;
use noetaryn_store::Digest;
use noetaryn_text::{Body, Document, Turn};
use noetaryn_tokenizer::bpe::{fit, Bpe, ChunkCounts, ASSISTANT, END_OF_TURN};

use super::*;

fn held() -> Vec<Document> {
    let bodies = [Body::Article { text: "The capital of this imaginary island is Alpha.".into() }, Body::Dialogue { turns: vec![
        Turn { role: "user".into(), text: "Where is the island?".into() },
        Turn { role: "assistant".into(), text: "It is in the sea.".into() },
    ] }];
    bodies.into_iter().enumerate().map(|(i, body)| Document { source_sha256: Digest::of(b"fixture"), key: i.to_string(), content_sha256: body.digest(), body }).collect()
}

fn exam(held: &[Document]) -> ConversationExam {
    let context = held[0].body.text().into_owned();
    let article = held[0].id();
    ConversationExam {
        format: "noetaryn.conversation-exam".into(), format_version: 1,
        tasks: vec![
            ConversationTask::Factual { id: "fact".into(), article: article.clone(), context: context.clone(), question: "What is the capital?".into(), answers: vec!["Alpha".into()] },
            ConversationTask::Format { id: "format".into(), instruction: "Return a JSON object with the key value.".into(), requirement: ResponseFormat::JsonObject { keys: vec!["value".into()] } },
            ConversationTask::Abstention { id: "abstain".into(), article, context, question: "What is its population?".into(), answers: vec!["I do not know.".into()] },
        ],
    }
}

fn tokenizer(held: &[Document]) -> Bpe {
    let mut counts = ChunkCounts::default();
    for d in held {
        for text in d.body.texts() { counts.add(text); }
    }
    fit(&counts, 288).unwrap()
}

#[test]
fn authored_questions_require_real_context_and_every_category() {
    let held = held();
    let good = exam(&held);
    good.validate(&held).unwrap();
    assert_eq!(good.counts().values().sum::<usize>(), 3);
    let mut wrong = good.clone();
    if let ConversationTask::Factual { answers, .. } = &mut wrong.tasks[0] {
        *answers = vec!["Beta".into()];
    }
    assert!(wrong.validate(&held).is_err());
    wrong = good.clone();
    if let ConversationTask::Factual { context, .. } = &mut wrong.tasks[0] {
        context.push_str(" fabricated text");
    }
    assert!(wrong.validate(&held).is_err());
    wrong = good.clone();
    wrong.tasks.pop();
    assert!(wrong.validate(&held).is_err());
    assert!(good.tasks[0].correct(" alpha  "));
    assert!(!good.tasks[0].correct("The answer is Alpha."));
    assert!(good.tasks[1].correct("{\"value\": 7}"));
    assert!(!good.tasks[1].correct("{\"value\": 7, \"extra\": 1}"));
    assert!(!good.tasks[1].correct("```json\n{\"value\":7}\n```"));
    assert!(good.tasks[2].correct("I DO NOT KNOW."));
}

struct FixedScorer {
    replies: Vec<Vec<u32>>,
}

impl Scorer for FixedScorer {
    fn doc_bits(&mut self, docs: &[Vec<u32>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        Ok(docs.iter().map(|d| ((d.len() - 1) as f64, d.len() - 1)).collect())
    }
    fn greedy(&mut self, prompts: &[Vec<u32>], max: usize, threads: usize) -> io::Result<Vec<Vec<u32>>> {
        self.greedy_until(prompts, max, END_OF_TURN, threads)
    }
}

impl WindowScorer for FixedScorer {
    fn window_bits(&mut self, docs: &[Vec<u32>], windows: &[Vec<Window>], _: usize) -> io::Result<Vec<(f64, usize)>> {
        Ok(docs.iter().zip(windows).map(|(doc, ws)| {
            let mut count = 0;
            for w in ws {
                let targets = &doc[w.start + w.score_from..w.end];
                assert_eq!(targets.last(), Some(&END_OF_TURN));
                assert!(!targets.contains(&ASSISTANT));
                count += targets.len();
            }
            (count as f64, count)
        }).collect())
    }

    fn greedy_until(&mut self, prompts: &[Vec<u32>], _: usize, stop: u32, _: usize) -> io::Result<Vec<Vec<u32>>> {
        assert_eq!(stop, END_OF_TURN);
        assert_eq!(prompts.len(), self.replies.len());
        assert!(prompts.iter().all(|p| p.last() == Some(&ASSISTANT)));
        Ok(self.replies.clone())
    }
}

#[test]
fn scores_only_held_out_article_and_assistant_answer_bytes() {
    let held = held();
    let exam = exam(&held);
    let bpe = tokenizer(&held);
    let replies = ["Alpha", "{\"value\":1}", "I do not know."].into_iter().map(|answer| {
        let mut ids = Vec::new();
        bpe.encoder().text(answer, &mut ids);
        ids
    }).collect();
    let mut scorer = FixedScorer { replies };
    let metrics = score_conversation(&mut scorer, &held, &exam, &bpe, 256, 32, 2).unwrap();
    assert_eq!(metrics.articles.bytes, held[0].body.text().len() as u64);
    assert_eq!(metrics.dialogue.bytes, "It is in the sea.".len() as u64);
    assert_eq!((metrics.factual.successes, metrics.format.successes, metrics.abstention.successes), (1, 1, 1));
    scorer.replies[0].insert(0, ASSISTANT);
    let metrics = score_conversation(&mut scorer, &held, &exam, &bpe, 256, 32, 2).unwrap();
    assert_eq!(metrics.factual.successes, 0, "a generated role marker is not a valid answer");
}
