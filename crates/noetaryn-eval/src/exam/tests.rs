// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::collections::HashSet;

use noetaryn_learn::corpus::synth::{semantic_key, Family};
use noetaryn_learn::corpus::tokenizer;
use noetaryn_learn::evaluation::scoring::{AnswerInterface, DigitOrder};

use crate::protocol::ExamSpec;
use crate::protocol::{Scoring, SplitSpec};
use noetaryn_learn::corpus::synth::{AgreementCondition, Difficulty};
use noetaryn_store::formats::tokenshard::TokenShardWriter;

fn shard(docs: &[&str]) -> Vec<u8> {
    let mut w = TokenShardWriter::new(Vec::new(), tokenizer::digest(), tokenizer::VOCAB_SIZE as u32).unwrap();
    for d in docs {
        w.push_document(&tokenizer::encode_document(d)).unwrap();
    }
    w.finish().unwrap()
}

#[test]
fn exposure_uses_semantic_keys_and_round_trips() {
    let bytes = shard(&["add:73+63=631", "chain:a=7;b=a;?b=a,7", "rev:abc=cba", "The cat sleeps. The dogs run."]);
    let (e, s) = Exposure::of_shard(&bytes).unwrap();
    assert_eq!((s.reasoning_documents, s.english_documents), (3, 1));
    assert_eq!(e.sentences.len(), 2);
    assert!(e.reasoning.binary_search(&key("reasoning", "add:63+73")).is_ok(), "commuted pair is the same problem");
    assert!(e.reasoning.binary_search(&key("reasoning", "chain:a=7;b=a?b")).is_ok());
    assert_eq!(Exposure::from_bytes(&e.to_bytes()).unwrap(), e);
    let mut corrupt = e.to_bytes();
    corrupt.pop();
    assert!(Exposure::from_bytes(&corrupt).is_err());
    assert!(Exposure::of_shard(&shard(&["add:7+8"])).is_err(), "reasoning text without '='");
}

#[test]
fn exam_excludes_exposure_and_is_deterministic() {
    let spec = ExamSpec {
        english_test_documents: 50,
        agreement_pairs_per_condition: 20,
        max_answer_tokens: 16,
        reasoning: vec![
            SplitSpec { split: "iid".into(), per_family: 300, difficulty: Difficulty { reverse_length: [3, 3], add_digits: [1, 2], chain_hops: [1, 2] } },
            SplitSpec { split: "ood".into(), per_family: 50, difficulty: Difficulty { reverse_length: [4, 4], add_digits: [3, 3], chain_hops: [3, 3] } },
        ],
        agreement_conditions: AgreementCondition::BASE.to_vec(),
        scoring: Scoring::Cpu,
        working_state: None,
    };
    // Expose every 1- and 2-digit addition with a first operand below 50.
    let mut docs = Vec::new();
    for a in 0..50u64 {
        for b in 0..100u64 {
            docs.push(format!("add:{a}+{b}={}", a + b));
        }
    }
    let refs: Vec<&str> = docs.iter().map(String::as_str).collect();
    let (e, _) = Exposure::of_shard(&shard(&refs)).unwrap();
    let mut set = ExposureSet::default();
    set.add(&e);
    let (exam, audit) = Exam::generate(&spec, 42, &set).unwrap();
    assert!(audit.reasoning_rejected_exposed > 0);
    for item in exam.reasoning.values().flatten().filter(|i| i.family == Family::Add) {
        let (a, b) = item.prompt[4..item.prompt.len() - 1].split_once('+').unwrap();
        let (a, b): (u64, u64) = (a.parse().unwrap(), b.parse().unwrap());
        assert!(a.min(b) >= 50 || a.max(b) >= 100, "exposed problem {a}+{b} (either order) in the exam");
        assert_eq!(item.answer, (a + b).to_string());
    }
    let keys: HashSet<String> = exam.reasoning.values().flatten().map(|i| semantic_key(&i.prompt).unwrap()).collect();
    assert_eq!(keys.len(), exam.reasoning.values().map(Vec::len).sum::<usize>(), "unique across splits");
    assert_eq!(exam.english_test.len(), 50);
    assert_eq!(exam.agreement.len(), 60);
    let (again, _) = Exam::generate(&spec, 42, &set).unwrap();
    assert_eq!(exam, again);
    let (other, _) = Exam::generate(&spec, 43, &set).unwrap();
    assert_ne!(exam, other);

    // A space too small for the request fails instead of looping.
    let tiny = ExamSpec { reasoning: vec![SplitSpec { split: "x".into(), per_family: 30_000, difficulty: Difficulty { reverse_length: [1, 1], add_digits: [1, 1], chain_hops: [1, 1] } }], ..spec };
    assert!(Exam::generate(&tiny, 1, &ExposureSet::default()).is_err());
}

/// Exams of protocols declared before the harder agreement conditions are
/// unchanged, and adding conditions appends items without changing others.
#[test]
fn harder_conditions_extend_exams_without_changing_them() {
    let spec = ExamSpec {
        english_test_documents: 40,
        agreement_pairs_per_condition: 50,
        max_answer_tokens: 16,
        reasoning: vec![SplitSpec { split: "iid".into(), per_family: 40, difficulty: Difficulty { reverse_length: [3, 8], add_digits: [1, 3], chain_hops: [1, 4] } }],
        agreement_conditions: AgreementCondition::BASE.to_vec(),
        scoring: Scoring::Cpu,
        working_state: None,
    };
    let (base, _) = Exam::generate(&spec, 7, &ExposureSet::default()).unwrap();
    let digest = noetaryn_store::Digest::of(&base.to_bytes().unwrap()).to_hex();
    assert_eq!(digest, "a864a4f2c7ee506b9f5550e03dbc19b25df60674351e9ce1d0a7044dd7bf408c");
    let mut conditions = AgreementCondition::BASE.to_vec();
    conditions.extend([AgreementCondition::NestedAttractors, AgreementCondition::LongDistance, AgreementCondition::UnseenNouns]);
    let (hard, _) = Exam::generate(&ExamSpec { agreement_conditions: conditions, ..spec }, 7, &ExposureSet::default()).unwrap();
    assert_eq!((&hard.english_test, &hard.reasoning), (&base.english_test, &base.reasoning));
    assert_eq!(hard.agreement[..150], base.agreement[..]);
    assert_eq!(hard.agreement.len(), 300);
    assert!(hard.agreement[150..].iter().all(|p| !AgreementCondition::BASE.contains(&p.condition)));
}

/// A scorer that continues every prompt with a fixed text.
struct Continue(std::collections::HashMap<Vec<u32>, String>);

impl noetaryn_learn::evaluation::scoring::Scorer for Continue {
    fn doc_bits(&mut self, docs: &[Vec<u32>], _: usize) -> std::io::Result<Vec<(f64, usize)>> {
        Ok(docs.iter().map(|d| (0.0, d.len())).collect())
    }

    fn greedy(&mut self, prompts: &[Vec<u32>], max_new: usize, _: usize) -> std::io::Result<Vec<Vec<u32>>> {
        Ok(prompts.iter().map(|p| tokenizer::encode(&self.0[p]).into_iter().take(max_new).collect()).collect())
    }
}

/// The turn exam is drawn from its seed under every condition, names its
/// metrics, and credits a continuation only when the answer closes its turn.
#[test]
fn turn_exams_credit_answers_that_close_their_turn() {
    use crate::protocol::{TurnCondition, TurnExamSpec};
    use noetaryn_learn::corpus::gates::TURN_END;
    let ws = TurnExamSpec { per_task: 3, events: 3, conditions: vec![TurnCondition { turns: 4, in_window: false }, TurnCondition { turns: 4, in_window: true }], dialogues_per_task: 2 };
    let spec = ExamSpec {
        english_test_documents: 0,
        agreement_pairs_per_condition: 0,
        max_answer_tokens: 16,
        reasoning: vec![],
        agreement_conditions: AgreementCondition::BASE.to_vec(),
        scoring: Scoring::Cpu,
        working_state: Some(ws),
    };
    spec.validate().unwrap();
    let (exam, _) = Exam::generate(&spec, 3, &ExposureSet::default()).unwrap();
    assert_eq!(exam.working_state.keys().collect::<Vec<_>>(), ["dialogue", "turns4", "window4"]);
    assert_eq!(exam.working_state["turns4"].len(), 15);
    assert!(exam.working_state["turns4"].iter().all(|p| p.prompt.matches(TURN_END).count() == 4 && p.prompt.ends_with(" Answer: ")));
    assert!(exam.working_state["window4"].iter().all(|p| !p.prompt.contains(TURN_END)));
    assert_eq!(Exam::generate(&spec, 3, &ExposureSet::default()).unwrap().0, exam);
    assert_ne!(Exam::generate(&spec, 4, &ExposureSet::default()).unwrap().0.working_state, exam.working_state);
    assert!(spec.metric_kind("working_state.turns4.TwoFacts").is_ok() && spec.metric_kind("working_state.dialogue.all").is_ok());
    assert!(spec.metric_kind("working_state.turns8.all").is_err() && spec.metric_kind("working_state.dialogue.OneFact").is_err());
    let all = |closing: &str| {
        let map = exam.working_state.values().flatten().map(|p| (tokenizer::encode_document(&p.prompt), format!("{}{closing}", p.answer))).collect();
        let interface = AnswerInterface { add_answer_order: DigitOrder::MostSignificantFirst, answer_after: None };
        let metrics = score(&mut Continue(map), &exam, &interface, 8, 1).unwrap();
        metrics.working_state.values().map(|m| m["all"].rate).collect::<Vec<_>>()
    };
    assert_eq!(all(&format!("{TURN_END}Next")), [1.0; 3]);
    assert_eq!(all(" and more"), [0.0; 3]);
}
