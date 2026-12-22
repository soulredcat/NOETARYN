// SPDX-License-Identifier: Apache-2.0
use super::*;
use std::collections::BTreeMap;

use noetaryn_learn::evaluation::scoring::AnswerInterface;
use noetaryn_learn::evaluation::stats::Proportion;
use noetaryn_learn::corpus::synth::{AgreementCondition, Difficulty};

use crate::exam::ExamMetrics;
use noetaryn_learn::evaluation::scoring::{DigitOrder, LanguageMetrics};

fn spec() -> ExamSpec {
    ExamSpec {
        english_test_documents: 10,
        agreement_pairs_per_condition: 10,
        max_answer_tokens: 24,
        reasoning: vec![SplitSpec {
            split: "iid".into(),
            per_family: 10,
            difficulty: Difficulty { reverse_length: [3, 8], add_digits: [1, 3], chain_hops: [1, 3] },
        }],
        agreement_conditions: AgreementCondition::BASE.to_vec(),
        scoring: Scoring::Cpu,
        working_state: None,
    }
}

#[test]
fn protocols_without_a_scoring_device_score_on_the_cpu() {
    let mut value = serde_json::to_value(spec()).unwrap();
    value.as_object_mut().unwrap().remove("scoring");
    assert_eq!(serde_json::from_value::<ExamSpec>(value.clone()).unwrap().scoring, Scoring::Cpu);
    value["scoring"] = "cuda".into();
    assert_eq!(serde_json::from_value::<ExamSpec>(value.clone()).unwrap().scoring, Scoring::Cuda);
    value["scoring"] = "tpu".into();
    assert!(serde_json::from_value::<ExamSpec>(value).is_err());
}

#[test]
fn harder_agreement_conditions_are_declared_per_protocol() {
    let value = serde_json::to_value(spec()).unwrap();
    assert!(value.get("agreement_conditions").is_none(), "base conditions serialize as before");
    assert_eq!(serde_json::from_value::<ExamSpec>(value).unwrap().agreement_conditions, AgreementCondition::BASE);
    assert!(spec().metric_kind("agreement.long_distance").is_err());
    let mut hard = spec();
    hard.agreement_conditions = vec![AgreementCondition::LongDistance, AgreementCondition::UnseenNouns];
    assert_eq!(hard.metric_kind("agreement.long_distance"), Ok(MetricKind::Proportion));
    assert_eq!(hard.metric_kind("agreement.all"), Ok(MetricKind::Proportion));
    assert!(hard.metric_kind("agreement.simple").is_err());
    assert!(hard.validate().is_ok());
    hard.agreement_conditions.push(AgreementCondition::UnseenNouns);
    assert!(hard.validate().is_err(), "a condition declared twice");
    hard.agreement_conditions.clear();
    assert!(hard.validate().is_err(), "no condition");
}

fn role(slots: u32) -> Role {
    Role {
        description: String::new(),
        slots,
        interface: AnswerInterface { add_answer_order: DigitOrder::MostSignificantFirst, answer_after: None },
        training_shards: vec!["a".repeat(64)],
    }
}

fn protocol(rules: Vec<Rule>) -> Protocol {
    Protocol {
        format: PROTOCOL_FORMAT.into(),
        format_version: 1,
        name: "t1".into(),
        description: String::new(),
        exam: spec(),
        roles: [("new".to_owned(), role(3)), ("old".to_owned(), role(2)), ("control".to_owned(), role(1))].into_iter().collect(),
        rules,
    }
}

fn metrics(add: u64, bpb: f64) -> ExamMetrics {
    let mut iid = BTreeMap::new();
    iid.insert("add".to_owned(), Proportion::new(add, 1000));
    ExamMetrics {
        english_test: LanguageMetrics { documents: 1, bytes: 1, bits_per_byte: bpb },
        agreement: BTreeMap::new(),
        reasoning: [("iid".to_owned(), iid)].into_iter().collect(),
        working_state: BTreeMap::new(),
    }
}

fn rules() -> Vec<Rule> {
    vec![
        Rule::Exceeds { id: "H-add".into(), purpose: Purpose::Hypothesis, metric: "reasoning.iid.add".into(), candidates: "new".into(), reference: vec!["old".into()], min_passing: 2 },
        Rule::NotWorse { id: "H-lang".into(), purpose: Purpose::Hypothesis, metric: "english_test.bits_per_byte".into(), candidates: "new".into(), reference: vec!["old".into()], margin: 0.01, min_passing: 3 },
        Rule::AtMost { id: "V-control".into(), purpose: Purpose::Validity, metric: "reasoning.iid.add".into(), candidates: "control".into(), threshold: 0.05 },
        Rule::AtLeast { id: "K-old".into(), purpose: Purpose::Hypothesis, metric: "reasoning.iid.add".into(), candidates: "old".into(), threshold: 0.1 },
    ]
}

#[test]
fn validation_catches_bad_protocols() {
    assert!(protocol(rules()).validate().is_ok());
    let mut p = protocol(rules());
    p.rules.push(Rule::AtMost { id: "X".into(), purpose: Purpose::Validity, metric: "reasoning.ood.add".into(), candidates: "new".into(), threshold: 0.1 });
    assert!(p.validate().is_err(), "unknown split");
    let mut p = protocol(rules());
    p.rules.push(Rule::AtMost { id: "Y".into(), purpose: Purpose::Validity, metric: "english_test.bits_per_byte".into(), candidates: "new".into(), threshold: 0.1 });
    assert!(p.validate().is_err(), "wrong metric kind");
    let mut p = protocol(rules());
    p.roles.get_mut("new").unwrap().training_shards = vec!["xyz".into()];
    assert!(p.validate().is_err(), "shard digest");
    let mut p = protocol(rules());
    p.exam.max_answer_tokens = 8;
    p.exam.reasoning[0].difficulty.chain_hops = [1, 5];
    assert!(p.validate().is_ok(), "value answers fit");
    p.roles.get_mut("new").unwrap().interface.answer_after = Some(',');
    assert!(p.validate().is_err(), "an 11-token trace exceeds the 8-token answer budget");
}

#[test]
fn decisions_follow_the_rules() {
    let p = protocol(rules());
    let mut by_role: BTreeMap<String, Vec<(String, ExamMetrics)>> = BTreeMap::new();
    by_role.insert("new".into(), vec![("a".into(), metrics(900, 0.76)), ("b".into(), metrics(880, 0.765)), ("c".into(), metrics(100, 0.77))]);
    by_role.insert("old".into(), vec![("x".into(), metrics(120, 0.77)), ("y".into(), metrics(110, 0.771))]);
    by_role.insert("control".into(), vec![("k".into(), metrics(10, 0.77))]);
    let o = decide(&p, &by_role).unwrap();
    assert!(o.valid);
    assert_eq!(o.accepted, ["H-add", "H-lang", "K-old"]);
    by_role.insert("old".into(), vec![("x".into(), metrics(120, 0.77)), ("y".into(), metrics(90, 0.771))]);
    let o = decide(&p, &by_role).unwrap();
    assert_eq!(o.rejected, ["K-old"], "one reference candidate fell below the floor");
    by_role.insert("old".into(), vec![("x".into(), metrics(120, 0.77)), ("y".into(), metrics(110, 0.771))]);

    by_role.insert("control".into(), vec![("k".into(), metrics(400, 0.77))]);
    let o = decide(&p, &by_role).unwrap();
    assert!(!o.valid);
    assert!(o.accepted.is_empty());
    assert_eq!(o.rejected, ["H-add", "H-lang", "K-old"]);

    by_role.get_mut("new").unwrap().pop();
    assert!(decide(&p, &by_role).is_err(), "every slot must be scored");
}

/// Every protocol committed under contracts/evaluation parses, passes
/// validation and is named after its file, before it is declared.
#[test]
fn committed_protocols_are_valid() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../contracts/evaluation");
    let mut checked = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "json") {
            let protocol: Protocol = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            protocol.validate().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert_eq!(Some(protocol.name.as_str()), path.file_stem().and_then(|s| s.to_str()), "{}", path.display());
            checked += 1;
        }
    }
    assert!(checked > 0, "no protocol under {}", dir.display());
}
