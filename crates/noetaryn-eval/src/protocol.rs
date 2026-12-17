// SPDX-License-Identifier: Apache-2.0
//! Evaluation protocols: the exam specification, candidate roles with fixed
//! submission slots and answer interfaces, and the decision rules. A
//! protocol is declared to the evaluator before its exam is sealed and can
//! never change afterwards, so rules and slots are fixed before any score
//! exists.

use std::collections::{BTreeMap, BTreeSet};

use noetaryn_learn::eval::AnswerInterface;
use noetaryn_learn::stats::Proportion;
use noetaryn_learn::synth::{Difficulty, Family, MAX_CHAIN_HOPS};
use serde::{Deserialize, Serialize};

use crate::exam::ExamMetrics;

pub const PROTOCOL_FORMAT: &str = "noetaryn.evaluation-protocol";
pub const MAX_ANSWER_TOKENS: usize = 64;
pub const MAX_ITEMS_PER_FAMILY: usize = 100_000;
pub const MAX_DOCUMENTS: usize = 100_000;
pub const MAX_SLOTS: u32 = 64;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub description: String,
    pub exam: ExamSpec,
    pub roles: BTreeMap<String, Role>,
    pub rules: Vec<Rule>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExamSpec {
    pub english_test_documents: usize,
    pub agreement_pairs_per_condition: usize,
    /// Greedy decoding stops after this many answer tokens.
    pub max_answer_tokens: usize,
    pub reasoning: Vec<SplitSpec>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitSpec {
    pub split: String,
    pub per_family: usize,
    pub difficulty: Difficulty,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Role {
    pub description: String,
    /// Exactly this many candidates are scored under the role; the evaluator
    /// refuses further submissions.
    pub slots: u32,
    pub interface: AnswerInterface,
    /// SHA-256 of every token shard the role's candidates were trained on.
    /// Each must be excluded from the exam before it is sealed.
    pub training_shards: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Purpose {
    /// A registered claim; accepted only if every validity rule passes.
    Hypothesis,
    /// A precondition (for example a negative control); if one fails, no
    /// hypothesis is accepted.
    Validity,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Rule {
    /// At least `min_passing` candidates have a Wilson 95% lower bound above
    /// the highest Wilson 95% upper bound among the `reference` roles.
    Exceeds { id: String, purpose: Purpose, metric: String, candidates: String, reference: Vec<String>, min_passing: u32 },
    /// Every candidate's rate is at most `threshold`.
    AtMost { id: String, purpose: Purpose, metric: String, candidates: String, threshold: f64 },
    /// Every candidate's rate is at least `threshold` (retention of a skill).
    AtLeast { id: String, purpose: Purpose, metric: String, candidates: String, threshold: f64 },
    /// For a lower-is-better scalar: at least `min_passing` candidates are at
    /// most the lowest `reference` value plus `margin`.
    NotWorse { id: String, purpose: Purpose, metric: String, candidates: String, reference: Vec<String>, margin: f64, min_passing: u32 },
}

impl Rule {
    pub fn id(&self) -> &str {
        match self {
            Self::Exceeds { id, .. } | Self::AtMost { id, .. } | Self::AtLeast { id, .. } | Self::NotWorse { id, .. } => id,
        }
    }

    pub fn purpose(&self) -> Purpose {
        match self {
            Self::Exceeds { purpose, .. } | Self::AtMost { purpose, .. } | Self::AtLeast { purpose, .. } | Self::NotWorse { purpose, .. } => *purpose,
        }
    }

    fn parts(&self) -> (&str, &str, &[String]) {
        match self {
            Self::Exceeds { metric, candidates, reference, .. } | Self::NotWorse { metric, candidates, reference, .. } => (metric, candidates, reference),
            Self::AtMost { metric, candidates, .. } | Self::AtLeast { metric, candidates, .. } => (metric, candidates, &[]),
        }
    }
}

fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

const CONDITIONS: [&str; 4] = ["simple", "prepositional_attractor", "relative_clause_attractor", "all"];

/// Kind of a metric path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    Proportion,
    LowerIsBetter,
}

impl ExamSpec {
    /// Kind of `path`, or why it does not name a metric of this exam:
    /// `english_test.bits_per_byte`, `agreement.<condition|all>`,
    /// `reasoning.<split>.<family|all>`.
    pub fn metric_kind(&self, path: &str) -> Result<MetricKind, String> {
        let parts: Vec<&str> = path.split('.').collect();
        match parts.as_slice() {
            ["english_test", "bits_per_byte"] if self.english_test_documents > 0 => Ok(MetricKind::LowerIsBetter),
            ["agreement", c] if self.agreement_pairs_per_condition > 0 && CONDITIONS.contains(c) => Ok(MetricKind::Proportion),
            ["reasoning", split, family]
                if self.reasoning.iter().any(|s| s.split == *split) && (*family == "all" || Family::from_name(family).is_some()) =>
            {
                Ok(MetricKind::Proportion)
            }
            _ => Err(format!("{path} is not a metric of this exam")),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.english_test_documents > MAX_DOCUMENTS || self.agreement_pairs_per_condition > MAX_DOCUMENTS {
            return Err(format!("at most {MAX_DOCUMENTS} English documents and agreement pairs per condition"));
        }
        if self.max_answer_tokens == 0 || self.max_answer_tokens > MAX_ANSWER_TOKENS {
            return Err(format!("max_answer_tokens must be 1..={MAX_ANSWER_TOKENS}"));
        }
        let mut names = BTreeSet::new();
        for s in &self.reasoning {
            crate::custody::check_name("split", &s.split, 32).map_err(|e| e.to_string())?;
            if !names.insert(&s.split) {
                return Err(format!("split {} declared twice", s.split));
            }
            if s.per_family == 0 || s.per_family > MAX_ITEMS_PER_FAMILY {
                return Err(format!("split {}: per_family must be 1..={MAX_ITEMS_PER_FAMILY}", s.split));
            }
            s.difficulty.validate().map_err(|e| format!("split {}: {e}", s.split))?;
            let longest = (s.difficulty.reverse_length[1] as usize).max(s.difficulty.add_digits[1] as usize + 1);
            if longest > self.max_answer_tokens {
                return Err(format!("split {}: answers of {longest} tokens exceed max_answer_tokens", s.split));
            }
        }
        Ok(())
    }

    /// Longest canonical-or-trace answer a role's interface needs.
    fn longest_trace(&self) -> usize {
        self.reasoning.iter().map(|s| 2 * s.difficulty.chain_hops[1] as usize + 1).max().unwrap_or(0)
    }
}

impl Protocol {
    pub fn validate(&self) -> Result<(), String> {
        if self.format != PROTOCOL_FORMAT || self.format_version != 1 {
            return Err(format!("format must be {PROTOCOL_FORMAT} version 1"));
        }
        crate::custody::check_name("protocol", &self.name, 64).map_err(|e| e.to_string())?;
        self.exam.validate()?;
        if self.roles.is_empty() {
            return Err("declare at least one role".into());
        }
        for (name, role) in &self.roles {
            crate::custody::check_name("role", name, 32).map_err(|e| e.to_string())?;
            if role.slots == 0 || role.slots > MAX_SLOTS {
                return Err(format!("role {name}: slots must be 1..={MAX_SLOTS}"));
            }
            if role.training_shards.is_empty() || !role.training_shards.iter().all(|s| is_hex64(s)) {
                return Err(format!("role {name}: list the SHA-256 of every training shard (lowercase hex)"));
            }
            if role.interface.answer_after.is_some() && self.exam.longest_trace() > self.exam.max_answer_tokens {
                return Err(format!("role {name}: chain traces of {} tokens exceed max_answer_tokens", self.exam.longest_trace()));
            }
            if let Some(c) = role.interface.answer_after {
                if !c.is_ascii_punctuation() || c == '=' {
                    return Err(format!("role {name}: answer_after must be ASCII punctuation other than '='"));
                }
            }
        }
        let mut ids = BTreeSet::new();
        for rule in &self.rules {
            let id = rule.id();
            crate::custody::check_name("rule", &id.to_ascii_lowercase(), 64).map_err(|e| e.to_string())?;
            if !ids.insert(id) {
                return Err(format!("rule {id} declared twice"));
            }
            let (metric, candidates, reference) = rule.parts();
            let kind = self.exam.metric_kind(metric)?;
            for role in std::iter::once(candidates).chain(reference.iter().map(String::as_str)) {
                if !self.roles.contains_key(role) {
                    return Err(format!("rule {id}: unknown role {role}"));
                }
            }
            match rule {
                Rule::Exceeds { min_passing, reference, .. } | Rule::NotWorse { min_passing, reference, .. } => {
                    let wanted = if matches!(rule, Rule::Exceeds { .. }) { MetricKind::Proportion } else { MetricKind::LowerIsBetter };
                    if kind != wanted {
                        return Err(format!("rule {id}: {metric} has the wrong kind for this rule"));
                    }
                    if reference.is_empty() || *min_passing == 0 || *min_passing > self.roles[candidates].slots {
                        return Err(format!("rule {id}: needs reference roles and 1 <= min_passing <= candidate slots"));
                    }
                }
                Rule::AtMost { threshold, .. } | Rule::AtLeast { threshold, .. } => {
                    if kind != MetricKind::Proportion || !(0.0..=1.0).contains(threshold) {
                        return Err(format!("rule {id}: needs a proportion metric and a threshold in [0, 1]"));
                    }
                }
            }
        }
        if self.exam.reasoning.iter().any(|s| s.difficulty.chain_hops[1] > MAX_CHAIN_HOPS) {
            return Err("chain hops out of range".into());
        }
        Ok(())
    }

    /// Every training shard any role names.
    pub fn training_shards(&self) -> BTreeSet<&str> {
        self.roles.values().flat_map(|r| r.training_shards.iter().map(String::as_str)).collect()
    }
}

/// Value of a metric path in a candidate's results.
pub fn metric_value(metrics: &ExamMetrics, path: &str) -> Option<Value> {
    let parts: Vec<&str> = path.split('.').collect();
    match parts.as_slice() {
        ["english_test", "bits_per_byte"] => Some(Value::Scalar(metrics.english_test.bits_per_byte)),
        ["agreement", c] => metrics.agreement.get(*c).copied().map(Value::Proportion),
        ["reasoning", split, family] => metrics.reasoning.get(*split)?.get(*family).copied().map(Value::Proportion),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    Proportion(Proportion),
    Scalar(f64),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleResult {
    pub id: String,
    pub purpose: Purpose,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    pub rules: Vec<RuleResult>,
    pub valid: bool,
    pub accepted: Vec<String>,
    pub rejected: Vec<String>,
}

fn proportions(by_role: &BTreeMap<String, Vec<(String, ExamMetrics)>>, role: &str, metric: &str) -> Result<Vec<(String, Proportion)>, String> {
    by_role
        .get(role)
        .map(|c| c.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|(label, m)| match metric_value(m, metric) {
            Some(Value::Proportion(p)) => Ok((label.clone(), p)),
            _ => Err(format!("{label}: no proportion {metric}")),
        })
        .collect()
}

fn scalars(by_role: &BTreeMap<String, Vec<(String, ExamMetrics)>>, role: &str, metric: &str) -> Result<Vec<(String, f64)>, String> {
    by_role
        .get(role)
        .map(|c| c.as_slice())
        .unwrap_or_default()
        .iter()
        .map(|(label, m)| match metric_value(m, metric) {
            Some(Value::Scalar(v)) => Ok((label.clone(), v)),
            _ => Err(format!("{label}: no scalar {metric}")),
        })
        .collect()
}

/// Applies the protocol's rules to the scored candidates, grouped by role
/// (label, metrics), in submission order.
pub fn decide(protocol: &Protocol, by_role: &BTreeMap<String, Vec<(String, ExamMetrics)>>) -> Result<Outcome, String> {
    for (name, role) in &protocol.roles {
        let have = by_role.get(name).map_or(0, Vec::len);
        if have != role.slots as usize {
            return Err(format!("role {name}: {have} of {} candidates scored", role.slots));
        }
    }
    let mut results = Vec::new();
    for rule in &protocol.rules {
        let (passed, detail) = match rule {
            Rule::Exceeds { metric, candidates, reference, min_passing, .. } => {
                let mut bar = f64::NEG_INFINITY;
                for r in reference {
                    for (_, p) in proportions(by_role, r, metric)? {
                        bar = bar.max(p.ci95[1]);
                    }
                }
                let cands = proportions(by_role, candidates, metric)?;
                let passing = cands.iter().filter(|(_, p)| p.ci95[0] > bar).count();
                let list: Vec<String> = cands.iter().map(|(l, p)| format!("{l} {:.4} [{:.4}, {:.4}]", p.rate, p.ci95[0], p.ci95[1])).collect();
                (
                    passing >= *min_passing as usize,
                    format!("{metric}: {passing}/{} {candidates} lower bounds above the highest {} upper bound {bar:.4} (need {min_passing}); {}", cands.len(), reference.join("+"), list.join(", ")),
                )
            }
            Rule::AtMost { metric, candidates, threshold, .. } => {
                let cands = proportions(by_role, candidates, metric)?;
                let worst = cands.iter().map(|(_, p)| p.rate).fold(f64::NEG_INFINITY, f64::max);
                (cands.iter().all(|(_, p)| p.rate <= *threshold), format!("{metric}: highest {candidates} rate {worst:.4} (limit {threshold:.4})"))
            }
            Rule::AtLeast { metric, candidates, threshold, .. } => {
                let cands = proportions(by_role, candidates, metric)?;
                let lowest = cands.iter().map(|(_, p)| p.rate).fold(f64::INFINITY, f64::min);
                (cands.iter().all(|(_, p)| p.rate >= *threshold), format!("{metric}: lowest {candidates} rate {lowest:.4} (floor {threshold:.4})"))
            }
            Rule::NotWorse { metric, candidates, reference, margin, min_passing, .. } => {
                let mut best = f64::INFINITY;
                for r in reference {
                    for (_, v) in scalars(by_role, r, metric)? {
                        best = best.min(v);
                    }
                }
                let cands = scalars(by_role, candidates, metric)?;
                let passing = cands.iter().filter(|(_, v)| *v <= best + margin).count();
                let list: Vec<String> = cands.iter().map(|(l, v)| format!("{l} {v:.4}")).collect();
                (
                    passing >= *min_passing as usize,
                    format!("{metric}: {passing}/{} {candidates} at most {} best {best:.4} + {margin} (need {min_passing}); {}", cands.len(), reference.join("+"), list.join(", ")),
                )
            }
        };
        results.push(RuleResult { id: rule.id().to_owned(), purpose: rule.purpose(), passed, detail });
    }
    let valid = results.iter().filter(|r| r.purpose == Purpose::Validity).all(|r| r.passed);
    let hyps = results.iter().filter(|r| r.purpose == Purpose::Hypothesis);
    let accepted = if valid { hyps.clone().filter(|r| r.passed).map(|r| r.id.clone()).collect() } else { Vec::new() };
    let rejected = hyps.filter(|r| !valid || !r.passed).map(|r| r.id.clone()).collect();
    Ok(Outcome { rules: results, valid, accepted, rejected })
}

#[cfg(test)]
mod tests {
    use super::*;
    use noetaryn_learn::eval::{DigitOrder, LanguageMetrics};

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
        }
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
}
