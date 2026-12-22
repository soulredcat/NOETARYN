// SPDX-License-Identifier: Apache-2.0
//! Protocol, exam specification, roles and rules, and their validation.

use std::collections::{BTreeMap, BTreeSet};

use noetaryn_learn::evaluation::scoring::AnswerInterface;
use noetaryn_learn::corpus::synth::{AgreementCondition, Difficulty, Family, MAX_CHAIN_HOPS};
use serde::{Deserialize, Serialize};

use super::*;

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
    /// Agreement conditions, in exam order. Absent from protocols declared
    /// before the harder conditions existed, which use the three base ones.
    #[serde(default = "base_conditions", skip_serializing_if = "is_base")]
    pub agreement_conditions: Vec<AgreementCondition>,
    /// Greedy decoding stops after this many answer tokens.
    pub max_answer_tokens: usize,
    pub reasoning: Vec<SplitSpec>,
    /// Where every candidate is scored. Absent from protocols declared
    /// before GPU scoring existed, which score on the CPU.
    #[serde(default)]
    pub scoring: Scoring,
    /// The working-state gate's turn tasks and dialogues, if the exam has them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_state: Option<TurnExamSpec>,
}

/// Where the evaluator scores a protocol's candidates. Both compute the
/// candidate's FP32 model and agree to FP32 rounding; a protocol fixes one
/// so that all its candidates are scored alike.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scoring {
    #[default]
    Cpu,
    /// The first CUDA device.
    Cuda,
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

    pub(super) fn parts(&self) -> (&str, &str, &[String]) {
        match self {
            Self::Exceeds { metric, candidates, reference, .. } | Self::NotWorse { metric, candidates, reference, .. } => (metric, candidates, reference),
            Self::AtMost { metric, candidates, .. } | Self::AtLeast { metric, candidates, .. } => (metric, candidates, &[]),
        }
    }
}

pub(super) fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn base_conditions() -> Vec<AgreementCondition> {
    AgreementCondition::BASE.to_vec()
}

fn is_base(conditions: &[AgreementCondition]) -> bool {
    conditions == AgreementCondition::BASE
}

/// Kind of a metric path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    Proportion,
    LowerIsBetter,
}

impl ExamSpec {
    /// Kind of `path`, or why it does not name a metric of this exam:
    /// `english_test.bits_per_byte`, `agreement.<condition|all>`,
    /// `reasoning.<split>.<family|all>`,
    /// `working_state.<condition>.<task|all>`.
    pub fn metric_kind(&self, path: &str) -> Result<MetricKind, String> {
        let parts: Vec<&str> = path.split('.').collect();
        match parts.as_slice() {
            ["english_test", "bits_per_byte"] if self.english_test_documents > 0 => Ok(MetricKind::LowerIsBetter),
            ["agreement", c]
                if self.agreement_pairs_per_condition > 0 && (*c == "all" || self.agreement_conditions.iter().any(|a| a.name() == *c)) =>
            {
                Ok(MetricKind::Proportion)
            }
            ["reasoning", split, family]
                if self.reasoning.iter().any(|s| s.split == *split) && (*family == "all" || Family::from_name(family).is_some()) =>
            {
                Ok(MetricKind::Proportion)
            }
            ["working_state", c, t] if self.working_state.as_ref().is_some_and(|w| w.names(c, t)) => Ok(MetricKind::Proportion),
            _ => Err(format!("{path} is not a metric of this exam")),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.english_test_documents > MAX_DOCUMENTS || self.agreement_pairs_per_condition > MAX_DOCUMENTS {
            return Err(format!("at most {MAX_DOCUMENTS} English documents and agreement pairs per condition"));
        }
        if self.agreement_conditions.is_empty() {
            return Err("declare at least one agreement condition".into());
        }
        let conditions = &self.agreement_conditions;
        if conditions.iter().enumerate().any(|(i, c)| conditions[..i].contains(c)) {
            return Err("an agreement condition is declared twice".into());
        }
        if let Some(w) = &self.working_state {
            w.validate()?;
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
    pub(super) fn longest_trace(&self) -> usize {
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
        let slots = self.roles.iter().map(|(name, role)| (name.clone(), role.slots)).collect();
        validate_rules(&slots, &self.rules, |metric| self.exam.metric_kind(metric))?;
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

/// Validates the shared rules of a protocol against its named metrics and
/// fixed role slots. Natural-language and synthetic exams use the same logic.
pub(crate) fn validate_rules(slots: &BTreeMap<String, u32>, rules: &[Rule], metric_kind: impl Fn(&str) -> Result<MetricKind, String>) -> Result<(), String> {
    let mut ids = BTreeSet::new();
    for rule in rules {
        let id = rule.id();
        crate::custody::check_name("rule", &id.to_ascii_lowercase(), 64).map_err(|e| e.to_string())?;
        if !ids.insert(id) {
            return Err(format!("rule {id} declared twice"));
        }
        let (metric, candidates, reference) = rule.parts();
        let kind = metric_kind(metric)?;
        for role in std::iter::once(candidates).chain(reference.iter().map(String::as_str)) {
            if !slots.contains_key(role) {
                return Err(format!("rule {id}: unknown role {role}"));
            }
        }
        match rule {
            Rule::Exceeds { min_passing, reference, .. } | Rule::NotWorse { min_passing, reference, .. } => {
                let wanted = if matches!(rule, Rule::Exceeds { .. }) { MetricKind::Proportion } else { MetricKind::LowerIsBetter };
                if kind != wanted {
                    return Err(format!("rule {id}: {metric} has the wrong kind for this rule"));
                }
                if reference.is_empty() || *min_passing == 0 || *min_passing > slots[candidates] {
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
    Ok(())
}
