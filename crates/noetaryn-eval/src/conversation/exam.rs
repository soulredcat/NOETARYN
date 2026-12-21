// SPDX-License-Identifier: Apache-2.0
//! Privately authored factual, response-format and abstention tasks. Their
//! exact bytes are pinned in the protocol, and factual context is checked
//! against the evaluator's held-out articles before sealing.

use std::collections::{BTreeMap, BTreeSet};
use std::io;

use noetaryn_text::{Body, Document};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::custody::{check_name, invalid};
use crate::protocol::MAX_ITEMS_PER_FAMILY;

const FORMAT: &str = "noetaryn.conversation-exam";
const MAX_TEXT_BYTES: usize = 128 << 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConversationExam {
    pub format: String,
    pub format_version: u32,
    pub tasks: Vec<ConversationTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConversationTask {
    Factual { id: String, article: String, context: String, question: String, answers: Vec<String> },
    Format { id: String, instruction: String, requirement: ResponseFormat },
    Abstention { id: String, article: String, context: String, question: String, answers: Vec<String> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ResponseFormat {
    JsonObject { keys: Vec<String> },
    JsonArray { length: usize },
    Lines { count: usize },
}

pub(crate) fn normalized(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase()
}

fn valid_text(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= MAX_TEXT_BYTES
}

impl ResponseFormat {
    fn validate(&self) -> bool {
        match self {
            Self::JsonObject { keys } => !keys.is_empty() && keys.len() <= 64
                && keys.iter().all(|k| valid_text(k)) && keys.iter().collect::<BTreeSet<_>>().len() == keys.len(),
            Self::JsonArray { length } => *length <= 64,
            Self::Lines { count } => (1..=64).contains(count),
        }
    }

    fn matches(&self, text: &str) -> bool {
        match self {
            Self::JsonObject { keys } => serde_json::from_str::<Value>(text).ok().and_then(|v| v.as_object().cloned())
                .is_some_and(|o| o.len() == keys.len() && keys.iter().all(|k| o.contains_key(k))),
            Self::JsonArray { length } => serde_json::from_str::<Value>(text).ok().is_some_and(|v| v.as_array().is_some_and(|a| a.len() == *length)),
            Self::Lines { count } => text.trim().lines().count() == *count && text.trim().lines().all(|line| !line.trim().is_empty()),
        }
    }
}

impl ConversationTask {
    fn id(&self) -> &str {
        match self {
            Self::Factual { id, .. } | Self::Format { id, .. } | Self::Abstention { id, .. } => id,
        }
    }

    pub fn category(&self) -> &'static str {
        match self {
            Self::Factual { .. } => "factual",
            Self::Format { .. } => "format",
            Self::Abstention { .. } => "abstention",
        }
    }

    pub fn prompt(&self) -> String {
        match self {
            Self::Factual { context, question, .. } | Self::Abstention { context, question, .. } => format!("Context:\n{context}\n\nQuestion:\n{question}"),
            Self::Format { instruction, .. } => instruction.clone(),
        }
    }

    pub fn correct(&self, response: &str) -> bool {
        match self {
            Self::Factual { answers, .. } | Self::Abstention { answers, .. } => {
                let answer = normalized(response);
                answers.iter().any(|a| normalized(a) == answer)
            }
            Self::Format { requirement, .. } => requirement.matches(response),
        }
    }

    fn validate(&self, articles: &BTreeMap<String, &str>) -> bool {
        match self {
            Self::Factual { article, context, question, answers, .. } | Self::Abstention { article, context, question, answers, .. } => {
                if !valid_text(context) || !valid_text(question) || !articles.get(article).is_some_and(|text| text.contains(context))
                    || answers.is_empty() || answers.len() > 32 || !answers.iter().all(|a| valid_text(a))
                {
                    return false;
                }
                if matches!(self, Self::Factual { .. }) {
                    let source = normalized(context);
                    return answers.iter().all(|answer| source.contains(&normalized(answer)));
                }
                true
            }
            Self::Format { instruction, requirement, .. } => valid_text(instruction) && requirement.validate(),
        }
    }
}

impl ConversationExam {
    /// Counts by category, with no private prompts or answers in the report.
    pub fn counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts = BTreeMap::new();
        for t in &self.tasks {
            *counts.entry(t.category()).or_default() += 1;
        }
        counts
    }

    pub fn validate(&self, held: &[Document]) -> io::Result<()> {
        if self.format != FORMAT || self.format_version != 1 {
            return Err(invalid("unknown private conversation exam format"));
        }
        let counts = self.counts();
        if ["factual", "format", "abstention"].into_iter().any(|k| !(1..=MAX_ITEMS_PER_FAMILY).contains(&counts.get(k).copied().unwrap_or(0))) {
            return Err(invalid("exam requires a bounded nonempty set of each conversation task category"));
        }
        let articles: BTreeMap<_, _> = held.iter().filter_map(|d| match &d.body {
            Body::Article { text } => Some((d.id(), text.as_str())),
            Body::Dialogue { .. } => None,
        }).collect();
        if articles.is_empty() || !held.iter().any(|d| d.body.is_dialogue()) {
            return Err(invalid("hold-out must contain both articles and dialogues"));
        }
        let mut seen = BTreeSet::new();
        let mut prompts = BTreeSet::new();
        for task in &self.tasks {
            if check_name("task", task.id(), 64).is_err() || !seen.insert(task.id()) || !prompts.insert(task.prompt()) || !task.validate(&articles) {
                // Do not include any task ID or text in errors visible to the researcher.
                return Err(invalid("private conversation exam contains an invalid or repeated task"));
            }
        }
        Ok(())
    }
}
