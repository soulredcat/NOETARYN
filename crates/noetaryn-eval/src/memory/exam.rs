// SPDX-License-Identifier: Apache-2.0
//! Private retrieval protocols and exam validation.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io;

use noetaryn_cognition::conversation::inspect_record;
use noetaryn_cognition::message::{CognitiveMessage, Representation};
use noetaryn_cognition::retrieval::{LexicalQuery, EPISODIC_COMPONENT};
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::custody::{check_name, invalid};
use crate::conversation::normalized;

pub(super) const MAX_RECORD_BYTES: usize = 1 << 20;

/// Whole phrases are checked without mistaking a short numeric answer for
/// a substring of a different operand. This is a literal exposure check.
pub(in crate::memory) fn contains_phrase(text: &str, phrase: &str) -> bool {
    contains_normalized_phrase(&normalized(text), &normalized(phrase))
}

pub(in crate::memory) fn contains_normalized_phrase(text: &str, phrase: &str) -> bool {
    if phrase.is_empty() { return false; }
    text.match_indices(phrase).any(|(start, _)| {
        let end = start + phrase.len();
        let begins_inside_word = phrase.starts_with(char::is_alphanumeric)
            && text[..start].chars().next_back().is_some_and(char::is_alphanumeric);
        let ends_inside_word = phrase.ends_with(char::is_alphanumeric)
            && text[end..].chars().next().is_some_and(char::is_alphanumeric);
        !begins_inside_word && !ends_inside_word
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryProtocol {
    pub format: String,
    pub format_version: u32,
    pub name: String,
    pub evaluator_sha256: Digest,
    pub scan_limit: usize,
    pub top: usize,
    pub minimum_queries_per_class: usize,
    pub max_total_scanned_bytes: u64,
    pub minimum_direct_recall: f64,
    pub minimum_paraphrase_recall: f64,
    pub maximum_absent_hit_rate: f64,
    pub minimum_mrr_gain: f64,
}

impl MemoryProtocol {
    pub fn validate(&self) -> io::Result<()> {
        check_name("memory protocol", &self.name, 64)?;
        let rates = [self.minimum_direct_recall, self.minimum_paraphrase_recall,
            self.maximum_absent_hit_rate, self.minimum_mrr_gain];
        if self.format != "noetaryn.memory-protocol" || self.format_version != 1
            || !(1..=1_000).contains(&self.scan_limit) || !(1..=self.scan_limit).contains(&self.top)
            || !(1..=333).contains(&self.minimum_queries_per_class)
            || !(1..=1 << 34).contains(&self.max_total_scanned_bytes)
            || !rates.iter().all(|rate| (0.0..=1.0).contains(rate))
        {
            return Err(invalid("invalid memory protocol format, budget or decision rule"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryClass {
    Direct,
    Paraphrase,
    Absent,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetrievalQuery {
    pub class: QueryClass,
    pub query: String,
    /// Independently judged relevance in the exam's identity namespace:
    /// transcript digests for ranking-layer exams, manifests for catalog exams.
    pub relevant: BTreeSet<Digest>,
}

impl RetrievalQuery {
    pub(super) fn lexical_query(&self) -> io::Result<LexicalQuery> {
        LexicalQuery::new(CognitiveMessage::new(EPISODIC_COMPONENT,
            Representation::Text { text: Cow::Borrowed(&self.query) })?)
            .map_err(|_| invalid("invalid private retrieval query"))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemoryExam {
    pub format: String,
    pub format_version: u32,
    /// Each string contains an entire typed conversation record, including line endings.
    pub records: Vec<String>,
    pub queries: Vec<RetrievalQuery>,
}

#[derive(Debug)]
pub(super) struct ExamRecord<'a> {
    pub digest: Digest,
    pub created: u64,
    pub bytes: &'a [u8],
}

impl MemoryExam {
    pub(super) fn prepared(&self, protocol: &MemoryProtocol) -> io::Result<Vec<ExamRecord<'_>>> {
        protocol.validate()?;
        if self.format != "noetaryn.memory-exam" || self.format_version != 1
            || !(1..=1_000).contains(&self.records.len()) || !(1..=1_000).contains(&self.queries.len())
        {
            return Err(invalid("invalid memory exam format or item count"));
        }
        let mut records = Vec::with_capacity(self.records.len());
        let mut identities = BTreeSet::new();
        for record in &self.records {
            if record.len() > MAX_RECORD_BYTES {
                return Err(invalid("private memory record exceeds its byte limit"));
            }
            let bytes = record.as_bytes();
            let summary = inspect_record(bytes, MAX_RECORD_BYTES)
                .map_err(|_| invalid("invalid private memory record"))?;
            if !summary.complete_pairs || !summary.timestamps_complete || !summary.timestamps_monotonic
                || summary.user_turns == 0 || !identities.insert(summary.record_sha256)
            {
                return Err(invalid("private memory record is incomplete or repeated"));
            }
            let created = summary.created_unix_ms.ok_or_else(|| invalid("private memory record has no observation time"))?;
            records.push(ExamRecord { digest: summary.record_sha256, created, bytes });
        }
        records.sort_by_key(|record| (record.created, record.digest));
        records.truncate(protocol.scan_limit);

        validate_queries(protocol, &self.queries, &identities)?;
        let scanned_bytes = records.iter().map(|record| record.bytes.len() as u64).sum::<u64>()
            * self.queries.len() as u64;
        if scanned_bytes > protocol.max_total_scanned_bytes {
            return Err(invalid("memory exam exceeds its registered total scan budget"));
        }
        Ok(records)
    }

    pub fn validate(&self, protocol: &MemoryProtocol) -> io::Result<()> {
        self.prepared(protocol).map(|_| ())
    }
}

/// Validate the independently authored relevance judgments against the sealed
/// identity set, including records outside the bounded retrieval prefix.
pub(super) fn validate_queries(protocol: &MemoryProtocol, queries: &[RetrievalQuery], identities: &BTreeSet<Digest>) -> io::Result<()> {
    if !(1..=1_000).contains(&queries.len()) {
        return Err(invalid("invalid private query count"));
    }
    let mut unique_queries = BTreeSet::new();
    for query in queries {
        if query.query.len() > 16 << 10 || !unique_queries.insert(query.query.trim().to_lowercase())
            || query.relevant.is_empty() != (query.class == QueryClass::Absent)
            || !query.relevant.is_subset(identities)
        {
            return Err(invalid("invalid or repeated private query or relevance judgment"));
        }
        query.lexical_query()?;
    }
    for class in [QueryClass::Direct, QueryClass::Paraphrase, QueryClass::Absent] {
        if queries.iter().filter(|query| query.class == class).count() < protocol.minimum_queries_per_class {
            return Err(invalid("insufficient private queries in a declared class"));
        }
    }
    Ok(())
}
