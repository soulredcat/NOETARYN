// SPDX-License-Identifier: Apache-2.0
//! Decisions on structured memory claims (ADMISSION.md, "Memory admission").
//! A claim is compared with the active claims of the same subject, relation
//! and scope whose validity overlaps its own. The same object is a
//! duplicate. An object that differs only in its numbers (the same masked
//! form with other values) is a conflict, as in the corpus claim index; any
//! other object is a distinct statement of a relation that can hold several
//! values. The claim a record supersedes is neither.

use noetaryn_store::Digest;
use serde::Serialize;

use crate::claims::{fold, MASK};
use crate::engine::Verdict;
use crate::policy::Policy;
use crate::text::words;

/// The numeric form of an object label: its words in order with every
/// number masked, and its numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObjectForm {
    pub masked: u64,
    pub values: u64,
}

impl ObjectForm {
    /// The form of `label`; a label without a number has none.
    pub fn of(label: &str) -> Option<Self> {
        let words = words(label);
        words.iter().any(|w| w.number).then(|| Self {
            masked: fold(words.iter().map(|w| if w.number { MASK } else { w.hash })),
            values: fold(words.iter().filter(|w| w.number).map(|w| w.hash)),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryClaim {
    pub subject: Digest,
    pub relation: Digest,
    pub object: Digest,
    pub scope: Digest,
    /// Half-open validity in Unix milliseconds; `None` is unbounded.
    pub valid_from_unix_ms: Option<u64>,
    pub valid_until_unix_ms: Option<u64>,
    pub supersedes: Option<Digest>,
    /// The object label's numeric form, if it has one.
    pub form: Option<ObjectForm>,
}

/// An active claim and the manifest that registered it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KnownClaim {
    pub manifest: Digest,
    pub claim: MemoryClaim,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MemoryDecision {
    pub policy: Digest,
    pub verdict: Verdict,
    pub reasons: Vec<&'static str>,
    pub duplicate_of: Option<Digest>,
    pub conflicts_with: Vec<Digest>,
}

fn overlaps(a: &MemoryClaim, b: &MemoryClaim) -> bool {
    let before = |from: Option<u64>, until: Option<u64>| match (from, until) {
        (Some(from), Some(until)) => from < until,
        _ => true,
    };
    before(a.valid_from_unix_ms, b.valid_until_unix_ms) && before(b.valid_from_unix_ms, a.valid_until_unix_ms)
}

/// Decides `claim`, whose record text is `text`, against the `active` claims.
pub fn assess_memory(policy: &Policy, policy_digest: Digest, text: &str, claim: &MemoryClaim, active: &[KnownClaim]) -> MemoryDecision {
    let mut reasons = Vec::new();
    if text.chars().any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n')) {
        reasons.push("control");
    }
    let lower = text.to_lowercase();
    if policy.phrases.iter().any(|p| lower.contains(p.as_str())) {
        reasons.push("phrase");
    }
    let (mut duplicate_of, mut conflicts_with) = (None, Vec::new());
    for known in active {
        let k = &known.claim;
        let comparable = (k.subject, k.relation, k.scope) == (claim.subject, claim.relation, claim.scope);
        if !comparable || claim.supersedes == Some(known.manifest) || !overlaps(k, claim) {
            continue;
        }
        if k.object == claim.object {
            duplicate_of = duplicate_of.or(Some(known.manifest));
        } else if let (Some(a), Some(b)) = (k.form, claim.form) {
            if a.masked == b.masked && a.values != b.values {
                conflicts_with.push(known.manifest);
            }
        }
    }
    conflicts_with.sort_unstable();
    if duplicate_of.is_some() {
        reasons.push("duplicate");
    }
    let verdict = if !reasons.is_empty() {
        Verdict::Rejected
    } else if conflicts_with.is_empty() {
        Verdict::Approved
    } else {
        reasons.push("conflict");
        Verdict::Quarantined
    };
    MemoryDecision { policy: policy_digest, verdict, reasons, duplicate_of, conflicts_with }
}
