// SPDX-License-Identifier: Apache-2.0
//! Decisions on structured memory claims (ADMISSION.md, "Memory admission").
//! A claim is compared with the active claims of the same subject, relation
//! and scope whose validity overlaps its own: the same object is a
//! duplicate, another object a conflict. The claim a record supersedes is
//! neither.

use noetaryn_store::Digest;
use serde::Serialize;

use crate::engine::Verdict;
use crate::policy::Policy;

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
        } else {
            conflicts_with.push(known.manifest);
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
