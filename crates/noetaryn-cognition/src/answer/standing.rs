// SPDX-License-Identifier: Apache-2.0
//! A reply's standing. A question with an arithmetic expression is
//! answered by the exact engine: the reply stands if it states the exact
//! value and is corrected otherwise. Any other reply takes the strongest
//! review status among the retrieved statements it is grounded in, or is
//! unverified.

use noetaryn_store::Digest;
use serde::Serialize;

use super::{arithmetic, grounded, render, stated_value, Statement};
use crate::reviewed::ReviewStatus;

/// What the Brain can say for a reply, strongest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Standing {
    /// Decided by an exact engine.
    Exact,
    /// Stated by an admitted statement whose review supports it.
    Supported,
    Uncertain,
    Disputed,
    /// Neither checked nor grounded in admitted evidence.
    Unverified,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Assessment {
    pub standing: Standing,
    /// The exact value of the question's expression, when it has one.
    pub exact: Option<String>,
    /// The reply contradicted the exact value and was replaced by it.
    pub corrected: bool,
    /// The statements the reply is grounded in, in retrieval order.
    pub sources: Vec<Digest>,
}

fn standing_of(status: ReviewStatus) -> Standing {
    match status {
        ReviewStatus::Supported => Standing::Supported,
        ReviewStatus::Uncertain => Standing::Uncertain,
        ReviewStatus::Disputed => Standing::Disputed,
    }
}

/// The standing of `reply` to `question`, asked in `context` (the question
/// and the turns it follows up), given the statements retrieved for it.
pub fn assess(question: &str, context: &str, reply: &str, retrieved: &[&Statement]) -> Assessment {
    if let Some(a) = arithmetic(question) {
        return match a.value {
            Ok(v) => Assessment { standing: Standing::Exact, exact: Some(render(&v)), corrected: stated_value(reply) != Some(v), sources: Vec::new() },
            Err(_) => Assessment { standing: Standing::Unverified, exact: None, corrected: false, sources: Vec::new() },
        };
    }
    let grounds: Vec<&Statement> = retrieved.iter().copied().filter(|s| grounded(s, context, reply)).collect();
    let standing = grounds.iter().map(|s| standing_of(s.status)).min().unwrap_or(Standing::Unverified);
    Assessment { standing, exact: None, corrected: false, sources: grounds.iter().map(|s| s.manifest).collect() }
}
