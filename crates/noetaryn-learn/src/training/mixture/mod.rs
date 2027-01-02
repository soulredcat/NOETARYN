// SPDX-License-Identifier: Apache-2.0
//! The branch mixture of a training run (docs/research/DATA-MIXTURE.md).
//! The selected knowledge tree is cut at the facets the run names; every
//! branch keeps its own stream and validation documents, and a registered
//! rule sets the share of windows each branch gets.
//!
//! Windows are allotted by deficit round-robin, so after any number of
//! windows every branch has had its share to within one window, and the
//! exposure ledger counts the windows and tokens every branch was trained
//! on. No branch is trained beyond `max_epochs` passes over its tokens: its
//! share is capped from its remaining budget and the excess goes to the
//! others (UniMax). Shares change only at evaluations and only from the
//! branches' validation loss, and the whole state is kept in checkpoints, so
//! a resumed run makes the same decisions as one that never stopped.
//!
//! The weighted rule gives shares at any node of the cut tree and spreads
//! them below by the natural rule (weighted.rs). A decay branched from a
//! stable checkpoint may cut and mix its own data; it carries the parent's
//! exposure ledger when it keeps the parent's data and cut.

mod rule;
mod state;
mod weighted;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

pub use state::{BranchRecord, MixtureRecord, MixtureState};

use super::TokenStream;
use crate::evaluation::scoring::TokenDocs;

/// How a run mixes the branches of its tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MixtureConfig {
    /// Facets that name a branch, such as `subject` or `tier`. Each takes
    /// the value of the next facet of that name on a document's path, so
    /// `["subject", "subject"]` cuts the tree at subfields, and a path
    /// without it gives the value `(none)`.
    pub by: Vec<String>,
    pub rule: MixtureRule,
    /// Most passes over one branch's training tokens in the whole run.
    pub max_epochs: f64,
}

/// The rule that sets the branches' shares.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MixtureRule {
    /// Shares proportional to the branches' training tokens.
    Natural,
    /// Equal shares (stratified sampling).
    Stratified,
    /// Equal shares at the start; at every evaluation each share is
    /// multiplied by `exp(rate * p / max p)`, where `p` is the branch's
    /// learning progress: the absolute change of its validation bits per
    /// byte over the round, per share of the round's windows it had,
    /// smoothed over rounds by `smoothing`. A share `floor` of the windows
    /// stays spread equally over every branch.
    Progress { rate: f64, smoothing: f64, floor: f64 },
    /// Shares given at nodes of the cut tree. A node is the leading
    /// `facet=value` parts of branch names, such as `subject=science` or
    /// `subject=science,subject=physics`, and its `share` is the part of
    /// its parent's windows it gets; the root's are all windows. What a
    /// node's weighted children leave goes to its other children in
    /// proportion to their tokens, the natural rule, and epoch caps move a
    /// capped node's excess to its siblings before any leaves its parent.
    /// The shares do not change at evaluations.
    Weighted { shares: Vec<NodeShare> },
}

/// The share of a node of the cut tree within its parent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeShare {
    pub node: String,
    pub share: f64,
}

impl MixtureConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.by.is_empty() || self.by.iter().any(|f| f.is_empty() || f.contains(['=', ','])) {
            return Err("a mixture names at least one facet, without '=' or ','".into());
        }
        if !(self.max_epochs.is_finite() && self.max_epochs > 0.0) {
            return Err("max_epochs must be positive".into());
        }
        match &self.rule {
            MixtureRule::Progress { rate, smoothing, floor } if !(rate.is_finite() && *rate > 0.0) || !(0.0..1.0).contains(smoothing) || !(*floor > 0.0 && *floor <= 1.0) => {
                Err("progress: rate > 0, 0 <= smoothing < 1 and 0 < floor <= 1".into())
            }
            MixtureRule::Weighted { shares } => weighted::validate(&self.by, shares),
            _ => Ok(()),
        }
    }
}

/// One branch: its name, training stream and validation documents.
#[derive(Debug)]
pub struct Branch {
    pub name: String,
    pub train: TokenStream,
    pub documents: usize,
    pub valid: TokenDocs,
}

/// What one branch was trained on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Exposure {
    pub windows: u64,
    pub tokens: u64,
}
