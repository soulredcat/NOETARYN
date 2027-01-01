// SPDX-License-Identifier: Apache-2.0
//! The placement policy: a canonical JSON document (RFC 8785, integers only)
//! whose SHA-256 is its identity. It names the subject tree and the stored
//! placer by their identities, the placer's settings, the source kind it was
//! calibrated on and its certificate: the threshold, the confidence and
//! every group's bound, documents and errors. A document of another kind is
//! never placed, because the certificate says nothing about it.

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use crate::certify::placement;
use crate::linear::{Linear, LinearConfig};
use crate::subjects::{Hierarchy, SubjectTree};
use crate::Result;

/// The format of a placement policy.
pub const POLICY_FORMAT: &str = "noetaryn.placement/1";
/// The subject facet value of a document no level certifies.
pub const UNPLACED: &str = "unplaced";

/// A group of the certificate, with its measured documents and errors at
/// the certified threshold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CertifiedGroup {
    pub name: String,
    pub alpha_per_mille: u32,
    pub documents: u64,
    pub errors: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementPolicy {
    pub format: String,
    pub subjects: String,
    pub subjects_sha256: Digest,
    pub placer_sha256: Digest,
    pub config: LinearConfig,
    /// The source kind of the calibration documents.
    pub kind: String,
    pub threshold_per_mille: u32,
    pub delta_per_million: u32,
    pub groups: Vec<CertifiedGroup>,
    /// Calibration documents placed below the root at the threshold.
    pub placed: u64,
}

impl PlacementPolicy {
    fn validate(&self) -> Result<()> {
        let bounded = |g: &CertifiedGroup| (1..1000).contains(&g.alpha_per_mille) && g.errors <= g.documents && !g.name.is_empty();
        if self.format != POLICY_FORMAT || self.kind.is_empty() || self.threshold_per_mille > 1000 || !(1..1_000_000).contains(&self.delta_per_million) || self.groups.is_empty() || !self.groups.iter().all(bounded) {
            return Err("placement policy: invalid format, kind, threshold, confidence or groups".into());
        }
        self.config.validate()
    }

    pub fn canonical_bytes(&self) -> Result<Vec<u8>> {
        self.validate()?;
        Ok(canonical::to_canonical_vec(self)?)
    }

    /// Parses canonical bytes only.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let policy: Self = canonical::from_canonical_slice(bytes)?;
        policy.validate()?;
        Ok(policy)
    }
}

/// A policy ready to place documents.
#[derive(Debug)]
pub struct Placement {
    pub policy: PlacementPolicy,
    tree: SubjectTree,
    h: Hierarchy,
    linear: Linear,
}

impl Placement {
    /// Binds a policy to its tree and the stored placer, refusing any that
    /// is not the one the policy names.
    pub fn new(policy: PlacementPolicy, tree: SubjectTree, stored: &[u8]) -> Result<Self> {
        policy.validate()?;
        if tree.id != policy.subjects || tree.digest()? != policy.subjects_sha256 || Digest::of(stored) != policy.placer_sha256 {
            return Err("the placement policy names another subject tree or placer".into());
        }
        let linear = Linear::decode(stored, &tree)?;
        if linear.config != policy.config {
            return Err("the stored placer's settings differ from its policy".into());
        }
        let h = tree.hierarchy()?;
        Ok(Self { policy, tree, h, linear })
    }

    /// The subject path of a document of `kind`, from its field down, or
    /// `unplaced` alone, read from its text by a hashed placer.
    pub fn place(&self, kind: &str, text: &str) -> Result<Vec<&str>> {
        self.place_features(kind, &self.linear.config.features_of(text)?)
    }

    /// [`Placement::place`] of a document whose features are `x`, as an
    /// encoder placer reads them (`dense` of the backbone's features).
    pub fn place_features(&self, kind: &str, x: &[(u32, f32)]) -> Result<Vec<&str>> {
        let placed = if kind == self.policy.kind { placement(&self.linear.descend(x)?, self.policy.threshold_per_mille) } else { None };
        Ok(placed.map_or_else(|| vec![UNPLACED], |n| self.tree.path(&self.h, n)))
    }
}
