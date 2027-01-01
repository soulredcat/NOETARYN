// SPDX-License-Identifier: Apache-2.0
//! Subject placement (docs/research/KNOWLEDGE-ORGANIZATION.md): where an
//! admitted document goes in the knowledge tree below its form, never whether
//! it enters.
//! - `subjects`: the reviewed subject tree, its label rule, its identity and
//!   the normal form of category names; `subjects1`: subject tree 1;
//! - `labels`: the category graph of a Wikipedia dump, the assignment of its
//!   categories to subjects and the subject label of every page;
//! - `features` and `linear`: linear classifiers per subject over hashed
//!   words and word pairs (the baseline arm) or over the features of the
//!   backbone read as an encoder (the encoder arm);
//! - `certify`: the certified threshold of a placer, per group of documents;
//! - `stored` and `policy`: the stored placer, and the placement policy that
//!   binds a placer, its tree and its certificate by identity.

mod certify;
mod features;
mod labels;
mod linear;
mod policy;
mod stored;
mod subjects;
mod subjects1;

pub use certify::{certify, placement, Calibrated, Certificate, Group};
pub use labels::{assign, label, Assigned, Assignment, Graph, Label};
pub use features::dense;
pub use linear::{Features, Linear, LinearConfig};
pub use policy::{CertifiedGroup, Placement, PlacementPolicy, POLICY_FORMAT, UNPLACED};
pub use subjects::{category_name, Hierarchy, LabelRule, Subject, SubjectTree, FORMAT};

/// Errors of this crate.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[cfg(test)]
mod tests;
