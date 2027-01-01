// SPDX-License-Identifier: Apache-2.0
//! Subject placement (docs/research/KNOWLEDGE-ORGANIZATION.md): where an
//! admitted document goes in the knowledge tree below its form, never whether
//! it enters.
//! - `subjects`: the reviewed subject tree, its label rule, its identity and
//!   the normal form of category names; `subjects1`: subject tree 1;
//! - `labels`: the category graph of a Wikipedia dump, the assignment of its
//!   categories to subjects and the subject label of every page;
//! - `features` and `linear`: the baseline placer, linear classifiers over
//!   hashed words and word pairs;
//! - `certify`: the certified threshold of a placer, per group of documents.

mod certify;
mod features;
mod labels;
mod linear;
mod subjects;
mod subjects1;

pub use certify::{certify, placement, Calibrated, Certificate, Group};
pub use labels::{assign, label, Assigned, Assignment, Graph, Label};
pub use linear::{Linear, LinearConfig};
pub use subjects::{category_name, Hierarchy, LabelRule, Subject, SubjectTree, FORMAT};

/// Errors of this crate.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[cfg(test)]
mod tests;
