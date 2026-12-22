// SPDX-License-Identifier: Apache-2.0
//! Reviewed semantic memory admission, the knowledge admission engine's
//! decision on each new claim, source access and concept retrieval.

mod access;
mod admission;
mod registration;
mod types;

pub(super) use registration::SemanticRegistration;
pub use types::{SemanticAdmission, SemanticAssociation, SemanticAssociations, SemanticInfo, SemanticPathNode, SemanticReceipt, SemanticRelated, SemanticScanEntry};
