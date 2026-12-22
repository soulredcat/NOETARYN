// SPDX-License-Identifier: Apache-2.0
//! Training commands over one data loader: `train` for the Transformer
//! family and `backbone-train` for the hybrid backbone.

mod backbone;
mod data;
mod transformer;

pub(in crate::cli) use backbone::*;
pub(in crate::cli) use data::require_corpus_admission;
pub(in crate::cli) use transformer::*;
