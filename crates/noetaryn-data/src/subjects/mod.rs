// SPDX-License-Identifier: Apache-2.0
//! Subject placement of documents (docs/architecture/DATA.md): labels from
//! the category links of a Wikipedia dump, the placer fitted on labeled
//! documents of a training pool and certified on others, and the published
//! placement that tokenization reads.

mod labels;
mod placer;

pub use labels::label_subjects;
pub(crate) use placer::load_placement;
pub use placer::{fit_placer, PlacerOptions};
