// SPDX-License-Identifier: Apache-2.0
//! Wikipedia multistream decoding, page selection, wikitext normalization
//! and the category links of raw pages.

mod categories;
mod markup;
mod streams;
#[cfg(test)]
mod tests;
mod xml;

pub(crate) use categories::{categorized, Categorized};
pub(crate) use streams::read;
pub(crate) use xml::item;
