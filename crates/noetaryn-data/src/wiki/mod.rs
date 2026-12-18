// SPDX-License-Identifier: Apache-2.0
//! Wikipedia multistream decoding, page selection and wikitext normalization.

mod markup;
mod streams;
#[cfg(test)]
mod tests;
mod xml;

pub(crate) use streams::read;
