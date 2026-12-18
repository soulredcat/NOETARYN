// SPDX-License-Identifier: Apache-2.0
//! Corpus: the synthetic generators, the dataset files built from them, and
//! the byte-level tokenizer v1 they are encoded with.

pub mod dataset;
pub mod synth;

pub use noetaryn_tokenizer::bytes as tokenizer;
