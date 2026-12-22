// SPDX-License-Identifier: Apache-2.0
//! Corpus: the synthetic generators, the dataset files built from them, and
//! the byte-level tokenizer v1 they are encoded with; the generators of the
//! stage 7 gates' tasks; and training input read from published token
//! manifests (B1).

pub mod dataset;
pub mod gates;
pub mod synth;
pub mod tokens;

pub use noetaryn_tokenizer::bytes as tokenizer;
