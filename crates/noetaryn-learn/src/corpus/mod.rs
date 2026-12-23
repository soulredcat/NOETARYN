// SPDX-License-Identifier: Apache-2.0
//! Corpus: the synthetic generators, the dataset files built from them, and
//! the byte-level tokenizer v1 they are encoded with; the generators of the
//! stage 7 gates' tasks and the gate datasets written from them; and
//! training input read from published token manifests (B1).

pub mod dataset;
pub mod gate_data;
pub mod gates;
pub mod grounded_data;
pub mod synth;
#[cfg(test)]
mod tests;
pub mod tokens;

pub use noetaryn_tokenizer::bytes as tokenizer;
