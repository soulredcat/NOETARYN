// SPDX-License-Identifier: Apache-2.0
//! Tokenizer v2: byte-level BPE with special tokens for documents and
//! conversation roles. Fitted deterministically from chunk counts
//! ([`fit`]), stored as a canonical specification and a binary merge table
//! ([`Bpe`]), and applied with a caching [`Encoder`].

mod encode;
mod fit;
mod hash;
mod model;
mod split;
#[cfg(test)]
mod tests;

pub use encode::{Encoder, Role};
pub use fit::{fit, ChunkCounts};
pub use model::{Bpe, TokenizerError, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER, VOCAB_SIZE};
