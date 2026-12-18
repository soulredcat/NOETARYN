// SPDX-License-Identifier: Apache-2.0
//! Tokenizers of NOETARYN. Each version has its own identity, the SHA-256 of
//! its canonical specification, and token shards carry the identity of the
//! tokenizer that produced them.
//!
//! * [`bytes`]: v1, every UTF-8 byte a token; used by the G1-R3 experiments.
//! * [`bpe`]: v2, a byte-level BPE fitted deterministically on a sample of
//!   the training pool, with special tokens for documents and conversation
//!   roles (docs/phases/B1.md).

pub mod bpe;
pub mod bytes;
