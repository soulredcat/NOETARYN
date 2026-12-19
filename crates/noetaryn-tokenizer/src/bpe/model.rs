// SPDX-License-Identifier: Apache-2.0
//! A fitted tokenizer v2: its token table, its merge table in binary form,
//! and its identity, the SHA-256 of its canonical specification, which names
//! the SHA-256 of the merge table.
//!
//! Token ids: 0-255 are the bytes (so every input is representable and
//! decoding is lossless), then the special tokens, then one token per merge
//! in the order the merges were fitted. Merge table layout, little-endian:
//!
//! ```text
//! 0   magic "NTBPEMRG"
//! 8   merge_count u32
//! 12  merge_count x (left u16, right u16)
//! ```

use std::collections::HashMap;

use noetaryn_store::identity::canonical;
use noetaryn_store::Digest;
use serde::{Deserialize, Serialize};

use super::hash::Fast;
use super::split::MAX_CHUNK_BYTES;

/// Beginning of a document or of a conversation.
pub const BOS: u32 = 256;
/// Starts a turn written by the user.
pub const USER: u32 = 257;
/// Starts a turn written by the assistant.
pub const ASSISTANT: u32 = 258;
/// Ends a turn.
pub const END_OF_TURN: u32 = 259;
/// Id of the first merged token.
pub const FIRST_MERGE: u32 = 260;
/// Largest vocabulary: ids are stored as u16 in token shards.
pub const MAX_VOCAB: u32 = 1 << 16;
/// Vocabulary size planned for B1 (docs/phases/B1.md).
pub const VOCAB_SIZE: u32 = 32_768;

const SPECIALS: [&str; 4] = ["bos", "user", "assistant", "end_of_turn"];
const MERGES_MAGIC: &[u8; 8] = b"NTBPEMRG";

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("tokenizer: {0}")]
    Invalid(String),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, TokenizerError> {
    Err(TokenizerError::Invalid(msg.into()))
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Spec {
    format: String,
    format_version: u32,
    kind: String,
    vocab_size: u32,
    specials: Vec<String>,
    first_special: u32,
    split: String,
    max_chunk_bytes: usize,
    merges: u32,
    merges_sha256: Digest,
}

/// A fitted byte-level BPE.
#[derive(Debug, Clone)]
pub struct Bpe {
    merges: Vec<(u32, u32)>,
    pub(super) ranks: HashMap<u64, u32, Fast>,
    tokens: Vec<Box<[u8]>>,
}

pub(super) const fn pack(left: u32, right: u32) -> u64 {
    ((left as u64) << 32) | right as u64
}

impl Bpe {
    /// A tokenizer from its merges, each joining two earlier tokens.
    pub(super) fn new(merges: Vec<(u32, u32)>) -> Result<Self, TokenizerError> {
        if FIRST_MERGE as usize + merges.len() > MAX_VOCAB as usize {
            return invalid(format!("more than {MAX_VOCAB} tokens"));
        }
        let mut tokens: Vec<Box<[u8]>> = (0..=255u8).map(|b| Box::from([b])).collect();
        tokens.extend(SPECIALS.iter().map(|_| Box::<[u8]>::default()));
        let mut ranks = HashMap::with_capacity_and_hasher(merges.len(), Fast);
        for (rank, &(l, r)) in merges.iter().enumerate() {
            let next = tokens.len() as u32;
            let ordinary = |t: u32| t < next && !(BOS..FIRST_MERGE).contains(&t);
            if !ordinary(l) || !ordinary(r) || ranks.insert(pack(l, r), rank as u32).is_some() {
                return invalid(format!("merge {rank} ({l}, {r}) is not a new pair of earlier tokens"));
            }
            let (left, right) = (&tokens[l as usize], &tokens[r as usize]);
            if left.len() + right.len() > MAX_CHUNK_BYTES {
                return invalid(format!("merge {rank} exceeds the pre-split chunk byte limit"));
            }
            tokens.push([&**left, &**right].concat().into());
        }
        Ok(Self { merges, ranks, tokens })
    }

    /// Tokens, special tokens included.
    pub fn vocab_size(&self) -> u32 {
        self.tokens.len() as u32
    }

    /// Largest byte expansion of any token; bounds representable input size.
    pub fn max_token_bytes(&self) -> usize {
        self.tokens.iter().map(|t| t.len()).max().expect("the byte vocabulary is nonempty")
    }

    pub(super) fn merged(&self, rank: u32) -> (u32, u32) {
        self.merges[rank as usize]
    }

    /// The merge table in its binary form.
    pub fn merges_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + 4 * self.merges.len());
        out.extend_from_slice(MERGES_MAGIC);
        out.extend_from_slice(&(self.merges.len() as u32).to_le_bytes());
        for &(l, r) in &self.merges {
            out.extend_from_slice(&(l as u16).to_le_bytes());
            out.extend_from_slice(&(r as u16).to_le_bytes());
        }
        out
    }

    fn spec(&self) -> Spec {
        Spec {
            format: "noetaryn.tokenizer".into(),
            format_version: 2,
            kind: "byte-bpe".into(),
            vocab_size: self.vocab_size(),
            specials: SPECIALS.iter().map(|s| (*s).into()).collect(),
            first_special: BOS,
            split: "noetaryn-split/1".into(),
            max_chunk_bytes: MAX_CHUNK_BYTES,
            merges: self.merges.len() as u32,
            merges_sha256: Digest::of(&self.merges_bytes()),
        }
    }

    /// Canonical JSON specification; its SHA-256 is the identity.
    pub fn spec_bytes(&self) -> Vec<u8> {
        canonical::to_canonical_vec(&self.spec()).expect("the specification is canonical JSON")
    }

    /// Identity of the tokenizer, recorded in every token shard it writes.
    pub fn digest(&self) -> Digest {
        Digest::of(&self.spec_bytes())
    }

    /// Loads a stored tokenizer, checking that the specification is
    /// canonical, of this version, and names exactly these merges.
    pub fn load(spec: &[u8], merges: &[u8]) -> Result<Self, TokenizerError> {
        let parsed: Spec = canonical::from_canonical_slice(spec).map_err(|e| TokenizerError::Invalid(format!("specification: {e}")))?;
        let body = merges.strip_prefix(MERGES_MAGIC).ok_or_else(|| TokenizerError::Invalid("merge table magic".into()))?;
        let (count, pairs) = body.split_at_checked(4).ok_or_else(|| TokenizerError::Invalid("merge table header".into()))?;
        let count = u32::from_le_bytes(count.try_into().expect("four bytes")) as usize;
        if pairs.len() != 4 * count {
            return invalid("merge table length");
        }
        let half = |l: u8, h: u8| u32::from(u16::from_le_bytes([l, h]));
        let bpe = Self::new(pairs.as_chunks::<4>().0.iter().map(|&[a, b, c, d]| (half(a, b), half(c, d))).collect())?;
        if bpe.spec() != parsed || bpe.spec_bytes() != spec {
            return invalid("specification does not describe this tokenizer v2 and merge table");
        }
        Ok(bpe)
    }

    /// Bytes of the ordinary tokens; special tokens write nothing.
    pub fn decode(&self, tokens: &[u32]) -> Result<Vec<u8>, TokenizerError> {
        let mut out = Vec::new();
        for &t in tokens {
            match self.tokens.get(t as usize) {
                Some(bytes) => out.extend_from_slice(bytes),
                None => return invalid(format!("token {t} is outside the vocabulary")),
            }
        }
        Ok(out)
    }
}
