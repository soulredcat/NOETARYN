// SPDX-License-Identifier: Apache-2.0
//! Token shard format v1: immutable little-endian token arrays with document
//! boundaries, bound to the exact tokenizer that produced them. Written in a
//! single streaming pass (document offsets go in a footer), read with full
//! validation. Layout, all integers little-endian:
//!
//! ```text
//! 0    magic "NTKSHRD1"
//! 8    format_version u32 (1)
//! 12   dtype u32 (1 = u16, 2 = u32)
//! 16   vocab_size u32
//! 20   reserved u32 (0)
//! 24   tokenizer_sha256 [32 bytes]
//! 56   tokens: token_count x dtype
//! ..   zero padding to an 8-byte boundary
//! ..   document offsets: (document_count + 1) x u64, from 0 to token_count
//! end-32  token_count u64, document_count u64, offsets_position u64, "NTKSEND1"
//! ```

use std::io::{self, Write};

use crate::Digest;

const MAGIC: &[u8; 8] = b"NTKSHRD1";
const END_MAGIC: &[u8; 8] = b"NTKSEND1";
pub const FORMAT_VERSION: u32 = 1;
/// Header length; the tokens start at this byte.
pub const HEADER_BYTES: u64 = 56;
const FOOTER_BYTES: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenDtype {
    U16,
    U32,
}

impl TokenDtype {
    const fn code(self) -> u32 {
        match self {
            Self::U16 => 1,
            Self::U32 => 2,
        }
    }
    const fn size(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
    /// Smallest dtype that holds every token id below `vocab_size`.
    pub const fn for_vocab(vocab_size: u32) -> Self {
        if vocab_size <= 1 << 16 {
            Self::U16
        } else {
            Self::U32
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TokenShardError {
    #[error("token shard: {0}")]
    Invalid(String),
    #[error("token shard I/O: {0}")]
    Io(#[from] io::Error),
}

fn invalid<T>(msg: impl Into<String>) -> Result<T, TokenShardError> {
    Err(TokenShardError::Invalid(msg.into()))
}

/// Streams documents into a shard. Memory: one u64 per document.
#[derive(Debug)]
pub struct TokenShardWriter<W: Write> {
    out: W,
    dtype: TokenDtype,
    vocab_size: u32,
    offsets: Vec<u64>,
    tokens: u64,
    buf: Vec<u8>,
}

impl<W: Write> TokenShardWriter<W> {
    pub fn new(mut out: W, tokenizer: Digest, vocab_size: u32) -> Result<Self, TokenShardError> {
        if vocab_size == 0 {
            return invalid("vocab_size must be positive");
        }
        let dtype = TokenDtype::for_vocab(vocab_size);
        let mut header = Vec::with_capacity(HEADER_BYTES as usize);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        header.extend_from_slice(&dtype.code().to_le_bytes());
        header.extend_from_slice(&vocab_size.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes());
        header.extend_from_slice(tokenizer.as_bytes());
        out.write_all(&header)?;
        Ok(Self { out, dtype, vocab_size, offsets: vec![0], tokens: 0, buf: Vec::new() })
    }

    pub fn push_document(&mut self, tokens: &[u32]) -> Result<(), TokenShardError> {
        self.buf.clear();
        for &t in tokens {
            if t >= self.vocab_size {
                return invalid(format!("token {t} outside vocabulary of {}", self.vocab_size));
            }
            match self.dtype {
                TokenDtype::U16 => self.buf.extend_from_slice(&(t as u16).to_le_bytes()),
                TokenDtype::U32 => self.buf.extend_from_slice(&t.to_le_bytes()),
            }
        }
        self.out.write_all(&self.buf)?;
        self.tokens += tokens.len() as u64;
        self.offsets.push(self.tokens);
        Ok(())
    }

    /// Writes padding, offsets and footer; returns the inner writer.
    pub fn finish(mut self) -> Result<W, TokenShardError> {
        let end_of_tokens = HEADER_BYTES + self.tokens * self.dtype.size();
        let pad = (8 - end_of_tokens % 8) % 8;
        self.out.write_all(&[0u8; 8][..pad as usize])?;
        let offsets_position = end_of_tokens + pad;
        for o in &self.offsets {
            self.out.write_all(&o.to_le_bytes())?;
        }
        let documents = self.offsets.len() as u64 - 1;
        self.out.write_all(&self.tokens.to_le_bytes())?;
        self.out.write_all(&documents.to_le_bytes())?;
        self.out.write_all(&offsets_position.to_le_bytes())?;
        self.out.write_all(END_MAGIC)?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// A validated shard borrowing its bytes.
#[derive(Debug)]
pub struct TokenShard<'a> {
    pub tokenizer: Digest,
    pub vocab_size: u32,
    pub dtype: TokenDtype,
    pub token_count: u64,
    pub document_count: u64,
    tokens: &'a [u8],
    offsets: &'a [u8],
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(a)
}

impl<'a> TokenShard<'a> {
    /// Checks magic numbers, version, sizes, monotonic document offsets and
    /// that every token id is inside the vocabulary.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, TokenShardError> {
        let len = bytes.len() as u64;
        if len < HEADER_BYTES + 8 + FOOTER_BYTES || &bytes[..8] != MAGIC || &bytes[bytes.len() - 8..] != END_MAGIC {
            return invalid("missing magic numbers");
        }
        if u32_at(bytes, 8) != FORMAT_VERSION {
            return invalid(format!("unsupported format version {}", u32_at(bytes, 8)));
        }
        let dtype = match u32_at(bytes, 12) {
            1 => TokenDtype::U16,
            2 => TokenDtype::U32,
            other => return invalid(format!("unknown dtype code {other}")),
        };
        let vocab_size = u32_at(bytes, 16);
        if vocab_size == 0 || dtype != TokenDtype::for_vocab(vocab_size) || u32_at(bytes, 20) != 0 {
            return invalid("inconsistent vocab_size, dtype or reserved field");
        }
        let mut tok = [0u8; 32];
        tok.copy_from_slice(&bytes[24..56]);
        let f = bytes.len() - FOOTER_BYTES as usize;
        let (token_count, document_count, offsets_position) = (u64_at(bytes, f), u64_at(bytes, f + 8), u64_at(bytes, f + 16));
        let token_bytes = token_count.checked_mul(dtype.size()).ok_or_else(|| TokenShardError::Invalid("overflow".into()))?;
        let end_of_tokens = HEADER_BYTES.checked_add(token_bytes).ok_or_else(|| TokenShardError::Invalid("overflow".into()))?;
        let offsets_len = document_count.checked_add(1).and_then(|n| n.checked_mul(8));
        if offsets_position != end_of_tokens.div_ceil(8) * 8 || Some(len - FOOTER_BYTES - offsets_position) != offsets_len {
            return invalid("section sizes do not match the footer");
        }
        if bytes[end_of_tokens as usize..offsets_position as usize].iter().any(|&b| b != 0) {
            return invalid("non-zero padding");
        }
        let shard = Self {
            tokenizer: Digest::from_bytes(tok),
            vocab_size,
            dtype,
            token_count,
            document_count,
            tokens: &bytes[HEADER_BYTES as usize..end_of_tokens as usize],
            offsets: &bytes[offsets_position as usize..(len - FOOTER_BYTES) as usize],
        };
        let mut prev = 0;
        for i in 0..=document_count as usize {
            let o = u64_at(shard.offsets, i * 8);
            if (i == 0 && o != 0) || o < prev || o > token_count {
                return invalid("document offsets are not monotonic from 0");
            }
            prev = o;
        }
        if prev != token_count {
            return invalid("last document offset differs from token_count");
        }
        if let Some(bad) = (0..token_count).map(|i| shard.token(i)).find(|&t| t >= vocab_size) {
            return invalid(format!("token {bad} outside vocabulary of {vocab_size}"));
        }
        Ok(shard)
    }

    pub fn token(&self, index: u64) -> u32 {
        let i = index as usize;
        match self.dtype {
            TokenDtype::U16 => u16::from_le_bytes([self.tokens[2 * i], self.tokens[2 * i + 1]]) as u32,
            TokenDtype::U32 => u32_at(self.tokens, 4 * i),
        }
    }

    /// Token range `[start, end)` of document `doc`.
    pub fn document_range(&self, doc: u64) -> (u64, u64) {
        let i = doc as usize * 8;
        (u64_at(self.offsets, i), u64_at(self.offsets, i + 8))
    }

    pub fn document(&self, doc: u64) -> Vec<u32> {
        let (s, e) = self.document_range(doc);
        (s..e).map(|i| self.token(i)).collect()
    }

    /// All tokens decoded into memory (for shards sized to fit RAM).
    pub fn tokens_u32(&self) -> Vec<u32> {
        (0..self.token_count).map(|i| self.token(i)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(docs: &[&[u32]], vocab: u32) -> Vec<u8> {
        let mut w = TokenShardWriter::new(Vec::new(), Digest::of(b"tokenizer"), vocab).unwrap();
        for d in docs {
            w.push_document(d).unwrap();
        }
        w.finish().unwrap()
    }

    #[test]
    fn round_trip_u16_and_u32() {
        let bytes = build(&[&[1, 2, 3], &[], &[257]], 258);
        let s = TokenShard::parse(&bytes).unwrap();
        assert_eq!((s.token_count, s.document_count, s.dtype), (4, 3, TokenDtype::U16));
        assert_eq!(s.document(0), vec![1, 2, 3]);
        assert!(s.document(1).is_empty());
        assert_eq!(s.document(2), vec![257]);
        assert_eq!(s.tokenizer, Digest::of(b"tokenizer"));
        let big = build(&[&[70_000, 5]], 100_000);
        let s = TokenShard::parse(&big).unwrap();
        assert_eq!((s.dtype, s.tokens_u32()), (TokenDtype::U32, vec![70_000, 5]));
    }

    #[test]
    fn format_is_pinned() {
        let bytes = build(&[&[0, 1, 2], &[255]], 258);
        assert_eq!(bytes.len(), 56 + 8 + 24 + 32);
        assert_eq!(
            Digest::of(&bytes).to_hex(),
            Digest::of(&build(&[&[0, 1, 2], &[255]], 258)).to_hex(),
            "deterministic"
        );
    }

    #[test]
    fn rejects_corruption() {
        let good = build(&[&[1, 2, 3], &[4]], 10);
        assert!(TokenShard::parse(&good).is_ok());
        let mut w = TokenShardWriter::new(Vec::new(), Digest::of(b"t"), 10).unwrap();
        assert!(w.push_document(&[10]).is_err(), "token outside vocabulary");
        for (at, value) in [(0usize, b'X'), (8, 9), (12, 7), (56, 0xFF), (good.len() - 1, b'X')] {
            let mut bad = good.clone();
            bad[at] = value;
            assert!(TokenShard::parse(&bad).is_err(), "corruption at {at}");
        }
        let mut short = good.clone();
        short.truncate(good.len() - 40);
        assert!(TokenShard::parse(&short).is_err());
    }
}
