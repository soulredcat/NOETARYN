// SPDX-License-Identifier: Apache-2.0
//! Encoding with a fitted [`Bpe`]. Within each chunk the merge of lowest
//! rank present is applied to all its occurrences, left to right, until no
//! merge applies: the order in which fitting merged the chunk. Chunks are
//! bounded (split.rs), so the cost per byte is bounded too. Each encoder
//! keeps a cache of the chunks it has seen.

use std::collections::HashMap;

use super::hash::Fast;
use super::model::{pack, Bpe, TokenizerError, ASSISTANT, BOS, END_OF_TURN, FIRST_MERGE, USER};
use super::split::chunks;

/// Most cached chunks; the cache is emptied when it is full.
const CACHE_CHUNKS: usize = 1 << 20;

/// Author of a conversation turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

impl Role {
    /// The role named in a normalized dialogue record.
    pub fn parse(name: &str) -> Result<Self, TokenizerError> {
        match name {
            "user" => Ok(Self::User),
            "assistant" => Ok(Self::Assistant),
            _ => Err(TokenizerError::Invalid(format!("unknown role {name:?}"))),
        }
    }

    const fn token(self) -> u32 {
        match self {
            Self::User => USER,
            Self::Assistant => ASSISTANT,
        }
    }
}

/// Encodes text with one tokenizer; one encoder per thread.
#[derive(Debug)]
pub struct Encoder<'a> {
    bpe: &'a Bpe,
    cache: HashMap<Box<[u8]>, Box<[u32]>, Fast>,
    symbols: Vec<u32>,
}

impl Bpe {
    pub fn encoder(&self) -> Encoder<'_> {
        Encoder { bpe: self, cache: HashMap::with_hasher(Fast), symbols: Vec::new() }
    }
}

impl Encoder<'_> {
    fn chunk(&mut self, chunk: &[u8], out: &mut Vec<u32>) {
        if let Some(tokens) = self.cache.get(chunk) {
            out.extend_from_slice(tokens);
            return;
        }
        let s = &mut self.symbols;
        s.clear();
        s.extend(chunk.iter().map(|&b| u32::from(b)));
        loop {
            let best = s.windows(2).filter_map(|w| self.bpe.ranks.get(&pack(w[0], w[1])).copied()).min();
            let Some(rank) = best else { break };
            let pair = self.bpe.merged(rank);
            let (mut read, mut write) = (0, 0);
            while read < s.len() {
                if read + 1 < s.len() && (s[read], s[read + 1]) == pair {
                    s[write] = FIRST_MERGE + rank;
                    read += 2;
                } else {
                    s[write] = s[read];
                    read += 1;
                }
                write += 1;
            }
            s.truncate(write);
        }
        out.extend_from_slice(s);
        if self.cache.len() >= CACHE_CHUNKS {
            self.cache.clear();
        }
        self.cache.insert(chunk.into(), s.as_slice().into());
    }

    /// Appends the tokens of `text`, without special tokens.
    pub fn text(&mut self, text: &str, out: &mut Vec<u32>) {
        chunks(text, |c| self.chunk(c.as_bytes(), out));
    }

    /// `[BOS, text...]`
    pub fn document(&mut self, text: &str) -> Vec<u32> {
        let mut out = vec![BOS];
        self.text(text, &mut out);
        out
    }

    /// `[BOS, (role, text..., END_OF_TURN)...]`
    pub fn dialogue<'t>(&mut self, turns: impl IntoIterator<Item = (Role, &'t str)>) -> Vec<u32> {
        let mut out = vec![BOS];
        for (role, text) in turns {
            out.push(role.token());
            self.text(text, &mut out);
            out.push(END_OF_TURN);
        }
        out
    }
}
