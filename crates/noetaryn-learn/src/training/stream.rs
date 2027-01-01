// SPDX-License-Identifier: Apache-2.0
//! The token stream training windows are cut from: documents in a
//! seed-determined order, read in place from owned buffers or from verified
//! mappings of token shards, so a corpus larger than memory is never copied.

use std::io;
use std::ops::Deref;

use noetaryn_store::MappedObject;

use crate::support::rng::Rng;
use crate::corpus::tokens::assistant_windows;
use crate::evaluation::scoring::Window;

/// Little-endian u16 tokens (no tokenizer has more than 65,536 entries).
#[derive(Debug)]
pub enum TokenBytes {
    Owned(Vec<u8>),
    Mapped(MappedObject),
}

impl Deref for TokenBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(b) => b,
            Self::Mapped(m) => m,
        }
    }
}

/// One document: `len` tokens from byte `at` of segment `segment`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DocumentSpan {
    pub segment: u32,
    pub len: u32,
    pub at: u64,
}

/// The documents of a corpus, concatenated in a seed-determined order. A
/// window is located by binary search over document offsets, so the stream
/// costs 24 bytes per document beside the token bytes.
#[derive(Debug)]
pub struct TokenStream {
    segments: Vec<TokenBytes>,
    order: Vec<DocumentSpan>,
    /// Stream offset of every document in `order`, then the stream length.
    offsets: Vec<usize>,
}

impl TokenStream {
    /// Documents held in memory, packed in the order of `seed`.
    pub fn pack(docs: Vec<Vec<u32>>, seed: u64) -> Self {
        let mut bytes = Vec::with_capacity(2 * docs.iter().map(Vec::len).sum::<usize>());
        let mut spans = Vec::with_capacity(docs.len());
        for d in &docs {
            spans.push(DocumentSpan { segment: 0, len: u32::try_from(d.len()).expect("document exceeds u32 tokens"), at: bytes.len() as u64 });
            bytes.extend(d.iter().flat_map(|&t| u16::try_from(t).expect("token exceeds u16").to_le_bytes()));
        }
        Self::new(vec![TokenBytes::Owned(bytes)], spans, seed)
    }

    /// The documents `spans` of `segments`, in the order [`TokenStream::pack`]
    /// gives documents listed in the same order. Every span must lie within
    /// its segment.
    pub fn new(segments: Vec<TokenBytes>, mut spans: Vec<DocumentSpan>, seed: u64) -> Self {
        for s in &spans {
            let end = s.at as usize + 2 * s.len as usize;
            assert!(segments.get(s.segment as usize).is_some_and(|b| end <= b.len()), "span outside its segment");
        }
        Rng::stream(seed, "document-order").shuffle(&mut spans);
        let mut offsets = Vec::with_capacity(spans.len() + 1);
        offsets.push(0);
        for s in &spans {
            offsets.push(offsets[offsets.len() - 1] + s.len as usize);
        }
        Self { segments, order: spans, offsets }
    }

    pub fn len(&self) -> usize {
        self.offsets[self.offsets.len() - 1]
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Assistant-answer windows with offsets in this stream. Each window
    /// is inside one conversation, even when the stream joins two documents.
    pub fn dialogue_windows(&self, ctx: usize) -> io::Result<Vec<Window>> {
        let mut doc = Vec::new();
        let mut windows = Vec::new();
        for offsets in self.offsets.windows(2) {
            self.window(offsets[0], offsets[1] - offsets[0], &mut doc);
            for mut w in assistant_windows(&doc, ctx)? {
                w.start += offsets[0];
                w.end += offsets[0];
                windows.push(w);
            }
        }
        Ok(windows)
    }

    /// Tokens `start..start + len` of the stream; the range must lie within it.
    pub fn window(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        out.clear();
        self.extend(start, len, out);
    }

    /// Tokens `start..start + len` of the stream read as a cycle, which
    /// returns to its first document after its last, from any `start` below
    /// its length, so a stream shorter than a window still fills one.
    pub fn window_cyclic(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        assert!(start < self.len(), "window start outside the stream");
        out.clear();
        let mut at = start;
        while out.len() < len {
            let take = (self.len() - at).min(len - out.len());
            self.extend(at, take, out);
            at = 0;
        }
    }

    /// Appends tokens `start..start + len` of the stream to `out`.
    fn extend(&self, start: usize, len: usize, out: &mut Vec<u32>) {
        let end = out.len() + len;
        let mut doc = self.offsets.partition_point(|&o| o <= start) - 1;
        let mut skip = start - self.offsets[doc];
        while out.len() < end {
            let s = self.order[doc];
            let take = (s.len as usize - skip).min(end - out.len());
            let from = s.at as usize + 2 * skip;
            let bytes = &self.segments[s.segment as usize][from..from + 2 * take];
            out.extend(bytes.as_chunks::<2>().0.iter().map(|&c| u32::from(u16::from_le_bytes(c))));
            doc += 1;
            skip = 0;
        }
    }
}
