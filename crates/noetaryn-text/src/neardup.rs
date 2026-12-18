// SPDX-License-Identifier: Apache-2.0
//! Near-duplicate detection. Stable MinHash bands select candidates; only an
//! exact comparison of shingle sets confirms a near match. The text kept for
//! that comparison lives in an anonymous file, so an index over a whole
//! corpus holds only signatures in memory.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;

use noetaryn_store::Digest;

use crate::Result;

const BANDS: usize = 16;
const ROWS: usize = 4;
const WIDTH: usize = 5;
const PERCENT: usize = 80;
const EMPTY: u32 = u32::MAX;

/// The deduplication policy, as recorded in pool manifests and evaluator
/// statements.
pub fn dedup_policy() -> String {
    format!("sha256; ascii-folded alphanumeric {WIDTH}-word sets; minhash-v1 {BANDS}x{ROWS}; exact Jaccard >= {PERCENT}%; first retained match")
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// A document's content identity, normalized text and MinHash bands. A
/// dialogue never matches an article: the kind is mixed into every band.
#[derive(Debug)]
pub struct Signature {
    pub digest: Digest,
    text: String,
    bands: [u64; BANDS],
}

impl Signature {
    pub fn new(digest: Digest, text: &str, dialogue: bool) -> Self {
        let text = text
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        let words: Vec<u64> = text
            .split(' ')
            .map(|s| {
                s.bytes().fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                })
            })
            .collect();
        let mut minima = [u64::MAX; BANDS * ROWS];
        for window in words.windows(WIDTH.min(words.len())) {
            let h = window.iter().fold(0u64, |h, &w| mix(h ^ w));
            for (i, slot) in minima.iter_mut().enumerate() {
                *slot = (*slot).min(mix(h.wrapping_add(i as u64)));
            }
        }
        let bands = std::array::from_fn(|i| {
            minima[i * ROWS..][..ROWS]
                .iter()
                .fold(u64::from(dialogue), |h, &x| mix(h ^ x))
        });
        Self { digest, text, bands }
    }
}

/// Whether two normalized texts share at least the policy's share of their
/// word shingles (exact Jaccard similarity).
pub fn similar(a: &str, b: &str) -> bool {
    let a: Vec<_> = a.split(' ').collect();
    let b: Vec<_> = b.split(' ').collect();
    let a: HashSet<_> = a.windows(WIDTH.min(a.len())).collect();
    let b: HashSet<_> = b.windows(WIDTH.min(b.len())).collect();
    let common = a.intersection(&b).count();
    100 * common >= PERCENT * (a.len() + b.len() - common)
}

#[derive(Debug)]
struct Entry {
    digest: Digest,
    start: u64,
    len: usize,
    previous: [u32; BANDS],
}

/// Retained signatures, searchable by band.
#[derive(Debug)]
pub struct Index {
    exact: HashMap<Digest, Digest>,
    heads: [HashMap<u64, u32>; BANDS],
    entries: Vec<Entry>,
    text: BufWriter<File>,
    offset: u64,
}

impl Index {
    pub fn new() -> Result<Self> {
        Ok(Self {
            exact: HashMap::new(),
            heads: std::array::from_fn(|_| HashMap::new()),
            entries: vec![],
            text: BufWriter::with_capacity(1 << 20, tempfile::tempfile()?),
            offset: 0,
        })
    }

    /// The retained document `sig` duplicates, exactly or nearly, if any.
    pub fn find(&mut self, sig: &Signature) -> Result<Option<(&'static str, Digest)>> {
        if let Some(&first) = self.exact.get(&sig.digest) {
            return Ok(Some(("exact", first)));
        }
        let mut candidates = vec![];
        for (band, &key) in sig.bands.iter().enumerate() {
            let mut id = *self.heads[band].get(&key).unwrap_or(&EMPTY);
            while id != EMPTY {
                candidates.push(id);
                id = self.entries[id as usize].previous[band];
            }
        }
        candidates.sort_unstable();
        candidates.dedup();
        if !candidates.is_empty() {
            self.text.flush()?;
        }
        for id in candidates {
            let entry = &self.entries[id as usize];
            let mut bytes = vec![0; entry.len];
            self.text.get_ref().read_exact_at(&mut bytes, entry.start)?;
            if similar(&sig.text, std::str::from_utf8(&bytes)?) {
                return Ok(Some(("near", entry.digest)));
            }
        }
        Ok(None)
    }

    /// Retains `sig` unless it duplicates a retained document, which it
    /// then names; the first retained copy wins.
    pub fn insert(&mut self, sig: Signature) -> Result<Option<(&'static str, Digest)>> {
        if let Some(found) = self.find(&sig)? {
            self.exact.insert(sig.digest, found.1);
            return Ok(Some(found));
        }
        let id = u32::try_from(self.entries.len())?;
        if id == EMPTY {
            return Err("deduplication index capacity exceeded".into());
        }
        let previous = std::array::from_fn(|i| self.heads[i].insert(sig.bands[i], id).unwrap_or(EMPTY));
        self.text.write_all(sig.text.as_bytes())?;
        self.entries.push(Entry {
            digest: sig.digest,
            start: self.offset,
            len: sig.text.len(),
            previous,
        });
        self.offset += sig.text.len() as u64;
        self.exact.insert(sig.digest, sig.digest);
        Ok(None)
    }
}
