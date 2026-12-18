// SPDX-License-Identifier: Apache-2.0
//! Near-duplicate detection. Stable MinHash bands select candidates; only an
//! exact comparison of shingle sets confirms a near match. The text kept for
//! that comparison lives in an anonymous compressed file on an explicitly
//! selected filesystem, so a corpus holds only index metadata in memory.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::os::unix::fs::FileExt;
use std::path::Path;

use zstd::bulk::{Compressor, Decompressor};
use zstd::zstd_safe::CParameter;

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
    shingles: usize,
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
        let words: Vec<&str> = text.split(' ').collect();
        let shingles = shingle_set(&words).len();
        let words: Vec<u64> = words
            .iter()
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
        Self { digest, text, shingles, bands }
    }
}

type Shingles<'a> = HashSet<&'a [&'a str]>;

fn shingle_set<'a>(words: &'a [&'a str]) -> Shingles<'a> {
    words.windows(WIDTH.min(words.len())).collect()
}

// Jaccard similarity cannot exceed the ratio of the smaller set to the
// larger one. This bound depends on exact cardinalities, not MinHash.
fn compatible_sizes(a: usize, b: usize) -> bool {
    100 * a.min(b) >= PERCENT * a.max(b)
}

fn similar(query: &Shingles<'_>, text: &str) -> bool {
    let words: Vec<_> = text.split(' ').collect();
    let other = shingle_set(&words);
    let required = (PERCENT * (query.len() + other.len())).div_ceil(100 + PERCENT);
    query.intersection(&other).take(required).count() == required
}

#[derive(Debug)]
struct Entry {
    digest: Digest,
    start: u64,
    physical_len: usize,
    logical_len: usize,
    shingles: usize,
    previous: [u32; BANDS],
}

/// Retained signatures, searchable by band.
pub struct Index {
    exact: HashMap<Digest, u32>,
    heads: [HashMap<u64, u32>; BANDS],
    entries: Vec<Entry>,
    text: BufWriter<File>,
    offset: u64,
    compressor: Compressor<'static>,
    decoder: Decompressor<'static>,
}

impl fmt::Debug for Index {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Index").field("retained", &self.entries.len()).field("identities", &self.exact.len())
            .field("scratch_bytes", &self.offset).finish_non_exhaustive()
    }
}

impl Index {
    /// Creates an anonymous, automatically removed scratch file on `directory`.
    /// Each retained normalized document is an independently checksummed frame.
    pub fn new(directory: &Path) -> Result<Self> {
        let mut compressor = Compressor::new(1)?;
        compressor.set_parameter(CParameter::ChecksumFlag(true))?;
        Ok(Self {
            exact: HashMap::new(),
            heads: std::array::from_fn(|_| HashMap::new()),
            entries: vec![],
            text: BufWriter::with_capacity(1 << 20, tempfile::tempfile_in(directory)?),
            offset: 0,
            compressor,
            decoder: Decompressor::new()?,
        })
    }

    /// Physical bytes of the compressed scratch file, including buffered bytes.
    pub fn scratch_bytes(&self) -> u64 {
        self.offset
    }

    /// The retained document `sig` duplicates, exactly or nearly, if any.
    pub fn find(&mut self, sig: &Signature) -> Result<Option<(&'static str, Digest)>> {
        Ok(self.locate(sig)?.map(|(kind, id)| (kind, self.entries[id as usize].digest)))
    }

    fn locate(&mut self, sig: &Signature) -> Result<Option<(&'static str, u32)>> {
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
        candidates.retain(|&id| compatible_sizes(sig.shingles, self.entries[id as usize].shingles));
        if candidates.is_empty() {
            return Ok(None);
        }
        self.text.flush()?;
        let words: Vec<_> = sig.text.split(' ').collect();
        let query = shingle_set(&words);
        for id in candidates {
            let entry = &self.entries[id as usize];
            let mut frame = vec![0; entry.physical_len];
            self.text.get_ref().read_exact_at(&mut frame, entry.start)?;
            let bytes = self.decoder.decompress(&frame, entry.logical_len)?;
            if bytes.len() != entry.logical_len {
                return Err("deduplication scratch frame has a different logical size".into());
            }
            if similar(&query, std::str::from_utf8(&bytes)?) {
                return Ok(Some(("near", id)));
            }
        }
        Ok(None)
    }

    /// Retains `sig` unless it duplicates a retained document, which it
    /// then names; the first retained copy wins.
    pub fn insert(&mut self, sig: Signature) -> Result<Option<(&'static str, Digest)>> {
        if let Some((kind, first)) = self.locate(&sig)? {
            self.exact.insert(sig.digest, first);
            return Ok(Some((kind, self.entries[first as usize].digest)));
        }
        let id = u32::try_from(self.entries.len())?;
        if id == EMPTY {
            return Err("deduplication index capacity exceeded".into());
        }
        let frame = self.compressor.compress(sig.text.as_bytes())?;
        let next_offset = self.offset.checked_add(frame.len() as u64).ok_or("deduplication scratch offset overflow")?;
        self.text.write_all(&frame)?;
        let previous = std::array::from_fn(|i| self.heads[i].insert(sig.bands[i], id).unwrap_or(EMPTY));
        self.entries.push(Entry {
            digest: sig.digest,
            start: self.offset,
            physical_len: frame.len(),
            logical_len: sig.text.len(),
            shingles: sig.shingles,
            previous,
        });
        self.offset = next_offset;
        self.exact.insert(sig.digest, id);
        Ok(None)
    }
}
