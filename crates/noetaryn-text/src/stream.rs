// SPDX-License-Identifier: Apache-2.0
//! A pool as a byte stream, for a reader that cannot open the object store:
//! the independent evaluator's account. The stream names its root, then
//! carries every manifest of the tree in the order a depth-first walk loads
//! it, then every document shard in leaf order:
//!
//! ```text
//! noetaryn.pool-stream 1 <root sha256>
//! manifest <sha256> <bytes>      followed by the manifest's bytes
//! shard <sha256> <bytes>         followed by the shard's bytes
//! end
//! ```
//!
//! The reader walks the same tree as it reads, so every object must be the
//! one the walk expects next, with its digest and size checked. Nothing can
//! be added, left out or reordered, and each document must match its
//! content identity.

use std::io::{BufRead, Read, Write};

use noetaryn_store::manifest::{walk_leaves, MAX_MANIFEST_BYTES};
use noetaryn_store::{Digest, LocalCas, Manifest, ObjectRef, ObjectStore};
use serde::Serialize;

use crate::{Document, Result, DOCUMENT_ROLES};

pub const POOL_STREAM: &str = "noetaryn.pool-stream";
const MAX_SHARD_BYTES: u64 = 64 << 20;
const MAX_LINE: u64 = 256;

/// What a stream carried.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct StreamCounts {
    pub manifests: u64,
    pub shards: u64,
    pub shard_bytes: u64,
    pub articles: u64,
    pub dialogues: u64,
}

fn document_leaves<E>(root: &Manifest, load: &mut impl FnMut(&Digest) -> std::result::Result<Manifest, E>) -> std::result::Result<Vec<ObjectRef>, E>
where
    E: From<noetaryn_store::ManifestError>,
{
    let mut leaves = Vec::new();
    walk_leaves(root, load, &mut |r: &ObjectRef| {
        if DOCUMENT_ROLES.contains(&r.role.as_str()) {
            leaves.push(r.clone());
        }
        Ok(())
    })?;
    Ok(leaves)
}

/// Writes the pool rooted at `root` as a stream.
pub fn write_pool(cas: &LocalCas, root: &Digest, out: &mut impl Write) -> Result<StreamCounts> {
    writeln!(out, "{POOL_STREAM} 1 {root}")?;
    let mut counts = StreamCounts::default();
    let mut load = |d: &Digest| -> Result<Manifest> {
        let bytes = cas.read_small(d, MAX_MANIFEST_BYTES as u64)?;
        writeln!(out, "manifest {d} {}", bytes.len())?;
        out.write_all(&bytes)?;
        counts.manifests += 1;
        Ok(Manifest::decode_verified(&bytes, d)?)
    };
    let manifest = load(root)?;
    let leaves = document_leaves(&manifest, &mut load)?;
    for leaf in &leaves {
        let bytes = cas.read_small(&leaf.sha256, MAX_SHARD_BYTES)?;
        writeln!(out, "shard {} {}", leaf.sha256, bytes.len())?;
        out.write_all(&bytes)?;
        counts.shards += 1;
        counts.shard_bytes += bytes.len() as u64;
        let documents = bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()).count() as u64;
        if leaf.role == "dialogues" {
            counts.dialogues += documents;
        } else {
            counts.articles += documents;
        }
    }
    writeln!(out, "end")?;
    out.flush()?;
    Ok(counts)
}

fn read_line(input: &mut impl BufRead) -> Result<String> {
    let mut line = Vec::new();
    input.by_ref().take(MAX_LINE).read_until(b'\n', &mut line)?;
    if line.pop() != Some(b'\n') {
        return Err("pool stream: truncated or overlong line".into());
    }
    Ok(String::from_utf8(line)?)
}

/// Reads the next object, which must be `expected` of `kind`.
fn read_object(input: &mut impl BufRead, kind: &str, expected: &Digest, max: u64) -> Result<Vec<u8>> {
    let line = read_line(input)?;
    let mut parts = line.split(' ');
    let (k, digest, len) = (parts.next(), parts.next(), parts.next().map(str::parse::<u64>));
    if k != Some(kind) || digest != Some(expected.to_hex().as_str()) || parts.next().is_some() {
        return Err(format!("pool stream: expected {kind} {expected}, found {line:?}").into());
    }
    let len = len.ok_or("pool stream: missing size")??;
    if len > max {
        return Err(format!("pool stream: {kind} {expected} exceeds {max} bytes").into());
    }
    let mut bytes = Vec::with_capacity(len as usize);
    input.by_ref().take(len).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len || Digest::of(&bytes) != *expected {
        return Err(format!("pool stream: {kind} {expected} is truncated or altered").into());
    }
    Ok(bytes)
}

/// A pool stream whose manifest tree has been read and checked.
#[derive(Debug)]
pub struct PoolReader<R> {
    input: R,
    pub root: Digest,
    pub manifest: Manifest,
    leaves: Vec<ObjectRef>,
    counts: StreamCounts,
}

impl<R: BufRead> PoolReader<R> {
    /// Reads the header and every manifest, checking each against the tree.
    pub fn open(mut input: R) -> Result<Self> {
        let header = read_line(&mut input)?;
        let root = match header.split(' ').collect::<Vec<_>>()[..] {
            [POOL_STREAM, "1", hex] => Digest::parse_hex(hex)?,
            _ => return Err(format!("not a {POOL_STREAM} version 1: {header:?}").into()),
        };
        let mut counts = StreamCounts::default();
        let mut load = |d: &Digest| -> Result<Manifest> {
            let bytes = read_object(&mut input, "manifest", d, MAX_MANIFEST_BYTES as u64)?;
            counts.manifests += 1;
            Ok(Manifest::decode_verified(&bytes, d)?)
        };
        let manifest = load(&root)?;
        let leaves = document_leaves(&manifest, &mut load)?;
        Ok(Self { input, root, manifest, leaves, counts })
    }

    /// Reads every document shard in leaf order and calls `visit` with its
    /// documents, each checked against its content identity; then requires
    /// the end of the stream. A shard at a time, so callers can work on its
    /// documents in parallel.
    pub fn shards(mut self, mut visit: impl FnMut(Vec<Document>) -> Result<()>) -> Result<StreamCounts> {
        for leaf in &self.leaves {
            if leaf.bytes > MAX_SHARD_BYTES {
                return Err(format!("pool stream: shard {} exceeds {MAX_SHARD_BYTES} bytes", leaf.sha256).into());
            }
            let bytes = read_object(&mut self.input, "shard", &leaf.sha256, leaf.bytes)?;
            self.counts.shards += 1;
            self.counts.shard_bytes += bytes.len() as u64;
            let docs = Document::parse_shard(&bytes)?;
            for doc in &docs {
                doc.verify()?;
                if doc.body.is_dialogue() {
                    self.counts.dialogues += 1;
                } else {
                    self.counts.articles += 1;
                }
            }
            visit(docs)?;
        }
        if read_line(&mut self.input)? != "end" {
            return Err("pool stream: expected its end".into());
        }
        if !self.input.fill_buf()?.is_empty() {
            return Err("pool stream: bytes after its end".into());
        }
        Ok(self.counts)
    }
}
