// SPDX-License-Identifier: Apache-2.0
//! Checking a training pool against the hold-out. The training pool must be
//! derived from the held-out pool, or inherit the hold-out: a pool of the
//! same sources that continues a model family's training records that it
//! excludes exactly these identities. None of its documents may be a
//! held-out document, an exact copy of one, or a near duplicate under the
//! ingestion policy (`noetaryn_text::dedup_policy`). Signatures are computed
//! on every thread, one shard at a time.

use std::collections::{BTreeMap, HashSet};
use std::io::{self, BufRead};
use std::path::Path;

use noetaryn_store::Digest;
use noetaryn_text::{dedup_policy, Document, Index, PoolReader, Signature, StreamCounts};
use serde::Serialize;

use super::draw::{identities, require_split};
use crate::custody::invalid;

const EXAMPLES: usize = 10;

/// The outcome of a check: violations by kind ("identity", "exact",
/// "near"), with the first identities of each.
#[derive(Debug, Clone, Serialize)]
pub struct CheckSummary {
    pub training_pool_sha256: Digest,
    pub held_out_pool_sha256: Digest,
    pub stream: StreamCounts,
    pub policy: String,
    pub violations: BTreeMap<&'static str, u64>,
    pub examples: BTreeMap<&'static str, Vec<String>>,
    pub excluded: bool,
}

fn signature(d: &Document) -> Signature {
    Signature::new(d.content_sha256, &d.body.text(), d.body.is_dialogue())
}

fn signatures(shard: &[Document], threads: usize) -> Vec<Signature> {
    let per = shard.len().div_ceil(threads.max(1)).max(1);
    std::thread::scope(|s| {
        let parts: Vec<_> = shard.chunks(per).map(|c| s.spawn(move || c.iter().map(signature).collect::<Vec<_>>())).collect();
        parts.into_iter().flat_map(|p| p.join().expect("signature threads do not panic")).collect()
    })
}

/// Reads a training pool from `input` and checks it against the documents
/// held out of `pool`.
pub fn check(input: impl BufRead, pool: &Digest, held: &[Document], threads: usize, scratch: &Path) -> io::Result<CheckSummary> {
    let reader = PoolReader::open(input).map_err(io::Error::other)?;
    require_split(&reader, "train")?;
    let attribute = |k: &str| reader.manifest.attributes.get(k).map(String::as_str);
    let inherited = attribute("held_out_inherited") == Some("true")
        && attribute("held_out_identities_sha256") == Some(Digest::of(identities(held).as_bytes()).to_hex().as_str());
    if !reader.manifest.parent_digests.contains(pool) && !inherited {
        return Err(invalid(format!("training pool {} neither derives from the held-out pool {pool} nor inherits its hold-out", reader.root)));
    }
    let training_pool_sha256 = reader.root;
    let ids: HashSet<String> = held.iter().map(Document::id).collect();
    let mut index = Index::new(scratch).map_err(io::Error::other)?;
    for d in held {
        index.insert(signature(d)).map_err(io::Error::other)?;
    }
    let (mut violations, mut examples) = (BTreeMap::new(), BTreeMap::<&str, Vec<String>>::new());
    let stream = reader
        .shards(|shard| {
            for (d, sig) in shard.iter().zip(signatures(&shard, threads)) {
                let kind = if ids.contains(&d.id()) { Some("identity") } else { index.find(&sig)?.map(|(kind, _)| kind) };
                if let Some(kind) = kind {
                    *violations.entry(kind).or_insert(0) += 1;
                    let list = examples.entry(kind).or_default();
                    if list.len() < EXAMPLES {
                        list.push(d.id());
                    }
                }
            }
            Ok(())
        })
        .map_err(io::Error::other)?;
    Ok(CheckSummary {
        training_pool_sha256,
        held_out_pool_sha256: *pool,
        stream,
        policy: dedup_policy(),
        excluded: violations.is_empty(),
        violations,
        examples,
    })
}
