// SPDX-License-Identifier: Apache-2.0
//! The training pool: an unsplit pool without the documents the independent
//! evaluator held out (docs/phases/B1.md, step 3). The evaluator returns the
//! held-out documents' identities (source and key), never their text. The
//! remaining documents keep their pool order and their exact bytes, and are
//! repacked into shards of the same size limit. The evaluator checks the
//! result for exact and near duplicates of what it holds before it seals
//! an exam.
//!
//! An inherited hold-out is one the evaluator drew for a model family on
//! another pool of the same sources: a pool that continues the family's
//! training excludes it too. Its documents are read from that held-out pool,
//! which becomes a parent of the training pool. This pool's own
//! deduplication never saw them, so exact and near copies of them (under the
//! ingestion policy) are removed with them; identities that are not
//! documents of this pool (units it never admitted) are counted.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, Encoding, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_text::{Document, Index, Signature};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::catalog::{derive, require_admitted};
use super::pool;
use crate::pipeline::SHARD;
use crate::source::Result;

const TRANSFORM: &str = "noetaryn.b1.split/1";

fn signature(d: &Document) -> Signature {
    Signature::new(d.content_sha256, &d.body.text(), d.body.is_dialogue())
}

/// A kept line, with its signature when copies of an inherited hold-out
/// are screened.
type Kept = (Vec<u8>, Option<Signature>);

/// The kept lines of one source shard, and how many documents it held out.
fn filter(cas: &LocalCas, shard: &ObjectRef, held_out: &BTreeSet<&str>, screen: bool) -> Result<(Vec<Kept>, usize)> {
    let bytes = cas.read_small(&shard.sha256, SHARD as u64)?;
    let (mut kept, mut removed) = (Vec::new(), 0);
    for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let doc: Document = serde_json::from_slice(line)?;
        doc.verify()?;
        if held_out.contains(doc.id().as_str()) {
            removed += 1;
        } else {
            kept.push((line.to_vec(), screen.then(|| signature(&doc))));
        }
    }
    Ok((kept, removed))
}

/// The signatures of an inherited hold-out's documents, read from the
/// unsplit pool it was drawn from; every identity must be one of them.
fn held_index(cas: &LocalCas, held_pool: &Digest, ids: &BTreeSet<&str>, jobs: usize) -> Result<Index> {
    let shards = pool::shards(cas, held_pool, "unsplit")?;
    let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let found: Vec<Vec<Signature>> = workers.install(|| shards.par_iter().map(|s| -> Result<_> {
        let bytes = cas.read_small(&s.sha256, SHARD as u64)?;
        let mut sigs = Vec::new();
        for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let doc: Document = serde_json::from_slice(line)?;
            if ids.contains(doc.id().as_str()) {
                doc.verify()?;
                sigs.push(signature(&doc));
            }
        }
        Ok(sigs)
    }).collect::<Result<_>>())?;
    let count: usize = found.iter().map(Vec::len).sum();
    if count != ids.len() {
        return Err(format!("{} inherited identities are not documents of the held-out pool {held_pool}", ids.len() - count).into());
    }
    let mut index = Index::new(&cas.root().join("staging"))?;
    for sig in found.into_iter().flatten() {
        index.insert(sig)?;
    }
    Ok(index)
}

/// An inherited hold-out: the pool it was drawn from and its documents.
struct Inherited {
    pool: Digest,
    index: Index,
}

/// The training pool's root, its new shards, and the numbers of documents
/// kept, held out by identity and removed as copies of held-out documents.
struct Built {
    root: Digest,
    written: Vec<Digest>,
    kept: usize,
    removed: usize,
    copies: usize,
}

/// Writes the training pool's shards and manifest tree.
fn build(cas: &LocalCas, pool: Digest, shards: &[ObjectRef], ids: &BTreeSet<&str>, canonical: &[u8], mut inherited: Option<Inherited>, jobs: usize) -> Result<Built> {
    let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let (mut out, mut written, mut kept, mut removed, mut copies) = (Vec::<ObjectRef>::new(), Vec::new(), 0, 0, 0);
    let screen = inherited.is_some();
    let mut buffer: (Option<&str>, Vec<u8>) = (None, Vec::new());
    let flush = |buffer: &mut (Option<&str>, Vec<u8>), out: &mut Vec<ObjectRef>, written: &mut Vec<Digest>| -> Result<()> {
        if let (Some(role), false) = (buffer.0, buffer.1.is_empty()) {
            let r = cas.put_encoded(&mut &buffer.1[..], Encoding::Zstd)?;
            out.push(ObjectRef { role: role.into(), sha256: r.digest, bytes: r.bytes });
            written.push(r.digest);
        }
        buffer.1.clear();
        Ok(())
    };
    eprintln!("split: filtering {} document shards", shards.len());
    for (batch_index, batch) in shards.chunks(jobs).enumerate() {
        let filtered: Vec<_> = workers.install(|| batch.par_iter().map(|s| filter(cas, s, ids, screen)).collect::<Result<_>>())?;
        for (shard, (lines, n)) in batch.iter().zip(filtered) {
            removed += n;
            if buffer.0 != Some(shard.role.as_str()) {
                flush(&mut buffer, &mut out, &mut written)?;
                buffer.0 = Some(shard.role.as_str());
            }
            for (line, sig) in lines {
                if let (Some(held), Some(sig)) = (inherited.as_mut(), &sig) {
                    if held.index.find(sig)?.is_some() {
                        copies += 1;
                        continue;
                    }
                }
                if buffer.1.len() + line.len() + 1 > SHARD {
                    flush(&mut buffer, &mut out, &mut written)?;
                }
                buffer.1.extend_from_slice(&line);
                buffer.1.push(b'\n');
                kept += 1;
            }
        }
        let previous = batch_index * jobs;
        let processed = previous + batch.len();
        if processed / 100 != previous / 100 || processed == shards.len() {
            eprintln!("split: filtered {processed} of {} shards, {kept} retained, {removed} held out", shards.len());
        }
    }
    flush(&mut buffer, &mut out, &mut written)?;
    if removed != ids.len() && !screen {
        return Err(format!("{} held-out identities are not documents of pool {pool}", ids.len() - removed).into());
    }
    if kept == 0 {
        return Err("the training pool would hold no document".into());
    }
    let mut attributes = BTreeMap::from([
        ("format".to_string(), TRANSFORM.to_string()),
        ("encoding".into(), "utf8-jsonl".into()),
        ("split".into(), "train".into()),
        ("shard_bytes".into(), SHARD.to_string()),
        ("held_out_documents".into(), removed.to_string()),
        ("held_out_identities_sha256".into(), Digest::of(canonical).to_hex()),
    ]);
    let mut parents = vec![pool];
    if let Some(held) = &inherited {
        attributes.insert("held_out_pool".into(), held.pool.to_hex());
        attributes.insert("held_out_identities".into(), ids.len().to_string());
        attributes.insert("held_out_copies".into(), copies.to_string());
        if held.pool != pool {
            parents.push(held.pool);
        }
    }
    let mut tree = SegmentedBuilder::new(ManifestKind::Dataset, parents, attributes)?;
    let mut put = |m: EncodedManifest| -> Result<()> {
        cas.put_bytes(&m.bytes)?;
        Ok(())
    };
    for r in out {
        tree.push(r, &mut put)?;
    }
    let root = cas.put_bytes(&tree.finish(&mut put)?.bytes)?.digest;
    Ok(Built { root, written, kept, removed, copies })
}

/// Writes and publishes the training pool of the unsplit `pool` without the
/// documents named in `held_out`: the evaluator's `heldout-keys` output, one
/// `source/key` identity per line. With `inherited`, they are a model
/// family's hold-out drawn on that unsplit pool of the same sources.
pub async fn split(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, held_out: String, inherited: Option<Digest>, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    let store = cas.clone();
    let shards = tokio::task::spawn_blocking(move || pool::shards(&store, &pool, "unsplit")).await??;
    require_admitted(db, &[pool]).await?;
    if let Some(held_pool) = inherited {
        require_admitted(db, &[held_pool]).await?;
    }
    let store = cas.clone();
    let (built, count) = tokio::task::spawn_blocking(move || -> Result<_> {
        let ids: BTreeSet<&str> = held_out.lines().filter(|l| !l.is_empty()).collect();
        let canonical: String = ids.iter().map(|id| format!("{id}\n")).collect();
        let held = inherited.map(|p| held_index(&store, &p, &ids, jobs).map(|index| Inherited { pool: p, index })).transpose()?;
        Ok((build(&store, pool, &shards, &ids, canonical.as_bytes(), held, jobs)?, ids.len()))
    })
    .await??;
    let Built { root, written, kept, removed, copies } = built;
    derive(db, &cas, &written, pool, TRANSFORM).await?;
    eprintln!("split: publishing verified training pool");
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": root, "pool": pool, "documents": kept, "held_out_documents": removed, "held_out_identities": count,
        "held_out_copies": copies, "inherited_from": inherited,
        "shards": written.len(), "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
