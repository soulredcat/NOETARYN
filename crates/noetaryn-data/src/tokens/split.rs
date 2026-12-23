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
//! training excludes it too. Its identities that are not documents of this
//! pool (units the pool never admitted) are recorded, not refused.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, Encoding, EncodedManifest, LocalCas, ManifestKind, ObjectRef, ObjectStore, SegmentedBuilder};
use noetaryn_text::Document;
use rayon::prelude::*;
use serde_json::{json, Value};

use super::catalog::{derive, require_admitted};
use super::pool;
use crate::pipeline::SHARD;
use crate::source::Result;

const TRANSFORM: &str = "noetaryn.b1.split/1";

/// The kept lines of one source shard, and how many documents it held out.
fn filter(cas: &LocalCas, shard: &ObjectRef, held_out: &BTreeSet<&str>) -> Result<(Vec<Vec<u8>>, usize)> {
    let bytes = cas.read_small(&shard.sha256, SHARD as u64)?;
    let (mut kept, mut removed) = (Vec::new(), 0);
    for line in bytes.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
        let doc: Document = serde_json::from_slice(line)?;
        doc.verify()?;
        if held_out.contains(doc.id().as_str()) {
            removed += 1;
        } else {
            kept.push(line.to_vec());
        }
    }
    Ok((kept, removed))
}

/// Writes the training pool's shards and manifest tree; returns its root,
/// its new shards and the numbers of documents kept and held out.
fn build(cas: &LocalCas, pool: Digest, shards: &[ObjectRef], ids: &BTreeSet<&str>, canonical: &[u8], inherited: bool, jobs: usize) -> Result<(Digest, Vec<Digest>, usize, usize)> {
    let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
    let (mut out, mut written, mut kept, mut removed) = (Vec::<ObjectRef>::new(), Vec::new(), 0, 0);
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
        let filtered: Vec<_> = workers.install(|| batch.par_iter().map(|s| filter(cas, s, ids)).collect::<Result<_>>())?;
        for (shard, (lines, n)) in batch.iter().zip(filtered) {
            removed += n;
            if buffer.0 != Some(shard.role.as_str()) {
                flush(&mut buffer, &mut out, &mut written)?;
                buffer.0 = Some(shard.role.as_str());
            }
            for line in lines {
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
    if removed != ids.len() && !inherited {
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
    if inherited {
        attributes.insert("held_out_inherited".into(), "true".into());
        attributes.insert("held_out_identities".into(), ids.len().to_string());
    }
    let mut tree = SegmentedBuilder::new(ManifestKind::Dataset, vec![pool], attributes)?;
    let mut put = |m: EncodedManifest| -> Result<()> {
        cas.put_bytes(&m.bytes)?;
        Ok(())
    };
    for r in out {
        tree.push(r, &mut put)?;
    }
    Ok((cas.put_bytes(&tree.finish(&mut put)?.bytes)?.digest, written, kept, removed))
}

/// Writes and publishes the training pool of the unsplit `pool` without the
/// documents named in `held_out`: the evaluator's `heldout-keys` output, one
/// `source/key` identity per line. With `inherited`, they are a model
/// family's hold-out drawn on another pool of the same sources.
pub async fn split(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, held_out: String, inherited: bool, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    let store = cas.clone();
    let shards = tokio::task::spawn_blocking(move || pool::shards(&store, &pool, "unsplit")).await??;
    require_admitted(db, &[pool]).await?;
    let store = cas.clone();
    let (root, written, kept, removed, count) = tokio::task::spawn_blocking(move || -> Result<_> {
        let ids: BTreeSet<&str> = held_out.lines().filter(|l| !l.is_empty()).collect();
        let canonical: String = ids.iter().map(|id| format!("{id}\n")).collect();
        let (root, written, kept, removed) = build(&store, pool, &shards, &ids, canonical.as_bytes(), inherited, jobs)?;
        Ok((root, written, kept, removed, ids.len()))
    })
    .await??;
    derive(db, &cas, &written, pool, TRANSFORM).await?;
    eprintln!("split: publishing verified training pool");
    let receipt = db.publish_tree(cas, root, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": root, "pool": pool, "documents": kept, "held_out_documents": removed, "held_out_identities": count,
        "inherited": inherited,
        "shards": written.len(), "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
