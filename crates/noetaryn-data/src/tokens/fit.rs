// SPDX-License-Identifier: Apache-2.0
//! Fits tokenizer v2 on a seeded sample of a training pool. A document is
//! in the sample when the SHA-256 of the seed and its key falls below the
//! sampling rate, so the sample depends only on the pool and the seed,
//! never on shard order or thread count.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_catalog::{Catalog, Verification};
use noetaryn_store::platform::parallel::available_jobs;
use noetaryn_store::{Digest, LocalCas, Manifest, ManifestKind, ObjectRef, ObjectStore};
use noetaryn_tokenizer::bpe::{fit, ChunkCounts};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::catalog::{derive, require_admitted};
use super::pool;
use crate::source::Result;

const TRANSFORM: &str = "noetaryn.b1.tokenizer/1";

/// Sample and size of a tokenizer fit.
#[derive(Debug, Clone, Copy)]
pub struct FitOptions {
    pub seed: u64,
    /// Documents sampled per million, 1..=1,000,000.
    pub per_million: u32,
    pub vocab_size: u32,
}

fn sampled(seed: u64, key: &str, per_million: u32) -> bool {
    let d = Digest::of(&[&seed.to_le_bytes()[..], key.as_bytes()].concat());
    let head = u64::from_le_bytes(d.as_bytes()[..8].try_into().expect("eight bytes"));
    head % 1_000_000 < u64::from(per_million)
}

fn count(cas: &LocalCas, shard: &ObjectRef, o: FitOptions) -> Result<(ChunkCounts, u64)> {
    let (mut counts, mut documents) = (ChunkCounts::default(), 0);
    for record in pool::records(cas, shard)? {
        if sampled(o.seed, &record.key, o.per_million) {
            documents += 1;
            record.body.texts().into_iter().for_each(|t| counts.add(t));
        }
    }
    Ok((counts, documents))
}

/// Fits, stores and publishes a tokenizer manifest whose parent is the pool.
pub async fn fit_tokenizer(db: &mut Catalog, cas: Arc<LocalCas>, pool: Digest, o: FitOptions, jobs: usize) -> Result<Value> {
    if jobs == 0 || jobs > available_jobs() {
        return Err("jobs must fit the available CPU allocation".into());
    }
    if o.per_million == 0 || o.per_million > 1_000_000 {
        return Err("per_million must be 1..=1000000".into());
    }
    let store = cas.clone();
    let shards = tokio::task::spawn_blocking(move || pool::shards(&store, &pool, "train")).await??;
    require_admitted(db, &[pool]).await?;
    let store = cas.clone();
    let (bpe, counts, documents) = tokio::task::spawn_blocking(move || -> Result<_> {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(jobs).build()?;
        eprintln!("fit-tokenizer: sampling {} document shards", shards.len());
        let (counts, documents) = workers.install(|| {
            shards.par_iter().map(|s| count(&store, s, o)).try_reduce(
                || (ChunkCounts::default(), 0),
                |(mut a, n), (b, m)| {
                    a.absorb(b);
                    Ok((a, n + m))
                },
            )
        })?;
        if documents == 0 {
            return Err("the sample holds no document".into());
        }
        eprintln!("fit-tokenizer: fitting {} entries from {documents} sampled documents and {} bytes", o.vocab_size, counts.bytes());
        Ok((fit(&counts, o.vocab_size)?, counts, documents))
    })
    .await??;
    let spec = cas.put_bytes(&bpe.spec_bytes())?;
    let merges = cas.put_bytes(&bpe.merges_bytes())?;
    let attributes = BTreeMap::from([
        ("format".to_string(), TRANSFORM.to_string()),
        ("tokenizer".into(), bpe.digest().to_hex()),
        ("sample_seed".into(), o.seed.to_string()),
        ("sample_per_million".into(), o.per_million.to_string()),
        ("sampled_documents".into(), documents.to_string()),
        ("sampled_bytes".into(), counts.bytes().to_string()),
        ("distinct_chunks".into(), counts.distinct().to_string()),
        ("requested_vocab_size".into(), o.vocab_size.to_string()),
    ]);
    let refs = vec![
        ObjectRef { role: "spec".into(), sha256: spec.digest, bytes: spec.bytes },
        ObjectRef { role: "merges".into(), sha256: merges.digest, bytes: merges.bytes },
    ];
    let encoded = Manifest::new(ManifestKind::Tokenizer, vec![pool], refs, attributes)?.encode()?;
    cas.put_bytes(&encoded.bytes)?;
    derive(db, &cas, &[spec.digest, merges.digest], pool, TRANSFORM).await?;
    let receipt = db.publish(cas, &encoded, Verification::Full, jobs).await?;
    Ok(json!({
        "manifest": encoded.digest, "tokenizer": bpe.digest(), "vocab_size": bpe.vocab_size(),
        "sampled_documents": documents, "sampled_bytes": counts.bytes(), "distinct_chunks": counts.distinct(),
        "newly_published": receipt.newly_published, "jobs": jobs,
    }))
}
