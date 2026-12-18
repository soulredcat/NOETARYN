// SPDX-License-Identifier: Apache-2.0
//! Ordered reduction of parallel source batches. Pack records by origin and
//! role before durable writes. The exclusion ledger never contains raw text.

use std::collections::BTreeMap;
use std::time::Instant;

use noetaryn_store::{Digest, Encoding, LocalCas, ObjectRef, ObjectStore};
use noetaryn_text::{Document, Index};
use serde::Serialize;

use crate::quality::Item;
use crate::source::{Kind, Plan, Result};
use crate::{dialogue, wiki};

pub(crate) const SHARD: usize = 8 << 20;

#[derive(Default, Serialize)]
pub(crate) struct Audit {
    pub seen: usize,
    pub retained: usize,
    pub decoded_bytes: u64,
    excluded: BTreeMap<&'static str, usize>,
}

pub(crate) struct Pool {
    pub audit: Audit,
    pub shards: Vec<(usize, ObjectRef)>,
    pub dedup_scratch_bytes: u64,
}

struct Buffer {
    role: &'static str,
    bytes: Vec<u8>,
}

impl Buffer {
    fn new(role: &'static str) -> Self {
        Self {
            role,
            bytes: Vec::new(),
        }
    }

    fn append(&mut self, cas: &LocalCas, pool: &mut Pool, origin: usize, row: impl Serialize) -> Result<()> {
        let mut bytes = serde_json::to_vec(&row)?;
        bytes.push(b'\n');
        if bytes.len() > SHARD {
            return Err("normalized record exceeds shard limit".into());
        }
        if self.bytes.len() + bytes.len() > SHARD {
            self.flush(cas, pool, origin)?;
        }
        self.bytes.extend_from_slice(&bytes);
        Ok(())
    }

    fn flush(&mut self, cas: &LocalCas, pool: &mut Pool, origin: usize) -> Result<()> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        let receipt = cas.put_encoded(&mut &self.bytes[..], Encoding::Zstd)?;
        pool.shards.push((
            origin,
            ObjectRef {
                role: self.role.into(),
                sha256: receipt.digest,
                bytes: receipt.bytes,
            },
        ));
        self.bytes.clear();
        Ok(())
    }
}

#[derive(Serialize)]
struct Exclusion<'a> {
    source_sha256: Digest,
    key: &'a str,
    reason: &'a str,
    content_sha256: Option<Digest>,
    retained_sha256: Option<Digest>,
}

pub(crate) fn build(plan: &Plan, cas: &LocalCas) -> Result<Pool> {
    let mut pool = Pool {
        audit: Audit::default(),
        shards: vec![],
        dedup_scratch_bytes: 0,
    };
    let mut budget = plan.max_decoded_bytes;
    let mut index = Index::new(&cas.root().join("staging"))?;
    let started = Instant::now();
    for (origin, source) in plan.sources.iter().enumerate() {
        eprintln!("ingest: source {} of {} ({:?})", origin + 1, plan.sources.len(), source.kind);
        let source_sha256 = source.file.sha256;
        let mut input = cas.open(&source_sha256)?;
        let mut included = Buffer::new(if source.kind == Kind::Wikipedia {
            "articles"
        } else {
            "dialogues"
        });
        let mut excluded = Buffer::new("exclusions");
        let mut push = |item: Item| {
            if pool.audit.seen > 0 && pool.audit.seen.is_multiple_of(100_000) {
                eprintln!("ingest: {} records processed, {} retained, scratch {} bytes, {:.1} seconds",
                    pool.audit.seen, pool.audit.retained, index.scratch_bytes(), started.elapsed().as_secs_f64());
            }
            pool.audit.seen += 1;
            if pool.audit.seen > plan.max_records {
                return Err("record budget exceeded".into());
            }
            let key = item.key.as_str();
            let (reason, content_sha256, retained_sha256) = match item.outcome {
                Ok((body, sig)) => {
                    let content_sha256 = sig.digest;
                    if let Some((reason, parent)) = index.insert(sig)? {
                        (reason, Some(content_sha256), Some(parent))
                    } else {
                        pool.audit.retained += 1;
                        return included.append(
                            cas,
                            &mut pool,
                            origin,
                            Document {
                                source_sha256,
                                key: key.to_owned(),
                                content_sha256,
                                body,
                            },
                        );
                    }
                }
                Err(reason) => (reason, None, None),
            };
            *pool.audit.excluded.entry(reason).or_default() += 1;
            excluded.append(
                cas,
                &mut pool,
                origin,
                Exclusion {
                    source_sha256,
                    key,
                    reason,
                    content_sha256,
                    retained_sha256,
                },
            )
        };
        if let Some(idx) = &source.index {
            wiki::read(
                &mut input,
                source.file.bytes,
                cas.open(&idx.sha256)?,
                &mut budget,
                &mut push,
            )?;
        } else {
            dialogue::read(source.kind, input, &mut budget, &mut push)?;
        }
        included.flush(cas, &mut pool, origin)?;
        excluded.flush(cas, &mut pool, origin)?;
    }
    if pool.audit.retained == 0 {
        return Err("no eligible records, refusing to publish an empty corpus".into());
    }
    pool.audit.decoded_bytes = plan.max_decoded_bytes - budget;
    pool.dedup_scratch_bytes = index.scratch_bytes();
    Ok(pool)
}
