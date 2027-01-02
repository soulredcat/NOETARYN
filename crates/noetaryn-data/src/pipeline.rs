// SPDX-License-Identifier: Apache-2.0
//! Ordered reduction of parallel source batches through the admission
//! engine. Pack records by origin and role before durable writes. Exact and
//! near duplicates of admitted documents are found first, those of the pool
//! a run extends included; the engine decides the rest, and only approved
//! documents are retained and indexed. The
//! decision ledger holds every unit's decision, reasons and signals, never
//! raw text.

use std::collections::BTreeMap;
use std::time::Instant;

use noetaryn_admission::{ClaimReport, Engine, Kind as UnitKind, Signals, Unit, Verdict};
use rayon::prelude::*;
use noetaryn_store::{Digest, Encoding, LocalCas, ObjectRef, ObjectStore};
use noetaryn_text::{Document, Index, Signature, DOCUMENT_ROLES};
use serde::Serialize;

use crate::item::Item;
use crate::source::{Kind, Plan, Result};
use crate::tokens::pool::records;
use crate::{dialogue, wiki};

pub(crate) const SHARD: usize = 8 << 20;
/// Items measured together: the admission engine analyzes a batch in
/// parallel, then decides every item in source order, so the decisions are
/// those of one unit at a time.
const BATCH: usize = 4096;

#[derive(Default, Serialize)]
pub(crate) struct Audit {
    pub seen: usize,
    pub retained: usize,
    pub quarantined: usize,
    pub rejected: usize,
    pub decoded_bytes: u64,
    reasons: BTreeMap<String, usize>,
}

pub(crate) struct Pool {
    pub audit: Audit,
    /// Every leaf of the pool this run extends, carried first.
    pub carried: Vec<ObjectRef>,
    /// The documents among them, each in the deduplication index.
    pub extended_documents: usize,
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
struct Ledger<'a> {
    source_sha256: Digest,
    key: &'a str,
    verdict: Verdict,
    reasons: &'a [String],
    content_sha256: Option<Digest>,
    duplicate_of: Option<Digest>,
    signals: Option<Signals>,
    claims: Option<ClaimReport>,
    /// The first admitted document that carried one of the unit's claims.
    first_match: Option<Digest>,
    /// The quality tier of an approved unit.
    tier: Option<String>,
}

pub(crate) fn build(plan: &Plan, cas: &LocalCas, engine: &mut Engine, carried: Vec<ObjectRef>) -> Result<Pool> {
    let mut pool = Pool {
        audit: Audit::default(),
        carried,
        extended_documents: 0,
        shards: vec![],
        dedup_scratch_bytes: 0,
    };
    let mut budget = plan.max_decoded_bytes;
    let mut index = Index::new(&cas.root().join("staging"))?;
    for leaf in pool.carried.iter().filter(|l| DOCUMENT_ROLES.contains(&l.role.as_str())) {
        for doc in records(cas, leaf)? {
            doc.verify()?;
            if index.insert(Signature::new(doc.content_sha256, &doc.body.text(), doc.body.is_dialogue()))?.is_some() {
                return Err(format!("the extended pool holds a duplicate of {}", doc.content_sha256).into());
            }
            pool.extended_documents += 1;
        }
    }
    let mut decided: Vec<Digest> = Vec::new();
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
        let mut ledger = Buffer::new("decisions");
        let unit_origin = u32::try_from(origin)?;
        let mut batch: Vec<Item> = Vec::with_capacity(BATCH);
        let mut decide = |items: &mut Vec<Item>| -> Result<()> {
            let shared: &Engine = engine;
            let analyses: Vec<_> = items.par_iter().map(|item| item.outcome.as_ref().ok().map(|(body, _)| {
                let kind = if body.is_dialogue() { UnitKind::Dialogue } else { UnitKind::Article };
                shared.analyze(&Unit { kind, text: &body.text(), origin: unit_origin })
            })).collect();
            for (item, analysis) in items.drain(..).zip(analyses) {
                if pool.audit.seen > 0 && pool.audit.seen.is_multiple_of(100_000) {
                    eprintln!("ingest: {} records processed, {} retained, scratch {} bytes, {:.1} seconds",
                        pool.audit.seen, pool.audit.retained, index.scratch_bytes(), started.elapsed().as_secs_f64());
                }
                pool.audit.seen += 1;
                if pool.audit.seen > plan.max_records {
                    return Err("record budget exceeded".into());
                }
                let key = item.key.as_str();
                let mut row = Ledger { source_sha256, key, verdict: Verdict::Rejected, reasons: &[], content_sha256: None,
                    duplicate_of: None, signals: None, claims: None, first_match: None, tier: None };
                let reasons = match item.outcome {
                    Err(reason) => vec![reason.into()],
                    Ok((body, sig)) => {
                        let content_sha256 = sig.digest;
                        row.content_sha256 = Some(content_sha256);
                        if let Some((kind, parent)) = index.find(&sig)? {
                            row.duplicate_of = Some(parent);
                            vec![kind.into()]
                        } else {
                            let decision = engine.commit(unit_origin, analysis.ok_or("an admissible item has no analysis")??)?;
                            decided.push(content_sha256);
                            (row.verdict, row.signals, row.claims) = (decision.verdict, Some(decision.signals), Some(decision.claims));
                            row.first_match = decision.claims.first_match.map(|unit| decided[unit as usize]);
                            row.tier = decision.tier.clone();
                            if decision.verdict == Verdict::Approved {
                                index.insert(sig)?;
                                pool.audit.retained += 1;
                                included.append(cas, &mut pool, origin, Document { source_sha256, key: key.to_owned(), content_sha256, body })?;
                            }
                            decision.reasons
                        }
                    }
                };
                match row.verdict {
                    Verdict::Approved => {}
                    Verdict::Quarantined => pool.audit.quarantined += 1,
                    Verdict::Rejected => pool.audit.rejected += 1,
                }
                reasons.iter().for_each(|r| *pool.audit.reasons.entry(r.clone()).or_default() += 1);
                row.reasons = &reasons;
                ledger.append(cas, &mut pool, origin, row)?;
            }
            Ok(())
        };
        let mut push = |item: Item| -> Result<()> {
            batch.push(item);
            if batch.len() == BATCH {
                decide(&mut batch)?;
            }
            Ok(())
        };
        if let Some(idx) = &source.index {
            wiki::read(
                &mut input,
                source.file.bytes,
                cas.open(&idx.sha256)?,
                &mut budget,
                &wiki::item,
                &mut push,
            )?;
        } else {
            dialogue::read(source.kind, input, &mut budget, &mut push)?;
        }
        decide(&mut batch)?;
        included.flush(cas, &mut pool, origin)?;
        ledger.flush(cas, &mut pool, origin)?;
    }
    if pool.audit.retained == 0 {
        return Err("no eligible records, refusing to publish an empty corpus".into());
    }
    pool.audit.decoded_bytes = plan.max_decoded_bytes - budget;
    pool.dedup_scratch_bytes = index.scratch_bytes();
    Ok(pool)
}
