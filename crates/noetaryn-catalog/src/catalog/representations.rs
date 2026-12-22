// SPDX-License-Identifier: Apache-2.0
//! Immutable physical representations recorded alongside logical objects.

use std::collections::BTreeMap;
use std::sync::Mutex;

use noetaryn_store::platform::parallel::run_pool;
use noetaryn_store::{Digest, Encoding, ObjectStore, Representation};
use tokio_postgres::{Row, Transaction};

use crate::error::{bad_row, CatalogError};

use super::{parse_digest, to_i64};

/// The representations of every object in `digests`,
/// read with `jobs` workers.
pub(super) fn representations(cas: &dyn ObjectStore, digests: &[Digest], jobs: usize) -> Result<BTreeMap<Digest, Vec<Representation>>, CatalogError> {
    let out = Mutex::new(BTreeMap::new());
    run_pool(
        jobs,
        |emit| {
            for d in digests {
                if !emit(*d) {
                    break;
                }
            }
            Ok::<_, CatalogError>(())
        },
        |digest: Digest| {
            let reps = cas.representations(&digest)?;
            if reps.is_empty() {
                return Err(CatalogError::MissingObject(digest));
            }
            out.lock().unwrap_or_else(|e| e.into_inner()).insert(digest, reps);
            Ok(())
        },
    )?;
    Ok(out.into_inner().unwrap_or_else(|e| e.into_inner()))
}

/// Record each discovered copy and reject any conflicting immutable record.
pub(super) async fn record(tx: &Transaction<'_>, reps: BTreeMap<Digest, Vec<Representation>>) -> Result<(), CatalogError> {
    let mut logical = Vec::new();
    let mut physical = Vec::new();
    let mut encodings = Vec::new();
    let mut physical_bytes = Vec::new();
    let mut keys = Vec::new();
    for (digest, copies) in &reps {
        for rep in copies {
            logical.push(digest.to_hex());
            physical.push(rep.physical_sha256.to_hex());
            encodings.push(rep.encoding.as_str());
            physical_bytes.push(to_i64(rep.physical_bytes)?);
            keys.push(rep.storage_key.as_str());
        }
    }
    let values: &[&(dyn tokio_postgres::types::ToSql + Sync)] = &[&logical, &physical, &encodings, &physical_bytes, &keys];
    tx.execute(
        "INSERT INTO noetaryn.representation
           (logical_sha256, physical_sha256, encoding, physical_bytes, storage_key, format_version)
         SELECT s, p, e, b, k, 1 FROM unnest($1::text[], $2::text[], $3::text[], $4::bigint[], $5::text[]) AS i(s, p, e, b, k)
         ON CONFLICT DO NOTHING", values,
    ).await?;
    let conflict = tx.query_opt(
        "SELECT i.s FROM unnest($1::text[], $2::text[], $3::text[], $4::bigint[], $5::text[]) AS i(s, p, e, b, k)
         WHERE NOT EXISTS (SELECT 1 FROM noetaryn.representation r WHERE r.logical_sha256 = i.s
           AND r.physical_sha256 = i.p AND r.encoding = i.e AND r.physical_bytes = i.b AND r.storage_key = i.k
           AND r.format_version = 1) LIMIT 1", values,
    ).await?;
    if let Some(row) = conflict {
        return Err(CatalogError::RepresentationConflict(parse_digest(row.get(0))?));
    }
    Ok(())
}

pub(crate) struct CatalogedObject {
    pub digest: Digest,
    pub bytes: u64,
    pub copies: Vec<Representation>,
    /// A legal deletion erased every copy; nothing may hold its bytes.
    pub tombstoned: bool,
}

impl CatalogedObject {
    pub(super) fn from_row(row: &Row) -> Result<Self, CatalogError> {
        let digest = parse_digest(row.get(0))?;
        let bytes = row.get::<_, i64>(1) as u64;
        let encodings = row.get::<_, Option<Vec<String>>>(2).unwrap_or_default();
        let physical = row.get::<_, Option<Vec<String>>>(3).unwrap_or_default();
        let sizes = row.get::<_, Option<Vec<i64>>>(4).unwrap_or_default();
        let keys = row.get::<_, Option<Vec<String>>>(5).unwrap_or_default();
        let versions = row.get::<_, Option<Vec<i32>>>(6).unwrap_or_default();
        let mut copies = Vec::with_capacity(encodings.len());
        for (index, value) in encodings.iter().enumerate() {
            let encoding = match value.as_str() {
                "raw" => Encoding::Raw,
                "zstd" => Encoding::Zstd,
                _ => return Err(bad_row(format!("unknown representation encoding {value}"))),
            };
            if versions[index] != 1 {
                return Err(bad_row(format!("unsupported representation version {}", versions[index])));
            }
            copies.push(Representation {
                encoding,
                physical_sha256: parse_digest(&physical[index])?,
                physical_bytes: sizes[index] as u64,
                storage_key: keys[index].clone(),
            });
        }
        Ok(Self { digest, bytes, copies, tombstoned: row.get(7) })
    }

    pub(super) fn representations_match(&self, actual: &[Representation]) -> bool {
        !self.copies.is_empty() && self.copies.iter().all(|rep| actual.contains(rep))
    }
}
