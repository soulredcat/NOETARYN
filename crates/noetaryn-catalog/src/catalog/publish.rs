// SPDX-License-Identifier: Apache-2.0
//! Publication of stored manifests and whole segmented trees in one
//! transaction per manifest, idempotent and resumable.

use std::collections::BTreeMap;
use std::sync::Arc;

use noetaryn_store::manifest::MAX_MANIFEST_BYTES;
use noetaryn_store::{
    Digest, EncodedManifest, Manifest, ManifestKind, ObjectStore,
};

use crate::error::{bad_row, CatalogError};

use super::*;
use super::memory::MemoryRegistration;
use super::representations;
use super::integrity::verify_objects;

impl Catalog {
    /// Loads a manifest stored in `cas` by digest and publishes it.
    pub async fn publish_stored(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        digest: Digest,
        verification: Verification,
        jobs: usize,
    ) -> Result<PublishReceipt, CatalogError> {
        let store = Arc::clone(&cas);
        let bytes = tokio::task::spawn_blocking(move || store.read_small(&digest, MAX_MANIFEST_BYTES as u64)).await??;
        let encoded = EncodedManifest::decode(bytes)?;
        if encoded.digest != digest {
            return Err(CatalogError::Manifest(noetaryn_store::ManifestError::DigestMismatch {
                expected: digest,
                actual: encoded.digest,
            }));
        }
        self.publish(cas, &encoded, verification, jobs).await
    }

    /// Publishes a stored manifest and, when it is segmented, every segment
    /// below it, children before parents (the order the catalog requires).
    /// Segments that are already cataloged are skipped together with their
    /// subtrees, so an interrupted publication resumes where it stopped.
    /// Memory holds one root-to-leaf path of documents, never the whole tree.
    pub async fn publish_tree(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        root: Digest,
        verification: Verification,
        jobs: usize,
    ) -> Result<PublishReceipt, CatalogError> {
        enum Frame {
            Expand(Digest),
            Publish(Box<EncodedManifest>),
        }
        let mut stack = vec![Frame::Expand(root)];
        let mut receipt = None;
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Publish(encoded) => {
                    receipt = Some(self.publish(Arc::clone(&cas), &encoded, verification, jobs).await?);
                }
                Frame::Expand(digest) => {
                    if digest != root && self.manifest_exists(&digest).await? {
                        continue;
                    }
                    let store = Arc::clone(&cas);
                    let bytes = tokio::task::spawn_blocking(move || store.read_small(&digest, MAX_MANIFEST_BYTES as u64))
                        .await??;
                    let encoded = EncodedManifest::decode(bytes)?;
                    let children: Vec<Digest> = if encoded.manifest.is_segmented() {
                        encoded.manifest.object_references.iter().rev().map(|r| r.sha256).collect()
                    } else {
                        Vec::new()
                    };
                    stack.push(Frame::Publish(Box::new(encoded)));
                    stack.extend(children.into_iter().map(Frame::Expand));
                }
            }
        }
        receipt.ok_or_else(|| bad_row("empty publication tree"))
    }

    pub async fn manifest_exists(&self, digest: &Digest) -> Result<bool, CatalogError> {
        Ok(self
            .client
            .query_one("SELECT EXISTS (SELECT 1 FROM noetaryn.manifest WHERE sha256 = $1)", &[&digest.to_hex()])
            .await?
            .get(0))
    }

    /// Publishes a manifest: stores its bytes, verifies every referenced
    /// object, then records everything in one transaction. Idempotent.
    pub async fn publish(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        encoded: &EncodedManifest,
        verification: Verification,
        jobs: usize,
    ) -> Result<PublishReceipt, CatalogError> {
        self.publish_registered(cas, encoded, verification, jobs, None).await
    }

    pub(super) async fn publish_registered(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        encoded: &EncodedManifest,
        verification: Verification,
        jobs: usize,
        registration: Option<MemoryRegistration<'_>>,
    ) -> Result<PublishReceipt, CatalogError> {
        let manifest = Manifest::decode_verified(&encoded.bytes, &encoded.digest)?;
        let digest = encoded.digest;
        let approved_kind = registration.as_ref().map(MemoryRegistration::kind);
        if matches!(manifest.kind, ManifestKind::Episode | ManifestKind::Semantic | ManifestKind::Procedure) {
            if approved_kind != Some(manifest.kind) || manifest.is_segmented() {
                return Err(match manifest.kind {
                    ManifestKind::Episode => CatalogError::Episode("episode manifests require an explicit owner-approved registration".into()),
                    ManifestKind::Semantic => CatalogError::Semantic("semantic manifests require an explicit owner-approved registration".into()),
                    _ => CatalogError::Procedure("procedural manifests require an explicit owner-approved registration".into()),
                });
            }
        } else if approved_kind.is_some() {
            return Err(bad_row("memory registration has the wrong manifest kind"));
        }

        // Distinct referenced objects with their sizes (a digest may appear
        // under several roles, but must always have one size).
        let mut sizes: BTreeMap<Digest, u64> = BTreeMap::new();
        for r in &manifest.object_references {
            if let Some(prev) = sizes.insert(r.sha256, r.bytes) {
                if prev != r.bytes {
                    return Err(CatalogError::SizeConflict { digest: r.sha256, expected: prev, actual: r.bytes });
                }
            }
        }

        // 1. Durable, verified objects first.
        let refs: Vec<(Digest, u64)> = sizes.iter().map(|(d, b)| (*d, *b)).collect();
        let manifest_bytes = encoded.bytes.clone();
        let store = Arc::clone(&cas);
        let reps = tokio::task::spawn_blocking(move || -> Result<_, CatalogError> {
            let r = store.put_bytes(&manifest_bytes)?;
            if r.digest != digest {
                return Err(CatalogError::Manifest(noetaryn_store::ManifestError::DigestMismatch { expected: digest, actual: r.digest }));
            }
            verify_objects(store.as_ref(), &refs, verification, jobs)?;
            let mut digests: Vec<Digest> = refs.iter().map(|(d, _)| *d).collect();
            digests.push(digest);
            representations::representations(store.as_ref(), &digests, jobs)
        })
        .await??;

        // 2. One catalog transaction.
        sizes.insert(digest, encoded.bytes.len() as u64);
        let parents = hexes(&manifest.parent_digests);
        let segmented = manifest.is_segmented();
        let tx = self.client.transaction().await?;

        if !parents.is_empty() {
            let rows = tx
                .query(
                    "SELECT p FROM unnest($1::text[]) AS p
                     WHERE NOT EXISTS (SELECT 1 FROM noetaryn.manifest m WHERE m.sha256 = p) LIMIT 1",
                    &[&parents],
                )
                .await?;
            if let Some(row) = rows.first() {
                return Err(CatalogError::UnknownParent(parse_digest(row.get(0))?));
            }
        }
        if let Some(registration) = &registration {
            registration.check_parents(&tx).await?;
        }
        let leaf_digests: Vec<String> = manifest.object_references.iter().map(|r| r.sha256.to_hex()).collect();
        if segmented {
            let rows = tx
                .query(
                    "SELECT s FROM unnest($1::text[]) AS s
                     WHERE NOT EXISTS (SELECT 1 FROM noetaryn.manifest m WHERE m.sha256 = s) LIMIT 1",
                    &[&leaf_digests],
                )
                .await?;
            if let Some(row) = rows.first() {
                return Err(CatalogError::UnknownSegment(parse_digest(row.get(0))?));
            }
        } else if manifest.kind == ManifestKind::Dataset {
            let rows = tx
                .query(
                    "SELECT s FROM unnest($1::text[]) AS s WHERE NOT noetaryn.object_admitted(s)",
                    &[&leaf_digests],
                )
                .await?;
            if let Some(row) = rows.first() {
                return Err(CatalogError::RightsNotApproved { count: rows.len(), first: parse_digest(row.get(0))? });
            }
        }

        // Sorted digest order gives every publisher the same lock order, so
        // concurrent publications with overlapping objects cannot deadlock.
        let shas: Vec<String> = sizes.keys().map(Digest::to_hex).collect();
        let bytes: Vec<i64> = sizes.values().map(|b| to_i64(*b)).collect::<Result<_, _>>()?;
        tx.execute(
            "INSERT INTO noetaryn.object (sha256, logical_bytes)
             SELECT * FROM unnest($1::text[], $2::bigint[]) ON CONFLICT (sha256) DO NOTHING",
            &[&shas, &bytes],
        )
        .await?;
        let conflicts = tx
            .query(
                "SELECT o.sha256, o.logical_bytes, i.b FROM noetaryn.object o
                 JOIN unnest($1::text[], $2::bigint[]) AS i(s, b) ON o.sha256 = i.s
                 WHERE o.logical_bytes <> i.b LIMIT 1",
                &[&shas, &bytes],
            )
            .await?;
        if let Some(row) = conflicts.first() {
            return Err(CatalogError::SizeConflict {
                digest: parse_digest(row.get(0))?,
                expected: row.get::<_, i64>(1) as u64,
                actual: row.get::<_, i64>(2) as u64,
            });
        }
        representations::record(&tx, reps).await?;

        let digest_hex = digest.to_hex();
        let format_version = manifest.format_version as i32;
        let inserted = tx
            .execute(
                "INSERT INTO noetaryn.manifest (sha256, kind, format_version) VALUES ($1, $2, $3)
                 ON CONFLICT (sha256) DO NOTHING",
                &[&digest_hex, &manifest.kind.as_str(), &format_version],
            )
            .await?;
        let object_count = manifest.object_references.len() as u64;
        if inserted == 0 {
            let row = tx
                .query_one("SELECT kind, format_version FROM noetaryn.manifest WHERE sha256 = $1", &[&digest_hex])
                .await?;
            if row.get::<_, &str>(0) != manifest.kind.as_str() || row.get::<_, i32>(1) != format_version {
                return Err(CatalogError::ManifestConflict(digest));
            }
            if let Some(registration) = &registration {
                registration.record(&tx, digest).await?;
            }
            tx.commit().await?;
            return Ok(PublishReceipt { manifest: digest, newly_published: false, object_count });
        }

        let ordinals: Vec<i64> = (0..object_count as i64).collect();
        let roles: Vec<&str> = manifest.object_references.iter().map(|r| r.role.as_str()).collect();
        tx.execute(
            "INSERT INTO noetaryn.manifest_object (manifest_sha256, ordinal, object_sha256, role)
             SELECT $1, o, s, r FROM unnest($2::bigint[], $3::text[], $4::text[]) AS i(o, s, r)",
            &[&digest_hex, &ordinals, &leaf_digests, &roles],
        )
        .await?;
        if !parents.is_empty() {
            tx.execute(
                "INSERT INTO noetaryn.manifest_parent (child_sha256, parent_sha256)
                 SELECT $1, p FROM unnest($2::text[]) AS p",
                &[&digest_hex, &parents],
            )
            .await?;
        }
        tx.execute(
            "INSERT INTO noetaryn.publication_event (manifest_sha256, object_count, parent_count, application)
             VALUES ($1, $2, $3, $4)",
            &[&digest_hex, &to_i64(object_count)?, &(parents.len() as i32), &concat!("noetaryn-catalog/", env!("CARGO_PKG_VERSION"))],
        )
        .await?;
        if let Some(registration) = &registration {
            registration.record(&tx, digest).await?;
        }
        tx.commit().await?;
        Ok(PublishReceipt { manifest: digest, newly_published: true, object_count })
    }
}
