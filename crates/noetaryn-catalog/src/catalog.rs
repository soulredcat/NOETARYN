// SPDX-License-Identifier: Apache-2.0
//! Catalog operations. Ordering rule (storage contract v1): objects are
//! verified durable in the object store first; only then is one PostgreSQL
//! transaction committed that references them. A failure between the two
//! steps leaves unreferenced objects (orphans), never dangling references.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use noetaryn_store::manifest::MAX_MANIFEST_BYTES;
use noetaryn_store::parallel::run_pool;
use noetaryn_store::{
    CasError, Digest, EncodedManifest, LocalCas, Manifest, ManifestKind, ObjectStore, ScanEntry,
    VerifyOutcome,
};
use tokio_postgres::{Client, IsolationLevel, NoTls};

use crate::connection::ConnectionSpec;
use crate::error::{bad_row, CatalogError};
use crate::migrations::{self, MigrationReport, LATEST_VERSION};

/// Rows fetched per cursor round trip when streaming the object table.
const FETCH_ROWS: usize = 10_000;
const SAMPLE_LIMIT: usize = 20;

/// How publication checks the referenced objects before committing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verification {
    /// Re-hash every referenced object (default; detects silent corruption).
    Full,
    /// Check presence and exact size only, for objects this process has just
    /// ingested (their digest was computed while writing them).
    PresenceAndSize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RightsStatus {
    Quarantine,
    Approved,
    Rejected,
    Withdrawn,
}

impl RightsStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quarantine => "quarantine",
            Self::Approved => "approved",
            Self::Rejected => "rejected",
            Self::Withdrawn => "withdrawn",
        }
    }
}

impl std::str::FromStr for RightsStatus {
    type Err = CatalogError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        [Self::Quarantine, Self::Approved, Self::Rejected, Self::Withdrawn]
            .into_iter()
            .find(|r| r.as_str() == s)
            .ok_or_else(|| CatalogError::Config(format!("unknown rights status {s:?}")))
    }
}

#[derive(Debug, Clone)]
pub struct ProvenanceRecord {
    pub object: Digest,
    pub source_id: String,
    pub acquired_at: SystemTime,
    pub rights_status: RightsStatus,
    pub rights_evidence: String,
    pub transform_version: String,
    pub reviewer: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PublishReceipt {
    pub manifest: Digest,
    /// False when the manifest was already cataloged (idempotent re-publish).
    pub newly_published: bool,
    pub object_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogManifest {
    pub digest: Digest,
    pub kind: ManifestKind,
    pub format_version: u32,
    pub parents: Vec<Digest>,
    /// (ordinal order) role and object digest.
    pub objects: Vec<(String, Digest)>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct CatalogStatus {
    pub schema_version: u32,
    pub objects: u64,
    pub object_bytes: u64,
    pub manifests: u64,
    pub publications: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct IntegrityReport {
    pub checked: u64,
    pub bytes: u64,
    pub missing: u64,
    pub corrupt: u64,
    pub size_mismatch: u64,
    pub samples: Vec<String>,
}

impl IntegrityReport {
    pub fn is_clean(&self) -> bool {
        self.missing == 0 && self.corrupt == 0 && self.size_mismatch == 0
    }

    fn note(&mut self, what: String) {
        if self.samples.len() < SAMPLE_LIMIT {
            self.samples.push(what);
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct ReconcileReport {
    pub scanned: u64,
    pub orphans: u64,
    pub orphan_bytes: u64,
    /// Unreferenced objects younger than the grace period (likely in flight).
    pub recent_unreferenced: u64,
    pub strays: u64,
    pub samples: Vec<String>,
}

fn parse_digest(s: &str) -> Result<Digest, CatalogError> {
    Digest::parse_hex(s).map_err(|e| bad_row(format!("{s:?}: {e}")))
}

fn hexes(ds: &[Digest]) -> Vec<String> {
    ds.iter().map(Digest::to_hex).collect()
}

fn to_i64(v: u64) -> Result<i64, CatalogError> {
    i64::try_from(v).map_err(|_| bad_row(format!("{v} exceeds bigint")))
}

#[derive(Debug)]
pub struct Catalog {
    client: Client,
    spec: ConnectionSpec,
    connection: tokio::task::JoinHandle<()>,
}

impl Drop for Catalog {
    fn drop(&mut self) {
        self.connection.abort();
    }
}

impl Catalog {
    /// Connects without checking the schema version (used by `migrate`).
    pub async fn connect(spec: &ConnectionSpec) -> Result<Self, CatalogError> {
        let mut config = spec.config().clone();
        config.application_name("noetaryn");
        let (client, connection) = config.connect(NoTls).await?;
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        Ok(Self { client, spec: spec.clone(), connection })
    }

    /// Connects and requires the schema to be exactly at [`LATEST_VERSION`].
    pub async fn open(spec: &ConnectionSpec) -> Result<Self, CatalogError> {
        let catalog = Self::connect(spec).await?;
        let found = catalog.schema_version().await?;
        if found > LATEST_VERSION {
            return Err(CatalogError::SchemaTooNew { database: found, supported: LATEST_VERSION });
        }
        if found < LATEST_VERSION {
            return Err(CatalogError::SchemaOutdated { found, required: LATEST_VERSION });
        }
        Ok(catalog)
    }

    pub fn spec(&self) -> &ConnectionSpec {
        &self.spec
    }

    /// Direct access for administration and tests.
    pub fn client(&self) -> &Client {
        &self.client
    }

    pub(crate) fn client_mut(&mut self) -> &mut Client {
        &mut self.client
    }

    pub async fn migrate(&mut self) -> Result<MigrationReport, CatalogError> {
        migrations::migrate(&mut self.client).await
    }

    pub async fn schema_version(&self) -> Result<u32, CatalogError> {
        migrations::current_version(&self.client).await
    }

    pub async fn status(&self) -> Result<CatalogStatus, CatalogError> {
        let row = self
            .client
            .query_one(
                "SELECT (SELECT count(*) FROM noetaryn.object),
                        (SELECT COALESCE(sum(logical_bytes), 0)::bigint FROM noetaryn.object),
                        (SELECT count(*) FROM noetaryn.manifest),
                        (SELECT count(*) FROM noetaryn.publication_event)",
                &[],
            )
            .await?;
        Ok(CatalogStatus {
            schema_version: self.schema_version().await?,
            objects: row.get::<_, i64>(0) as u64,
            object_bytes: row.get::<_, i64>(1) as u64,
            manifests: row.get::<_, i64>(2) as u64,
            publications: row.get::<_, i64>(3) as u64,
        })
    }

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
        let manifest = Manifest::decode_verified(&encoded.bytes, &encoded.digest)?;
        let digest = encoded.digest;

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
        tokio::task::spawn_blocking(move || -> Result<(), CatalogError> {
            let r = store.put_bytes(&manifest_bytes)?;
            if r.digest != digest {
                return Err(CatalogError::Manifest(noetaryn_store::ManifestError::DigestMismatch { expected: digest, actual: r.digest }));
            }
            verify_objects(store.as_ref(), &refs, verification, jobs)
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
        let keys: Vec<String> = sizes.keys().map(|d| cas.storage_key(d)).collect();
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
        tx.execute(
            "INSERT INTO noetaryn.representation
               (logical_sha256, physical_sha256, encoding, physical_bytes, storage_key, format_version)
             SELECT s, s, 'raw', b, k, 1 FROM unnest($1::text[], $2::bigint[], $3::text[]) AS i(s, b, k)
             ON CONFLICT DO NOTHING",
            &[&shas, &bytes, &keys],
        )
        .await?;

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
        tx.commit().await?;
        Ok(PublishReceipt { manifest: digest, newly_published: true, object_count })
    }

    /// Verifies an object in the store and records it (needed before
    /// provenance can reference it). Idempotent.
    pub async fn register_object(&mut self, cas: Arc<dyn ObjectStore>, digest: Digest) -> Result<u64, CatalogError> {
        let store = Arc::clone(&cas);
        let bytes = tokio::task::spawn_blocking(move || match store.verify(&digest)? {
            VerifyOutcome::Valid { bytes } => Ok(bytes),
            VerifyOutcome::Missing => Err(CatalogError::MissingObject(digest)),
            VerifyOutcome::Corrupt { .. } => Err(CatalogError::CorruptObject(digest)),
        })
        .await??;
        let (hex, b, key) = (digest.to_hex(), to_i64(bytes)?, cas.storage_key(&digest));
        let tx = self.client.transaction().await?;
        tx.execute(
            "INSERT INTO noetaryn.object (sha256, logical_bytes) VALUES ($1, $2) ON CONFLICT (sha256) DO NOTHING",
            &[&hex, &b],
        )
        .await?;
        let recorded: i64 = tx.query_one("SELECT logical_bytes FROM noetaryn.object WHERE sha256 = $1", &[&hex]).await?.get(0);
        if recorded != b {
            return Err(CatalogError::SizeConflict { digest, expected: recorded as u64, actual: bytes });
        }
        tx.execute(
            "INSERT INTO noetaryn.representation
               (logical_sha256, physical_sha256, encoding, physical_bytes, storage_key, format_version)
             VALUES ($1, $1, 'raw', $2, $3, 1) ON CONFLICT DO NOTHING",
            &[&hex, &b, &key],
        )
        .await?;
        tx.commit().await?;
        Ok(bytes)
    }

    /// The first provenance record of `object` from `source_id`, if any.
    pub async fn provenance_id(&mut self, object: &Digest, source_id: &str) -> Result<Option<i64>, CatalogError> {
        let row = self
            .client
            .query_opt(
                "SELECT id FROM noetaryn.provenance WHERE object_sha256 = $1 AND source_id = $2 ORDER BY id LIMIT 1",
                &[&object.to_hex(), &source_id],
            )
            .await?;
        Ok(row.map(|r| r.get(0)))
    }

    pub async fn record_provenance(&mut self, rec: &ProvenanceRecord) -> Result<i64, CatalogError> {
        let row = self
            .client
            .query_one(
                "INSERT INTO noetaryn.provenance
                   (object_sha256, source_id, acquired_at, rights_status, rights_evidence, transform_version, reviewer)
                 VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id",
                &[
                    &rec.object.to_hex(),
                    &rec.source_id,
                    &rec.acquired_at,
                    &rec.rights_status.as_str(),
                    &rec.rights_evidence,
                    &rec.transform_version,
                    &rec.reviewer,
                ],
            )
            .await?;
        Ok(row.get(0))
    }

    /// Appends a rights decision; earlier decisions are kept as history.
    pub async fn decide_rights(
        &mut self,
        provenance_id: i64,
        status: RightsStatus,
        evidence: &str,
        reviewer: &str,
    ) -> Result<i64, CatalogError> {
        let row = self
            .client
            .query_one(
                "INSERT INTO noetaryn.rights_decision (provenance_id, rights_status, rights_evidence, reviewer)
                 VALUES ($1, $2, $3, $4) RETURNING id",
                &[&provenance_id, &status.as_str(), &evidence, &reviewer],
            )
            .await?;
        Ok(row.get(0))
    }

    pub async fn object_admitted(&self, digest: &Digest) -> Result<bool, CatalogError> {
        Ok(self.client.query_one("SELECT noetaryn.object_admitted($1)", &[&digest.to_hex()]).await?.get(0))
    }

    pub async fn manifest(&self, digest: &Digest) -> Result<Option<CatalogManifest>, CatalogError> {
        let hex = digest.to_hex();
        let Some(row) = self
            .client
            .query_opt("SELECT kind, format_version FROM noetaryn.manifest WHERE sha256 = $1", &[&hex])
            .await?
        else {
            return Ok(None);
        };
        let kind: ManifestKind = row.get::<_, &str>(0).parse()?;
        let parents = self
            .client
            .query("SELECT parent_sha256 FROM noetaryn.manifest_parent WHERE child_sha256 = $1 ORDER BY parent_sha256", &[&hex])
            .await?
            .iter()
            .map(|r| parse_digest(r.get(0)))
            .collect::<Result<_, _>>()?;
        let objects = self
            .client
            .query("SELECT role, object_sha256 FROM noetaryn.manifest_object WHERE manifest_sha256 = $1 ORDER BY ordinal", &[&hex])
            .await?
            .iter()
            .map(|r| Ok((r.get::<_, String>(0), parse_digest(r.get(1))?)))
            .collect::<Result<_, CatalogError>>()?;
        Ok(Some(CatalogManifest { digest: *digest, kind, format_version: row.get::<_, i32>(1) as u32, parents, objects }))
    }

    /// Checks that every cataloged object exists in the store with the
    /// recorded size (and, with [`Verification::Full`], the recorded digest).
    /// Streams the object table through a cursor; memory stays bounded.
    pub async fn verify_references(
        &mut self,
        cas: Arc<dyn ObjectStore>,
        verification: Verification,
        jobs: usize,
    ) -> Result<IntegrityReport, CatalogError> {
        let tx = self
            .client
            .build_transaction()
            .isolation_level(IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .await?;
        let report = Arc::new(Mutex::new(IntegrityReport::default()));
        let sink = Arc::clone(&report);
        stream_cataloged_objects(&tx, jobs, move |(digest, expected)| {
            let found = match verification {
                Verification::Full => match cas.verify(&digest)? {
                    VerifyOutcome::Valid { bytes } => Ok(bytes),
                    VerifyOutcome::Missing => Err("missing"),
                    VerifyOutcome::Corrupt { .. } => Err("corrupt"),
                },
                Verification::PresenceAndSize => cas.size(&digest)?.ok_or("missing"),
            };
            let mut r = sink.lock().unwrap_or_else(|e| e.into_inner());
            r.checked += 1;
            match found {
                Ok(b) if b == expected => r.bytes += b,
                Ok(b) => {
                    r.size_mismatch += 1;
                    r.note(format!("{digest}: catalog {expected} bytes, store {b}"));
                }
                Err(kind) => {
                    if kind == "missing" {
                        r.missing += 1
                    } else {
                        r.corrupt += 1
                    }
                    r.note(format!("{digest}: {kind}"));
                }
            }
            Ok(())
        })
        .await?;
        tx.commit().await?;
        let report = report.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Ok(report)
    }

    /// Finds objects in a local store that no catalog record references.
    /// Reports only: nothing is deleted (storage contract v1 reconciles
    /// conservatively). Objects younger than `grace` are counted separately
    /// because they may belong to a publication still in flight.
    pub async fn reconcile(&mut self, cas: Arc<LocalCas>, grace: Duration) -> Result<ReconcileReport, CatalogError> {
        let (send, mut recv) = tokio::sync::mpsc::channel::<Vec<(Digest, u64, SystemTime)>>(4);
        let scanner = tokio::task::spawn_blocking(move || -> Result<u64, CatalogError> {
            let mut strays = 0u64;
            let mut batch = Vec::with_capacity(FETCH_ROWS);
            let gone = || CasError::Io {
                op: "reconcile",
                path: cas.root().to_path_buf(),
                source: std::io::Error::other("catalog side stopped"),
            };
            cas.scan(|entry| {
                match entry {
                    ScanEntry::Object { digest, bytes, modified } => {
                        batch.push((digest, bytes, modified));
                        if batch.len() == FETCH_ROWS {
                            send.blocking_send(std::mem::take(&mut batch)).map_err(|_| gone())?;
                        }
                    }
                    ScanEntry::Stray(_) => strays += 1,
                }
                Ok(())
            })?;
            if !batch.is_empty() {
                send.blocking_send(batch).map_err(|_| gone())?;
            }
            Ok(strays)
        });
        let mut report = ReconcileReport::default();
        let now = SystemTime::now();
        while let Some(batch) = recv.recv().await {
            report.scanned += batch.len() as u64;
            let shas: Vec<String> = batch.iter().map(|(d, _, _)| d.to_hex()).collect();
            let rows = self
                .client
                .query(
                    "SELECT u.i FROM unnest($1::text[]) WITH ORDINALITY AS u(sha, i)
                     WHERE NOT EXISTS (SELECT 1 FROM noetaryn.object o WHERE o.sha256 = u.sha)",
                    &[&shas],
                )
                .await?;
            for row in rows {
                let (digest, bytes, modified) = batch[(row.get::<_, i64>(0) - 1) as usize];
                let age = now.duration_since(modified).unwrap_or_default();
                if age >= grace {
                    report.orphans += 1;
                    report.orphan_bytes += bytes;
                    if report.samples.len() < SAMPLE_LIMIT {
                        report.samples.push(digest.to_hex());
                    }
                } else {
                    report.recent_unreferenced += 1;
                }
            }
        }
        report.strays = scanner.await??;
        Ok(report)
    }
}

fn verify_objects(
    cas: &dyn ObjectStore,
    refs: &[(Digest, u64)],
    verification: Verification,
    jobs: usize,
) -> Result<(), CatalogError> {
    run_pool(
        jobs,
        |emit| {
            for r in refs {
                if !emit(*r) {
                    break;
                }
            }
            Ok(())
        },
        |(digest, expected)| {
            let actual = match verification {
                Verification::Full => match cas.verify(&digest)? {
                    VerifyOutcome::Valid { bytes } => bytes,
                    VerifyOutcome::Missing => return Err(CatalogError::MissingObject(digest)),
                    VerifyOutcome::Corrupt { .. } => return Err(CatalogError::CorruptObject(digest)),
                },
                Verification::PresenceAndSize => cas.size(&digest)?.ok_or(CatalogError::MissingObject(digest))?,
            };
            if actual != expected {
                return Err(CatalogError::SizeConflict { digest, expected, actual });
            }
            Ok(())
        },
    )
}

/// Streams `(digest, logical_bytes)` of every cataloged object, as seen by
/// `tx`'s snapshot, through a server-side cursor into `jobs` blocking workers.
/// Memory stays bounded by the fetch size, whatever the catalog size.
pub(crate) async fn stream_cataloged_objects<W>(
    tx: &tokio_postgres::Transaction<'_>,
    jobs: usize,
    work: W,
) -> Result<(), CatalogError>
where
    W: Fn((Digest, u64)) -> Result<(), CatalogError> + Send + Sync + 'static,
{
    tx.batch_execute("DECLARE noetaryn_objects NO SCROLL CURSOR FOR SELECT sha256, logical_bytes FROM noetaryn.object")
        .await?;
    let (send, mut recv) = tokio::sync::mpsc::channel::<Vec<(Digest, u64)>>(4);
    let worker = tokio::task::spawn_blocking(move || {
        run_pool(
            jobs,
            |emit| {
                while let Some(batch) = recv.blocking_recv() {
                    for item in batch {
                        if !emit(item) {
                            return Ok(());
                        }
                    }
                }
                Ok(())
            },
            work,
        )
    });
    let fetch = format!("FETCH FORWARD {FETCH_ROWS} FROM noetaryn_objects");
    loop {
        let rows = tx.query(fetch.as_str(), &[]).await?;
        if rows.is_empty() {
            break;
        }
        let batch = rows
            .iter()
            .map(|r| Ok((parse_digest(r.get(0))?, r.get::<_, i64>(1) as u64)))
            .collect::<Result<Vec<_>, CatalogError>>()?;
        if send.send(batch).await.is_err() {
            break; // a worker failed; its error is returned below
        }
    }
    drop(send);
    worker.await??;
    tx.batch_execute("CLOSE noetaryn_objects").await?;
    Ok(())
}
