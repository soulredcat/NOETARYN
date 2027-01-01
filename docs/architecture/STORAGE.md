# Permanent storage and database architecture (contract v1)

The production data path uses immutable content-addressed objects plus a transactional PostgreSQL catalog. Local POSIX storage is the first backend behind a stable `ObjectStore` interface; future local cluster backends preserve IDs and manifest semantics. No temporary SQLite catalog, monolithic JSON corpus or ad hoc checkpoint format. Test fixtures may be in memory but must never be treated as durable stores.

## Layering and invariants
| Layer | Choice | Invariant |
|---|---|---|
| Raw data | CAS objects | SHA-256 of logical uncompressed bytes; immutable |
| Object encoding | raw or Zstandard | store physical digest, encoding, logical size, format version separately |
| Dataset metadata | PostgreSQL | versioned manifests, provenance, rights, split, lineage, transactional publication |
| Analytical corpus | Parquet/Arrow | schema version; stable field meanings; DuckDB read-only analytics, not concurrent catalog |
| Dedup index | Rust streaming exact hash + MinHash-LSH candidate index | exact verification; independently validate near-duplicate precision/recall; no silent deletion |
| Token shards | fixed versioned binary little-endian u16/u32 | tokenizer digest, dtype, token count, bounds, document offsets; mmap immutable shards |
| Knowledge tree | `noetaryn.tree/1`: canonical JSON Lines in CAS, the leading `tree` leaves of a token manifest | pre-order nodes with facet paths; own and subtree counts of shards, documents, tokens and bytes; each subtree owns a contiguous range of shards; no depth or breadth limit |
| Neural artifacts | Safetensors shards + manifest | tensor name, dtype, shape, shard digest; optimizer/RNG state typed and versioned separately |
| Operational DB | PostgreSQL | migrations, role separation, WAL, consistent backup, restore drills |

Local CAS paths are `objects/sha256/<first2>/<next2>/<64hex>` for raw bytes and `objects/sha256-zstd/<first2>/<next2>/<64hex>` for Zstandard bytes; `objects/erased-sha256/<first2>/<next2>/<64hex>` holds empty markers of legally erased objects. Both paths use the logical digest; the catalog records the physical digest and size of each stored representation. Never trust arbitrary input paths or symlinks. Stage a file on the destination filesystem; stream and hash it, fsync file, atomically publish without replacement, fsync directory; validate any existing object's digest. Commit catalog references only after verified durable object publication. Filesystem and DB are not a single atomic transaction: a failed catalog transaction leaves an orphan; reconcile conservatively after a grace period, never delete referenced objects. Readers pin a committed manifest. Verify before use; corrupt objects are quarantined, not overwritten silently.

The Zstandard representation (format version 1) uses independent frames of up to 4 MiB at compression level 3, with content sizes and frame checksums. Frames are compressed in parallel and written in order, followed by the standard seekable-format table. Reads validate each frame against the table and hash the uncompressed bytes. A standard Zstandard decoder can read the same object. Raw representations are preferred for reads and are required for memory mapping. A Zstandard put deduplicates against existing verified raw bytes; a raw put can add a raw representation of compressed bytes. Stores predating compression acquire the alternate tree on first use. Backups and restores transfer each cataloged physical representation byte for byte, verifying physical and logical identities.

Manifest canonical encoding must be explicitly versioned (canonical JSON for small manifests, columnar object lists for large datasets); hash exact stored bytes, do not rely on arbitrary JSON serialization. Record parent digests, rights, transformation version, tokenizer and split identities. For dedup, cluster before splitting, preserve provenance links, distinguish retrieval data from training. Record exclusions and tombstones; legal deletions may restrict reproducibility and must propagate through backups under approved policy.

## Scale and durability
Use bounded queues and streaming I/O, external sort/merge, partitioned indices and batch inserts; avoid holding entire corpus or vocabulary in RAM. Partition PostgreSQL only after measured access patterns justify it. Store large bodies outside PostgreSQL. Prefer SSD/NVMe hot cache, capacity HDD/cold tier where available; independent replicas and verified backups, not RAID alone. No assumption that these devices exist. Use versioned immutable snapshots, explicit retention, transactional references and conservative garbage collection. Cross-host copies verify physical and logical digests before catalog publication. Backup DB and objects at a consistent manifest boundary; test recovery with a missing/corrupt shard and interrupted publication. Never use destructive migrations; forward-compatible readers and dual-read migrations where necessary.

## Acceptance G0-D
Test streaming round-trip, exact dedup, manifest identity, concurrent publish, crash windows, reference integrity, migration from prior schema, backup/restore, path rejection, corruption detection, bounded RAM and incremental append without rebuilding old snapshots. Benchmark increasing corpus sizes and report actual peak RSS, bytes/s, CPU and disk I/O. SQL in db/migrations is an initial schema contract: validate with real PostgreSQL before marking integrated. Target scale is measured over time; no claim of PB readiness or zero future migration.

## Implementation status (G0-D)
Implemented in Rust and tested against real PostgreSQL 18 (see PROGRESS.md and EXPERIMENTS.md E001 for measured results):

| Contract item | Implementation | Evidence |
|---|---|---|
| CAS layout, SHA-256 identity, immutability | `noetaryn_store::LocalCas` (raw and Zstandard encodings) | `crates/noetaryn-store/tests/cas.rs`, `tests/zstd.rs` |
| Stage, stream-hash, fsync, atomic no-replace publish, directory fsync | `renameat2(RENAME_NOREPLACE)`, link+unlink fallback; pipelined hash/write threads | `tests/crash.rs` (three crash windows) |
| Symlink and path rejection | `O_NOFOLLOW`, regular-file check, strict 64-hex digests | `tests/cas.rs`, digest unit tests |
| Corruption detection and quarantine | verifying readers, `verify`, parallel `fsck` | `tests/cas.rs`, catalog `verify_references` tests |
| Canonical manifest identity | RFC 8785 subset, golden digest | `src/manifest.rs`, `src/canonical.rs` tests |
| Large object lists | hierarchical segment manifests (65,536 entries per document) | `tests/manifest_scale.rs` (200,000 entries), catalog segmented-tree tests |
| Transactional publication after verified durability | `Catalog::publish`/`publish_tree`; failure leaves only orphans | `crates/noetaryn-catalog/tests/catalog.rs` |
| Concurrent publication | sorted-digest batch inserts, `ON CONFLICT`, unique audit row | concurrent same-manifest and overlapping-object tests |
| Migration from the prior schema | forward-only pinned migrations, advisory lock | v1→v3 and v2→v3 upgrade tests with data |
| Append-only records, acyclic lineage, rights admission | database triggers and `object_admitted` (migration 0002) | catalog tests |
| Conservative reconciliation | `Catalog::reconcile` reports orphans, never deletes them; grace period; finishes interrupted legal erasures | reconcile and tombstone tests |
| Consistent backup and restore | `pg_dump --snapshot` + verified physical representation copy, tombstoned objects excluded; empty-target restore with forward migration | backup/restore round-trip test, real-catalog drill |
| Memory admission decisions | migration 0007, `Catalog::register_semantic` under the knowledge admission engine | `crates/noetaryn-catalog/tests/catalog/semantic.rs` |
| Tombstones for legal deletion | migration 0006, `Catalog::tombstone`, `ObjectStore::erase`, `backup::propagate_erasures` | `crates/noetaryn-catalog/tests/catalog/tombstones.rs`, `crates/noetaryn-store/tests/erase.rs` |
| Bounded RAM | streaming I/O, bounded worker queues, server-side cursors | E001 per-phase peak RSS |

Not yet implemented: columnar (Parquet) object lists, multi-host backends and cross-host replication, TLS for remote catalogs. Token-shard and Safetensors writers were implemented in G1. Each will extend this contract without changing object or manifest identities.

Operator CLI: `noetaryn-store` (`cas`, `manifest`, `catalog`, `bench`). `cas put --zstd` requests compressed storage. `catalog tombstone --reason TEXT --by NAME DIGEST...` records legal deletions and erases the objects; `catalog propagate-erasures BACKUP` carries the catalog's legal deletions into an existing backup. `catalog admitted DIGEST` checks the current rights of a published data manifest and every data-manifest ancestor and segment leaf. It reads the catalog connection from `--pg`, then `$NOETARYN_PG`, then `NOETARYN_PG` in `./.env`. Exit status 3 means an integrity problem was found.

## Episodic records

Catalog migration 0003 adds the `episode` manifest kind, append-only approval and revocation records and the current access view. The episode publication transaction binds a verified conversation and its summary to the recorded checkpoint manifest. Approval is purpose-specific and does not grant training admission. The approved access interval and historical revocation remain authoritative in PostgreSQL; immutable object bytes remain in the CAS. See [B3](../phases/B3.md) for the operator contract and fixture coverage.

Catalog migration 0004 adds the `semantic` manifest kind. One canonical statement object and its source and revision parent manifests are committed with the explicit human review and retention decision. Concept and scope digests support indexed metadata lookup, while statement text stays in the CAS. The unique predecessor constraint binds one successor to each explicit revision and enforces matching scopes. Current access depends on the claim's own retention and revocation, and the eligibility of all named source references. Semantic admission confers no training rights. Migration 0005 adds the `procedure` manifest kind for ordered, reviewed task-solving records with canonical instruction bytes, task and scope identities, immutable approval, named source references and optional same-scope revisions. It shares source-eligibility and CAS verification with semantic admission. Its append-only tables preserve history and enforce a unique revision successor. Neither procedural nor semantic memory admission grants training rights or execution authority. These migrations preserve existing object, manifest and publication identities. The live private catalog remains at schema 3 pending its separately controlled upgrade.

## Tombstones for legal deletion

Catalog migration 0006 adds the append-only `tombstone` table. A tombstone names an object, the withdrawn rights record it rests on, who decided it and why. The database accepts it only when the object has a withdrawn rights record and none of its sources is still approved, in quarantine or undecided (SQLSTATE NTT01). From then on it refuses every new provenance record, representation and manifest entry of the object, and every rights decision other than withdrawn or rejected (NTT02); training admission excludes it explicitly. Objects, manifests, provenance and rights history are kept, so the deletion is auditable, but whatever referenced the object may no longer be reproducible.

`Catalog::tombstone` records a batch of tombstones in one transaction. A share lock on the intake and publication tables waits for transactions in flight and holds back new ones until the decision commits. Only then does `ObjectStore::erase` remove each object. The local store first writes a durable marker under `objects/erased-sha256`, then unlinks the raw and Zstandard copies and any quarantined copy, and syncs each directory. From the marker on, reads and new copies of the object fail with `CasError::Erased`. Publication checks the marker before and after its rename, so a copy racing an erasure is removed. `Catalog::reconcile` erases leftover copies of tombstoned objects, which finishes an erasure interrupted between the decision and the unlinks. `verify_references` counts tombstoned objects separately and reports any copy that remains.

Backups never copy tombstoned objects. `backup::propagate_erasures` merges the catalog's tombstones into the backup's `ERASURES.jsonl`: a header, then one canonical JSON record per deletion in strictly increasing digest order. The list is replaced atomically before the backup's copies are erased, so the obligation is durable first. A restore migrates the restored catalog forward and applies the list before copying any object. For a deletion the dump did not know, it withdraws the object's remaining sources (adding a withdrawn source record when none exists), then writes the tombstone with its original decision; those objects are not restored. A backup taken before a deletion and never propagated still holds the bytes, so propagation must reach every backup.
