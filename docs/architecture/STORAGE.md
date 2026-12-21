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
| Neural artifacts | Safetensors shards + manifest | tensor name, dtype, shape, shard digest; optimizer/RNG state typed and versioned separately |
| Operational DB | PostgreSQL | migrations, role separation, WAL, consistent backup, restore drills |

Local CAS paths are `objects/sha256/<first2>/<next2>/<64hex>` for raw bytes and `objects/sha256-zstd/<first2>/<next2>/<64hex>` for Zstandard bytes. Both paths use the logical digest; the catalog records the physical digest and size of each stored representation. Never trust arbitrary input paths or symlinks. Stage a file on the destination filesystem; stream and hash it, fsync file, atomically publish without replacement, fsync directory; validate any existing object's digest. Commit catalog references only after verified durable object publication. Filesystem and DB are not a single atomic transaction: a failed catalog transaction leaves an orphan; reconcile conservatively after a grace period, never delete referenced objects. Readers pin a committed manifest. Verify before use; corrupt objects are quarantined, not overwritten silently.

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
| Conservative reconciliation | `Catalog::reconcile` reports, never deletes; grace period | reconcile test |
| Consistent backup and restore | `pg_dump --snapshot` + verified physical representation copy; empty-target restore | backup/restore round-trip test, real-catalog drill |
| Bounded RAM | streaming I/O, bounded worker queues, server-side cursors | E001 per-phase peak RSS |

Not yet implemented: columnar (Parquet) object lists, multi-host backends and cross-host replication, TLS for remote catalogs, tombstones for legal deletion. Token-shard and Safetensors writers were implemented in G1. Each will extend this contract without changing object or manifest identities.

Operator CLI: `noetaryn-store` (`cas`, `manifest`, `catalog`, `bench`). `cas put --zstd` requests compressed storage. `catalog admitted DIGEST` checks the current rights of a published data manifest and every data-manifest ancestor and segment leaf. It reads the catalog connection from `--pg`, then `$NOETARYN_PG`, then `NOETARYN_PG` in `./.env`. Exit status 3 means an integrity problem was found.

## Episodic records

Catalog migration 0003 adds the `episode` manifest kind, append-only approval and revocation records and the current access view. The episode publication transaction binds a verified conversation and its summary to the recorded checkpoint manifest. Approval is purpose-specific and does not grant training admission. The approved access interval and historical revocation remain authoritative in PostgreSQL; immutable object bytes remain in the CAS. See [B3](../phases/B3.md) for the operator contract and fixture coverage.

Catalog migration 0004 adds the `semantic` manifest kind. One canonical statement object and its source and revision parent manifests are committed with the explicit human review and retention decision. Concept and scope digests support indexed metadata lookup, while statement text stays in the CAS. The unique predecessor constraint binds one successor to each explicit revision and enforces matching scopes. Current access depends on the claim's own retention and revocation, and the eligibility of all named source references. Semantic admission confers no training rights. Migration 0005 adds the `procedure` manifest kind for ordered, reviewed task-solving records with canonical instruction bytes, task and scope identities, immutable approval, named source references and optional same-scope revisions. It shares source-eligibility and CAS verification with semantic admission. Its append-only tables preserve history and enforce a unique revision successor. Neither procedural nor semantic memory admission grants training rights or execution authority. These migrations preserve existing object, manifest and publication identities. The live private catalog remains at schema 3 pending its separately controlled upgrade.
