# Experiment log

## E000 — synthetic affine harness
Hypothesis: a deterministic exact affine learner should recover a simple generated rule from distinct examples and retain earlier fitted tasks. Constant baseline and inconsistent input rejection provide controls. The generator is visible; this is a smoke fixture, not a blind exam or proof of generalization beyond the affine family.

Run: `python3 -m noetaryn smoke --out artifacts/smoke.json`.
Evidence: report includes seed, counts, candidate and control results, retention result and digest. See packaging report for observed execution. No neural training or internet retrieval occurred.

## E001 — durable storage benchmark (G0-D)
Purpose: measure throughput, worker scaling and peak memory of the Rust content-addressed store and the PostgreSQL catalog on the development machine, and find the bottleneck before G1. Machine specifications and raw outputs are private (ADR-020); results only are reported here.

Method: `noetaryn-store bench --dir <private scratch> --jobs 16,8,4,2,1 --catalog-objects 10000,100000` (release build). Deterministic synthetic data. Hash phase in memory (256 MiB buffer). Ingest and cold verification of 2 GiB as 64 MiB objects per worker count, page cache dropped before verification. Catalog phase on a durable ephemeral native PostgreSQL 18 cluster with 4 KiB objects: ingest, segmented manifest tree, publication, reference verification (presence/size and full re-hash), reconciliation, backup and restore into an empty cluster. Peak RSS is reset per phase.

Runs: run 2 (2026-12-17) is the result of record. Run 1, earlier the same day, overlapped with builds and tests and is preliminary; its catalog ingest, backup and restore rates agree with run 2 within 10%, while publication and full verification differed by up to 35% under the extra load. The machine is shared with other workloads, which adds noise to the large-object ingest numbers.

| Phase | Result (run 2) |
|---|---|
| SHA-256, one thread / all threads | 2,182 MiB/s / 21,038 MiB/s |
| Ingest, 64 MiB objects, jobs 1 / 2 / 4 / 8 / 16 | 42 / 62 / 64 / 182 / 52 MiB/s |
| Cold verification, jobs 1–16 | 518–544 MiB/s |
| Catalog, 10,000 × 4 KiB: ingest / backup / restore | 291 / 303 / 273 objects/s |
| Catalog, 100,000 × 4 KiB: ingest / backup / restore | 360 / 271 / 262 objects/s |
| Manifest tree build, 100,000 entries (2 segments) | 0.46 s |
| Publication of the tree, 100,000 references | 17.4 s (5,733 references/s) |
| Reference verification, presence and size / full re-hash | ~1,050,000 / 5,491 references/s |
| Reconciliation, 100,000 objects | 0.79 s |
| Catalog database size | 1,437 bytes per object at 100,000 objects |
| Peak RSS per phase | ≤ 286 MiB (catalog phases), 274 MiB (hash phase, dominated by its buffer) |

Interpretation:
- Hashing is about 40 times faster than the storage path; the store is storage-bound, not CPU-bound. Cold verification saturates the device at every worker count.
- Durable large-object ingest is bounded by synchronous writes and is noisy on a shared machine. Durable small-object ingest costs one fsync per object (~300 objects/s), and backup and restore copy objects at the same rate.
- Catalog-only work is fast: publishing and verifying references is far below one second per 10,000 objects except full re-hashing, which is bounded by small random reads.

Consequences:
1. Small items are never stored one object per document: documents are packed into token shards and large data files (already the design; G1 uses shards).
2. Group commit for many small objects (batched durability barriers) is an open engineering item (ISSUES.md).
3. The 1,000,000-object catalog run was not executed: at the measured ~300 objects/s, ingest, backup and restore would each take about an hour. This is a projection, not a measurement.
