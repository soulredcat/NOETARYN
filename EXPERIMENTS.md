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

## E002 — G1 from-scratch baselines (protocol g1-prereg-1, amendment 1)
Purpose: test whether a small decoder-only transformer trained from random initialization on locally generated English and reasoning data beats count-based and trivial baselines. Hypotheses and decision rules were registered in docs/G1.md before training. Raw reports, checkpoints and data are private (ADR-017); machine specifications are private (ADR-020).

Setup:
- Model: 842,624 parameters (4 layers, width 128, 4 heads, context 128, byte tokenizer).
- Training: 4,000 AdamW steps of 32 sequences, 16.4M tokens per run.
- Runs: seeds 1–3 and a control trained on label-shuffled reasoning answers. Baselines are Witten-Bell n-grams of order 3 and 6, the majority answer and a random-initialization model.
- Backend: the CUDA backend at commit 2c2e7e2 with cuBLAS 12.8.4 (amendment 1; docs/ACCELERATION.md). Evaluation used the candidate-side harness on the private exam.

Run: `tools/g1_protocol.sh PRIVATE_ROOT`, then `noetaryn-learn verdict` and `tools/g1_publish.sh PRIVATE_ROOT`.

Results (rates in %, Wilson 95% intervals in brackets):

| Metric | seed 1 | seed 2 | seed 3 | shuffled control | n-gram 3 | n-gram 6 | random init | majority |
|---|---|---|---|---|---|---|---|---|
| English test bits/byte | 0.770 | 0.769 | 0.771 | 0.769 | 1.709 | 0.930 | 8.099 | – |
| Agreement, simple | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 49.8 [46.7, 52.9] | 52.8 [49.7, 55.9] | 51.1 [48.0, 54.2] | – |
| Agreement, prepositional attractor | 100.0 [99.6, 100.0] | 99.8 [99.3, 99.9] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 48.2 [45.1, 51.3] | 44.3 [41.2, 47.4] | 47.6 [44.5, 50.7] | – |
| Agreement, relative-clause attractor | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 47.9 [44.8, 51.0] | 54.8 [51.7, 57.9] | 47.1 [44.0, 50.2] | – |
| Reasoning IID, reverse | 99.8 [99.3, 99.9] | 98.9 [98.0, 99.4] | 99.6 [99.0, 99.8] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] |
| Reasoning IID, add | 0.1 [0.0, 0.6] | 0.4 [0.2, 1.0] | 0.4 [0.2, 1.0] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.2 [0.1, 0.7] |
| Reasoning IID, chain | 18.8 [16.5, 21.3] | 17.2 [15.0, 19.7] | 18.1 [15.8, 20.6] | 9.7 [8.0, 11.7] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 10.7 [8.9, 12.8] |
| Reasoning OOD, reverse (exploratory) | 61.8 [57.5, 66.0] | 31.2 [27.3, 35.4] | 34.0 [30.0, 38.3] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| Reasoning OOD, add (exploratory) | 0.0 [0.0, 0.8] | 0.2 [0.0, 1.1] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| Reasoning OOD, chain (exploratory) | 18.8 [15.6, 22.5] | 13.8 [11.1, 17.1] | 17.2 [14.1, 20.8] | 10.4 [8.0, 13.4] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 11.2 [8.7, 14.3] |

Verdict (applied mechanically by `noetaryn-learn verdict`):
- **H1 accepted.** Every seed beats the best n-gram on English test bits per byte: 0.770, 0.770 and 0.771 against 0.930.
- **H2 accepted.** On both attractor conditions, 3 of 3 seeds have Wilson lower bounds above the order-6 n-gram's upper bound.
- **H3 rejected.** `reverse` and `chain` pass on 3 of 3 seeds. `add` fails on 0 of 3: exact match of 0.1–0.4%, indistinguishable from the 0.2% majority baseline.
- **Control valid.** The shuffled control stays within 1 percentage point of the majority baseline on every family.

Resources:
- Per training run: 40.7–43.6 s wall, 376,000–402,000 tokens/s including periodic CPU validation scoring, 8.77e13 approximate training FLOPs, peak host RSS 609 MiB.
- Evaluation: 6–8 s per model.
- Whole protocol: 3 min 41 s wall, against a registered budget of 12 hours and 8 GiB RSS.

Interpretation and limitations:
- The neural model learns the synthetic English far better than count-based models and resolves number agreement across attractors that defeat the order-6 n-gram. The agreement items are at ceiling for every trained model, including the shuffled control, which saw the same English. The test therefore separates neural models from n-grams but does not rank neural models.
- Multi-digit addition is not learned. Answers are written most-significant digit first, so the model must emit the leading digit before any carry is computed. Addition is also only a third of a small reasoning mix. Reversed-digit answers, more data and a larger model are candidate changes for a new registered protocol; G1 itself is not changed after the fact.
- `chain` exceeds the baselines by about 7–8 points only, and OOD `reverse` varies strongly across seeds (31–62%). Both are reported as measured.
- The grammar is small (32 nouns, 20 adjectives, 20 verbs) and all data is synthetic. The evaluation is candidate-side, not independent; G2 requires an independent evaluator.

Failures and deviations:
- The first execution trained seeds 1–3 on the CPU trainer and was stopped externally during the control run.
- Before any exam scoring, the CPU trainer was replaced by the validated CUDA backend (ADR-022, amendment 1), and all four runs were retrained on it. The CPU seeds are kept privately as a cross-check: validation bits per byte 0.771, 0.770 and 0.769, against 0.769, 0.769 and 0.769 on the GPU.

Lineage:
- The PostgreSQL catalog records dataset, tokens, experiment, checkpoint and evaluation manifests per run, plus the baselines.
- Dataset manifest `0822eb16…`, token manifest `b081d5ab…`.
- Dataset objects carry approved rights records (locally generated, no third-party content).
- Publication is idempotent: a repeated run adds no records.

