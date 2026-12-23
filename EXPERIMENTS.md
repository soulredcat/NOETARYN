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
Purpose: test whether a small decoder-only transformer trained from random initialization on locally generated English and reasoning data beats count-based and trivial baselines. Hypotheses and decision rules were registered in docs/experiments/G1.md before training. Raw reports, checkpoints and data are private (ADR-017); machine specifications are private (ADR-020).

Setup:
- Model: 842,624 parameters (4 layers, width 128, 4 heads, context 128, byte tokenizer).
- Training: 4,000 AdamW steps of 32 sequences, 16.4M tokens per run.
- Runs: seeds 1–3 and a control trained on label-shuffled reasoning answers. Baselines are Witten-Bell n-grams of order 3 and 6, the majority answer and a random-initialization model.
- Backend: the CUDA backend at commit 2c2e7e2 with cuBLAS 12.8.4 (amendment 1; docs/architecture/ACCELERATION.md). Evaluation used the candidate-side harness on the private exam.

Run: `tools/experiments/g1/protocol.sh PRIVATE_ROOT`, then `noetaryn-learn verdict` and `tools/experiments/g1/publish.sh PRIVATE_ROOT`.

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

## E003 — G1b scaled model with least-significant-digit-first addition (protocol g1b-prereg-1, amendment 1)
Purpose: test whether the G1 reasoning failure (multi-digit addition) disappears when three things change together: addition answers are written least-significant digit first, the model is scaled to the GPU memory free for training, and the data grows. The pre-registration (docs/experiments/G1B.md, commit a45089c) was written before any G1b data existed. The G1 decision rules were applied unchanged. Raw reports, checkpoints and data are private (ADR-017); machine specifications are private (ADR-020).

Setup:
- Model: 10,795,392 parameters (6 layers, width 384, 6 heads, MLP 1,536, context 128, byte tokenizer), 12.8 times G1.
- Training: 8,000 AdamW steps of 128 sequences, 131M tokens per run; peak learning rate 6e-4, cosine decay to 6e-5.
- Data: 60 MB of English and 200,000 training examples per reasoning family, from fresh private seeds; addition answers least-significant digit first (`add:73+63=` → `631`). The split audit reported zero collisions.
- Runs: seeds 1–3 and a label-shuffled control. Baselines as in G1.
- Backend: CUDA backend with cuBLAS 13.2.1, training commit a45089c, GPU engine memory 3.53 GB per run.
- Evaluation: candidate-side harness on the private G1b exam.

Run: `tools/experiments/g1b/protocol.sh PRIVATE_ROOT`, then `noetaryn-learn verdict --protocol g1b-prereg-1` and `tools/experiments/g1/publish.sh PRIVATE_ROOT g1b g1b-prereg-1`.

Results (rates in %, Wilson 95% intervals in brackets; OOD rows are exploratory):

| Metric | seed 1 | seed 2 | seed 3 | shuffled control | n-gram 3 | n-gram 6 | random init | majority |
|---|---|---|---|---|---|---|---|---|
| English test bits/byte | 0.762 | 0.762 | 0.762 | 0.762 | 1.697 | 0.927 | 8.150 | – |
| Agreement, simple | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 50.8 [47.7, 53.9] | 54.0 [50.9, 57.1] | 54.9 [51.8, 58.0] | – |
| Agreement, prepositional attractor | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 51.4 [48.3, 54.5] | 46.4 [43.3, 49.5] | 52.7 [49.6, 55.8] | – |
| Agreement, relative-clause attractor | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 50.7 [47.6, 53.8] | 52.9 [49.8, 56.0] | 49.7 [46.6, 52.8] | – |
| Reasoning IID, reverse | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 99.9 [99.4, 100.0] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] |
| Reasoning IID, add | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.1 [0.0, 0.6] |
| Reasoning IID, chain | 55.8 [52.7, 58.9] | 54.4 [51.3, 57.5] | 52.8 [49.7, 55.9] | 10.5 [8.7, 12.6] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.4] | 9.8 [8.1, 11.8] |
| Reasoning OOD, reverse (9–10 letters) | 63.4 [59.1, 67.5] | 70.2 [66.0, 74.0] | 44.8 [40.5, 49.2] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| Reasoning OOD, add (4 digits) | 0.0 [0.0, 0.8] | 0.2 [0.0, 1.1] | 0.6 [0.2, 1.7] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| Reasoning OOD, chain (4 hops) | 57.0 [52.6, 61.3] | 56.8 [52.4, 61.1] | 51.4 [47.0, 55.8] | 11.0 [8.5, 14.0] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 10.4 [8.0, 13.4] |

Verdict (applied mechanically by `noetaryn-learn verdict`):
- **H1 accepted.** English test bits per byte: 0.762 for every seed, against 0.927 for the best n-gram.
- **H2 accepted.** 3 of 3 seeds pass on both attractor conditions.
- **H3 accepted.** All three families pass on 3 of 3 seeds:
  - `reverse`: 99.9–100%;
  - `add`: 100%, against 0.1–0.4% in G1;
  - `chain`: 52.8–55.8%, against a majority baseline of 9.8% and a control of 10.5%.
- **Control valid.** The control is within 1 percentage point of the majority baseline on every family.

Comparison with G1 (E002), descriptive only (the exam sets differ):

| Family | G1 IID | G1b IID | G1 OOD | G1b OOD |
|---|---|---|---|---|
| reverse | 98.9–99.8% | 99.9–100% | 31.2–61.8% | 44.8–70.2% |
| add | 0.1–0.4% | 100% | 0–0.2% | 0–0.6% |
| chain | 17.2–18.8% | 52.8–55.8% | 13.8–18.8% | 51.4–57.0% |

Resources:
- Per training run: 1,285–1,313 s wall, 99,900–102,000 tokens/s including periodic CPU validation scoring, 8.68e15 approximate training FLOPs, peak host RSS 1.61 GB.
- Evaluation: 87–110 s per trained model; 289 s for the random-initialization model, which generates up to the answer limit on every item.
- Whole protocol: 1 h 38 min wall, peak RSS 1.58 GB, against a registered budget of 6 hours and 8 GiB.

Interpretation and limitations:
- Writing addition answers least-significant digit first, together with scale and more data, turns a family G1 could not learn into exact in-distribution performance. G1b cannot say which of the three changes is responsible; an ablation is needed.
- Addition does not generalize to 4-digit operands (at most 0.6%). The model learned the digit positions of 1–3-digit operands, not a length-independent procedure.
- Chain lookup improves in distribution and holds its level on 4 hops (51–57%), but stays far from exact. OOD `reverse` varies across seeds (45–70%).
- Agreement remains at ceiling for every trained model, including the control.
- All data is synthetic, the grammar is small, and the evaluation is candidate-side. The researcher holds the exam seeds, so G1b is not independent evidence.

Failures and deviations:
- Amendment 1: the first execution ran on cuBLAS 12.8.4 and was stopped at step 1,200 of seed 1 when the system cuBLAS 13.2.1 was installed. It is kept privately as aborted, and the protocol restarted from step 0. No exam item had been scored.
- The verdict command recorded the G1 protocol name for any protocol. It now takes `--protocol`, and the G1b verdict records `g1b-prereg-1`.

Lineage:
- Dataset manifest `6f3dd1b5…`, token manifest `70df21cd…`, baselines `af3f3a8c…`.
- Evaluations: seed 1 `22237014…`, seed 2 `77806258…`, seed 3 `d6a362ac…`, control `110e768f…`.
- Experiment manifests record source revision a45089c, the commit the runs were trained with.

## E004 — R1 lookup traces for chain reasoning (protocol r1), stopped before its decision
Purpose: test whether writing the lookup path before the value (`?b=` → `c,a,7`) improves chain reasoning and generalizes to more hops than were trained. The question, candidates, exam and rules are pre-registered in docs/experiments/R1.md (commit 6b29752), and the decision belongs to the independent evaluator.

Status: **stopped by the owner and recorded as failed; no hypothesis was decided** (docs/experiments/R1.md amendment A2).
- **R1 training.** Seeds 1 and 2 completed 8,000 steps; their final English validation bits per byte were 0.760 for both. Seed 3 was stopped at step 500, and the control was not started.
- **Evaluator.** The installed evaluator (binary `c23a6022…`, built from 6b29752) did the following:
  - declared the protocol (`d179dd95…`);
  - excluded the G1, G1b, R1 and R1-control training shards by semantic key;
  - sealed a 9,000-item exam (`53b7b1ec…`): 3,000 IID, 1,500 OOD 1 and 1,500 OOD 2 reasoning items, plus 1,000 English documents and 3,000 agreement pairs;
  - scored the six frozen G1 and G1b candidates.
- **Not scored.** No R1 candidate was scored, and no decision was issued.
- **Signed statements.** The 12 signed statements are in `contracts/evaluation/statements/r1.jsonl`. All of them verify against the evaluator's published key:
  `noetaryn-evaluator verify --allowed-signers contracts/evaluator/allowed_signers contracts/evaluation/statements/r1.jsonl`.

Independent results for the frozen candidates. These are exploratory under the protocol; the rates are percentages with Wilson 95% intervals in brackets.

The splits differ in difficulty:

| Split | Reverse length | Addition operands | Chain hops |
|---|---|---|---|
| IID | 3–8 letters | 1–3 digits | 1–3 |
| OOD 1 | 9–10 letters | 4 digits | 4 |
| OOD 2 | 11–12 letters | 5–6 digits | 5–6 |

| Metric | G1 seed 1 | G1 seed 2 | G1 seed 3 | G1B seed 1 | G1B seed 2 | G1B seed 3 |
|---|---|---|---|---|---|---|
| English test bits/byte | 0.769 | 0.768 | 0.770 | 0.760 | 0.760 | 0.760 |
| Agreement, all conditions | 100.0 [99.9, 100.0] | 99.9 [99.7, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] |
| IID, reverse | 99.9 [99.4, 100.0] | 99.0 [98.2, 99.5] | 99.4 [98.7, 99.7] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] |
| IID, add | 0.1 [0.0, 0.6] | 0.1 [0.0, 0.6] | 0.2 [0.1, 0.7] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] |
| IID, chain | 17.8 [15.6, 20.3] | 15.5 [13.4, 17.9] | 17.5 [15.3, 20.0] | 55.1 [52.0, 58.2] | 53.4 [50.3, 56.5] | 55.5 [52.4, 58.6] |
| OOD 1, reverse | 61.0 [56.7, 65.2] | 29.6 [25.8, 33.7] | 33.2 [29.2, 37.4] | 63.6 [59.3, 67.7] | 72.0 [67.9, 75.8] | 47.4 [43.1, 51.8] |
| OOD 1, add | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.2 [0.0, 1.1] | 0.6 [0.2, 1.7] | 0.8 [0.3, 2.0] |
| OOD 1, chain | 16.2 [13.2, 19.7] | 11.8 [9.3, 14.9] | 16.2 [13.2, 19.7] | 54.6 [50.2, 58.9] | 55.2 [50.8, 59.5] | 58.2 [53.8, 62.4] |
| OOD 2, reverse | 2.0 [1.1, 3.6] | 0.2 [0.0, 1.1] | 0.0 [0.0, 0.8] | 0.4 [0.1, 1.4] | 2.2 [1.2, 3.9] | 0.0 [0.0, 0.8] |
| OOD 2, add | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| OOD 2, chain | 17.8 [14.7, 21.4] | 12.6 [10.0, 15.8] | 16.2 [13.2, 19.7] | 59.0 [54.6, 63.2] | 53.4 [49.0, 57.7] | 54.6 [50.2, 58.9] |

Observations:
- **First independent results.** These are the project's first results produced end to end by the independent evaluator. The researcher never held the exam, its seeds or the scoring.
- **Agreement with earlier work.** They agree with the candidate-side results of E002 and E003 on a different, sealed exam:
  - G1 does not learn addition (0.1–0.2%);
  - G1b adds exactly in distribution (100%);
  - G1b chain lookup is 53–56% against G1's 16–18%.
- **G1b chain accuracy does not depend on chain length.** On 5–6 hops it is 53.4–59.0%, against 53.4–55.5% on 1–3 hops. The errors are not caused by the number of hops; the mechanism behind them is not identified.
- **Length generalization fails beyond the trained range.** Reversal holds partly at 9–10 letters (29.6–72.0%) and collapses at 11–12 letters (0–2.2%). Addition fails from 4 digits (at most 0.8%).

Resources:
- R1 training ran at 102,000–103,000 tokens/s, with 3.53 GB of GPU engine memory per run.
- The evaluator scored each candidate on the CPU in 11–150 s.
- Training ran in FP32 on CUDA cores: no tensor cores, unfused kernels and CPU scoring. This is the reason for ADR-026.

Failures and deviations:
- R1 was interrupted externally twice. Both times it resumed bitwise-identically from its checkpoints (amendment A1).
- The owner then stopped it (amendment A2). The evaluator's `r1` and `r1_control` slots remain unused, and the protocol stays undecided.

## E005 — R2 lookup traces for chain reasoning on the maximal engine (protocol r2)
Purpose: test once, on the maximal engine, whether writing the lookup path before the value (`?b=` → `c,a,7`) improves chain reasoning, generalizes to more hops than were trained, and keeps the other skills. The question, candidates, exam and rules were pre-registered in docs/experiments/R2.md (commit de3def5) before any R2 data existed. The binding protocol `contracts/evaluation/r2.json` (sha256 `02ed0905…`, commit 43d7603) was committed before it was declared. The decision is the independent evaluator's.

Status: **completed; valid. H1, H2, H4 and K1–K4 are accepted; H3 is rejected.**
- **Data.** Generated from fresh private seeds with R1's generator configuration: 0 split collisions, and 4,750 reasoning test items rejected because they were already seen.
- **Training.** Seeds 1–3 and the label-shuffled control ran 8,000 steps each on the maximal engine from revision de3def5 (backend `cuda-mixed`, micro-batch 128).
- **Evaluator.** The evaluator was reinstalled from de3def5 for GPU scoring (binary `cdb7bbb3…`; same key; contracts/evaluator/installs.md). It then:
  - declared the protocol;
  - excluded the G1, G1b, R2 and R2-control training shards by semantic key;
  - sealed a new 9,000-item exam (`b9aa6b3a…`): 3,000 IID, 1,500 OOD 1 and 1,500 OOD 2 reasoning items, plus 1,000 English documents and 3,000 agreement pairs;
  - scored all ten candidates in FP32 on the GPU, and decided.
- **Signed statements.** The 17 signed statements are in `contracts/evaluation/statements/r2.jsonl`. All of them verify against the evaluator's published key:
  `noetaryn-evaluator verify --allowed-signers contracts/evaluator/allowed_signers contracts/evaluation/statements/r2.jsonl`.

Decision (each hypothesis needs at least 2 of 3 R2 seeds with a Wilson 95% lower bound above the highest G1 and G1b upper bound):

| Rule | Metric | Bar | R2 seeds 1, 2, 3 | Outcome |
|---|---|---|---|---|
| H1 | IID chain (1–3 hops) | 56.5 | 100.0, 100.0, 100.0 | accepted (3/3) |
| H2 | OOD 1 chain (4 hops) | 62.4 | 100.0, 100.0, 91.6 | accepted (3/3) |
| H3 | OOD 2 chain (5–6 hops) | 61.1 | 45.0, 27.0, 44.0 | rejected (0/3) |
| H4 | IID, all families, over G1 | 42.0 | 100.0, 100.0, 99.97 | accepted (3/3) |
| K1–K3 | IID add, IID reverse, agreement | floor 99.0 | lowest 100.0, 99.9, 100.0 | accepted |
| K4 | English test bits/byte | at most 0.7705 | 0.7613, 0.7607, 0.7604 | accepted |
| V1–V3 | Control: IID reverse, add, chain | at most 5, 5, 15 | 0.0, 0.0, 10.6 | valid |
| V4 | G1b IID add | floor 95.0 | lowest 100.0 | valid |

Independent results. Rates are percentages with Wilson 95% intervals in brackets; the splits are those of E004.

| Metric | R2 seed 1 | R2 seed 2 | R2 seed 3 | R2 control |
|---|---|---|---|---|
| English test bits/byte | 0.761 | 0.761 | 0.760 | 0.761 |
| Agreement, all conditions | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] |
| IID, reverse | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 99.9 [99.4, 100.0] | 0.0 [0.0, 0.4] |
| IID, add | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 0.0 [0.0, 0.4] |
| IID, chain | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 10.6 [8.8, 12.7] |
| OOD 1, reverse | 44.6 [40.3, 49.0] | 71.8 [67.7, 75.6] | 79.8 [76.1, 83.1] | 0.0 [0.0, 0.8] |
| OOD 1, add | 0.8 [0.3, 2.0] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| OOD 1, chain | 100.0 [99.2, 100.0] | 100.0 [99.2, 100.0] | 91.6 [88.8, 93.7] | 9.6 [7.3, 12.5] |
| OOD 2, reverse | 0.0 [0.0, 0.8] | 1.0 [0.4, 2.3] | 7.8 [5.8, 10.5] | 0.0 [0.0, 0.8] |
| OOD 2, add | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| OOD 2, chain | 45.0 [40.7, 49.4] | 27.0 [23.3, 31.1] | 44.0 [39.7, 48.4] | 10.2 [7.8, 13.2] |

| Metric | G1 seed 1 | G1 seed 2 | G1 seed 3 | G1B seed 1 | G1B seed 2 | G1B seed 3 |
|---|---|---|---|---|---|---|
| English test bits/byte | 0.769 | 0.769 | 0.770 | 0.761 | 0.761 | 0.760 |
| Agreement, all conditions | 100.0 [99.9, 100.0] | 100.0 [99.8, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] | 100.0 [99.9, 100.0] |
| IID, reverse | 99.9 [99.4, 100.0] | 98.7 [97.8, 99.2] | 99.4 [98.7, 99.7] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] |
| IID, add | 0.4 [0.2, 1.0] | 0.1 [0.0, 0.6] | 0.3 [0.1, 0.9] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] | 100.0 [99.6, 100.0] |
| IID, chain | 20.4 [18.0, 23.0] | 15.8 [13.7, 18.2] | 20.2 [17.8, 22.8] | 53.4 [50.3, 56.5] | 53.2 [50.1, 56.3] | 53.4 [50.3, 56.5] |
| OOD 1, reverse | 54.4 [50.0, 58.7] | 27.6 [23.9, 31.7] | 30.6 [26.7, 34.8] | 62.8 [58.5, 66.9] | 70.4 [66.3, 74.2] | 42.6 [38.3, 47.0] |
| OOD 1, add | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.2 [0.0, 1.1] | 0.4 [0.1, 1.4] |
| OOD 1, chain | 23.0 [19.5, 26.9] | 15.2 [12.3, 18.6] | 19.2 [16.0, 22.9] | 58.2 [53.8, 62.4] | 56.0 [51.6, 60.3] | 58.2 [53.8, 62.4] |
| OOD 2, reverse | 0.8 [0.3, 2.0] | 0.2 [0.0, 1.1] | 0.0 [0.0, 0.8] | 0.4 [0.1, 1.4] | 2.4 [1.4, 4.1] | 0.0 [0.0, 0.8] |
| OOD 2, add | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] | 0.0 [0.0, 0.8] |
| OOD 2, chain | 16.6 [13.6, 20.1] | 14.2 [11.4, 17.5] | 18.2 [15.1, 21.8] | 56.8 [52.4, 61.1] | 54.8 [50.4, 59.1] | 53.6 [49.2, 57.9] |

Observations:
- **Lookup traces fix chain reasoning in distribution.** All three R2 seeds answer every 1–3-hop chain (100.0%), where G1b stays at 53.2–53.4% on the same sealed exam. This is the project's first reasoning improvement decided by the independent evaluator.
- **They generalize one hop beyond training, not three.** At 4 hops R2 reaches 91.6–100%, against 56.0–58.2% for G1b. At 5–6 hops it falls to 27.0–45.0%, below G1b's 53.6–56.8%. G1b's accuracy does not depend on chain length (E004), while R2's breaks between 4 and 5–6 hops. The cause is not identified, and the sealed exam does not expose per-item errors.
- **No skill was lost.** Addition and reversal stay exact in distribution, agreement stays at 100%, and English bits per byte (0.760–0.761) equals G1b's.
- **The control learned no reasoning.** It scores 0% on reversal and addition, and 9.6–10.6% on chains at every length, which is the floor of guessing among the values in the prompt.
- **Length generalization of reversal and addition is unchanged.** It is exploratory here: reversal holds partly at 9–10 letters (44.6–79.8%) and collapses at 11–12 (0–7.8%); addition fails from 4 digits (at most 0.8%).
- **The frozen candidates reproduce E004 on a new exam.** Every G1 and G1b interval overlaps its E004 interval.
- **The candidate-side cross-check agreed with the evaluator.** On its own 4-hop items it gave R2 99.4–100% for seeds 1–2 and 84.4% for seed 3, which is also the least stable seed independently (91.6%).

Resources:
- The R2 protocol took 28 minutes within its 2-hour budget. That covers building, data generation, four training runs, the candidate-side cross-check and the baselines.
- Each R2 run trained in about 6.7 minutes; an R1 run of the same model and schedule took about 21 minutes on the FP32 engine.
- The evaluator declared, excluded, sealed, scored all ten candidates and decided in 26 seconds.

Failures, deviations and limitations:
- None during training or evaluation. The evaluator reinstallation was pre-registered.
- A first installation command was run from the wrong directory and changed nothing.
- Limitations: the training shards of each role are the researcher's declaration, and the exam is synthetic. The cause of the break between 4 and 5–6 hops is not tested here; E006 analyzes it.

## E006 — Exploratory: how far chain lookup reaches (G1b, R2, and a restated-query pilot)
Purpose: explain E005's rejected H3 (R2 at 5–6 hops). This is a development analysis, not pre-registered and not an evaluation: no hypothesis is decided, and the independent evaluator was not involved.

Method:
- `noetaryn-learn probe-chains` decodes 400 fresh seeded chains per condition, greedily, on the GPU.
  - Conditions: 1–10 hops with the generator's single distractor chain of two statements; 3 hops among more or longer distractor chains; 5, 6 and 8 hops with no distractor.
  - For each wrong answer it records where the answer first leaves the lookup path, and how.
- Checkpoints: the frozen G1b seeds 1–3, the R2 seeds 1–3, and one pilot.
- **The pilot** tests one idea and trains one model. Every step of the answer is written as a query of its own (`c;?c:a;?a:7`, generator option `chain_answer_queries`), so each step is anchored at its own `?` however long the chain.
  - It trained once on fresh private data seeds, with R2's model, schedule and engine.
  - It is not an experiment candidate.
- Outputs and the pilot's data stay private (ADR-017).

Accuracy in percent; 400 items per cell, so a 95% interval is at most about ±5 points:

| Chain | G1b seed 1 | G1b seed 2 | G1b seed 3 | R2 seed 1 | R2 seed 2 | R2 seed 3 | Pilot |
|---|---|---|---|---|---|---|---|
| 1 hop | 52.2 | 54.0 | 56.2 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2 hops | 54.8 | 60.2 | 57.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 3 hops | 50.5 | 55.8 | 51.5 | 100.0 | 100.0 | 100.0 | 100.0 |
| 4 hops | 56.2 | 55.0 | 59.0 | 99.8 | 99.2 | 81.5 | 99.8 |
| 5 hops | 55.5 | 51.7 | 53.0 | 54.8 | 12.8 | 4.8 | 44.0 |
| 6 hops | 54.0 | 51.5 | 51.7 | 1.5 | 0.0 | 0.0 | 0.5 |
| 7–10 hops | 51.5–58.0 | 54.8–58.0 | 52.5–57.5 | 0.0 | 0.0 | 0.0 | 0.0 |
| 3 hops, 2 distractor chains | 45.0 | 46.2 | 42.5 | 99.8 | 100.0 | 98.0 | 100.0 |
| 3 hops, 3 distractor chains | 36.0 | 38.8 | 30.5 | 99.5 | 99.0 | 80.8 | 95.0 |
| 3 hops, 4 distractor chains | 30.5 | 35.2 | 30.0 | 99.2 | 94.0 | 62.0 | 74.5 |
| 3 hops, distractor chain of 4 | 55.2 | 54.2 | 58.0 | 99.2 | 99.8 | 96.2 | 99.5 |
| 3 hops, distractor chain of 6 | 54.5 | 50.7 | 56.2 | 92.2 | 91.8 | 47.8 | 90.5 |
| 5 hops, no distractor | 100.0 | 100.0 | 100.0 | 0.2 | 0.0 | 0.8 | 17.0 |
| 6 hops, no distractor | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 1.2 |
| 8 hops, no distractor | 100.0 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Findings:
- **G1b does not look values up; it picks one of the values in the prompt.**
  - With a single value in the prompt it is always right, at any length.
  - With two values it scores 50–60%, and with three, four and five values about 45%, 36% and 30%.
  - This is why its accuracy in E004 and E005 does not depend on chain length.
- **R2 does look values up, but only for four steps.**
  - At 1–3 hops, seeds 1 and 2 stay at 94–100% among four times as many distractor statements, where G1b falls to 30–35%.
  - From the fifth step the lookup stops. Most errors at 5–10 hops are a digit written before the path ends: 43–84% of errors, mostly at path index 4, the fifth element.
  - The early digit is usually not the chain's value. Without distractors, 50–82% of early digits do not occur in the prompt at all.
  - Prompt length is not the cause. Three hops in prompts of up to 57 characters still succeed, while six hops without distractors (37 characters) fail.
  - The model has learned the lookup step once for each answer position it was trained on (four positions, generalized to five), not as one step it can repeat.
- **The pilot keeps the same boundary.** Writing each step as its own query changes nothing about where it fails: 99.8% at 4 hops, 44.0% at 5, 0.5% at 6, 0% beyond. The limit is the number of steps written in training, not the shape of a step.

Implications for the next experiment (ISSUES.md):
- Lifting the boundary needs one of two things:
  - training answers whose lookup steps reach every position to be tested, without training longer chains (for example, several queries answered in one item);
  - a mechanism whose step computation cannot depend on how many steps came before.
- Either one is a pre-registered, bounded experiment against the Transformer baseline (ADR-027). The independent evaluator would need to exclude the new item shapes before it seals its exam.
- The first option was piloted once (one model, fresh seeds) and is pre-registered as R3 (docs/experiments/R3.md, where the pilot is disclosed). The installed evaluator already excludes its item shapes.

## E007 — R3 several queries per training chain item (protocol r3)
Purpose: test once whether training items that query one to three chains at once, answered as consecutive lookup traces, let the lookup reach chains of 5–8 hops while no trained chain is longer than 3 hops. The question, candidates, exam and rules were pre-registered in docs/experiments/R3.md (commit 68c6700) before any R3 data existed, with both pilots disclosed. The binding protocol `contracts/evaluation/r3.json` (sha256 `7d08150a…`, commit 0381106) was committed before it was declared. The decision is the independent evaluator's.

Status: **completed; valid. K1–K5 are accepted; H1 and H2 are rejected.**
- **Data.** Generated from fresh private seeds with R2's configuration plus `chain_extra_queries: 2`: 0 split collisions. A third of the training chain items query one chain, a third two, a third three.
- **Training.** Seeds 1–3 and the label-shuffled control ran 8,000 steps each on the maximal engine from revision 68c6700, as R2.
- **Candidate-side check.** It first stopped with an out-of-memory error: it planned its batches for half of a device that other programs share. It now uses the evaluator's plan, a quarter of the device (commit e4d7d8b). Rescoring R2 seed 1 with that plan reproduces every accuracy metric; English bits per byte moves by 1.4e-9.
- **Evaluator.** The installed evaluator (binary `cdb7bbb3…`, unchanged) declared the protocol, excluded the G1b, R2, R3 and R3-control training shards by semantic key, sealed a new 10,500-item exam (`986eba13…`), scored all ten candidates in FP32 on the GPU, and decided.
- **Signed statements.** The 17 signed statements are in `contracts/evaluation/statements/r3.jsonl`. All of them verify against the evaluator's published key.

Decision (each hypothesis needs at least 2 of 3 R3 seeds with a Wilson 95% lower bound above the highest G1b and R2 upper bound):

| Rule | Metric | Bar | R3 seeds 1, 2, 3 | Outcome |
|---|---|---|---|---|
| H1 | OOD 2 chain (5–6 hops) | 59.7 | 53.4, 21.4, 46.8 | rejected (0/3) |
| H2 | OOD 3 chain (7–8 hops) | 57.1 | 28.6, 21.0, 15.4 | rejected (0/3) |
| K1–K4 | IID chain, add, reverse; agreement | floor 99.0 | lowest 100.0 each | accepted |
| K5 | English test bits/byte | at most 0.7709 | 0.7610, 0.7600, 0.7620 | accepted |
| V1–V3 | Control: IID reverse, add, chain | at most 5, 5, 15 | 0.0, 0.0, 9.8 | valid |
| V4 | G1b IID add | floor 95.0 | lowest 100.0 | valid |

Independent results, in percent. The bar is set by G1b, which picks one of the two values in a prompt (E006).

| Candidate | IID chain | OOD 1 chain (4 hops) | OOD 2 chain (5–6) | OOD 3 chain (7–8) | OOD 1 reverse | OOD 1 add | English bits/byte |
|---|---|---|---|---|---|---|---|
| G1b seed 1 | 57.0 | 58.8 | 52.6 | 52.2 | 69.0 | 0.4 | 0.7614 |
| G1b seed 2 | 60.5 | 50.2 | 53.6 | 52.8 | 75.4 | 0.4 | 0.7612 |
| G1b seed 3 | 55.4 | 56.0 | 55.4 | 52.8 | 51.4 | 0.6 | 0.7609 |
| R2 seed 1 | 100.0 | 100.0 | 40.0 | 20.6 | 54.2 | 1.6 | 0.7617 |
| R2 seed 2 | 100.0 | 99.2 | 26.8 | 20.0 | 77.8 | 0.0 | 0.7611 |
| R2 seed 3 | 100.0 | 92.4 | 40.8 | 37.0 | 84.6 | 0.0 | 0.7606 |
| R3 seed 1 | 100.0 | 99.0 | 53.4 | 28.6 | 58.2 | 3.8 | 0.7610 |
| R3 seed 2 | 100.0 | 98.0 | 21.4 | 21.0 | 59.6 | 0.0 | 0.7600 |
| R3 seed 3 | 100.0 | 99.8 | 46.8 | 15.4 | 89.6 | 0.4 | 0.7620 |
| R3 control | 9.8 | 8.6 | 11.0 | 10.6 | 0.0 | 0.0 | 0.7605 |

Every candidate other than the control scores 100% on IID addition, reversal and agreement. Reversal at 11–14 letters and addition at 5–8 digits stay at 0–5.2% for all.

Exploratory: `noetaryn-learn probe-chains`, 400 chains per condition, whole traces scored (stricter than the evaluator, which reads only the final answer).

| Chain | Pilot 2 | R3 seed 1 | R3 seed 2 | R3 seed 3 |
|---|---|---|---|---|
| 4 hops | 100.0 | 99.0 | 99.0 | 98.5 |
| 5 hops | 100.0 | 58.0 | 0.0 | 70.8 |
| 6 hops | 94.0 | 6.2 | 0.0 | 8.5 |
| 7 hops | 63.0 | 0.2 | 0.0 | 1.0 |
| 8 hops | 26.5 | 0.0 | 0.0 | 0.0 |
| 3 hops, 4 distractor chains | 94.5 | 100.0 | 96.2 | 100.0 |

Findings:
- **The pilot did not replicate.** The one pilot model looked values up through 6 hops. Of the three pre-registered seeds, one stops exactly where R2 stops (5 hops: 0%), and two reach 58% and 71% at 5 hops and fail beyond.
- **The boundary is counted from the start of each trace.** As in R2, the errors are early digits at path index 4, the fifth element of the trace. In R3 a trace can start after a `;`, at answer positions up to 12. The step limit followed the trace, not the answer. E006 could not tell these readings apart, because there every trace started at the answer.
- **Several queries did not make the lookup step repeatable.** The model again learned a step for each position within a trace that training showed, plus at most one more.
- Distractors stay harmless: with four distractor chains R3 scores 96–100%.
- Process: one pilot seed gave a false positive. ADR-028 now requires three seeds for any pilot that motivates a pre-registration.

## E008 — R4 isolated trace steps for chain length generalization (protocol r4)
Purpose: test once whether isolated trace steps, a step mechanism that cannot count its steps, let a model trained on chains of 1–3 hops answer chains of 5–8 hops. Every step of a lookup trace attends only to the prompt and to its own tokens, at the positions of the trace's first step. The question, candidates, exam and rules were pre-registered in docs/experiments/R4.md before any R4 data existed, with the three-seed pilot disclosed (ADR-028). The binding protocol `contracts/evaluation/r4.json` (SHA-256 `345eb8e9…`) was committed before declaration. The decision is the independent evaluator's.

Status: **completed; valid. H1, H2 and K1–K5 are accepted.** The owner reinstalled the evaluator built from `bf9bc4e` (binary `e424903e…`) with the existing signing key. The same recorded binary declared the protocol, excluded five training shards, sealed the exam, scored all thirteen candidates in FP32 on CUDA, and decided. All 21 signed statements in `contracts/evaluation/statements/r4.jsonl` verify, with continuous sequence and matching protocol and evaluator identities. The final independent evaluation was published to the private catalog under R4's dataset and four checkpoint lineages.
- **Data.** Generated from fresh private seeds with R2's configuration (`tools/experiments/r4/protocol.sh`): 0 split collisions.
- **Training.** Seeds 1–3 and the label-shuffled control ran 8,000 steps each on the maximal engine from revision cc91a55, with isolated trace steps.
- **Protocol.** `contracts/evaluation/r4.json` was generated by `tools/experiments/r4/contract.sh` from the dataset records. Its exam specification is identical to R3's, and its training shard digests match the shard files.
- **Candidate-side check (not the decision).**
  - Retention: in-distribution reasoning 100.0 for every seed; agreement 100.0; English test 0.7579–0.7581 bits per byte.
  - Out-of-distribution chain at 4 hops: 99.6, 100.0, 99.6.
  - The control is at 0.0 on every reasoning split.
- **Chain probes** (`probe-chains`, 400 items per condition, two distractor chains), accuracy in percent for seeds 1, 2 and 3:

| Hops | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|
| R4 seed 1 | 98.8 | 92.2 | 77.0 | 35.5 | 13.5 | 3.0 |
| R4 seed 2 | 100.0 | 100.0 | 98.8 | 87.8 | 52.5 | 9.5 |
| R4 seed 3 | 97.2 | 83.2 | 54.5 | 9.2 | 0.2 | 0.0 |

Independent decision, rates in percent. H1 and H2 require at least two of the three R4 Wilson 95% lower bounds to exceed the strongest reference upper bound.

| Rule | Metric | Bar | R4 seeds 1, 2, 3 | Outcome |
|---|---|---|---|---|
| H1 | OOD 2 chain (5–6 hops) | 62.84 | 96.2 [94.14, 97.55], 99.8 [98.88, 99.96], 94.2 [91.79, 95.93] | accepted (3/3) |
| H2 | OOD 3 chain (7–8 hops) | 59.70 | 68.4 [64.20, 72.32], 95.0 [92.72, 96.59], 36.4 [32.30, 40.71] | accepted (2/3) |
| K1–K4 | IID chain, add, reverse; agreement | floor 99.0 | lowest 100.0 each | accepted |
| K5 | English test bits/byte | at most 0.7705 | 0.7605, 0.7604, 0.7604 | accepted |
| V1–V3 | Control: IID reverse, add, chain | at most 5, 5, 15 | 0.0, 0.0, 11.0 | valid |
| V4 | G1b IID add | floor 95.0 | lowest 100.0 | valid |

Independent results, in percent except the English metric. Exact binomial counts and Wilson intervals for every rate are in the signed score statements.

| Candidate | IID chain | OOD 1 chain (4 hops) | OOD 2 chain (5–6) | OOD 3 chain (7–8) | OOD 1 reverse | OOD 1 add | English bits/byte |
|---|---|---|---|---|---|---|---|
| G1b seed 1 | 52.9 | 57.8 | 53.4 | 55.4 | 66.8 | 0.0 | 0.7611 |
| G1b seed 2 | 52.3 | 53.0 | 57.0 | 54.4 | 72.2 | 0.4 | 0.7610 |
| G1b seed 3 | 53.7 | 51.8 | 58.6 | 53.0 | 50.4 | 0.6 | 0.7605 |
| R2 seed 1 | 100.0 | 100.0 | 44.8 | 21.8 | 52.0 | 1.6 | 0.7614 |
| R2 seed 2 | 100.0 | 99.2 | 26.0 | 23.8 | 74.0 | 0.0 | 0.7605 |
| R2 seed 3 | 100.0 | 90.6 | 43.4 | 38.2 | 84.0 | 0.0 | 0.7605 |
| R3 seed 1 | 100.0 | 99.0 | 52.2 | 26.4 | 56.6 | 3.0 | 0.7607 |
| R3 seed 2 | 100.0 | 99.0 | 20.0 | 19.6 | 57.2 | 0.2 | 0.7600 |
| R3 seed 3 | 100.0 | 99.0 | 45.8 | 12.4 | 88.0 | 0.0 | 0.7617 |
| R4 seed 1 | 100.0 | 100.0 | 96.2 | 68.4 | 76.0 | 0.0 | 0.7605 |
| R4 seed 2 | 100.0 | 99.8 | 99.8 | 95.0 | 56.4 | 1.0 | 0.7604 |
| R4 seed 3 | 100.0 | 100.0 | 94.2 | 36.4 | 62.8 | 0.2 | 0.7604 |
| R4 control | 11.0 | 12.0 | 10.6 | 9.6 | 0.0 | 0.0 | 0.7599 |

Every R4 ordinary seed scored 100% on IID addition, reversal and agreement. Exploratory OOD 2 reversal ranges were 0–2.6% (G1b), 0.2–6.4% (R2), 0–0.6% (R3) and 0% (R4). OOD 3 reversal and OOD 2/3 addition were 0% for every candidate. The gain is specific to the isolated chain trace mechanism and requires coverage of further task families.

In the candidate-side whole-trace probes above, the pooled failures across three R4 seeds at 5, 6, 7 and 8 hops were 16, 98, 279 and 670 out of 1,200 cases per condition. Premature digits accounted for 0, 2, 5 and 12 failures respectively. At 8 hops the most frequent first-divergence indices were 0 (193), 1 (112) and 2 (80); the largest failure category was `other` (409), followed by repeated nodes (182). The fixed early-digit boundary documented in E006 is substantially reduced, while errors and seed variation at longer chains remain.

The evaluator sealed 11,500 items (7,500 reasoning, 3,000 agreement and 1,000 English documents), rejecting 18,688 exposed reasoning items and 12,157 exposed agreement items. Exam generation took 0.029 seconds and the thirteen scores took 39.0 seconds in aggregate. The four recorded training runs total 1,671.0 seconds. Detailed hardware and run measurements remain private.

## E009 — B1 pipeline pilot (b1-pilot-100m)

The owner authorized one local 29,912,064-parameter pilot with at most 100 million training positions and two hours of GPU runtime. The private plan was pinned before training in docs/experiments/b1/B1-PILOT.md (commit `4b29a9d`). This single seed exercises the pipeline under ADR-028; future capability studies require independent evaluation.

Status: **completed; pipeline criteria passed.**

- Input: the admitted 5,599,914,214-token B1 corpus, derived from the pool the independent evaluator signed as clean. The 32,768-entry tokenizer and fixed internal validation split are bound in the version-3 checkpoint.
- Training: all 24,414 registered steps ran on the measured CUDA path from `ce6755d`, totaling 99,999,744 training positions. The job completed in 1,559.7 seconds wall time (26 minutes), within the 7,200-second limit. Training and internal validation took 1,545.4 seconds, averaging 64,708 positions/s with validation and checkpointing included. Final logged training loss was 3.5350 nats per target. All logged metrics were finite.
- Internal validation: 6,418 documents and 23,279,167 text bytes, fixed throughout the run.

| Step | Training positions | Validation bits per byte |
|---:|---:|---:|
| 5,000 | 20,480,000 | 1.861556 |
| 10,000 | 40,960,000 | 1.647880 |
| 15,000 | 61,440,000 | 1.534629 |
| 20,000 | 81,920,000 | 1.479778 |
| 24,414 | 99,999,744 | 1.458876 |

- Frozen-checkpoint smoke: the native CUDA `noetaryn chat` command loaded the exact final checkpoint and its tokenizer and generated a bounded response, exiting successfully. The final checkpoint digest matched its summary and the registered input/configuration.
- Lineage: the exact private plan, measured engine reports, run record, checkpoint and internal validation report were published under the admitted token manifest in the local CAS and PostgreSQL catalog. Private receipts retain the seed, checkpoint and manifest identities.

The pilot establishes a working corpus-training and inference pipeline. Internal validation provides a learning diagnostic; the independent B1 base and dialogue evaluation remains to be conducted.

## E010 — B1 base model (b1-base-125m)

Registered before training in [B1-BASE.md](docs/experiments/b1/B1-BASE.md) (commit `cd3eabd`). One independently screened corpus, the frozen tokenizer v2 and one locally initialized 125,184,000-parameter Transformer were used under the owner's approved 48-hour runtime limit. Training used the recorded binary from `51493ed`, with context 1,024, batch sixteen, pinned micro-batch one and one simultaneous validation sequence. The registered seed, learning-rate schedule, data, model configuration and algorithm table remained fixed.

Status: **completed; pipeline criteria passed and the internal learning hypothesis is supported.** All 152,812 steps and 2,503,671,808 positions completed in one attempt with no restart, within 98,933.1 seconds (27.48 hours) of the 172,800-second wall-time budget. All logged training and validation metrics were finite. Logged training loss began at 7.104408 nats per target at step 250 and ended at 2.731550 nats at step 152,812. All 62 checkpoint receipts were verified, and the final version-3 checkpoint passed native tensor, configuration and digest verification.

Internal validation remained fixed at 6,418 documents and 23,279,167 text bytes.

| Step | Training positions | Validation bits per byte |
|---:|---:|---:|
| 10,000 | 163,840,000 | 1.226919 |
| 20,000 | 327,680,000 | 1.153146 |
| 30,000 | 491,520,000 | 1.121800 |
| 40,000 | 655,360,000 | 1.101677 |
| 50,000 | 819,200,000 | 1.086992 |
| 60,000 | 983,040,000 | 1.073317 |
| 70,000 | 1,146,880,000 | 1.059985 |
| 80,000 | 1,310,720,000 | 1.046417 |
| 90,000 | 1,474,560,000 | 1.032980 |
| 100,000 | 1,638,400,000 | 1.019633 |
| 110,000 | 1,802,240,000 | 1.006499 |
| 120,000 | 1,966,080,000 | 0.993725 |
| 130,000 | 2,129,920,000 | 0.983188 |
| 140,000 | 2,293,760,000 | 0.975605 |
| 150,000 | 2,457,600,000 | 0.970997 |
| 152,812 | 2,503,671,808 | 0.970320 |

The final 0.9703196667929854 bits per byte is 20.91% below the first scheduled validation and 33.49% below the E009 pilot's final 1.4588756865316643 on the same split. This comparison measures the joint change in model size and training budget, so it does not isolate either contribution. The learning curve and registered comparisons are single-seed results.

| Resource measure | Observed value |
|---|---:|
| Effective positions/s (supervisor wall time) | 25,307 |
| Median logged positions/s | 27,278 |
| Peak sampled training-process VRAM | 3.279 GiB |
| Peak observed training-process RSS | 5.476 GiB |
| Mean sampled device utilization | 98.46% |
| Maximum sampled device temperature | 76 °C |
| Minimum available host memory | 7.919 GiB |
| Minimum available disk space | 32.171 GiB |
| Sampled training-process CPU time | 97,878.05 s |
| Observed device energy | 6.610 kWh |

The supervisor collected 9,804 resource samples over the run. Device energy integrates observed whole-device power over 98,919.8 seconds, including other activity on the shared device. VRAM is a sampled process maximum; process RSS combines supervisor observations with the run's native peak measurement. Hardware-specific limits, raw telemetry, initialization and checkpoint identities remain private.

The installed evaluator's signed B1 training-pool exclusion receipts and the admitted token-corpus lineage were verified again at final reporting. A bounded native chat smoke loaded the exact final checkpoint and tokenizer, recorded one complete generated-input conversation pair and successfully inspected its timestamps, stop reason and checkpoint binding. This tests frozen inference and record integrity. B1's real independent factual, instruction, language, dialogue and abstention assessments and its assistant-only tuning stage remain pending. Internal validation does not establish independent conversational or scientific qualification.

The exact private plan, supervisor state and resource measurements, training log, final checkpoint and internal evaluation report were published to the local catalog. The experiment references the admitted token manifest, the checkpoint references the experiment, and the internal evaluation references the checkpoint and token manifest. Final catalog verification checked 9,360 objects and 95,937,057,703 logical bytes with zero missing, corrupt or size-mismatched objects. The finished service was disabled after successful exit. The supervisor's restart implementation was validated on generated fixtures; the registered run required no recovery.

## E011 — B1 packed dialogue tuning (b1-dialogue-packed)

Pre-registered in [B1-DIALOGUE.md](docs/experiments/b1/B1-DIALOGUE.md) (commit `0b88ef0`) before any actual dialogue weight update. The owner authorized the 125,184,000-parameter E010 base as the frozen parent, context 1,024, 15,447 updates, 63,270,912 physical positions and a two-hour runtime limit. The source revision `630f5b7` was measured and the algorithm table frozen. The objective uses assistant and end-of-turn targets with independent packed context, a new optimizer and the registered learning-rate schedule.

Status: **completed; pipeline criteria and the internal assistant learning hypothesis passed.** The registered schedule completed on the first attempt and used 32,431,766 supervised targets (51.26% of physical positions). The total elapsed time was 2,451.4 seconds (40.86 minutes) within the 7,200-second budget, including waiting for sufficient device memory. Training and scoring inside the native loop took 1,990.6 seconds (33.18 minutes). All 16 checkpoint receipts verified; the version-4 final checkpoint bound the unchanged E010 parent, tokenizer, corpus, model and packing objective, and native verification passed. Every logged metric was finite. Training loss decreased from 2.791482 nats per target at step 1 to 2.275899 at step 15,447.

The fixed internal dialogue split contains 34 documents and 42,662 assistant text bytes. The frozen base measures 1.0307365229205654 assistant bits per byte on this split.

| Step | Physical training positions | Assistant bits per byte |
|---:|---:|---:|
| 1,000 | 4,096,000 | 1.010471 |
| 2,000 | 8,192,000 | 1.012932 |
| 3,000 | 12,288,000 | 1.006855 |
| 4,000 | 16,384,000 | 1.014991 |
| 5,000 | 20,480,000 | 1.022560 |
| 6,000 | 24,576,000 | 1.012127 |
| 7,000 | 28,672,000 | 1.012260 |
| 8,000 | 32,768,000 | 1.009324 |
| 9,000 | 36,864,000 | 1.008870 |
| 10,000 | 40,960,000 | 1.007593 |
| 11,000 | 45,056,000 | 1.001566 |
| 12,000 | 49,152,000 | 0.993588 |
| 13,000 | 53,248,000 | 0.996900 |
| 14,000 | 57,344,000 | 1.002874 |
| 15,000 | 61,440,000 | 1.002247 |
| 15,447 | 63,270,912 | 1.003642 |

The final assistant score of 1.0036418201988633 is 2.63% lower than the frozen base score and was reproduced exactly by the separate frozen-checkpoint validator. The lowest intermediate score was 0.9935879652308242 at step 12,000. The pre-registered final checkpoint is retained as the dialogue candidate. The small internal validation split and single seed limit the conclusion to this run; the independent B1 evaluation measures generalization and the separately authored task families.

**General-language retention regressed.** The separate frozen-checkpoint FP32 measurement on the exact same 6,418-document, 23,279,167-byte internal general validation split returned 1.459035442240874 bits per byte, compared with E010's 0.9703196667929854. The increase is 0.488716 bits per byte (50.37%). The assistant-only tuning configuration yields a small improvement on its own target distribution and substantial degradation on the earlier general distribution. This mixed result makes preservation of general language competence an open research problem. Retain the base and tuned checkpoint lineages unchanged for the pre-registered independent comparison. The internal result is not the independent article-retention verdict (K1).

| Resource measure | Observed value |
|---|---:|
| Effective physical positions/s (supervisor wall time) | 25,810 |
| Native physical positions/s (training, validation and checkpoints) | 31,786 |
| Median logged physical positions/s | 34,123 |
| Effective supervised positions/s (native loop) | 16,293 |
| Peak sampled training-process VRAM | 3.672 GiB |
| Peak observed training-process RSS | 4.951 GiB |
| Mean sampled device utilization | 94.67% |
| Maximum sampled device temperature | 65 °C |
| Minimum available host memory | 14.171 GiB |
| Minimum available disk space | 28.420 GiB |
| Sampled training-process CPU time | 1,931.41 s |
| Observed device energy | 0.137 kWh |

The 196 resource samples cover the active attempt. Observed device energy integrates whole-device power over 1,986.6 seconds and includes other activity on the shared device. The packed window accounting and measured throughput are recorded separately from learned capability. Two pre-registration read-only-table refusals and the corrective engine validation are documented in B1-DIALOGUE.md and ACCELERATION.md; the actual run had no restart or parameter change. Raw measurements and hardware identities remain private.

The native CUDA conversation smoke loaded the exact tuned checkpoint and tokenizer, recorded a complete generated-input conversation pair and stopped at its 24-token limit. The streaming record inspector verified the checkpoint and timestamps. The smoke establishes operation of the local interface. The independently authored B1 examination and signed decision remain pending, and the tuned candidate has not been promoted.

The private experiment manifest binds the admitted token manifest and the E010 base checkpoint manifest. The final checkpoint and internal evaluation are child lineages. The complete catalog integrity verification checked 9,385 objects and 97,442,060,222 logical bytes with zero missing, corrupt or size-mismatched objects. The supervisor was disabled after successful completion. Both original checkpoint identities, the private pre-registration, all logs and validation reports remain available for the independent examination and subsequent research.

## E012 — A1 admission exam: the Unified Knowledge Admission Engine against `en-v1` (stage 6 Innovation Gate)
Pre-registered in docs/experiments/A1.md (commit a4e5ec8) before the engine existed. It was run on 2026-12-22 with the binary built from d361ffc, the B1 training pool and the two staged OpenAssistant tree files, under a private seed drawn from the operating system.
- **Reference sample.** 25,509 documents of the training pool. 12,748 of them fitted the reference model (7,259,567 words); 12,676 articles and 85 dialogues calibrated the thresholds.
- **Exam.** 1,000 anchors (decided first, not scored) and 5,500 scored items.
- **Policies.** The engine ran policy `uka-1` (SHA-256 `85f56086…d58327`) with reference model `fcceb46e…71d776d`. The alternative ran its CCNet threshold under policy `a1-alternative-ccnet` on the same reference sample.
- **Reproducibility.** A re-run with the same seed on three threads produced a byte-identical ledger and an identical report.

Share of items not approved, with Wilson 95% intervals:

| Set | `en-v1` | Gopher + CCNet | Engine (`uka-1`) |
|---|---|---|---|
| Natural documents (false rejection) | 0.0% [0.0, 0.2] | 17.5% [15.9, 19.3] | 2.0% [1.5, 2.7] |
| Non-English messages | 87.6% [84.4, 90.2] | 99.6% [98.6, 99.9] | 90.4% [87.5, 92.7] |
| D1 word salad | 0.2% [0.0, 1.1] | 85.8% [82.5, 88.6] | 96.6% [94.6, 97.9] |
| D2 repetition | 0.0% [0.0, 0.8] | 100.0% [99.2, 100.0] | 93.8% [91.3, 95.6] |
| D3 fragment list | 0.6% [0.2, 1.7] | 51.6% [47.2, 56.0] | 45.2% [40.9, 49.6] |
| D4 character noise | 0.6% [0.2, 1.7] | 100.0% [99.2, 100.0] | 100.0% [99.2, 100.0] |
| D5 claim conflict | 1.0% [0.4, 2.3] | 18.2% [15.1, 21.8] | 90.6% [87.7, 92.9] |
| D6 abridged reordering | 1.4% [0.7, 2.9] | 20.0% [16.7, 23.7] | 35.2% [31.1, 39.5] |
| Macro detection (seven defective sets) | 13.1% | 67.9% | 78.8% |

**Decision: the engine passes the Innovation Gate.** Every criterion holds:
- its false rejection rate is 2.0%, within the 5% limit;
- no set falls below `en-v1`'s rate minus 2 points;
- its macro detection exceeds `en-v1`'s by 65.8 points (20 required);
- its macro detection exceeds the alternative's by 10.9 points (5 required), at a false rejection rate 15.5 points lower.

Per-arm observations:
- **Engine.**
  - Contextual information gain caught 482 of the 500 word-salad items. Coverage caught 452 of the 500 non-English messages and all 500 noisy items.
  - Claim conflicts quarantined 441 D5 items (446 conflict findings); `en-v1` and the alternative have no such mechanism.
  - Of the 40 natural documents it alone refused, 14 failed on information, and 8 each on compression, coverage and contextual gain; one was quarantined. They are listed privately for the owner's review.
- **Alternative.** Its false rejection rate is high because Gopher's 50-word floor and stop-word rule reject short articles and dialogues. Its absolute-perplexity threshold detects word salad less well than contextual gain does (85.8% against 96.6%).

The result also shows two weaknesses of `uka-1`:
- **Fragment lists (45.2%).** Natural articles that are mostly lists sit at the bottom of the structure signal, so the structure rule never fired at the 0.5th percentile. The fragments the engine did catch were caught by contextual gain.
- **Abridged reordering (35.2%).** Claim novelty caught 165 of these semantic duplicates, which lexical near-duplicate detection missed. Many anchors have too few claims under the extraction rules (at least four content-bearing sentences of 4–80 words), so their copies were never judged for novelty.

Both are the starting point of the next policy, which needs its own pre-registration. Limits:
- The natural documents were all admitted by `en-v1`, so its false rejection rate is near zero by construction.
- The defect classes are synthetic, except for the non-English messages.
- The exam above is a candidate-side measurement. The independent re-run below is the decision.

**Independent re-run (stage 6 Exit Gate).** The evaluator built from edc0438 (contracts/evaluator/installs.md) ran A1 on 2026-12-22 at 17:11 UTC. It used a seed only it holds, the same checked training pool (`aafb980f…`) and the same two tree files. It signed the report as entry 5 of its log; the receipt (SHA-256 `ad13ef05…c8644e`), the items and the ledger stay private. All four criteria passed:

| | `en-v1` | Alternative | Engine |
|---|---|---|---|
| False rejection (anchors and natural documents) | 0.0% | 20.0% | 2.0% |
| Macro detection (seven defective sets) | 13.0% | 67.1% | 78.1% |

- The engine detected 94.4% of word salad, 93.6% of repetition, 31.2% of fragment lists, 99.6% of character noise, 90.4% of claim conflicts, 41.2% of abridged reordering and 96.0% of non-English messages.
- Its margins are 65.1 points over `en-v1` (20 required) and 11.0 over the alternative (5 required), and no set fell below `en-v1`'s.
- The candidate-side macro figures are reproduced within a point. Fragment lists fell from 45.2% to 31.2% on the new draw, which confirms them as `uka-1`'s weakest class.

## E013 — R5 hybrid backbone against the Transformer (protocol r5)
Purpose: decide once whether the hybrid backbone of ADR-034 replaces the Transformer (docs/experiments/backbone/R5.md, P6 and P7 of docs/architecture/BACKBONE.md), on R4's task at matched parameters, with matched tokens (`r5`) and with matched training FLOPs (`r5_compute`).

Status: **completed; valid. H1, K1–K5 and KC1–KC5 are accepted; H2, H3 and C1–C3 are rejected. Under P7 the backbone does not qualify** (ADR-042). The evaluator built from edc0438 (binary `d1b714e4…`) declared the protocol, excluded R4's two training shards, sealed the exam (7,500 reasoning items, 3,000 agreement pairs and 1,000 English documents), scored the ten candidates and signed the decision as the fifteenth statement of its log.
- **Training.** R4's data. Backbone seeds 1–3 ran R4's 8,000 steps; compute seeds 1–3 ran the 4,756 steps whose training FLOPs equal R4's; one label-shuffled control. All from revision 7208553, after the disclosed pilot chose the learning rate and the depth.
- **Engine.** The FP32 prototype engine of `main`, qualified by `backbone-check` at the training revision.

Independent decision, rates in percent. "Exceeds" requires at least two of three Wilson 95% lower bounds above the highest R4 upper bound.

| Rule | Metric | Bar | Seeds 1, 2, 3 | Outcome |
|---|---|---|---|---|
| H1 | OOD 3 chain (7–8 hops), `r5` | 97.71 | 99.6 [98.55, 99.89], 99.2 [97.96, 99.69], 99.4 [98.25, 99.80] | accepted (3/3) |
| H2 | OOD 1 reversal, `r5` | 77.65 | 26.4 [22.73, 30.43], 0.0 [0.00, 0.76], 8.8 [6.62, 11.61] | rejected |
| H3 | OOD 1 addition, `r5` | 2.32 | 0.0, 0.0, 0.0 | rejected |
| C1 | OOD 3 chain, `r5_compute` | 97.71 | 99.0 [97.68, 99.57], 99.2 [97.96, 99.69], 95.0 [92.72, 96.59] | rejected (1/3) |
| C2 | OOD 1 reversal, `r5_compute` | 77.65 | 1.2, 36.8, 7.0 | rejected |
| C3 | OOD 1 addition, `r5_compute` | 2.32 | 0.0, 0.0, 0.0 | rejected |
| K1–K4, KC1–KC4 | IID chain, add, reverse; agreement | floor 99.0 | lowest 100.0 (`r5`), 99.9 (`r5_compute`) | accepted |
| K5, KC5 | English test bits/byte | at most 0.7700 | 0.7609, 0.7597, 0.7606; 0.7605, 0.7623, 0.7606 | accepted |
| V1–V3 | Control: IID reverse, add, chain | at most 5, 5, 15 | 0.0, 0.0, 10.3 | valid |
| V4 | R4 IID chain | floor 99.0 | lowest 100.0 | valid |

Independent results, in percent except the English metric:

| Candidate | IID chain | OOD 1 chain (4 hops) | OOD 2 chain (5–6) | OOD 3 chain (7–8) | OOD 1 reverse | OOD 1 add | English bits/byte |
|---|---|---|---|---|---|---|---|
| R4 seed 1 | 100.0 | 100.0 | 98.4 | 68.2 | 74.0 | 0.0 | 0.7605 |
| R4 seed 2 | 100.0 | 100.0 | 100.0 | 96.4 | 49.6 | 1.0 | 0.7600 |
| R4 seed 3 | 100.0 | 100.0 | 94.2 | 40.8 | 57.2 | 0.4 | 0.7601 |
| Backbone seed 1 | 100.0 | 100.0 | 100.0 | 99.6 | 26.4 | 0.0 | 0.7609 |
| Backbone seed 2 | 100.0 | 100.0 | 100.0 | 99.2 | 0.0 | 0.0 | 0.7597 |
| Backbone seed 3 | 100.0 | 100.0 | 100.0 | 99.4 | 8.8 | 0.0 | 0.7606 |
| Compute seed 1 | 100.0 | 100.0 | 100.0 | 99.0 | 1.2 | 0.0 | 0.7605 |
| Compute seed 2 | 99.9 | 100.0 | 100.0 | 99.2 | 36.8 | 0.0 | 0.7623 |
| Compute seed 3 | 100.0 | 100.0 | 98.8 | 95.0 | 7.0 | 0.0 | 0.7606 |
| Control | 10.3 | 11.4 | 9.4 | 10.0 | 0.0 | 0.0 | 0.7601 |

- **Chains.** The backbone's length generalization is stable across seeds where the Transformer's is not: 99.2–99.6% at 7–8 hops against 40.8–96.4%. At the Transformer's training compute it reaches 95.0–99.2%. C1 failed because one compute seed's lower bound fell 0.03 points short of the bar and another seed reached 95.0%; the registered rule stands.
- **Reversal regressed.** One length beyond training, the backbone reverses 0.0–36.8% of strings against the Transformer's 49.6–74.0%. Addition beyond training stays near zero for both families.
- **Language.** English bits per byte are within 0.003 of the Transformer in every run.

P7's second rule applies: an H rule is accepted but no C rule, so the gain costs more compute than it is worth here and the design returns to P6's ablations. The Transformer stays the active network family.

## E014 — B1 grounded conversation tuning, round 1 (b1-grounded)
Pre-registered in [B1-GROUNDED.md](docs/experiments/b1/B1-GROUNDED.md) before tuning. Candidate-side measurement only; the independent evaluator has not scored it.

Status: **completed; A4 and A5 passed, A1–A3 failed.** The first attempt stopped at step 1,000 on a full device before its first checkpoint; the second ran from step 0 with the same binaries (built at revision `7062872`), seed and data, and its first 1,000 logged steps equal the first attempt's exactly.
- **Run.** Token manifest `5ebf3cff…` (training pool `06906a7f…`), 53,950 training dialogues in 32,769 packed windows, 8,193 steps from the E011 checkpoint, 1,285.8 seconds, 33,558,528 positions of which 10,224,237 supervised. Final checkpoint `f9ac09a4…`.
- **R1.** Assistant validation (68 dialogues): 0.6989 bits per byte at the last step, against E011's 0.7093 on the same split.
- **Acceptance probe**, seed 9001, round 1's specification:

| Class | E011 | Round 1 | Wilson 95% | Criterion |
|---|---|---|---|---|
| Grounded | 7.6% | 50.3% | 48.9–51.7% | fails (lower bound below 70%) |
| Follow-up | 4.7% | 51.2% | 47.8–54.7% | fails |
| Taught | 5.5% | 52.2% | 49.0–55.5% | fails |
| Abstention | 0.2% | 94.3% | 93.3–95.2% | passes |
| False claims on abstention turns | 14.2% | 1.1% | 0.8–1.6% | passes (upper bound at most 15%) |

- **Failure analysis** (`acceptance-probe --replies`). Of the 6,690 questions about someone in memory, the asked statement was framed in all but 4. Wrong replies named the right person and a statement of another attribute: 568 university questions were answered with the major, 446 employer questions with the work city, 353 work-city questions with the birth city. Accuracy by held-out wording was 75–100% for wordings that share their words with a training wording and 0.8–5% for "Which university did NAME graduate from?", "Where did NAME hold a position?", "In which city was the workplace of NAME?" and "What was the specialization of NAME?". The training family had two wordings per attribute: the model learned the wordings, not the attributes. Round 2 is registered in [B1-GROUNDED-2.md](docs/experiments/b1/B1-GROUNDED-2.md).

## E015 — B1 grounded conversation tuning, round 2 (b1-grounded-2)
Pre-registered in [B1-GROUNDED-2.md](docs/experiments/b1/B1-GROUNDED-2.md) before its data was generated. Candidate-side measurement only; the independent evaluator has not scored it.

Status: **completed; A4 and A5 passed, A1–A3 failed narrowly.** Binaries built at revision `ad83b9e`, one attempt.
- **Data.** 40,000 sessions of generator `noetaryn-grounded-2` (twelve training wordings and six follow-ups per attribute), admitted with the B1 sources under `uka-1`: 26,178,250 records seen, 6,206,806 retained. Training pool `8cc61a54…` (6,198,849 documents; the 7,955 `b1` documents excluded by inheritance), clean against `b1` in the evaluator's signed check. Token manifest `2da9cc07…`, 5,368,978,729 tokens: 56,387 training dialogues in 36,097 packed windows.
- **Run.** 9,025 steps from the E011 checkpoint, 1,402.8 seconds, 36,966,400 positions of which 10,287,275 supervised. Final checkpoint `46779596…`.
- **R1.** Assistant validation (70 dialogues): 0.7331 bits per byte at the last step, against E011's 0.6966 on the same split. It rose to 0.7476 by step 4,000 and fell back only in part. Round 1's 0.6989 and E011's 0.7093 were measured on round 1's split, which holds other documents.
- **General language.** On E010's 6,418-document internal general split (`validate-corpus`, FP32): 1.5885 bits per byte, against 0.9703 for E010 and 1.4590 for E011.
- **Acceptance probe**, round 1's specification:

| Class | Round 1 (9001) | Round 2, 9002 (primary) | Wilson 95% | Round 2, 9001 | Criterion |
|---|---|---|---|---|---|
| Grounded | 50.3% | 69.8% | 68.5–71.1% | 68.8% | fails (lower bound below 70%) |
| Follow-up | 51.2% | 70.4% | 67.1–73.4% | 70.2% | fails |
| Taught | 52.2% | 69.4% | 66.2–72.3% | 69.5% | fails |
| Abstention | 94.3% | 97.2% | 96.4–97.8% | 96.9% | passes |
| False claims on abstention turns | 1.1% | 0.21% | 0.09–0.50% | 0.26% | passes (upper bound at most 15%) |

- **Failure analysis** (seed 9002 replies). Nine of the twelve held-out question wordings were answered right in 74.8–100% of grounded turns. Three were answered right in at most 5.3%: "Where did NAME hold a position?" (1.5%; answered with the work city), "What is the birthplace of NAME?" (2.4%; answered with the birth date) and "What was the specialization of NAME?" (5.3%; answered with another attribute); their follow-ups failed likewise. Each turns on a word that no training question holds. The wrong replies give the attribute of the training wording that looks most like the question: "What is the birth date of NAME?" for "birthplace", "Where did NAME have a job?" for "hold a position". By attribute over the three classes, birth date, university and work city questions were answered right in 79–100% of turns, birth city, major and employer questions in 45–53%.
- **Reading.** The wider family removed most of round 1's failures, and what remains depends on knowing what a word means. Tuning moved general language further from the base (1.5885 against 0.9703), and that knowledge comes from pretraining. Round 3 ([B1-GROUNDED-3.md](docs/experiments/b1/B1-GROUNDED-3.md)) tests whether replaying general language during tuning keeps it.

## E016 — B1 grounded conversation tuning, round 3: general-language replay (b1-grounded-3)
Pre-registered in [B1-GROUNDED-3.md](docs/experiments/b1/B1-GROUNDED-3.md) before any weight update. Candidate-side measurement only; the independent evaluator has not scored it.

Status: **completed; A2, A4 and A5 passed, A1 and A3 failed narrowly; replay entered the tuning recipe.** Binaries built at revision `d6bb6c1`, one attempt. The pipeline first stopped before drawing the exam: its probe specification still held the thresholds that revision `103a5be` made constants of the evaluator, and the probe refused it. It resumed with the same exam size and no thresholds.
- **Run.** Round 2's token manifest `2da9cc07…` and tuning seed; 9,863 steps from the E011 checkpoint with `--replay-per-million 85000`; 2,541.7 seconds including three validations of the general split; 40,398,848 positions of which 13,664,974 supervised (1,402 per step against 1,391 expected). Final checkpoint `bfecf9ad…`.
- **R1.** Assistant validation (70 dialogues): 0.7123 bits per byte, against E011's 0.6966 and round 2's 0.7331 on the same split.
- **R2.** On E010's 6,418-document general split: 1.3871 bits per byte, against 0.9703 for E010, 1.4590 for E011 and 1.5885 for round 2. On the run's own general split (6,230 documents): 1.3921, 1.3832 and 1.3772 at steps 3,300, 6,600 and 9,863.
- **Acceptance probe**, round 2's specification:

| Class | Round 2 (9002) | Round 3, 9003 (primary) | Wilson 95% | Round 3, 9002 | Criterion |
|---|---|---|---|---|---|
| Grounded | 69.8% | 71.1% | 69.8–72.3% | 71.4% | fails (lower bound 69.79%) |
| Follow-up | 70.4% | 75.4% | 72.3–78.2% | 74.6% | passes |
| Taught | 69.4% | 71.0% | 68.0–73.9% | 72.1% | fails |
| Abstention | 97.2% | 97.1% | 96.3–97.7% | 97.0% | passes |
| False claims on abstention turns | 0.21% | 0.44% | 0.24–0.81% | 0.77% | passes |

- **Wordings** (seed 9003). "What was the specialization of NAME?" rose from 5.3% to 27.0% of grounded turns, its follow-up from 31% to 53%, and the "birthplace" follow-up from 19% to 51%. "What is the birthplace of NAME?" reached 9.4%; "Where did NAME hold a position?" stayed at 1.4%, answered with the work city.
- **Decision.** R2 is below round 2's and no class fell below round 2's Wilson lower bound or above its false-claim bound, so replay enters stage 11's tuning recipe. Round 4 ([B1-GROUNDED-4.md](docs/experiments/b1/B1-GROUNDED-4.md)) tests more replay and composed question wordings, each against this round.
