# Progress

- G0: reference harness included. `python3 -m unittest discover -s tests -v` passes (11 tests, 2026-12-17).
- G0-D (durable infrastructure): implemented and measured; see below and EXPERIMENTS.md E001 (storage benchmark, 2026-12-17).
- Zstandard CAS representations: independently compressed and checksummed frames, a seek table, logical and physical digest verification, quarantine, atomic publication and exact physical transfers in catalog backups and restores are implemented. Document and exclusion shards produced by B1 ingestion use compression; token shards remain raw and memory-mappable. Tests cover old stores, the standard decoder, frame boundaries and corruption, the three crash windows, catalog records and restore. A release-build CLI measurement on 230,462,848 generated text bytes stored 41,343,218 compressed bytes (17.94% of the raw size); raw and compressed ingest reached 30.4 and 172.4 MiB/s respectively, and verification reached 1,262.4 and 806.6 MiB/s. This was one local fixture measurement during corpus acquisition; detailed logs stay private.
- G1 (from-scratch baselines): protocol g1-prereg-1 completed on the GPU backend (EXPERIMENTS.md E002, 2026-12-17). H1 (language) and H2 (agreement) are accepted; H3 (IID reasoning) is rejected because multi-digit addition was not learned. The evaluation is candidate-side.
- G1b (scaled model, least-significant-digit-first addition): protocol g1b-prereg-1 completed (EXPERIMENTS.md E003, 2026-12-18). H1, H2 and H3 are accepted. Addition reaches 100% in distribution (G1: 0.1–0.4%) but does not generalize to 4-digit operands. Chain lookup rises from 17–19% to 53–56%. The evaluation is candidate-side.
- Independent evaluator (docs/evaluation/EVALUATOR.md): implemented, tested, and installed 2026-12-18 under its own operating-system account (contracts/evaluator/installs.md); custody checks passed after installation.
- R1 (chain answers as lookup traces; reasoning and hop generalization decided by the independent evaluator against the frozen G1 and G1b candidates): pre-registered in docs/experiments/R1.md (commit 6b29752); data generated from new private seeds (0 split collisions); binding evaluation contract `contracts/evaluation/r1.json`; exam sealed by the installed evaluator. The owner stopped R1 and recorded it as failed (docs/experiments/R1.md amendment A2):
  - **Training.** Seeds 1 and 2 were trained; no R1 candidate was scored, and its hypotheses are undecided.
  - **Evaluator.** It scored the six frozen G1 and G1b candidates. These are the project's first results scored by the independent evaluator, with 12 signed statements that verify against its key (EXPERIMENTS.md E004).
  - **Next.** R2 asks the same questions once, on the maximal engine.
- R2 (lookup traces for chain reasoning on the maximal engine): pre-registered in docs/experiments/R2.md (commit de3def5) before its data existed, trained on the maximal engine, and decided by the independent evaluator on the GPU (EXPERIMENTS.md E005, 17 signed statements):
  - **Valid; H1, H2, H4 and K1–K4 accepted.** Chain accuracy is 100% at 1–3 hops and 91.6–100% at 4 hops, against 53.2–58.2% for G1b. It is the project's first reasoning improvement decided by the independent evaluator.
  - **H3 rejected.** At 5–6 hops R2 falls to 27.0–45.0%, below G1b.
  - **Unchanged.** Reversal and addition still fail beyond the trained lengths (exploratory).
- R3 (training chain items that query one to three chains at once): pre-registered in docs/experiments/R3.md after two disclosed pilots, and decided by the independent evaluator (EXPERIMENTS.md E007, 17 signed statements):
  - **Valid; K1–K5 accepted, H1 and H2 rejected.** At 5–6 hops R3 scores 21.4–53.4% and at 7–8 hops 15.4–28.6%, no better than R2. No other skill was lost.
  - The pilot that motivated R3 did not replicate: each trace counts its own steps, wherever in the answer it starts. Pilots that motivate an experiment now train three seeds (ADR-028).
- R4 (isolated trace steps on R2's data): pre-registered in docs/experiments/R4.md after a disclosed three-seed pilot, trained, and declared as `contracts/evaluation/r4.json` (EXPERIMENTS.md E008).
  - Candidate side, not the decision: at 5–6 hops the seeds reach 83.2–100%, at 7–8 hops 9.2–98.8%. In-distribution skills, agreement and English bits per byte are retained.
  - The independent evaluation waits for the owner to reinstall the evaluator, which then accepts checkpoint format version 2.
- Training runs on a deterministic CUDA backend validated against a CPU reference (docs/architecture/ACCELERATION.md); the CPU trainer was removed under ADR-022.
- G2–G6: not started. The independent evaluator G2 requires is installed (docs/evaluation/EVALUATOR.md, contracts/evaluator/installs.md).
- Charter: GOAL.md, the brain-inspired cognitive architecture (ADR-023, 2026-12-18). B0 audit done (below); B1 (conversational foundation) is next.
- Repository rules (ADR-025, 2026-12-18): AGENTS.md states absolute rules for every contributor and AI agent, enforced by the hooks and by GitHub on every push.
  - Every folder is listed in a folder map with a single responsibility; at most 10 files per folder.
  - Files are limited to 200, 300 or 400 lines by kind.
  - No dead code.
  - The whole workspace was restructured into that hierarchy without behavior change: all tests pass, and the G1, G1b and R1 data regenerate byte-identically.
- Maximal engine (ADR-026, docs/architecture/ACCELERATION.md): built, validated against the oracle and measured privately.
  - It has BF16 tensor-core products with fused epilogues and measured algorithms, NOETARYN's own fused attention, and the whole step as one CUDA graph.
  - Validation and evaluator scoring run on the GPU in FP32.
  - `train` and `gpu-check` run it. The FP32 engine that trained G1, G1b and R1 was deleted, and those experiments reproduce from their recorded revisions.
- Experiment lineage: the datasets, token shards, runs, checkpoints and evaluations of G1, G1b, R1, R2 and R3 are published in the private CAS and the PostgreSQL catalog (`tools/experiments/g1/publish.sh PRIVATE_ROOT NAME PROTOCOL`). For R1–R3 this includes one evaluation manifest of the independent evaluator's records, under the dataset and the run checkpoints. `catalog verify` found every cataloged object intact on 2026-12-18.
- Isolated trace steps (`model/steps.rs`), the step mechanism ISSUES.md names for length generalization, built in the maximal engine before any experiment uses it (ADR-026):
  - In a chain answer written as a lookup trace, each step attends to the tokens before the trace and to its own tokens only, at the positions of the trace's first step. A step's computation is then the same function of the prompt and the current node at every step.
  - The CPU model, the GPU training step (attention holes, explicit positions) and GPU evaluation implement it. They agree with the CPU oracle, and a CPU test checks that logits of the same step at steps 1, 4 and 7 of a trace are bitwise identical (and differ with shared steps).
  - Models with isolated steps are written as checkpoint format version 2, which earlier readers, the installed evaluator included, refuse. Shared-step training is bitwise unchanged.
  - The mechanism reads tokenizer v1 bytes; a tokenizer v2 configuration with isolated steps is refused.
- B1 ingestion (`crates/noetaryn-data`, docs/phases/B1.md step 2): built and tested on generated fixtures; no real corpus has been ingested. The owner authorized acquisition of English Wikipedia, OASST1, OASST2 and Dolly 15k on 2026-12-18. The owner also explicitly approved their local ingestion under the source licenses recorded in the intake plan. Acquisition completed in the private workspace on 2026-12-18: 27,519,204,401 bytes across the four sources and the matching Wikipedia index. Publisher checksums passed for every file, and the pinned revisions and SHA-256 identities are recorded privately.
- Harder agreement conditions in the evaluator's exam (ISSUES.md): nested attractors, long-distance dependencies across a relative clause, and nouns no training generator uses. A protocol declares them; protocols that do not keep their exams, which a test pins by digest. The synthetic corpora are pinned by digest too, and match the previous revision byte for byte.
- B1 evaluation hold-out (docs/phases/B1.md step 3, docs/evaluation/EVALUATOR.md): built and tested on generated pools and end to end with the real binaries; it has not run on a corpus.
  - The evaluator reads a pool as a verified pool stream (`noetaryn-data export-pool`, `crates/noetaryn-text`): every manifest and shard is checked against the tree as it is read.
  - `holdout` selects documents by the SHA-256 of a fresh secret seed and each document's identity, keeps their text, and signs the SHA-256 of their identities. `noetaryn-data split` builds the training pool from the rest.
  - `check-pool` signs whether a training pool holds a held-out document, an exact copy or a near duplicate of one, under the ingestion's deduplication policy.
  - Ingestion and the evaluator share one record format and one near-duplicate implementation (`crates/noetaryn-text`). Moving them changed no output: on the ingestion fixture, every document shard and exclusion ledger is byte-identical to the previous revision's.
- Current data admission follows manifest ancestors and segment leaves through the PostgreSQL catalog. Tests withdraw original source provenance and verify that splitting, fitting, tokenization and a resumed corpus-training command then refuse the derived inputs. The native `catalog admitted` command checks a published data manifest; `train --tokens` uses `NOETARYN_PG` for its live admission preflight. This leaves the append-only catalog schema and all prior migrations intact.
- B1 tokenizer v2 (`crates/noetaryn-tokenizer`, docs/phases/B1.md step 4): byte-level BPE with special tokens for documents and conversation roles, fitted deterministically. The `fit-tokenizer` and `tokenize` actions of `noetaryn-data` publish it and its u16 token shards to the CAS and catalog. Tested end to end on generated fixtures; not yet fitted on a real corpus.
- B1 training input (docs/phases/B1.md): `train --tokens <manifest> --cas <store>` trains on published token shards.
  - Shards are read in place as SHA-256-verified read-only mappings, so the corpus is never copied into process memory.
  - A fixed share of documents, selected by SHA-256, is held out for validation. Validation is scored in bits per byte of text, for any tokenizer.
  - The tokenizer's identity and a pinned micro-batch are recorded in the training configuration. Configurations of earlier runs keep their bytes: training on the synthetic data reproduces a short R2 run's checkpoint bit for bit with the previous revision.
  - The training and evaluation engines are tested against the CPU oracle at vocabulary 32,768 and context 1,024. The weight-decay mask takes one byte per parameter.
- B1 dialogue tuning is built and validated on generated fixtures. It uses assistant-answer and end-of-turn targets within one conversation, while user and role tokens remain context. The GPU cross-entropy kernel skips ignored targets and reads the current whole-batch loss scale through the captured CUDA graph. Validation scores assistant answer bits per assistant text byte. Corpus checkpoints record the token manifest and validation split in format version 3; a dialogue run records its initial base checkpoint and resets the optimizer. The CLI test verifies identical resumed and uninterrupted checkpoints.
  - `gpu-check --masked-targets` measured vocabulary 32,768, context 1,024, and a one-layer width-64 test model: the gradient relative L2 error against the CPU oracle was 0.00253, the NLL relative error was 1.61e-6, repeat gradients were bitwise identical, and all nine greedy comparisons agreed. At batch four the generated mask benchmark processed 739,463 positions and 365,038 supervised tokens per second. The detailed report stays private; this is an engine test, before any corpus training.
- B1 independent conversation evaluation is implemented and tested with private generated fixtures. Its protocol verifies the token manifest and tokenizer against a training pool screened by the hold-out check, fixes model shapes, steps, the validation split, role slots and rule criteria. The examiner provisions the private question file independently; the evaluator validates factual excerpts against held-out articles, then signs a sealed digest. On CUDA it measures article bits per byte, assistant-answer bits per byte, factual exact match, response-format compliance and abstention. The end-to-end test verifies that only a clean pool can register, invalid and absent question files cannot seal, a dialogue checkpoint must name a scored base checkpoint, additional submissions are refused and the signed decisions verify. No real B1 questions or candidate scores exist yet.
- `noetaryn chat` (`crates/noetaryn`, docs/phases/B1.md step 8): a local conversation with a frozen tokenizer v2 checkpoint, loaded with its tokenizer from the CAS by identity.
  - Each turn is encoded with role tokens and extends one key-value cache on the GPU; the engine returns the full FP32 logits of the next token.
  - Replies are greedy or drawn by a seeded top-p sampler, and bounded by the context, a number of new tokens and a time. Conversations are recorded only on request.
  - Tested end to end against the CPU model; no dialogue checkpoint exists yet.
  - `stage` stores the exact local inputs in the CAS and requests review under quarantine. `ingest` normalizes only objects whose current rights review approves them, and publishes an unsplit document pool with lineage to its raw parents.
  - Wikipedia: indexed multistream ranges are decoded in parallel by the system `bzip2` and committed in source order; pages are parsed from XML and wikitext is normalized without expanding templates.
  - Human dialogue: invalid turns prune their descendants, and each branch becomes its own conversation.
  - English and quality gates, exact deduplication by SHA-256, and near-duplicate candidates from MinHash bands confirmed by exact shingle-set comparison (checked against exhaustive comparison on generated groups).
  - Corpus-scale intake preparation: the downloaded Wikipedia index has 26,042,560 indexed pages over 260,462 ranges, a first indexed offset of 567 bytes and a maximum compressed range of 5,266,343 bytes. The first range's page IDs match the index. A fixture covers independent unindexed header and footer streams. The dialogue source schemas and maximum input-line sizes fit the parser's declared limits.
  - Deduplication's exact-comparison scratch file now uses independent checksummed Zstandard frames on the CAS filesystem, and the evaluator uses its own private state volume. Exact aliases point to the retained entry ID, reducing index memory. A 90,000-record generated benchmark against the preceding revision produced an identical decision fingerprint (30,000 retained, 30,000 near duplicates and 30,000 exact duplicates). Scratch bytes fell from 45,736,800 to 5,016,953; peak RSS was 38,380 and 34,232 KiB, and elapsed time was 2.829 and 3.128 seconds for the original and compressed index respectively. The compressed spool permits a larger corpus on disk. Detailed measurements stay private.
- No pretrained model, AGI, or independent capability qualification exists.

## B0 current-state audit (2026-12-18)

Charter adoption (GOAL.md, ADR-023) started with an audit of what exists. No completed work was reset or rebuilt.

| Item | Verified state |
|---|---|
| Repository | `main` at 4f5e07d, identical to `origin/main`; clean working tree; one branch |
| Running experiments | R1 training was stopped externally at step 4,450 of seed 1. It resumed from its step-4,000 checkpoint, and the losses at the five steps logged before and after the stop are bitwise identical (deterministic recovery on a real interruption). R1 evaluation: exam sealed (sha256 53b7b1ec…); 5 of the 6 frozen G1/G1b candidates scored before the stop. The interrupted sixth score signed nothing and used no slot. |
| Model artifacts | All eight G1 and G1b checkpoints (3 seeds + control each) match the SHA-256 recorded by their training runs |
| Evaluator | Installed binary c23a6022… built from 6b29752. The researcher account cannot list the state directory; the binary is root-owned; sudo permits only that binary as the evaluator account; a state-path override is ignored |
| Tests | `cargo test --offline --workspace` passed on 2026-12-18, GPU tests and the PostgreSQL integration suites included: library tests store 25, learn 60, eval 13, data 6, text 4, tokenizer 7, catalog 3, noetaryn 2; workspace clippy clean |
| Compatibility with the charter | Rust, native CUDA and cuBLAS, Safetensors, token shards, SHA-256 and the CAS/PostgreSQL catalog are in place. The gaps are listed in ISSUES.md under "Open after B0". |

## G0-D evidence (2026-12-17)
Implemented in Rust (`crates/`), validated against real PostgreSQL 18.7:

| Check | Command | Result |
|---|---|---|
| Store unit tests (digest, canonical JSON, manifests, safetensors, token shards, syscalls) | `cargo test --offline -p noetaryn-store --lib` | 25 passed |
| Store integration: streaming round trip, dedup, verified mappings, symlink/path rejection, corruption quarantine, recovery, fsck, concurrent small puts with shared duplicates | `cargo test --offline -p noetaryn-store --test cas` | 13 passed |
| Crash windows (after staging write, after staging sync, after publish) | `--test crash` | 3 passed |
| 200,000-entry segmented manifest round trip through the store | `--test manifest_scale` | 1 passed |
| Catalog on ephemeral native PostgreSQL clusters: migrations (fresh, idempotent, serialized, refuse newer), v1→v2 upgrade with data, append-only enforcement, idempotent and concurrent publication (8 writers, overlapping objects, no deadlock), lineage and cycle rejection, failed publication leaves only orphans, rights admission, reference verification (missing/truncated/corrupt), reconciliation, segmented and resumable tree publication, backup/restore round trip incl. tampered dump | `NOETARYN_REQUIRE_PG=1 cargo test --offline -p noetaryn-catalog` | 3 unit + 14 integration passed, stable over 3 consecutive runs |
| Operator workflow through the real binary, exit status 3 on corruption | `cargo test --offline -p noetaryn-cli` | 1 passed |
| Lints | `cargo clippy --offline --workspace --all-targets --all-features` | 0 warnings |

Real catalog (owner-approved local PostgreSQL 18, dedicated least-privilege role and database `noetaryn`): migrated from version 0 to 2 (`catalog migrate`: applied [1, 2]; second run applied nothing). Restore drill: `catalog backup` of the real catalog, `catalog restore` into an empty ephemeral native cluster, then `catalog status` (schema 2) and `catalog verify` (clean); all 19 triggers restored and a DELETE on the restored database was rejected as append-only. The drill ran on the empty catalog; drills with data are covered by the integration tests.

Known limits: one host, one local POSIX store, raw encoding only, backups on the same physical volume. See ISSUES.md.
