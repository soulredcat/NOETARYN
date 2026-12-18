# Open issues

- Need owner-approved hardware, dataset rights, software dependencies, budget and independent evaluator for G1.
- Need neural baselines trained from scratch and diverse independent evaluation tasks.
- The independent evaluator (docs/evaluation/EVALUATOR.md) separates exam custody and signing from the researcher by operating-system account on one machine. Separate hardware or a separate operator, and a release process, are still needed before actual capability qualification.
- Need measured storage and runtime requirements, and license decision for public artifacts.
- No internet retrieval, general-language model, autonomous tool execution, production deployment or AGI in this bootstrap.

G0-D status: Rust CAS and catalog integration, real PostgreSQL migration, backup/restore and the durable ingestion benchmark are implemented and measured (PROGRESS.md, EXPERIMENTS.md E001). Dependency inventory: docs/operations/DEPENDENCIES.md. Hardware inventory does not validate GPU training or cluster scaling.

Open after G0-D:
- Storage device: on the current development machine, large-object ingest is bounded by the storage device, not the CPU (E001; measurements and machine specifications are private). A faster volume for the hot object store is an owner hardware decision.
- Small-object durability: each object costs two durability barriers (its bytes, then its name), which bounds durable ingest, backup and restore of small objects (E001). A store-level group commit was built and measured on 2026-12-18: concurrent puts shared two `syncfs` barriers per group. It was slower than per-object barriers on ext4, whose journal already merges concurrent syncs, so it was not adopted. Workloads with many small objects pack them into shards or manifest segments, as bulk data already is, and ingest with parallel workers.
- No off-host or second-device backup exists yet; backups currently land on the same volume as the store. Choose a backup target on a different physical device.
- Not implemented: Parquet object lists, multi-host backends, TLS for remote catalogs, tombstones for legal deletion. (Token-shard and Safetensors writers exist since G1.)
- Catalog roles: one owner role is used for migrations and publication; separate read-only and evaluator roles are still needed before G1 evaluation work.

Open after G1 (EXPERIMENTS.md E002):
- Multi-digit addition is not learned in G1 (H3 rejected). G1b learns it in distribution (E003) but not for longer operands. Length generalization (addition, reversal) and multi-hop lookup (chain at 53–56%) remain open; R1 (docs/experiments/R1.md) tests lookup traces for chains. G1b changed three things at once; an ablation is needed to attribute the gain.
- The agreement test is at ceiling for every trained model. Harder agreement conditions (nested attractors, long-distance dependencies across a relative clause, unseen nouns) are built into the evaluator's exam (docs/evaluation/EVALUATOR.md); a protocol declares them, and none has yet. They take effect with the next evaluator installation.
- The independent evaluator is installed (contracts/evaluator/installs.md). Its signed statements are kept in its own append-only log; recording them in the PostgreSQL catalog needs an evaluator database role.

Open after B0 (GOAL.md, ADR-023):
- Generalization beyond the trained lengths is the open reasoning problem (E005):
  - Lookup traces generalize chains one hop beyond training (4 hops: 91.6–100%) but not to 5–6 hops (27.0–45.0%, below G1b's 53.6–56.8%).
  - E006 (exploratory) locates the break. R2 performs the lookup at the four answer positions it was trained on, plus one more. From the fifth step it writes an early digit, at any prompt length. Restating each step as its own query does not move the boundary.
  - G1b's chain accuracy comes from picking one of the values in the prompt: 100% with one value, about 1/k with k values.
  - R3 (E007) trained lookup steps at answer positions up to 12 by querying several chains per item; the boundary stayed at 4–5 steps per trace. Training data shaped this way does not make the step repeatable.
  - The step limit is counted from the start of each trace. The remaining lever is a step mechanism whose computation cannot depend on its position within the trace. Isolated trace steps (`model/steps.rs`, PROGRESS.md) are built in the maximal engine. A three-seed pilot on R2's data reached 88.5–99.8% at 5–6 hops with no skill lost, and its errors are no longer early digits at the fifth step (docs/experiments/R4.md). R4 is pre-registered against the Transformer baseline and trained (EXPERIMENTS.md E008); on the candidate side its seeds reach 83.2–100% at 6 hops and 9.2–87.8% at 8 hops. Its independent evaluation needs the evaluator rebuilt and reinstalled by the owner, because the installed evaluator refuses checkpoint format version 2.
  - Reversal collapses at 11–12 letters, and addition does not reach 4 or more digits, for every candidate (E004, E005).
  - Each change aimed at these goes through a registered, bounded experiment against the Transformer baseline (ADR-027).
- The only natural-language data is the synthetic English grammar. B1 needs reviewed, rights-cleared English corpora and human-written dialogue. The owner authorized acquisition and local ingestion on 2026-12-18. All source downloads passed publisher checksums; the five raw objects have been staged and approved, and corpus normalization is in progress.
- Tokenizer v1 is byte-level (257 symbols). Tokenizer v2 (byte-level BPE, its own identity) is built, but it can be fitted only once the corpus is acquired and the evaluator has held out its documents.
- Training uses one GPU. Data-parallel and then tensor-parallel training, with a deterministic collective order, come when more than one device is available.
- `noetaryn chat` is built but has no dialogue checkpoint to serve. Conversation evaluation code is built and tested on fixtures; the real protocol and private questions await independent preparation. Memory, routing and metacognitive components are not implemented yet.
