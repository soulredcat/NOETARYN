# Open issues

- Need owner-approved hardware, dataset rights, software dependencies, budget and independent evaluator for G1.
- Need neural baselines trained from scratch and diverse independent evaluation tasks.
- The independent evaluator (docs/evaluation/EVALUATOR.md) separates exam custody and signing from the researcher by operating-system account on one machine. Separate hardware or a separate operator, and a release process, are still needed before actual capability qualification.
- Need measured storage and runtime requirements, and license decision for public artifacts.
- No internet retrieval, general-language model, autonomous tool execution, production deployment or AGI in this bootstrap.

G0-D status: Rust CAS and catalog integration, real PostgreSQL migration, backup/restore and the durable ingestion benchmark are implemented and measured (PROGRESS.md, EXPERIMENTS.md E001). Dependency inventory: docs/operations/DEPENDENCIES.md. Hardware inventory does not validate GPU training or cluster scaling.

Open after G0-D:
- Storage device: on the current development machine, large-object ingest is bounded by the storage device, not the CPU (E001; measurements and machine specifications are private). A faster volume for the hot object store is an owner hardware decision.
- Small-object durability: one fsync per object limits durable ingest, backup and restore to about 300 objects/s (E001). Implement group commit (batched durability barriers) before any workload stores many small objects; bulk data already goes into shards.
- No off-host or second-device backup exists yet; backups currently land on the same volume as the store. Choose a backup target on a different physical device.
- Not implemented: Zstandard representations, Parquet object lists, multi-host backends, TLS for remote catalogs, tombstones for legal deletion. (Token-shard and Safetensors writers exist since G1.)
- Catalog roles: one owner role is used for migrations and publication; separate read-only and evaluator roles are still needed before G1 evaluation work.

Open after G1 (EXPERIMENTS.md E002):
- Multi-digit addition is not learned in G1 (H3 rejected). G1b learns it in distribution (E003) but not for longer operands. Length generalization (addition, reversal) and multi-hop lookup (chain at 53–56%) remain open; R1 (docs/experiments/R1.md) tests lookup traces for chains. G1b changed three things at once; an ablation is needed to attribute the gain.
- The agreement test is at ceiling for every trained model; harder agreement items (deeper nesting, longer distances, unseen vocabulary) are needed to rank neural models.
- Validation and exam scoring still run on the CPU. A batched GPU scorer replaces them once it agrees with the CPU scorer (docs/architecture/ACCELERATION.md, next steps).
- The independent evaluator is installed (contracts/evaluator/installs.md). Its signed statements are kept in its own append-only log; recording them in the PostgreSQL catalog needs an evaluator database role.

Open after B0 (GOAL.md, ADR-023):
- R1 was stopped before its decision (docs/experiments/R1.md amendment A2).
  - Whether lookup traces improve chain reasoning and hop generalization is still unanswered.
  - The next reasoning experiment runs once, on the maximal engine (ADR-026), with its own pre-registration and evaluator protocol.
  - The independent evaluator shows that G1b's chain accuracy does not fall from 1–3 to 5–6 hops (53–59%), so the remaining errors are not explained by chain length. Reversal collapses at 11–12 letters, and addition does not reach 4 or more digits (E004).
- The training engine does not yet use the hardware fully (ADR-026). Its matrix products are FP32 on CUDA cores, without tensor cores. Attention, normalization and the optimizer are separate unfused kernels, launched one at a time, and validation and exam scoring run on the CPU. No new experiment trains on it.
- Experiment artifacts are outside the permanent metadata authority. Datasets, token shards, checkpoints and evaluation records of G1, G1b and R1 are content-hashed files with JSON lineage in the private workspace. They are not yet published into the CAS and the PostgreSQL catalog.
- The only natural-language data is the synthetic English grammar. B1 needs reviewed, rights-cleared English corpora and human-written dialogue, and network acquisition needs owner authorization.
- Tokenizer v1 is byte-level (257 symbols). Real text at useful context lengths needs a learned tokenizer with its own versioned identity.
- Training is FP32 on cuBLAS at a 128-token context. Conversation-scale models need BF16 tensor-core matrix products with FP32 accumulation, fused attention and long contexts, validated against the FP32 reference.
- There is no inference interface (`noetaryn chat`), no conversational evaluation protocol, and no memory, routing or metacognitive component yet.
