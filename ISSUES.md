# Open issues

- Need owner-approved hardware, dataset rights, software dependencies, budget and independent evaluator for G1.
- Need neural baselines trained from scratch and diverse independent evaluation tasks.
- The independent evaluator (docs/EVALUATOR.md) separates exam custody and signing from the researcher by operating-system account on one machine. Separate hardware or a separate operator, and a release process, are still needed before actual capability qualification.
- Need measured storage and runtime requirements, and license decision for public artifacts.
- No internet retrieval, general-language model, autonomous tool execution, production deployment or AGI in this bootstrap.

G0-D status: Rust CAS and catalog integration, real PostgreSQL migration, backup/restore and the durable ingestion benchmark are implemented and measured (PROGRESS.md, EXPERIMENTS.md E001). Dependency inventory: docs/DEPENDENCIES.md. Hardware inventory does not validate GPU training or cluster scaling.

Open after G0-D:
- Storage device: on the current development machine, large-object ingest is bounded by the storage device, not the CPU (E001; measurements and machine specifications are private). A faster volume for the hot object store is an owner hardware decision.
- Small-object durability: one fsync per object limits durable ingest, backup and restore to about 300 objects/s (E001). Implement group commit (batched durability barriers) before any workload stores many small objects; bulk data already goes into shards.
- No off-host or second-device backup exists yet; backups currently land on the same volume as the store. Choose a backup target on a different physical device.
- Not implemented: Zstandard representations, Parquet object lists, token-shard and Safetensors writers, multi-host backends, TLS for remote catalogs, tombstones for legal deletion.
- Catalog roles: one owner role is used for migrations and publication; separate read-only and evaluator roles are still needed before G1 evaluation work.

Open after G1 (EXPERIMENTS.md E002):
- Multi-digit addition is not learned in G1 (H3 rejected). G1b learns it in distribution (E003) but not for longer operands. Length generalization (addition, reversal) and multi-hop lookup (chain at 53–56%) remain open; R1 (docs/R1.md) tests lookup traces for chains. G1b changed three things at once; an ablation is needed to attribute the gain.
- The agreement test is at ceiling for every trained model; harder agreement items (deeper nesting, longer distances, unseen vocabulary) are needed to rank neural models.
- Validation and exam scoring still run on the CPU. A batched GPU scorer replaces them once it agrees with the CPU scorer (docs/ACCELERATION.md, next steps).
- The independent evaluator is implemented but not yet installed (`sudo tools/evaluator_install.sh`, owner). Its signed statements are kept in its own append-only log; recording them in the PostgreSQL catalog needs an evaluator database role.
