# NOETARYN — Advanced General Intelligence Research

**Beyond memorization. Towards general intelligence.**

NOETARYN is an independent research initiative investigating artificial general intelligence (AGI) through a brain-inspired cognitive architecture: learning mechanisms, differentiated memory, reasoning, knowledge acquisition and cross-domain generalization. Its charter, decisions and experiment records up to December 2026 remain in the Git history (commit e1c71db). The long-term research objective is general intelligence, not a claim that AGI has been achieved.

Research explores learning and reasoning from first principles, with locally developed models and evidence-driven evaluation.

## Research questions
- How can systems acquire useful, transferable skills while retaining prior capabilities?
- How can generalization, reasoning, uncertainty and knowledge use be measured across unfamiliar tasks?
- How can AI assist scientific investigation while independent evaluation and human authorization remain effective?
- Which architectures offer the best measured capability at a given resource budget?

## Status
**Early research initiative.** The durable storage and catalog foundation (G0-D), from-scratch neural baselines on a native CUDA backend (G1, G1b) and an independent evaluator are implemented and tested; their records are in the Git history up to commit e1c71db. No AGI, superintelligence, or trained foundation-model release is claimed. Results will be published selectively when reviewed, with reproducibility details and limitations where appropriate.

## Source code
Since 2026-12-17 the research source code is developed in this repository (owner decision; see [PUBLICATION.md](PUBLICATION.md)). Credentials, private data, raw hardware inventory and blind evaluation material are never committed here.

| Path | Contents |
|---|---|
| `crates/noetaryn-store` | Rust content-addressed object store (SHA-256), canonical and segmented manifests, safetensors and token-shard formats |
| `crates/noetaryn-catalog` | PostgreSQL catalog: pinned forward-only migrations, transactional publication, rights admission, integrity checks, backup/restore |
| `crates/noetaryn-cli` | `noetaryn-store` operator CLI and the E001 storage benchmark |
| `crates/noetaryn-tokenizer` | Versioned lossless tokenizers: v1 (bytes) and v2 (byte-level BPE with document and role tokens) |
| `crates/noetaryn-data` | Offline corpus intake: rights review, normalization, deduplication, training pools, tokenizer fitting and token shards |
| `crates/noetaryn-learn` | From-scratch training (native CUDA and cuBLAS, validated against a CPU reference), synthetic data generators, evaluation |
| `crates/noetaryn-eval` | Independent evaluator: hidden exams, exposure exclusion, OpenSSH-signed scores and decisions |
| `crates/noetaryn-cognition` | Cognitive messages, bounded working context, reviewed semantic and procedural records |
| `crates/noetaryn` | `noetaryn chat` and `noetaryn recall`: the Brain's conversation pipeline over admitted statements, and explicitly selected reviewed memory inference |
| `db/migrations`, `contracts` | SQL schema and storage contract |
| `noetaryn`, `tests`, `tools` | G0 Python reference harness and contract tests |
| `docs` | Architecture, storage, data, evaluation, safety, hardware and research gates |
| `AGENTS.md` | Instructions for contributors and coding agents, and the folder map that `tools/checks/layout.py` enforces |

Requirements: Rust 1.89+, PostgreSQL 18 client and server tools (`pg_config --bindir` or `NOETARYN_PG_BINDIR`), Python 3.11+. No containers.

```bash
cargo test --offline --workspace                 # integration tests start private native PostgreSQL clusters
python3 -m unittest discover -s tests -v
cargo build --offline --release -p noetaryn-cli
```

The catalog connection is read from `--pg`, `$NOETARYN_PG`, or `NOETARYN_PG` in a `.env` file in the working directory. Keep that file outside this repository (or git-ignored, mode 0600); a pre-commit check refuses secret files. Corpus ingestion and `noetaryn-learn train --tokens` use the `NOETARYN_PG` environment variable and check current catalog admission before processing training inputs.

The experimental `noetaryn recall` command accepts one question on standard input and an explicitly selected episodic, semantic, associative or procedural memory route from the local operator-controlled catalog. The candidate uses a frozen tokenizer-v2 checkpoint, bounded verified memory context and the existing CUDA decoder. It emits the model answer and retrieval provenance as JSON. Use the current catalog schema and a dedicated read-only `NOETARYN_PG` connection. See [B3](docs/phases/B3.md) for commands, resource limits and the distinction between engineering fixtures and independently measured capabilities.

## License
The software and documentation in this repository are licensed under the [Apache License 2.0](LICENSE) (SPDX: `Apache-2.0`); see also [NOTICE](NOTICE). This covers:
- the Rust source and the CUDA kernels;
- the storage, catalog, testing and evaluation infrastructure;
- the published neural and cognitive architecture;
- the research protocols and the technical documentation.

NOETARYN is open-source **software**, not an open-source AI model. The license does not cover, and this repository does not contain:
- trained model weights, checkpoints and optimizer states;
- training datasets, evaluation data, blind exams and their seeds;
- restricted "super core" material and other private research artifacts;
- hardware inventories and specifications, credentials, and private databases and object stores.

These are maintained separately and are not published.

Third-party components keep their own licenses (docs/operations/DEPENDENCIES.md). In particular, the NVIDIA CUDA driver, NVRTC and cuBLAS are proprietary NVIDIA software: users install them separately, and this repository neither contains nor relicenses them.

**Name and branding.** The Apache License grants no permission to use the NOETARYN name or branding (Section 6), except to describe the origin of the work and to reproduce the NOTICE file. The name is not a registered trademark; the owner keeps whatever rights in it exist.

Contributions: [CONTRIBUTING.md](CONTRIBUTING.md). Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Security reports: [SECURITY.md](SECURITY.md).

## Research disclosure
See [PUBLICATION.md](PUBLICATION.md).
