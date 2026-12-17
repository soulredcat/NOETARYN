# NOETARYN — Advanced General Intelligence Research

**Beyond memorization. Towards general intelligence.**

NOETARYN is an independent research initiative investigating artificial general intelligence (AGI), cognitive architectures, reasoning, continual learning, knowledge acquisition, and cross-domain generalization. The long-term research objective is general intelligence, not a claim that AGI has been achieved.

Research explores learning and reasoning from first principles, with locally developed models and evidence-driven evaluation. Internet access is a potential knowledge source, not a substitute for intelligence. Hardware efficiency is a research objective rather than a mandatory restriction on capability.

## Research questions
- How can systems acquire useful, transferable skills while retaining prior capabilities?
- How can generalization, reasoning, uncertainty and knowledge use be measured across unfamiliar tasks?
- How can AI assist scientific investigation while independent evaluation and human authorization remain effective?
- Which architectures offer the best measured capability at a given resource budget?

## Status
**Early research initiative.** The durable storage and catalog foundation (gate G0-D) is implemented and tested; see PROGRESS.md. No AGI, superintelligence, or trained foundation-model release is claimed. Results will be published selectively when reviewed, with reproducibility details and limitations where appropriate.

## Source code
Since 2026-12-17 the research source code is developed in this repository (owner decision; see [PUBLICATION.md](PUBLICATION.md)). Credentials, private data, raw hardware inventory and blind evaluation material are never committed here.

| Path | Contents |
|---|---|
| `crates/noetaryn-store` | Rust content-addressed object store (SHA-256), canonical and segmented manifests, safetensors and token-shard formats |
| `crates/noetaryn-catalog` | PostgreSQL catalog: pinned forward-only migrations, transactional publication, rights admission, integrity checks, backup/restore |
| `crates/noetaryn-cli` | `noetaryn-store` operator CLI and the E001 storage benchmark |
| `db/migrations`, `contracts` | SQL schema and storage contract |
| `noetaryn`, `tests`, `tools` | G0 Python reference harness and contract tests |
| `docs` | Architecture, storage, data, evaluation, safety, hardware and research gates |
| `PROGRESS.md`, `EXPERIMENTS.md`, `DECISIONS.md`, `ISSUES.md` | Evidence log, experiments, architecture decisions and open issues |

Requirements: Rust 1.85+, PostgreSQL 18 client and server tools (`pg_config --bindir` or `NOETARYN_PG_BINDIR`), Python 3.11+. No containers.

```bash
cargo test --offline --workspace                 # integration tests start private native PostgreSQL clusters
python3 -m unittest discover -s tests -v
cargo build --offline --release -p noetaryn-cli
```

The catalog connection is read from `--pg`, `$NOETARYN_PG`, or `NOETARYN_PG` in a `.env` file in the working directory. Keep that file outside this repository (or git-ignored, mode 0600); a pre-commit check refuses secret files.

## Research disclosure
See [PUBLICATION.md](PUBLICATION.md). No open-source license is granted unless one is explicitly added by the owner; public visibility is not permission to reuse this material.
