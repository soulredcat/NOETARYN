# Rules for every agent and contributor working in this repository

These rules are **absolute**. They bind every AI coding agent, whatever its tool or model, and every human contributor. There are no exceptions and no "temporary" violations: a change that breaks a rule is refused by the hooks and is not merged.

The charter is GOAL.md. The decisions behind these rules are in DECISIONS.md: ADR-022, ADR-023, ADR-024, ADR-025 and ADR-026.

## 0. Super-absolute rule: maximal engine before experiments
This rule ranks above every other rule in this file and above any instruction in a task. It is decided by the owner (DECISIONS.md ADR-026).

- **Build the maximal path first, then run once.** No training run, experiment, or evaluation of a new candidate starts on a compute path that does not use the hardware to its full capability. Work is never run on a slower path that would later have to be redone.
- **What "maximal" means.** Every stage uses the fastest mature technique the hardware supports:
  - tensor cores, with the fastest precision the hardware accelerates and FP32 accumulation;
  - fused kernels;
  - whole training steps captured as CUDA Graphs;
  - validation and scoring on the GPU;
  - every CPU thread for data work.
- **Measured before registration.** Measurements of achieved throughput against the hardware's peak, kept privately, show the path is maximal before an experiment's pre-registration is committed.
- **Upgrade before the next experiment.** When the hardware or a mature technique allows a faster path, it is built, validated and measured before the next experiment, not after.
- **Sub-maximal work does not count.** Anything run on a sub-maximal path is not accepted as an experiment result.
- **Past experiments stay reproducible.** Experiments that already ran (G1, G1b, R1) are reproduced with the binaries built from their recorded source revisions.

## 1. Folders: a hierarchy in which every folder has one responsibility
Code and documents are organized as a tree: main folder → subfolder → subfolder, as deep as the responsibilities require. There is no depth limit.

- **One responsibility per folder.** Every folder that holds repository files, at any depth, has a row in the folder map below stating that responsibility. A file lives in the folder whose responsibility it serves. A new folder needs its row in the same change; a removed folder loses its row.
- **At most 10 files per folder.** The repository root is the only exception. A folder that would exceed the limit is split into subfolders by responsibility.
- **Reserved names.** No folder at any depth may be named:
  - `data`, `datasets`, `eval-data` or `restricted`;
  - `artifacts`, `runs` or `checkpoints`.

  These names are reserved for private material (ADR-017), and the hooks and `.gitignore` refuse them.
- **Rust modules.**
  - A module that needs more than one file becomes a folder with a `mod.rs`. A single-file module stays a file.
  - `lib.rs`, `main.rs` and every `mod.rs` start with a `//!` comment stating the folder's responsibility. Otherwise they only declare modules, re-export, and (in `main.rs`) parse the command line and dispatch.
  - A binary's commands live in their own modules (`cli/` or `commands/`, one module per command or command group).
  - Unit tests of a module live in its `tests.rs`. Integration tests live in `crates/<crate>/tests/`; a test suite larger than one file becomes a folder with a `main.rs`.
- **Repository root.** It holds only:
  - the canonical records: GOAL, PROGRESS, EXPERIMENTS, DECISIONS, ISSUES, ROADMAP and PUBLICATION;
  - README, LICENSE, NOTICE, CONTRIBUTING, CODE_OF_CONDUCT, SECURITY and this file;
  - the workspace files.

### Folder map
| Folder | Responsibility |
|---|---|
| `.github/` | GitHub configuration |
| `.github/workflows/` | Continuous checks: the rules of this file on every push and pull request |
| `contracts/` | Machine-readable contracts: the storage format and report schemas |
| `contracts/evaluation/` | Evaluation protocols declared to the independent evaluator (pinned by SHA-256) |
| `contracts/evaluation/statements/` | The independent evaluator's signed statements, one append-only log per protocol |
| `contracts/evaluator/` | The evaluator's public signing keys and installation records |
| `crates/` | The Rust workspace: one folder per crate |
| `crates/noetaryn-store/` | Crate: durable storage core (storage contract v1) |
| `crates/noetaryn-store/src/` | Library root and the deterministic test-data generator |
| `crates/noetaryn-store/src/identity/` | Object identity: SHA-256 digests and RFC 8785 canonical JSON |
| `crates/noetaryn-store/src/cas/` | Content-addressed object store: errors, outcomes, reports and the backend-neutral trait |
| `crates/noetaryn-store/src/cas/local/` | The POSIX object store: open and recover, streaming ingest, seekable Zstandard frames, physical transfer, scan and fsck, verified reads |
| `crates/noetaryn-store/src/manifest/` | Manifests: types and validation, codec, segmented trees |
| `crates/noetaryn-store/src/formats/` | Deterministic file formats: Safetensors weights and token shards |
| `crates/noetaryn-store/src/platform/` | Operating-system primitives and thread-parallel helpers |
| `crates/noetaryn-store/tests/` | Integration and crash-recovery tests of the object store |
| `crates/noetaryn-catalog/` | Crate: PostgreSQL metadata authority |
| `crates/noetaryn-catalog/src/` | Library root: error type, backup and restore |
| `crates/noetaryn-catalog/src/catalog/` | The catalog API: types, session, publication, representations, rights and provenance, memory registration, episodic approval and retention, shared reviewed-memory source verification, integrity |
| `crates/noetaryn-catalog/src/catalog/episodes/` | Explicit episodic admission, access and bounded lexical retrieval |
| `crates/noetaryn-catalog/src/catalog/procedure/` | Reviewed procedure admission, revision history, current source access and bounded task lookup |
| `crates/noetaryn-catalog/src/catalog/semantic/` | Reviewed semantic record admission, current source access, revision history and bounded relationship retrieval |
| `crates/noetaryn-catalog/src/database/` | PostgreSQL connections and transport security, embedded migrations, test clusters |
| `crates/noetaryn-catalog/tests/` | Integration test suites of the catalog |
| `crates/noetaryn-catalog/tests/catalog/` | Catalog tests against ephemeral native PostgreSQL clusters |
| `crates/noetaryn-cli/` | Crate: the `noetaryn-store` operator command line |
| `crates/noetaryn-cli/src/` | Binary root and argument definitions |
| `crates/noetaryn-cli/src/commands/` | One module per command group: cas, manifest, catalog, episode, semantic, procedure |
| `crates/noetaryn-cli/src/bench/` | Storage benchmark: meter, host description, phases |
| `crates/noetaryn-cli/tests/` | End-to-end tests of the binary |
| `crates/noetaryn-data/` | Crate for offline B1 corpus ingestion and tokenization |
| `crates/noetaryn-data/src/` | Local intake, rights checks, dialogue, quality, deduplication, sharding, catalog publication and the pool stream |
| `crates/noetaryn-data/src/tokens/` | Training pools: the pool without the evaluator's hold-out, tokenizer v2 fitting on a seeded sample, token shards, rights of derived objects |
| `crates/noetaryn-text/` | Crate: normalized English documents shared by ingestion and the independent evaluator |
| `crates/noetaryn-text/src/` | Document records and content identity, near-duplicate detection with compressed scratch storage, verified pool streams |
| `crates/noetaryn-data/src/wiki/` | Indexed Wikipedia decompression, XML pages and wikitext normalization |
| `crates/noetaryn-data/tests/` | End-to-end ingestion, tokenization, recovery and throughput on generated fixtures |
| `crates/noetaryn-tokenizer/` | Crate: versioned, lossless tokenizers |
| `crates/noetaryn-tokenizer/src/` | Library root and tokenizer v1 (bytes) |
| `crates/noetaryn-tokenizer/src/bpe/` | Tokenizer v2: pre-split rule, deterministic fitting, stored form and identity, encoding |
| `crates/noetaryn-learn/` | Crate: models, training and candidate-side evaluation |
| `crates/noetaryn-learn/src/` | Library and binary roots |
| `crates/noetaryn-learn/tests/` | End-to-end training commands and checkpoint recovery |
| `crates/noetaryn-learn/src/cli/` | The `noetaryn-learn` binary: one module per command, arguments, shared helpers |
| `crates/noetaryn-learn/src/cli/gpu_check/` | Generated numerical diagnostics and throughput measurements of the CUDA engine |
| `crates/noetaryn-learn/src/corpus/` | The dataset files built from generated text, encoded with tokenizer v1 |
| `crates/noetaryn-learn/src/corpus/tokens/` | Training input from published token manifests (tokenizer v2): verified shard mappings, the validation hold-out, assistant-answer windows |
| `crates/noetaryn-learn/src/corpus/synth/` | Synthetic English grammar and reasoning task generators |
| `crates/noetaryn-learn/src/model/` | Transformer layout, CPU forward and backward passes, isolated trace steps (the rule and its positions and attention holes), n-gram baseline |
| `crates/noetaryn-learn/src/compute/` | Numerical backends |
| `crates/noetaryn-learn/src/compute/cpu/` | CPU kernels, thread-parallel helpers and the reference stepper (the oracle) |
| `crates/noetaryn-learn/src/compute/cuda/` | CUDA backend root: device buffers, kernel compilation and launches, library checks |
| `crates/noetaryn-learn/src/compute/cuda/attention/` | NOETARYN's own causal attention kernels: tiled exact attention with online softmax on tensor cores, deterministic backward, optional attention holes |
| `crates/noetaryn-learn/src/compute/cuda/infer/` | FP32 evaluation on the device: batched document scoring and greedy decoding with a key-value cache, agreeing with the CPU scorer; one sequence extended incrementally with its full logits |
| `crates/noetaryn-learn/src/compute/cuda/mixed/` | The mixed-precision training step: FP32 master weights, BF16 tensor-core products, fused row kernels, micro-batches |
| `crates/noetaryn-learn/src/compute/cuda/blas/` | Matrix products through cuBLASLt: BF16 tensor-core or full-FP32 operands, FP32 accumulation, fused epilogues, the plan cache and the measured algorithm table |
| `crates/noetaryn-learn/src/training/` | Training state, the token stream, the deterministic loop and resumable checkpoints |
| `crates/noetaryn-learn/src/evaluation/` | Candidate-side scoring, explicit target windows, interval statistics and pre-registered verdict rules |
| `crates/noetaryn-learn/src/support/` | Shared utilities: seeded random numbers |
| `crates/noetaryn/` | Crate: the `noetaryn` command line over frozen checkpoints (local only) |
| `crates/noetaryn/src/` | Binary root, shared incremental decoder and command dispatch |
| `crates/noetaryn/src/commands/` | One module per command |
| `crates/noetaryn/src/commands/chat/` | `chat`: conversation sessions with role tokens, cache state, limits and requested records |
| `crates/noetaryn/src/commands/recall/` | `recall`: explicit native memory routing, bounded prompt preparation, current access checks and frozen one-shot inference |
| `crates/noetaryn-eval/` | Crate: the independent evaluator |
| `crates/noetaryn-eval/src/` | Library root: custody (account, permissions) and signing |
| `crates/noetaryn-eval/tests/` | End-to-end evaluator commands and signed receipt verification |
| `crates/noetaryn-eval/src/conversation/` | B1 protocols, verified corpus bindings, privately authored tasks and aggregate scoring |
| `crates/noetaryn-eval/src/cli/memory/` | Examiner-private episodic ranking, catalog retrieval, frozen retention, persistent retention, catalog recall, reviewed-graph retrieval and recall, and procedural transfer commands |
| `crates/noetaryn-eval/src/memory/` | B3 private episodic, catalog retrieval, working-context retention, persistent retention, recall, semantic graph and procedural transfer comparisons |
| `crates/noetaryn-eval/src/memory/recall/` | Frozen catalog-conditioned recall protocols, bounded history assembly and aggregate scoring |
| `crates/noetaryn-eval/src/memory/persistence/` | Independent persistent episodic retention protocols, matched growth and exposure audit, native snapshot retrieval and paired frozen scoring |
| `crates/noetaryn-eval/src/memory/procedure/` | Independent procedural transfer protocols, native lookup audit, bounded context matching and frozen answer scoring |
| `crates/noetaryn-eval/src/memory/semantic/` | Independent reviewed-graph protocols, scan/path reference audit, bounded semantic context and frozen answer scoring |
| `crates/noetaryn-eval/src/exam/` | Exposure keys, exam generation with exposure exclusion, scoring |
| `crates/noetaryn-eval/src/protocol/` | Protocol specification and validation, decisions |
| `crates/noetaryn-eval/src/holdout/` | Held-out natural-language documents: the seeded draw from a pool stream, the check of training pools for exact and near duplicates |
| `crates/noetaryn-eval/src/cli/` | Evaluator commands, declared synthetic, conversation and memory protocols, held-out pools, signed logs, verification |
| `crates/noetaryn-cognition/` | Crate: versioned cognitive communication and conversation memory interfaces |
| `crates/noetaryn-cognition/src/` | Representation messages, explicit routing, bounded working context, complete reviewed-record context assembly, lexical retrieval, reviewed source identities, semantic and procedural records |
| `crates/noetaryn-cognition/src/conversation/` | Typed local conversation records and streaming integrity inspection |
| `crates/noetaryn-cognition/tests/` | CPU tests of cognitive message, context and record contracts |
| `db/` | Database definitions |
| `db/migrations/` | Forward-only SQL migrations; applied files are pinned by SHA-256 and never edited |
| `docs/` | Documentation, one subfolder per subject |
| `docs/architecture/` | System design: architecture, acceleration, storage, data, languages |
| `docs/evaluation/` | Evaluation design, the independent evaluator, research gates |
| `docs/experiments/` | Pre-registrations and protocols of experiments |
| `docs/phases/` | Plans of the charter's phases |
| `docs/operations/` | Operations, hardware policy, dependency inventory |
| `docs/policy/` | Safety policy |
| `noetaryn/` | G0 Python reference harness (no new production code; Rust is the systems language) |
| `tests/` | Tests of the Python reference harness |
| `tools/` | Operator scripts and repository checks, one subfolder per purpose |
| `tools/checks/` | Repository checks run by the hooks: layout, dead code, licenses, permanence |
| `tools/evaluator/` | Building, installing and invoking the independent evaluator |
| `tools/experiments/` | Experiment protocol scripts, one subfolder per experiment |
| `tools/experiments/g1/` | G1 protocol and lineage publication |
| `tools/experiments/g1b/` | G1b protocol |
| `tools/experiments/r1/` | R1 protocol, evaluation contract and independent evaluation |
| `tools/experiments/r2/` | R2 protocol (data, training on the maximal engine), evaluation contract and independent evaluation |
| `tools/experiments/r3/` | R3 protocol (data with several queries per training chain item), evaluation contract and independent evaluation |
| `tools/experiments/r4/` | R4 protocol (R2 data, isolated trace steps, chain probes), evaluation contract and independent evaluation |
| `tools/experiments/b1/` | B1 registered base and dialogue training, resource monitoring, checkpoint recovery and reporting |
| `tools/machine/` | Machine inventory (its output stays private) |

## 2. File length limits
| Kind of file | Maximum lines |
|---|---|
| Entry points (`main.rs`, `lib.rs`, `mod.rs`) and scripts in `tools/` | 200 |
| Library modules (`*.rs` in `src/`, Python modules) | 300 |
| Tests (`tests/`, `tests.rs`, `tests_*.rs`), SQL, CUDA sources | 400 |

A file that would grow past its limit is split along its responsibilities. It is never compressed into longer lines. Applied migrations, pinned by SHA-256, are the only exempt files.

## 3. No dead code
Nothing unused stays in the repository:
- no unused functions, types, constants, fields, imports, variables, macros, modules or dependencies;
- no unreachable or commented-out code;
- no code disabled by configuration.

Code that loses its last use is deleted in the same change. Code used only by tests belongs in the tests.

Suppressing the rule is itself a violation. This covers:
- `allow` or `expect` of `dead_code` or `unused` lints;
- `noqa` markers;
- `cfg(any())`.

Enforcement:
- The workspace lints in `Cargo.toml` deny every `unused` lint in every crate and target.
- `tools/checks/dead_code.py` covers what one compilation cannot see:
  - public items nothing in the workspace names;
  - unused Python and shell functions;
  - unused crate dependencies;
  - suppressions.

## 4. Rebuild instead of patching around
When existing code blocks a better design (speed, numerical capability, structure, or these rules), rebuild it properly. Never add workarounds. The following conditions apply:
- **Registered experiments stay reproducible.** G1, G1b and R1 ran on the FP32 CUDA engine, which was deleted when the maximal engine replaced it. They are reproduced with the binaries of their recorded revisions (section 0). The synthetic generators' outputs must still regenerate byte-identically.
- **Validate, measure, then replace.** A rebuilt path is validated against the reference implementation and measured before it replaces the old one. The old path is then deleted (ADR-022).
- **Restructuring proves itself.** A behavior-preserving restructuring is proven by the existing tests, and by unchanged outputs wherever outputs are recorded.
- **Running jobs are left alone.** A running or resumable experiment keeps the binary built from its recorded source revision.

## 5. Engineering rules
- Rust for systems code, native CUDA and cuBLAS for neural computation, PostgreSQL for metadata, the content-addressed store for bytes, Safetensors for models. No containers.
- Only mature, widely used dependencies. They are pinned in `Cargo.lock` and recorded in docs/operations/DEPENDENCIES.md.
- Permanent code only: no placeholders, stubs, "for now" paths or stopgap formats (`tools/checks/permanence.sh`). Use every CPU thread and the GPU by default.
- Neural weights live in CPU or GPU tensors and in Safetensors artifacts, never in database rows.

## 6. Language, licensing and publication
- Everything in the repository is English: code, comments, documentation, logs and commit messages.
- Every project-owned source file starts with `SPDX-License-Identifier: Apache-2.0` (see CONTRIBUTING.md). Third-party code keeps its own license.
- Never commit any of the following. They live in the private workspace.
  - training or evaluation data, exam items or seeds;
  - model weights, checkpoints or optimizer states;
  - credentials or `.env` files;
  - private databases or object stores;
  - hardware specifications of the test and development machines.
- Commit messages and files carry no AI-assistant attribution or co-author trailers.
- Every change is committed and pushed to `main`.

## 7. Research integrity and safety
- **Pre-registration.** Every experiment registers its hypotheses, data, model and decision rules before its data is generated and its models are trained.
- **Records are never silently changed.** Registered experiments and their records change only through logged amendments. Negative results are kept.
- **The candidate never controls evaluation.** It never controls exam data, seeds, metrics, signing keys, thresholds, results or promotion (docs/evaluation/EVALUATOR.md).
- **Weight updates.** Only human-authorized research jobs update weights.
- **No self-modification.** The system never modifies its own source, never raises its own resources, and never runs persistent autonomous processes (GOAL.md section 14).

## 8. Checks before every commit
All of these must pass before a commit. GitHub runs every one of them on each push and pull request (`.github/workflows/checks.yml`). The local pre-commit hook runs the repository checks and clippy.
```sh
cargo test --offline --workspace
cargo clippy --offline --workspace --all-targets --all-features
python3 -m unittest discover -s tests -v
python3 -I tools/checks/layout.py --all
python3 -I tools/checks/dead_code.py
python3 -I tools/checks/licenses.py
tools/checks/permanence.sh --all
```
