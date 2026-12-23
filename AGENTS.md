# Rules for every agent and contributor working in this repository

These rules are **absolute**. They bind every AI coding agent, whatever its tool or model, and every human contributor. There are no exceptions and no "temporary" violations: a change that breaks a rule is refused by the hooks and is not merged.

The charter is GOAL.md. The decisions behind these rules are in DECISIONS.md: ADR-022, ADR-023, ADR-024, ADR-025, ADR-033, ADR-035 and ADR-043.

## Permanent research and engineering mandate
This mandate is the owner's (DECISIONS.md ADR-033). It governs **all development in this repository, not only neural architecture**: storage and the catalog, data ingestion and tokenizers, training, engines and kernels, evaluation, memory and cognition, tools, checks and documentation. Its parts are numbered M1–M10, apart from the numbered rules below (sections 0–8), which enforce it in this repository. Where both apply, the stricter binds.

### M1. Primary mission
NOETARYN is a brain-centric intelligence research system, not merely another conventional large language model.

Its development must prioritize advanced intelligence, reasoning, memory, cognition, learning, verification, computational efficiency, and long-term architectural evolution.

The original Brain concept must remain the central identity of NOETARYN.

### M2. Frontier technology requirement
Every subsystem, algorithm, architecture, data structure, computational kernel, and engineering implementation must be evaluated against the latest relevant scientific research and modern engineering practices.

Before implementing a significant component:
- Research current frontier technologies.
- Examine original scientific publications.
- Identify limitations in existing approaches.
- Compare relevant architectural alternatives.
- Evaluate computational and cognitive efficiency.
- Determine whether a superior original approach can be developed.

Do not automatically adopt conventional implementations merely because they are popular, familiar, or easier to develop.

The newest technology is not automatically the best technology. Technical superiority must be demonstrated.

### M3. Original research and innovation
NOETARYN must not be limited to reproducing existing AI architectures.

When existing technologies have fundamental limitations, investigate original solutions through:
- Novel neural architectures.
- Novel cognitive mechanisms.
- Novel memory representations.
- Novel reasoning algorithms.
- Novel learning mechanisms.
- Novel optimization techniques.
- Novel subsystem communication protocols.
- Novel computational strategies.
- Novel knowledge verification methods.

Existing research should serve as a scientific foundation, not as a limitation on architectural creativity.

Original approaches must be mathematically coherent, experimentally testable, reproducible, and independently evaluated.

Do not claim novelty or superiority without supporting evidence.

### M4. Brain-centric architecture
Preserve and advance the complete NOETARYN Brain concept, including:
- Neural processing.
- Cognitive communication.
- Working memory.
- Episodic memory.
- Semantic memory.
- Associative memory.
- Procedural memory.
- Adaptive neural memory.
- Cognitive processing.
- Recursive reasoning.
- Continual learning.
- Knowledge verification.
- Metacognition.
- World modeling.
- Adaptive computational allocation.

Preserve all established B2, B3, and B4 functional objectives while improving their underlying implementations whenever justified.

Language generation must remain one capability of the Brain rather than define the entire intelligence architecture.

### M5. Zero legacy policy
Maintain one unified, advanced active architecture.

Do not retain:
- Legacy execution modes.
- Backward compatibility layers.
- Deprecated algorithms.
- Obsolete neural architectures.
- Redundant implementations.
- Dead code.
- Unnecessary dependencies.
- Abandoned experiments.
- Obsolete configuration formats.
- Historical checkpoint compatibility loaders.

Once a superior replacement is qualified, completely remove the superseded implementation from the active repository.

Preserve necessary historical research artifacts outside the active source tree.

### M6. Computational architecture
Neural and cognitive computation is technology agnostic: each component is implemented in Python, Rust, Triton or CUDA, whichever its validation and measurements justify (ADR-035).

Research and apply appropriate modern techniques for:
- Tensor Core utilization.
- Fused computational kernels.
- Memory bandwidth optimization.
- Mixed-precision computation.
- Adaptive computation.
- Parallel execution.
- Numerical stability.
- Efficient recurrent computation.
- Sparse and selective activation.
- Hardware-aware execution.

Performance claims must be supported by measurements on relevant hardware.

### M7. Intelligence and learning efficiency
Optimize for intelligence rather than parameter count alone.

Primary research metrics must include:
- Capability per parameter.
- Reasoning quality per unit of computation.
- Learning efficiency per training token.
- Knowledge retention.
- Generalization.
- Sample efficiency.
- Memory efficiency.
- Energy efficiency.
- Factual reliability.
- Uncertainty calibration.
- Out-of-distribution performance.

Do not assume that increasing model size is the best solution to an intelligence limitation.

### M8. Independent scientific qualification
Every significant architectural replacement must undergo:
- Mathematical validation.
- CPU reference validation.
- CPU/CUDA numerical parity testing.
- Gradient verification.
- Numerical stability testing.
- Controlled ablation studies.
- Independent capability evaluation.
- Generalization testing.
- Knowledge retention testing.
- Regression testing.
- Computational benchmarking.
- Reproducibility verification.

Use matched parameter, data, and computational budgets where appropriate.

Do not modify evaluation criteria to manufacture successful results.

### M9. Long-term evolution
Design NOETARYN to support future scientific and technological discoveries without accumulating legacy implementations.

Future self-improvement research must operate through isolated experiments, externally controlled resource limits, immutable evaluation criteria, independent qualification, and authorized deployment.

The system being evaluated must not control its own qualification or deployment authority.

### M10. Final engineering standard
NOETARYN must continuously pursue:
- Frontier technology.
- Original scientific innovation.
- Brain-centric intelligence.
- Architectural simplicity.
- Maximum justified computational efficiency.
- Verified capability improvements.
- Clean implementations.
- Zero unnecessary legacy.

Never introduce complexity without demonstrated value.

Never retain inferior technology solely because it already exists.

Never sacrifice scientific integrity for impressive claims.

Build the most capable architecture supported by reproducible evidence, and create new technology when existing approaches are insufficient.

## 0. Super-absolute rule: stage-gate development
This rule ranks above every other rule in this file and above any instruction in a task. It is decided by the owner (DECISIONS.md ADR-035, which replaces ADR-026).

- **Stages in dependency order.** Development follows the stages in ROADMAP.md. A stage starts only when the stages it depends on have passed their Exit Gates. Full training starts only after the supporting Brain systems and knowledge admission have passed theirs, so initial language training is the last stage.
- **Four gates.**
  - *Entry Gate*: the stage's dependencies have passed, and its question, success criteria, budgets and evaluation are recorded before work starts.
  - *Innovation Gate*: every new or replacement mechanism, original or taken from a frontier reference, beats the component it would replace and the strongest alternative weighed, in a controlled comparison with matched parameter, data and compute budgets. A frontier reference is never assumed superior. A conventional component listed in docs/architecture/MODERNIZATION.md is replaced by its modern target without this veto (ADR-044): the comparison is still run and recorded, and the Innovation Gate decides between modern alternatives.
  - *Validation Gate*: the mechanism passes the qualification of M8: mathematical validation, CPU reference, CPU/GPU parity, gradient checks, numerical stability, generalization, retention, regression and reproducibility.
  - *Exit Gate*: the independent evaluator scores the result against the criteria recorded at entry, the superseded implementation is removed (M5), and the records are updated.
- **Prototype, validate, profile, optimize.**
  - *Prototype*: a mechanism is first built as the simplest correct implementation, in whichever of Python, Rust, Triton or CUDA answers its research question fastest.
  - *Validate*: it passes its Innovation and Validation Gates at the smallest scale that answers the question.
  - *Profile*: the validated design is measured end to end to find where time and memory go.
  - *Optimize*: the parts that dominate are rebuilt with the fastest mature techniques the hardware supports (tensor cores with FP32 accumulation, fused kernels, CUDA Graphs, scoring on the GPU, every CPU thread for data work) and checked against the prototype's numerics.
- **Scale only on qualified, optimized paths.** Full training and large registered runs use only mechanisms that passed their gates, on a path that was profiled and optimized. Its throughput against the hardware's peak is measured privately before authorization.
- **Short tests until the modern model exists.** Until the modern release model is trained, every test, check, probe, pilot and benchmark finishes within five minutes and the release training is the only long run; the cap is lifted once that model exists (ADR-044).
- **The model first.** Until the first release, work serves the mature release model; optimization beyond what its training needs follows the release, when the stages restart at stage 1 (ADR-044).
- **One active implementation.** A prototype becomes the optimized implementation or is removed once its question is answered. Two implementations of one mechanism coexist only inside the qualification that decides between them.
- **Past experiments stay reproducible.** Experiments that already ran are reproduced with the binaries built from their recorded source revisions.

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
| `crates/noetaryn-store/src/cas/local/` | The POSIX object store: open and recover, streaming ingest, seekable Zstandard frames, physical transfer, scan and fsck, verified reads, legal erasure |
| `crates/noetaryn-store/src/manifest/` | Manifests: types and validation, codec, segmented trees |
| `crates/noetaryn-store/src/formats/` | Deterministic file formats: Safetensors weights and token shards |
| `crates/noetaryn-store/src/platform/` | Operating-system primitives and thread-parallel helpers |
| `crates/noetaryn-store/tests/` | Integration and crash-recovery tests of the object store |
| `crates/noetaryn-catalog/` | Crate: PostgreSQL metadata authority |
| `crates/noetaryn-catalog/src/` | Library root: error type |
| `crates/noetaryn-catalog/src/backup/` | Consistent snapshot backups, non-destructive restores, and propagation of legal deletions to existing backups |
| `crates/noetaryn-catalog/src/catalog/` | The catalog API: types, session, publication, representations, rights and provenance, memory registration, episodic approval and retention, shared reviewed-memory source verification, integrity, tombstones for legal deletion |
| `crates/noetaryn-catalog/src/catalog/episodes/` | Explicit episodic admission, access, bounded lexical retrieval and the derived lexical index |
| `crates/noetaryn-catalog/src/catalog/procedure/` | Reviewed procedure admission, revision history, current source access and bounded task lookup |
| `crates/noetaryn-catalog/src/catalog/semantic/` | Reviewed semantic record admission with the knowledge admission engine's decision on each new claim, current source access, revision history and bounded relationship retrieval |
| `crates/noetaryn-catalog/src/database/` | PostgreSQL connections and transport security, embedded migrations, test clusters |
| `crates/noetaryn-catalog/tests/` | Integration test suites of the catalog |
| `crates/noetaryn-catalog/tests/catalog/` | Catalog tests against ephemeral native PostgreSQL clusters |
| `crates/noetaryn-cli/` | Crate: the `noetaryn-store` operator command line |
| `crates/noetaryn-cli/src/` | Binary root and argument definitions |
| `crates/noetaryn-cli/src/commands/` | One module per command group: cas, manifest, catalog, episode, semantic, procedure |
| `crates/noetaryn-cli/src/bench/` | Storage benchmark: meter, host description, phases |
| `crates/noetaryn-cli/tests/` | End-to-end tests of the binary |
| `crates/noetaryn-data/` | Crate for offline B1 corpus ingestion and tokenization |
| `crates/noetaryn-data/src/` | Local intake, rights checks, dialogue, admission of every unit by the knowledge admission engine and its published reference model, deduplication, sharding, the decision ledger, catalog publication and the pool stream |
| `crates/noetaryn-data/src/tokens/` | Training pools: the pool without the evaluator's hold-out, tokenizer v2 fitting on a seeded sample, token shards, rights of derived objects |
| `crates/noetaryn-text/` | Crate: normalized English documents shared by ingestion and the independent evaluator |
| `crates/noetaryn-text/src/` | Document records and content identity, near-duplicate detection with compressed scratch storage, verified pool streams |
| `crates/noetaryn-data/src/wiki/` | Indexed Wikipedia decompression, XML pages and wikitext normalization |
| `crates/noetaryn-data/tests/` | Integration test suites of the crate |
| `crates/noetaryn-data/tests/ingestion/` | End-to-end ingestion through the admission engine, reference fitting, training pools, tokenization, recovery and throughput on generated fixtures |
| `crates/noetaryn-admission/` | Crate: the Unified Knowledge Admission Engine (ADR-038) |
| `crates/noetaryn-admission/src/` | Library root, versioned admission policies, words and sentences, unit signals, canonical claims, the admitted-claim index, corpus and memory decisions |
| `crates/noetaryn-admission/src/reference/` | NOETARYN's own reference language model: exact hashed counts, calibrated policy thresholds, stored form |
| `crates/noetaryn-verify/` | Crate: the exact engines of knowledge verification (stage 7) |
| `crates/noetaryn-verify/src/` | Library root, rational arithmetic claims with replayable traces, validity intervals and Allen's relations, grounded argumentation, claim statuses from strengths and V2's support discounted for source dependence |
| `crates/noetaryn-verify/src/rules/` | First-order rule bases in the style of ProofWriter under the closed or the open world: strata, the least-depth closure, answers with proofs, proof replay |
| `crates/noetaryn-verify/src/world/` | The claim world of the verification gate: seeded streams and invented names, arithmetic, rule-base and temporal items with truth from the exact engines, the catalog of sources with its gold statuses, ripple queries for continual learning, training and held-out wordings |
| `crates/noetaryn-verify/src/logic/` | Propositional entailment: formulas and the Tseitin encoding, a DPLL search that returns models or tree-resolution refutations, the refutation checker |
| `crates/noetaryn-random/` | Crate: the shared seeded generator core |
| `crates/noetaryn-random/src/` | SplitMix64 and its finalizer, with their pinned outputs |
| `crates/noetaryn-tokenizer/` | Crate: versioned, lossless tokenizers |
| `crates/noetaryn-tokenizer/src/` | Library root and tokenizer v1 (bytes) |
| `crates/noetaryn-tokenizer/src/bpe/` | Tokenizer v2: pre-split rule, deterministic fitting, stored form and identity, encoding |
| `crates/noetaryn-learn/` | Crate: models, training and candidate-side evaluation |
| `crates/noetaryn-learn/src/` | Library and binary roots |
| `crates/noetaryn-learn/tests/` | End-to-end training commands and checkpoint recovery |
| `crates/noetaryn-learn/src/cli/train/` | The training commands, `train` (Transformer family) and `backbone-train`, over one data loader for synthetic datasets and token manifests |
| `crates/noetaryn-learn/src/cli/` | The `noetaryn-learn` binary: one module per command, arguments, shared helpers |
| `crates/noetaryn-learn/src/cli/gpu_check/` | Generated numerical diagnostics and throughput measurements of the CUDA engine |
| `crates/noetaryn-learn/src/corpus/` | The dataset files built from generated text, encoded with tokenizer v1, and the gate datasets a stage 7 gate trains on |
| `crates/noetaryn-learn/src/corpus/tokens/` | Training input from published token manifests (tokenizer v2): verified shard mappings, the validation hold-out, assistant-answer windows |
| `crates/noetaryn-learn/src/corpus/synth/` | Synthetic English grammar and reasoning task generators |
| `crates/noetaryn-learn/src/corpus/gates/` | Task generators of the stage 7 gates: bioS-form biographies, plasticity streams, synthetic recall in token ids, variable tracking, group state tracking, needles with near-duplicate distractors, grounded conversations and the training family's question wordings; multi-turn tasks and puzzles in subfolders |
| `crates/noetaryn-learn/src/corpus/gates/turns/` | Multi-turn tasks of the working-state gate: bAbI's task forms spread over turns, goal-oriented dialogue in the bAbI dialog form, and both as documents whose turns a separator closes |
| `crates/noetaryn-learn/src/corpus/gates/puzzles/` | Puzzles of the working-state gate that need search: mazes with a long, unique shortest path, Sudoku beyond singles |
| `crates/noetaryn-learn/src/model/` | Transformer layout, CPU forward and backward passes, isolated trace steps (the rule and its positions and attention holes), n-gram baseline |
| `crates/noetaryn-learn/src/backbone/` | The hybrid Gated DeltaNet-2 backbone (ADR-034): shape, parameter layout and initialization, the f64 CPU reference with the exact adjoint of hierarchical recursion and halting, the multi-objective loss, gradient and step-invariance qualification checks |
| `crates/noetaryn-learn/src/backbone/sublayer/` | Backbone sublayers and their adjoints: Gated DeltaNet-2 mixer and its chained recurrence with the chunkwise derivation checked in tests, gated grouped-query attention with QK-Norm and RoPE, adaptive SwiGLU, Attention Residuals |
| `crates/noetaryn-learn/src/compute/` | Numerical backends |
| `crates/noetaryn-learn/src/compute/cpu/` | CPU kernels, thread-parallel helpers and the reference stepper (the oracle) |
| `crates/noetaryn-learn/src/compute/cuda/` | CUDA backend root: device buffers, kernel compilation and launches, library checks |
| `crates/noetaryn-learn/src/compute/cuda/attention/` | NOETARYN's own causal attention kernels: tiled exact attention with online softmax on tensor cores, deterministic backward, optional attention holes |
| `crates/noetaryn-learn/src/compute/cuda/infer/` | FP32 evaluation on the device: batched document scoring and greedy decoding with a key-value cache, agreeing with the CPU scorer; one sequence extended incrementally with its full logits |
| `crates/noetaryn-learn/src/compute/cuda/mixed/` | The mixed-precision training step: FP32 master weights, BF16 tensor-core products, fused row kernels, micro-batches |
| `crates/noetaryn-learn/src/compute/cuda/backbone/` | The backbone engine on CUDA: FP32 forward and backward of batches (stacks, attention, Gated DeltaNet-2, SwiGLU, recursion, head and objective), its device layer with profiling, and the training stepper |
| `crates/noetaryn-learn/src/compute/cuda/backbone/check/` | Qualification of the backbone engine: parity of its objective and gradient with the CPU reference, and the profile of a training step that decides its optimization |
| `crates/noetaryn-learn/src/compute/cuda/backbone/infer/` | Backbone inference on CUDA under the exit rule: the exit and freeze kernels' driver, the readout, the scorer for documents and greedy decoding, and its parity check against the reference inference |
| `crates/noetaryn-learn/src/compute/cuda/backbone/kernels/` | The engine's NVRTC kernels: row operations and the objective, the attention core, the Gated DeltaNet-2 convolution and the recurrence's scan with its adjoint |
| `crates/noetaryn-learn/src/compute/cuda/muon/` | The backbone's Muon/AdamW hybrid update on the device (FP32 Newton–Schulz products) and its parity check against the CPU reference |
| `crates/noetaryn-learn/src/compute/cuda/blas/` | Matrix products through cuBLASLt: BF16 tensor-core or full-FP32 operands, FP32 accumulation, fused epilogues, the plan cache and the measured algorithm table |
| `crates/noetaryn-learn/src/training/backbone/` | Backbone training: the run configuration, the deterministic loop over a backend, validation in bits per byte, and resumable checkpoints |
| `crates/noetaryn-learn/src/training/` | Training state, the token stream, the deterministic loop and resumable checkpoints |
| `crates/noetaryn-learn/src/evaluation/` | Candidate-side scoring of both families (the backbone's reference scorer under its exit rule), the one reader of frozen candidates of either family, explicit target windows, interval statistics and pre-registered verdict rules |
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
| `crates/noetaryn-eval/src/exam/` | Exposure keys, exam generation with exposure exclusion, the working-state gate's turn prompts, scoring |
| `crates/noetaryn-eval/src/protocol/` | Protocol specification and validation, the turn exam's section, decisions |
| `crates/noetaryn-eval/src/acceptance/` | Phase 1 usability acceptance: held-out sessions, reply judgement and decision |
| `crates/noetaryn-eval/src/admission/` | The independent A1 admission exam: draws from a pool stream and staged trees, defect classes, the frozen `en-v1` and Gopher/CCNet baselines, arms and the pre-registered decision rule |
| `crates/noetaryn-eval/src/holdout/` | Held-out natural-language documents: the seeded draw from a pool stream, the check of training pools for exact and near duplicates |
| `crates/noetaryn-eval/src/cli/` | Evaluator commands, candidates of either architecture family, declared synthetic and memory protocols, held-out pools, signed logs, verification |
| `crates/noetaryn-eval/src/cli/protocols/` | Conversational candidate protocols: the B1 conversation protocol and the usability acceptance protocol |
| `crates/noetaryn-cognition/` | Crate: versioned cognitive communication and conversation memory interfaces |
| `crates/noetaryn-cognition/src/` | Representation messages, explicit routing, bounded working context, complete reviewed-record context assembly, lexical retrieval and its derived index, reviewed source identities, semantic and procedural records |
| `crates/noetaryn-cognition/src/answer/` | A reply's standing: exact arithmetic, statement retrieval and grounding |
| `crates/noetaryn-cognition/src/conversation/` | Typed local conversation records and streaming integrity inspection |
| `crates/noetaryn-cognition/tests/` | CPU tests of cognitive message, context and record contracts |
| `db/` | Database definitions |
| `db/migrations/` | Forward-only SQL migrations; applied files are pinned by SHA-256 and never edited |
| `docs/` | Documentation, one subfolder per subject |
| `docs/architecture/` | System design: architecture, technology audit, Brain design, neural backbone, knowledge admission, acceleration, storage, data, languages |
| `docs/evaluation/` | Evaluation design, the independent evaluator, research gates, Phase 1 acceptance and stage 8 qualification |
| `docs/experiments/` | Pre-registrations and protocols of experiments |
| `docs/experiments/b1/` | Pre-registrations of the B1 Transformer runs: pilot, base, dialogue and the rounds of grounded tuning |
| `docs/experiments/backbone/` | Pre-registrations of the backbone's qualification against the Transformer (R5) |
| `docs/research/` | Stage 4 frontier research, one document per Brain component: publications, limitations, alternatives, original candidates, Innovation Gate protocol |
| `docs/phases/` | Functional objectives and work records of the former B-phases, now carried by the stages in ROADMAP.md |
| `docs/operations/` | Operations, hardware policy, dependency inventory |
| `docs/policy/` | Safety policy |
| `noetaryn/` | G0 Python reference harness |
| `tests/` | Tests of the Python reference harness |
| `tools/` | Operator scripts and repository checks, one subfolder per purpose |
| `tools/catalog/` | Automatic upgrade of the live catalog: snapshot, rehearsal on a throwaway cluster, migration (ADR-039) |
| `tools/checks/` | Repository checks run by the hooks: layout, dead code, licenses, permanence |
| `tools/evaluator/` | Installing, updating and invoking the independent evaluator |
| `tools/evaluator/updater/` | The root-installed updater: builds the evaluator from a commit of the public main branch as its own account, installs and logs it (ADR-043) |
| `tools/experiments/` | Experiment protocol scripts, one subfolder per experiment |
| `tools/experiments/g1/` | G1 protocol and lineage publication |
| `tools/experiments/g1b/` | G1b protocol |
| `tools/experiments/r1/` | R1 protocol, evaluation contract and independent evaluation |
| `tools/experiments/r2/` | R2 protocol (data, training on the maximal engine), evaluation contract and independent evaluation |
| `tools/experiments/r3/` | R3 protocol (data with several queries per training chain item), evaluation contract and independent evaluation |
| `tools/experiments/r4/` | R4 protocol (R2 data, isolated trace steps, chain probes), evaluation contract and independent evaluation |
| `tools/experiments/backbone/` | The backbone's disclosed three-seed pilot (learning rate and recursion depth, ADR-028) |
| `tools/experiments/r5/` | R5: engine qualification, training of the backbone at matched tokens and compute, contract and independent evaluation |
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

Code that loses its last use is deleted in the same change. Code used only by tests belongs in the tests. A replaced mechanism leaves nothing behind: no fallback path, compatibility layer, loader of old checkpoints, second implementation or option that restores it (ADR-044).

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
- **Weight updates.** Only authorized research jobs update weights. A job is authorized by its pre-registration, committed before its data and run, and a full training run also by the automatic authorization of stage 10 (ADR-043). The system being trained never authorizes its own job.
- **No self-modification outside the cycle.** The system never modifies its own source, never raises its own resources, and never runs persistent autonomous processes (GOAL.md section 14), except through ADR-040's self-improvement cycle from stage 12 on. That cycle runs as the `noetaryn-agent` account, which cannot update the evaluator, read its exams or change its own resource limits (ADR-043).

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
