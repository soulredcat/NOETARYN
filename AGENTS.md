# NOETARYN

This project is planned with the codingflownode tools.
- Call project_start before you work. Follow its next step, and stay within the goals, limits and rules.
- Save what the owner asks for as a request, in their exact words, before you work on it.
- Take work with task_claim. It returns everything recorded about the task, also what failed before.
- Report with task_report: steps, evidence such as test results and commits, and notes about what you tried,
  found out or need an answer to. Nothing counts as done without passed evidence.
- When a gate has a command, run the line that task_claim gives you for it. Only that result counts.
- Rules, gates, limits and the owner's own words stay as they are. If one of them is wrong, save a proposal.
- Record problems as issues with their cause and fix, and decisions with their reason, with project_save.
- Call project_end before you stop.

These rules hold in every project. Rules of this project can add to them, and nobody loosens them.
You may:
- Read the code and everything in this plan
- Change the code, tests and documents that the claimed task needs
- Add tasks, issues, notes, decisions, evidence and stricter rules to the plan
- Run the tests of the project and the commands of its gates
- Object, discuss, and give work back with a reason
Ask the owner first. Their clear instruction counts as a yes:
- Change or remove rules, gates, limits or the words of the owner
- Start work that no request, goal or task asks for
- Delete data, or undo work of somebody else
- Publish, deploy or send anything to other people or services
- Spend money, create accounts or use the logins of the owner
Never:
- Write passwords, keys or other secrets into code, commits or this plan
- Call something done or tested that nobody has checked
- Weaken a test, a check or a gate to make it pass
- Edit the project file by hand, or decide something in place of the owner
- Change files outside the repository of this project, such as the installed CodingFlowNode
- Overwrite or take over what another agent still works on

## The plan and the code map

The plan of this repository is kept with CodingFlowNode in `neotry.project.json`, and the code map in `neotry.json`
beside it. Both stay local and are listed in `.gitignore`. The goals, decisions (the ADRs as `adr-001` to `adr-044`),
issues, experiment records and the rules of this repository live there, so read them with `project_start`,
`project_list` and `task_claim` instead of looking for GOAL.md, DECISIONS.md, PROGRESS.md, EXPERIMENTS.md, ISSUES.md
or ROADMAP.md, which were moved into the plan.

The documents cite those records by short names:
- `ADR-038` is the decision `adr-038`;
- `E013` is the experiment record `old-exp-e013`;
- "the charter" is the former GOAL.md;
- "stage 4" is a stage of the former ROADMAP.md;
- "the progress records" are the former PROGRESS.md.

Anyone without the plan reads them as they stood at commit e1c71db, for example with `git show e1c71db:EXPERIMENTS.md`.
The evaluation contracts in `contracts/evaluation/` and the scripts that write them keep the old file names in their
text, because the contracts are pinned by SHA-256 and their scripts must reproduce them byte for byte.

CodingFlowNode does not analyze code, so write the map again whenever the code changes. Give code that does not exist
yet `"status": "planned"`, and remove that once it exists, because the tools for agents leave planned symbols out of
their answers. The format is described in https://github.com/soulredcat/CodingFlowNode/blob/main/wiki/Create-a-map.md

## Folder map

Every folder that holds repository files has one responsibility and a row in this table. `tools/checks/layout.py`
reads the table, locally and on every push and pull request, so a new folder needs its row in the same change and a
removed folder loses its row.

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
| `crates/noetaryn-store/src/formats/` | Deterministic file formats: Safetensors weights, token shards and the knowledge tree |
| `crates/noetaryn-store/src/formats/tree/` | The knowledge tree of token shards: facet paths, pre-order node records with their counts, building, validation, storage as leaves and branch selection |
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
| `crates/noetaryn-data/src/` | Command arguments, local intake, rights checks, dialogue, admission of every unit by the knowledge admission engine and its published reference model, deduplication, sharding, the decision ledger, catalog publication and the pool stream |
| `crates/noetaryn-data/src/reference/` | The admission engine's reference model as a catalog artifact: fitted on a training pool or, for a catalog's first reference, on reviewed raw sources read as ingestion reads them, and the engine loaded from it |
| `crates/noetaryn-data/src/subjects/` | Subject labels from the category links of a Wikipedia dump, the placer fitted on a training pool's labeled documents and certified on others, and the published placement that tokenization reads |
| `crates/noetaryn-data/src/tokens/` | Training pools: the pool without the evaluator's hold-out, tokenizer v2 fitting on a seeded sample, token shards placed in the knowledge tree by form, subject, quality tier and source, rights of derived objects |
| `crates/noetaryn-text/` | Crate: normalized English documents shared by ingestion and the independent evaluator |
| `crates/noetaryn-text/src/` | Document records and content identity, near-duplicate detection with compressed scratch storage, verified pool streams |
| `crates/noetaryn-data/src/wiki/` | Indexed Wikipedia decompression, XML pages, wikitext normalization and the category links of raw pages |
| `crates/noetaryn-data/tests/` | Integration test suites of the crate |
| `crates/noetaryn-data/tests/ingestion/` | End-to-end ingestion through the admission engine, runs that extend an admitted pool, reference fitting, training pools, tokenization, subject labels and placement, recovery and throughput on generated fixtures |
| `crates/noetaryn-place/` | Crate: subject placement in the knowledge tree |
| `crates/noetaryn-place/src/` | Library root, the reviewed subject tree with its label rule and identity, subject tree 1, the category graph, the assignment of categories to subjects and page labels, hashed and dense features, the linear placer over either (the baseline and encoder arms), the certified threshold per group, the stored placer and the placement policy |
| `crates/noetaryn-admission/` | Crate: the Unified Knowledge Admission Engine (ADR-038) |
| `crates/noetaryn-admission/src/` | Library root, versioned admission policies with their quality tiers, words and sentences, unit signals, canonical claims, the admitted-claim index, corpus and memory decisions |
| `crates/noetaryn-admission/src/reference/` | NOETARYN's own reference language model: exact hashed counts, calibrated policy and tier thresholds, stored form |
| `crates/noetaryn-verify/` | Crate: the exact engines of knowledge verification (stage 7) |
| `crates/noetaryn-verify/src/` | Library root, rational arithmetic claims with replayable traces, validity intervals and Allen's relations, grounded argumentation, claim statuses from strengths and V2's support discounted for source dependence |
| `crates/noetaryn-verify/src/rules/` | First-order rule bases in the style of ProofWriter under the closed or the open world: strata, the least-depth closure, answers with proofs, proof replay |
| `crates/noetaryn-verify/src/world/` | The claim world of the verification gate: seeded streams and invented names, arithmetic, rule-base and temporal items with truth from the exact engines, the catalog of sources with its gold statuses, ripple queries for continual learning, year swaps of the store for retrieval, antonyms declared disjoint, training and held-out wordings |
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
| `crates/noetaryn-learn/src/corpus/tokens/` | Training input from published token manifests (tokenizer v2): verified shard mappings, the validation hold-out, branches of a mixture cut at named facets, assistant-answer windows |
| `crates/noetaryn-learn/src/corpus/synth/` | Synthetic English grammar and reasoning task generators |
| `crates/noetaryn-learn/src/corpus/gates/` | Task generators of the stage 7 gates: bioS-form biographies, plasticity streams, synthetic recall in token ids, variable tracking, group state tracking, needles with near-duplicate distractors, grounded conversations and the training family's question wordings; multi-turn tasks, puzzles and retraction sets in subfolders |
| `crates/noetaryn-learn/src/corpus/gates/retraction/` | Retraction sets in TOFU's form over biography people: nested forget splits, four question forms per attribute and the exact type prior, for the retrieval gate's deletion audit |
| `crates/noetaryn-learn/src/corpus/gates/turns/` | Multi-turn tasks of the working-state gate: bAbI's task forms spread over turns, goal-oriented dialogue in the bAbI dialog form, and both as documents whose turns a separator closes |
| `crates/noetaryn-learn/src/corpus/gates/puzzles/` | Puzzles of the working-state gate that need search: mazes with a long, unique shortest path, Sudoku beyond singles |
| `crates/noetaryn-learn/src/model/` | Transformer layout, CPU forward and backward passes, isolated trace steps (the rule and its positions and attention holes), n-gram baseline |
| `crates/noetaryn-learn/src/backbone/` | The hybrid Gated DeltaNet-2 backbone (ADR-034): shape, parameter layout and initialization, the f64 CPU reference with the exact adjoint of hierarchical recursion and halting and the document features of the backbone read as an encoder, the multi-objective loss, gradient and step-invariance qualification checks |
| `crates/noetaryn-learn/src/backbone/sublayer/` | Backbone sublayers and their adjoints: Gated DeltaNet-2 mixer and its chained recurrence with the chunkwise derivation checked in tests, gated grouped-query attention with QK-Norm and RoPE, adaptive SwiGLU, Attention Residuals |
| `crates/noetaryn-learn/src/compute/` | Numerical backends |
| `crates/noetaryn-learn/src/compute/cpu/` | CPU kernels, thread-parallel helpers and the reference stepper (the oracle) |
| `crates/noetaryn-learn/src/compute/cuda/` | CUDA backend root: device buffers, kernel compilation and launches, library checks |
| `crates/noetaryn-learn/src/compute/cuda/attention/` | NOETARYN's own causal attention kernels: tiled exact attention with online softmax on tensor cores, deterministic backward, optional attention holes |
| `crates/noetaryn-learn/src/compute/cuda/infer/` | FP32 evaluation on the device: batched document scoring and greedy decoding with a key-value cache, agreeing with the CPU scorer; one sequence extended incrementally with its full logits |
| `crates/noetaryn-learn/src/compute/cuda/mixed/` | The mixed-precision training step: FP32 master weights, BF16 tensor-core products, fused row kernels, micro-batches |
| `crates/noetaryn-learn/src/compute/cuda/backbone/` | The backbone engine on CUDA: FP32 forward and backward of batches (stacks, attention, Gated DeltaNet-2 with its chunkwise recurrence, SwiGLU, recursion, head and objective), its device layer with profiling, and the training stepper |
| `crates/noetaryn-learn/src/compute/cuda/backbone/check/` | Qualification of the backbone engine: parity of its objective and gradient with the CPU reference, and the profile of a training step that decides its optimization |
| `crates/noetaryn-learn/src/compute/cuda/backbone/infer/` | Backbone inference on CUDA under the exit rule: the exit and freeze kernels' driver, the readout, the scorer for documents and greedy decoding, and its parity check against the reference inference |
| `crates/noetaryn-learn/src/compute/cuda/backbone/kernels/` | The engine's NVRTC kernels: row operations and the objective, the tiled attention core, the Gated DeltaNet-2 convolution, and the chunkwise recurrence and its adjoint over their shared chunk trees |
| `crates/noetaryn-learn/src/compute/cuda/muon/` | The backbone's Muon/AdamW hybrid update on the device (FP32 Newton–Schulz products) and its parity check against the CPU reference |
| `crates/noetaryn-learn/src/compute/cuda/blas/` | Matrix products through cuBLASLt: BF16 tensor-core or full-FP32 operands, FP32 accumulation, fused epilogues, the plan cache and the measured algorithm table |
| `crates/noetaryn-learn/src/training/backbone/` | Backbone training: the run configuration, the deterministic loop over a backend from one stream or a branch mixture, validation in bits per byte, learning-rate schedules with decays branched from stable checkpoints onto the parent's data or their own, and resumable checkpoints |
| `crates/noetaryn-learn/src/training/` | Training state, the token stream, the deterministic loop and resumable checkpoints |
| `crates/noetaryn-learn/src/training/mixture/` | The branch mixture of a training run: registered rules (natural, stratified, learning progress, shares weighted at any node of the tree), epoch caps node by node, deficit round-robin allotment, the exposure ledger and its checkpointed state |
| `crates/noetaryn-learn/src/evaluation/` | Candidate-side scoring of both families (the backbone's reference scorer under its exit rule), the one reader of frozen candidates of either family, explicit target windows, interval statistics and pre-registered verdict rules |
| `crates/noetaryn-learn/src/support/` | Shared utilities: seeded random numbers |
| `crates/noetaryn/` | Crate: the `noetaryn` command line over frozen checkpoints (local only) |
| `crates/noetaryn/src/` | Binary root, shared incremental decoder and command dispatch |
| `crates/noetaryn/src/commands/` | One module per command |
| `crates/noetaryn/src/commands/acceptance_probe/` | `acceptance-probe`: the usability acceptance exam on a frozen checkpoint of either family, and the chat's acceptance gate (`--gate`) |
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
| `docs/experiments/training/` | Pre-registrations of the training comparisons: the rules that mix the branches of the knowledge tree, the quality tiers, the schedule and the data of the decay phase |
| `docs/research/` | Frontier research, one document per Brain component or data mechanism: publications, limitations, alternatives, the chosen method or original candidates, and its gate |
| `docs/phases/` | Functional objectives and work records of the former B-phases, now carried by the phases of the plan |
| `docs/operations/` | Operations, hardware policy, dependency inventory |
| `docs/policy/` | Safety policy |
| `noetaryn/` | G0 Python reference harness |
| `tests/` | Tests of the Python reference harness |
| `tools/` | Operator scripts and repository checks, one subfolder per purpose |
| `tools/catalog/` | Automatic upgrade of the live catalog: snapshot, rehearsal on a throwaway cluster, migration (ADR-039) |
| `tools/checks/` | Repository checks run by the hooks: layout, dead code, licenses, permanence, and the full local run |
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
| `tools/experiments/training/` | The registered decision rules of the training comparisons (MIXTURE-1, TIERS-1, SCHEDULE-1), applied to the runs' scores |
| `tools/machine/` | Machine inventory (its output stays private) |
