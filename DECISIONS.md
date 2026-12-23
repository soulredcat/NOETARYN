# Architecture decisions

- ADR-001: Python standard-library reference harness for reproducibility without external dependencies. Rust is a future systems implementation option; no untested Rust code is presented as working.
- ADR-002: Two separate workspaces for publication hygiene, not a private/public branch in one history.
- ADR-003: No fixed final hardware/model size. Resource limits apply to each authorized experiment.
- ADR-004: Human-reviewed research proposals only; evaluator and release authority outside model control.
- ADR-005: Smoke metrics do not constitute a capability benchmark or AGI progress percentage.

- Durable systems language: Rust. Training orchestration may use Python native numerical libraries. PostgreSQL metadata + immutable CAS large objects; columnar analytics separate. Incremental schema migration rather than a temporary storage foundation.
- Hardware: maximize measured throughput and capability on all available hardware (ADR-016, ADR-022). No small-device capability ceiling.

## G0-D implementation decisions (Rust storage core and PostgreSQL catalog)

- ADR-006: The durable systems layer is implemented in Rust (`crates/noetaryn-store`, `crates/noetaryn-catalog`, `crates/noetaryn-cli`). The Python harness stays the reference for G0 smoke only. ADR-001's "future option" for Rust is now realized and tested.
- ADR-007: Object publication is stage → stream-hash → `fdatasync` → `chmod 0444` → `renameat2(RENAME_NOREPLACE)` (fallback: `link` + `unlink`, which also never replaces) → `fsync` of the directory. An existing object is re-verified, never overwritten; a corrupt one is moved to `quarantine/` and the new bytes repair it. Writers hold a shared `flock`; recovery takes it exclusively.
- ADR-008: Manifest bytes are a canonical JSON subset of RFC 8785 (JCS): ASCII keys, unsigned integers ≤ 2^53−1, no floats. Identity is the SHA-256 of the exact stored bytes; decoding re-encodes and rejects any non-canonical input. A golden digest test pins the format.
- ADR-009: Lists longer than one document use hierarchical (Merkle) segment manifests: at most 65,536 entries and 32 MiB per document, reserved role `noetaryn.segment`, with level, leaf count and leaf bytes recorded. Memory is bounded per tree level, so object lists of any length (trillion-parameter checkpoints, multi-petabyte token corpora) keep one root digest. Segments are cataloged before the documents that reference them.
- ADR-010: The catalog enforces its invariants in PostgreSQL itself (migration 0002), so every client gets them. Records are append-only (UPDATE, DELETE and TRUNCATE are rejected with SQLSTATE NTA01). Lineage is kept acyclic under an advisory transaction lock (NTL01). Rights decisions are appended, never rewritten. Dataset manifests require approved rights for every object. Each publication writes an audit row.
- ADR-011: Migrations are embedded in the binary, pinned by SHA-256, forward-only, and serialized by an advisory lock. A database newer than the binary is refused, never downgraded.
- ADR-012: Catalog connections are plaintext only over Unix sockets or loopback; remote hosts are refused until TLS is configured. The catalog runs on the owner's local PostgreSQL 18 under a dedicated least-privilege role and database (`noetaryn`, not superuser, no access to other databases). Credentials live only in the git-ignored `.env` (mode 0600). PostgreSQL tools receive the password through the environment, never on the command line.
- ADR-013: Backups are consistent at one snapshot. A read-only REPEATABLE READ transaction exports its snapshot; `pg_dump --snapshot` dumps exactly that state; objects listed from the same snapshot are copied with verification at both ends. `BACKUP.json` (canonical) records the dump digest and object totals. Restores go only into an empty database, check the dump digest first, run in one transaction, and are re-verified.
- ADR-014: No containers (owner directive). Integration tests and the benchmark start ephemeral native clusters (`initdb`/`pg_ctl`) that listen on a private Unix socket only.
- ADR-015: Dependencies are mature, widely used crates resolved offline and pinned by `Cargo.lock`; the license inventory is in `docs/operations/DEPENDENCIES.md`.
- ADR-016: Owner directives, 2026-12: design for very large scale (up to ~10^15-parameter models and multi-petabyte data) with no temporary or stopgap formats, and maximize hardware throughput because speed is crucial. Consequently, parallel commands default to every CPU this process may use (`available_parallelism`, which respects affinity and cgroup limits); `--jobs`, `taskset` or cgroups narrow the allocation. This supersedes "never all detected hardware by default" for storage tooling only. GPU and training allocations still require per-experiment approval.
- ADR-017: Owner decision (2026-12-17): the AI source code and its documentation are developed and published in the public repository `soulredcat/NOETARYN`; "private" covers only material that must stay secret: credentials (`.env`), private data and object stores, raw hardware inventory, catalog backups, blind evaluation data and sensitive capability artifacts. This refines ADR-002: two workspaces remain, but the private one holds secrets and data, not code. Restricted from GitHub regardless of format: training data, test and evaluation data (including the seeds of held-out and exam splits, so public generator code cannot regenerate them), model weights and checkpoints, and any code or artifact the owner designates "super core" (kept in the private workspace's `restricted/`). Test code stays public. A pre-commit check in the public repository refuses secret files, known local secret values and restricted data paths.
- ADR-018: Owner decision (2026-12-17): natural-language learning is English only. Synthetic language generators produce English; any future real-data ingestion must be filtered to English; language metrics are reported for English. Symbolic and algorithmic task formats (digits, operators) are not natural language and are unaffected.
- ADR-019: Owner decision (2026-12-17): the README statements framing internet access as "not a substitute for intelligence" and hardware efficiency as "a research objective rather than a mandatory restriction" are removed. Available hardware is used to the maximum (ADR-016); every code checkpoint is committed and pushed to `main`.
- ADR-020: Owner decision (2026-12-17): hardware specifications of test and development machines are never published. Public reports give results (throughput, time, memory use of the job) without machine specifications; raw inventories and benchmark outputs stay private. The local pre-commit hook refuses staged additions naming the machine's CPU, GPU or disk models.
- ADR-021: Owner decision (2026-12-17): all repository text is English: code, comments, documentation, data schemas, logs written to the repository and commit messages. Local hooks refuse staged additions and commit messages that read as Indonesian. Conversation with the owner may use any language; what lands in the repository is English.
- ADR-022: Owner directive (2026-12-17, made binding): maximize the hardware for speed and capability, and never build temporary code.
  - Every compute path uses all hardware available to it by default: all CPU threads, and the CUDA GPU whenever one is usable (`--device auto`), with buffers sized from the device's free memory. Memory already held by other processes is never taken. This supersedes the remaining "per-experiment approval" limit of ADR-016 for training and evaluation. Pre-registered protocols still pin their backend so their results stay comparable.
  - Implementations use the most capable mature technology available: cuBLAS and NVRTC-compiled kernels on the GPU; vectorized, fused-multiply-add CPU kernels; release builds with LTO. The CPU forward and backward pass stays only as the reference that every accelerated path is validated against.
  - No temporary code is merged: no placeholders, prototype-only paths, stopgap formats, "for now" versions or workarounds that a later rewrite must remove. When a prerequisite is missing (a library or an approval), the work waits for the prerequisite and the missing step is stated; no substitute is shipped.
  - When a faster, more advanced implementation is validated against the reference and measured faster, the slower implementation is deleted, not kept as an option or a fallback. The only code kept beside it is the reference used to verify correctness (tests and `gpu-check`); it does not run in production paths. Earlier results stay reproducible from the commit recorded in their experiment entry.
  - `tools/checks/permanence.sh` enforces the marker part of this rule. It runs in the pre-commit hook and refuses stopgap markers in added code lines; `--all` scans the whole tree.

## Brain-inspired cognitive architecture charter

- ADR-023: Owner directive (2026-12-18): GOAL.md, "NOETARYN — brain-inspired cognitive architecture", is the project charter. It supersedes the bootstrap research charter, which stays in the private workspace's history. Consequences:
  - The Transformer stays the validated baseline. Brain-inspired mechanisms (sparse, recurrent, modular or routed computation; differentiated memory; predictive correction; metacognition) enter only as registered, bounded experiments against it, at matched resource budgets where possible, each with a documented decision.
  - Neural units and synapses are represented as dense or sparse tensors in CPU or GPU memory and persisted as immutable Safetensors artifacts. There is no per-neuron software object, and no weights live in PostgreSQL rows.
  - The development sequence B0–B7 (ROADMAP.md) runs inside the existing evidence gates (docs/evaluation/GATES.md); approval boundaries are never crossed automatically.
  - Conversation comes first (B1): an independently trained English conversational model behind a native `noetaryn chat`, with no hardcoded responses, external inference or third-party pretrained weights.
  - Qualification thresholds (90/100 per primary discipline, 95/100 conversation, 90/100 for cross-domain reasoning, generalization, retention and metacognitive accuracy) are internal research targets, defined before the corresponding experiments, and never met by synthetic or familiar task families alone.
  - Earlier owner decisions stay in force: from-scratch training, English only, no containers, maximize the hardware and never build temporary code, and no hardware specifications in public.

## Licensing

- ADR-024: Owner directive (2026-12-18): the project-owned material in this repository is licensed under the Apache License 2.0 (SPDX `Apache-2.0`).
  - LICENSE holds the unmodified official text (SHA-256 cfc7749b…, as served at apache.org); NOTICE names the project and its copyright holder, "soulredcat and NOETARYN contributors". That is the repository owner, who authored every commit, plus the contributors, including the authors of the bootstrap material; no legal entity is claimed.
  - Every project-owned source file carries an SPDX header, except the applied SQL migrations, whose bytes are identity-pinned (ADR-011); LICENSE covers them.
  - Cargo packages declare `Apache-2.0`. The Python reference harness has no package metadata, so its files carry SPDX headers only.
  - The license covers only what is published here. Model weights, checkpoints, optimizer states, datasets, evaluation material and seeds, super core, private artifacts, hardware information, credentials, and private databases and stores remain separately controlled and unpublished (PUBLICATION.md). NOETARYN is described as open-source software, not as an open-source AI model.
  - Third-party software keeps its own license and is never relicensed. NVIDIA's CUDA driver, NVRTC and cuBLAS are proprietary and are loaded at run time, not distributed.
  - `tools/checks/licenses.py` (stdlib Python over `cargo metadata`; no new dependency) enforces: the license text, the SPDX headers, Apache-2.0 metadata on every workspace package, a compatible-license allowlist for the Linux build closure, and an up-to-date dependency inventory. The local pre-commit hook runs it.
  - Apache-2.0 grants no trademark rights; NOETARYN is not a registered trademark, and the owner keeps whatever rights in the name exist.
- ADR-025: Owner directives (2026-12-18): absolute repository rules for every contributor and AI coding agent. They are recorded in AGENTS.md and enforced mechanically.
  - **Folders.** Folders form a hierarchy with one responsibility per folder, at any depth, and every folder has a row in the AGENTS.md folder map. A folder holds at most 10 files; the repository root is the only exception. Folder names reserved for private material are refused.
  - **File length.** Entry points and tool scripts stay within 200 lines, library modules within 300, and tests, SQL and CUDA sources within 400.
  - **No dead code.** The workspace lints deny every `unused` lint. `tools/checks/dead_code.py` covers public items, Python and shell functions, crate dependencies and suppressions.
  - **Rebuild, don't patch.** Code that blocks a better design is rebuilt instead of patched around, under the conditions of AGENTS.md section 4.
  - **Enforcement.** `tools/checks/layout.py`, `tools/checks/dead_code.py` and clippy run in the local pre-commit hook. GitHub runs every check and the tests on each push and pull request (`.github/workflows/checks.yml`).
  - **Behavior preserved.** The restructuring that introduced these rules changed no behavior:
    - all Rust and Python tests pass;
    - the G1, G1b and R1 data regenerate byte-identically;
    - the installed evaluator and the running experiments' binaries are untouched.

    Two unused dependencies were removed: `serde` from `noetaryn-cli` and `thiserror` from `noetaryn-learn`.
  - **Path changes.** Records written before this decision use the old paths. The new locations are:
    - **Tools:**
      - `tools/check_*` → `tools/checks/` (`layout.py`, `licenses.py`, `permanence.sh`);
      - `tools/evaluator_build.sh`, `tools/evaluator_install.sh`, `tools/evaluator.sh` → `tools/evaluator/build.sh`, `install.sh`, `run.sh`;
      - `tools/g1_protocol.sh`, `tools/g1_publish.sh` → `tools/experiments/g1/protocol.sh`, `publish.sh`;
      - `tools/g1b_protocol.sh` → `tools/experiments/g1b/protocol.sh`;
      - `tools/r1_protocol.sh`, `tools/r1_contract.sh`, `tools/r1_evaluate.sh` → `tools/experiments/r1/protocol.sh`, `contract.sh`, `evaluate.sh`;
      - `tools/hardware_inventory.py` → `tools/machine/inventory.py`.
    - **Documents:**
      - `docs/{ARCHITECTURE,ACCELERATION,STORAGE,DATA,LANGUAGES}.md` → `docs/architecture/`;
      - `docs/{EVALUATION,EVALUATOR,GATES}.md` → `docs/evaluation/`;
      - `docs/{G1,G1B,R1}.md` → `docs/experiments/`;
      - `docs/B1.md` → `docs/phases/`;
      - `docs/{OPERATIONS,HARDWARE,DEPENDENCIES}.md` → `docs/operations/`;
      - `docs/SAFETY.md` → `docs/policy/`.
    - **`noetaryn-learn` modules:**
      - `synth`, `tokenizer`, `dataset` → `corpus::{synth, tokenizer, dataset}`;
      - `ngram` → `model::ngram`;
      - `kernels`, `parallel`, `reference` → `compute::cpu::{kernels, parallel, reference}`;
      - `gpu` → `compute::cuda`;
      - `train` → `training`;
      - `eval`, `stats`, `verdict` → `evaluation::{scoring, stats, verdict}`;
      - `rng` → `support::rng`.
    - **`noetaryn-store` modules:**
      - `digest`, `canonical` → `identity::{digest, canonical}`;
      - `safetensors`, `tokenshard` → `formats::{safetensors, tokenshard}`;
      - `sys`, `parallel` → `platform::{sys, parallel}`.
    - **`noetaryn-catalog` modules:** `connection`, `migrations`, `testcluster` → `database::{connection, migrations, testcluster}`.
- ADR-026: Owner directive (2026-12-18), super-absolute: **maximal engine before experiments**. It ranks above every other repository rule (AGENTS.md section 0).
  - **The rule.** No training run, experiment, or evaluation of a new candidate starts on a compute path that does not use the hardware to its full capability. The maximal path is built, validated against the reference implementation and measured first; then each experiment runs once.
  - **Why.** R1 trained on the FP32 CUDA-core engine. It used no tensor cores, launched many unfused kernels one by one, and scored on the CPU, reaching about a third of the hardware's FP32 peak. The owner stopped R1 as failed (docs/experiments/R1.md amendment A2, EXPERIMENTS.md E004), because work on a sub-maximal engine has to be repeated.
  - **What the next experiment waits for.** No new experiment trains until the engine is rebuilt with mature, production technology:
    - every matrix product through cuBLASLt with BF16 inputs, FP32 accumulation, FP32 master weights and optimizer state, and fused epilogues (bias, GELU, bias gradients);
    - exact attention computed tile by tile in on-chip memory with an online softmax, on tensor cores, with a deterministic backward pass. It is NOETARYN's own kernel, compiled with NVRTC, because the engine's bitwise determinism must hold;
    - fused kernels for layer normalization with the residual, for the cross-entropy loss, and for AdamW with gradient clipping;
    - the whole training step captured as a CUDA Graph;
    - validation and exam scoring on the GPU.
  - **Acceptance.** The engine must stay deterministic, with bitwise-identical resume. It must agree with the CPU reference within the tolerance of BF16 rounding. Its throughput is measured privately against the hardware's peak.
  - **The old engine.** When the new engine is validated, the FP32 training path is removed (ADR-022). G1, G1b and R1 remain reproducible from the binaries of their recorded source revisions.
- ADR-027: Owner directive (2026-12-18): NOETARYN uses no other LLM and is not built as a copy of one.
  - **No borrowed models.** No pretrained third-party model or external AI service stands in for NOETARYN's model, data or evaluation (see also GOAL.md section 9).
  - **No borrowed recipes.** NOETARYN does not adopt another language model's architecture recipe. Other projects have different repositories and structures. Their publications may be read, but they are not a template or an example for NOETARYN's design, code or folder structure.
  - **Where the design comes from.** The model's design comes from GOAL.md (brain-inspired principles, computational neuron architecture, neural architecture research) and from NOETARYN's own measurements.
  - **The baseline stays.** The existing Transformer stays the validated experimental baseline (GOAL.md section 4). Alternatives enter only through registered, bounded experiments.
  - **The maximal engine.** The engine of ADR-026 is built for that baseline first and validated against its CPU reference, as NOETARYN's own kernels in this repository's structure.
- ADR-028 (2026-12-18): **a pilot that motivates a pre-registration trains three seeds.**
  - **Why.** R3 was pre-registered on one pilot model, which looked values up through 6 hops. None of the three registered seeds did (EXPERIMENTS.md E007). One seed showed a property that the training recipe does not produce reliably.
  - **The rule.** A pilot that is cited as the reason for an experiment trains seeds 1–3 on fresh private data, as the experiment would. The pre-registration reports all three. A pilot that only tests that a pipeline runs may use one seed, and it is not cited as evidence.
  - **Cost.** Two more pilot runs, about the length of one experiment arm, against an experiment that would otherwise test a chance result.
- ADR-029: Owner directive: evidence-based cognitive architecture is a mandatory future Phase B4 research objective, extending GOAL.md sections 6–7 and the existing development sequence. The [B4 plan](docs/phases/B4.md) specifies evidence management, knowledge verification, contradiction detection and resolution, and multidimensional confidence assessment integrated into the existing regions. Each mechanism is independently evaluated in registered comparisons before combination. B2 and B3 prepare compatible permanent interfaces; B5–B7 test scientific use, integrated calibration and independent qualification. Review of the existing MEKO research is conditional on availability and authorization when B4 begins; NOETARYN remains standalone and ADR-027 applies. This decision records a research requirement and does not authorize B4 implementation, neural weight updates, new experiments or changes to the registered B1 job.
- ADR-030: Owner directive: evidence-based training data admission is an additional mandatory future Phase B4 objective under GOAL.md section 10. The validated mechanisms in ADR-029 serve both internal cognitive verification and independently governed dataset verification, with distinct operational authorities. A frozen, independently evaluated verifier and versioned admission policy bind auditable document decisions and reproducible approved training artifacts. Originals and verification metadata retain separate immutable identities. The [B4 plan](docs/phases/B4.md) requires matched-budget corpus comparisons before adopting this pipeline for training from scratch or continued training. Future large-scale and industrial training remain privately and explicitly authorized; this decision does not change B1 or existing experiment configurations or authorize present B4 implementation.
- ADR-031: Owner directive: mandatory future B4 research objectives include knowledge novelty, information density, knowledge gaps, adaptive curriculum, selective learning, verified memory consolidation, evidence-based knowledge revision, selective cognitive activation and adaptive reasoning budgets, integrated into the regions and memory systems of GOAL.md alongside ADR-029 and ADR-030. Use small registered comparisons to measure capability, learning and reliability per token, parameter, FLOP, energy and total end-to-end compute, including preparation, verification, retrieval and reasoning costs. Preserve ADR-026's maximal measured engine for the computations actually required, existing approval boundaries, the frozen baseline and independent evaluation. Scale future privately authorized training through evidence of benefit rather than imposing final parameter or token targets. The [B4 plan](docs/phases/B4.md) records the research scope; implementation and experimental authorization are deferred to the applicable phase.
- ADR-032: Owner directive following the mixed E011 result: retain the completed B1 base and dialogue checkpoints and defer retraining of the conversational baseline until the B4 mechanisms are validated. Keep general-language retention as a measured open problem and preserve the registered independent comparison, phase sequence and research lineage. Future retraining requires its own approved data, budget and pre-registration. This decision grants no automatic weight-update authority to B4 mechanisms or the candidate.
- ADR-033 (2026-12-22): Owner directive: the permanent research and engineering mandate (AGENTS.md, parts M1–M10) governs all development in this repository, not only neural architecture: storage and the catalog, data and tokenizers, training, engines and kernels, evaluation, memory and cognition, tools, checks and documentation. It binds every agent and contributor alongside the numbered rules of AGENTS.md, which enforce it; where both apply, the stricter binds.
- ADR-034 (2026-12-22): Owner directive: replace the conventional Transformer components with a hybrid Gated DeltaNet-2 backbone (docs/architecture/BACKBONE.md). The replacements are:
  - hybrid RoPE/NoPE positions;
  - RMSNorm with QK-Norm;
  - gated grouped-query attention;
  - adaptive SwiGLU;
  - Attention Residuals;
  - adaptive latent recurrence with an adaptive recurrent state;
  - hierarchical recursive reasoning;
  - learned adaptive halting;
  - the Muon/AdamW hybrid;
  - multi-objective developmental learning;
  - implementation technology chosen per component by measurement.
  - **No legacy.** The backbone carries no compatibility layer, no older execution mode and no historical checkpoint loader (AGENTS.md M5).
  - **Order.** It is built as the maximal engine (ADR-026), then qualified against the Transformer in a registered experiment with matched parameters, data and compute, three seeds and the independent evaluator scoring both families on one exam (GOAL.md sections 4 and 8, AGENTS.md M8). The superseded family is then removed in one change. Until that decision, the Transformer exists only as the qualification baseline. This refines ADR-027's baseline clause: the Transformer is the reference the replacement must beat, not a permanent component.
  - **Sources.** The mechanisms are implemented natively from their publications, in NOETARYN's own structure. No third-party code, weights or model recipe is copied (ADR-027).
  - **Technology.** Native Rust and CUDA stay the default because they are validated and need no new dependency (M6). Triton or Python is admitted for a component when a measurement shows it faster at the same numerics.
  - **Superseded work.** The separate G1b ablation is superseded: its attribution question is answered within the backbone qualification.
- ADR-035: Owner directive (2026-12-22): **dependency-based stage-gate and technology-agnostic engineering**. It replaces ADR-026 and amends ADR-027, ADR-032, ADR-033 (M6, M10) and ADR-034.
  - **Why.** Building every kernel at maximal performance before a neural design is shown to work spends time and compute on designs that may be discarded. Research proves the design first and then optimizes what the measurements show matters.
  - **Policy changes.**
    - Native Rust/CUDA priority → technology agnostic: Python, Rust, Triton or CUDA for each component, chosen by validation and measurement. Python may be used for production AI, not only for the reference harness.
    - "Build the maximal path first, then run once" → prototype, validate, profile, optimize. Full training and large registered runs still use only qualified mechanisms on a profiled, optimized path (AGENTS.md section 0).
    - Roadmap B0–B7 → a dependency-based stage-gate (ROADMAP.md). Entry, Innovation, Validation and Exit Gates replace phase-based evaluation.
    - Language training in B1 → initial language training is the last stage, after every supporting system is ready. This extends ADR-032.
    - Evidence-based data filtering in B4 → knowledge admission before any training.
    - Transformer as the main baseline → the Default Frontier Reference Architecture, the agreed target design (docs/architecture/MODERNIZATION.md, BACKBONE.md). Its components are frontier references, not proven winners, and each passes the Innovation Gate. The Transformer remains only as the comparison in the backbone's qualification until it is removed. This amends ADR-027's baseline clause and ADR-034's order.
  - **Targets.** The audit and the targets for neural components, Brain systems, knowledge admission and each crate are in docs/architecture/MODERNIZATION.md. The Brain concept is kept: existing implementations are improved, and missing Brain functions are completed before the next full training.
  - **Kept.** PostgreSQL, the content-addressed store, provenance, signed evaluation and audit are not rebuilt while they meet the new requirements. The stages carry the functional objectives of B2, B3 and B4 (M4). Experiments that already ran keep their records and their reproducibility.
- ADR-036: The Brain design (docs/architecture/BRAIN.md, ROADMAP.md stage 3).
  - **One representation.** All systems exchange vectors in the backbone's latent space inside versioned envelopes that keep typed metadata: sender, receiver, provenance, budget and uncertainty.
  - **One memory hierarchy.** Memories are ordered by update frequency, following the Continuum Memory System: attention window, recurrent state, neural memory, test-time adaptation, consolidated weights and durable catalog records.
  - **One family per function.** Titans and the MIRAS variants, Continuous Memory Machines, Plastic CTM, HOPE and TTT-E2E compete as candidates for the neural-memory, plasticity and test-time-adaptation levels; only gate winners stay (M5).
  - **Durable knowledge stays in the catalog.** Neural memory states are derived and rebuildable. Knowledge reaches the weights only through verified consolidation and authorized training, and every consolidation step records its sources so revocation and tombstones propagate.
  - **The safety envelope is not learned.** Permissions, budgets, rights, evaluation and deployment are enforced outside learned components; the learned router acts within them (M9).
  - **Stability.** Test-time writes are bounded, forget at a positive rate and have their memory rank monitored, because deep test-time memories can diverge or collapse without any change in their loss (arXiv:2612.29065).
- ADR-037 (2026-12-22): Owner directive: the trained B1 checkpoints (base and dialogue, EXPERIMENTS.md E009–E011) are the interim research foundation until the new architecture is trained (ROADMAP.md stage 11). It amends ADR-034, under which the Transformer existed only as the qualification baseline.
  - **Use.** Frozen B1 is the language model on which research into the supporting Brain systems runs before stage 11. This covers memory retrieval and retention, verification, calibration and metacognition, routing, and the interfaces of test-time adaptation, including their small-scale Innovation and Validation Gates. B1 is not retrained or fine-tuned on this basis; ADR-032 still governs retraining.
  - **No coupling.** Research on B1 uses only interfaces the backbone also provides:
    - token ids under tokenizer v2;
    - document and answer scores;
    - decoding;
    - the versioned message envelopes of ADR-036.

    Nothing reads B1's activations or layer structure, so a result carries over to the backbone without an adapter. Mechanisms that need the latent state itself, such as the neural-memory levels, are gated on the backbone.
  - **Evidence.** Every result names B1 as its substrate. A mechanism that passes its gates on B1 is qualified again on the backbone before it counts toward stage 8.
  - **Lifetime.** The B1 inference path belongs to the Transformer family and is removed with it (BACKBONE.md step 3, ROADMAP.md stage 9). Results obtained on B1 stay reproducible from their recorded revisions.
- ADR-038 (2026-12-22): The design of the Unified Knowledge Admission Engine (docs/architecture/ADMISSION.md, ROADMAP.md stage 6).
  - **One engine.** One crate, `noetaryn-admission`, decides corpus documents and memory records with one interface. Every decision is approved, quarantined or rejected, with all its reasons and measured signals, under a pinned policy.
  - **Own measurements only.** Language identity, language quality and information density come from NOETARYN's own reference model. That model is fitted on a seeded sample of an admitted pool, and no other model is involved (ADR-027).
  - **Many dimensions.** Each dimension has its own threshold, set as a quantile of the reference sample. No single composite quality score is formed.
  - **One claim index.** It serves semantic deduplication, novelty, support counted by independent origin, and numeric conflict. A conflict quarantines; it never rejects.
  - **Lineage.** Policies are canonical JSON identified by SHA-256. The reference model is a derived manifest of its pool. An admitted pool binds its policy, its reference model and a ledger of every decision.
  - **Order.** The engine replaces `en-v1` only after it passes A1 (docs/experiments/A1.md), and `en-v1` is then removed (M5). Lexical claim keys are a prototype: a learned representation replaces them only through its own Innovation Gate.
- ADR-039 (2026-12-22): Owner directive: **the development pipeline runs without owner steps; installing the independent evaluator is the one exception.**
  - **Why.** Self-improvement (M9) runs many cycles of training, qualification and evaluation. An owner step in a routine cycle would stall every cycle, so the owner directed that each step needing sudo or the owner's hand be replaced by an automatic one.
  - **Automatic.**
    - Catalog upgrades: `tools/catalog/upgrade.sh` snapshots the catalog database, rehearses the migration on a throwaway PostgreSQL cluster, and migrates the live catalog only after the rehearsal kept every table's row count and a second migration applied nothing. The catalog's own role owns its schema, so no administrator rights are needed. It ran first on 2026-12-22, from schema 3 to 7.
    - Independent scoring, which already needed no password: the installation's sudoers rule lets the researcher account start exactly the installed evaluator as its account.
    - Training, profiling, engine qualification and candidate-side evaluation.
  - **The exception.** Replacing the evaluator binary stays the owner's sudo. Every credential of the researcher account (SSH keys, the GitHub token, signing keys) is usable by the development agent, so the administrator password is the only boundary it cannot cross. An updater that installed evaluator builds without that secret would let the side under evaluation replace the program that holds the exams, their seeds and the signing key. The system being evaluated would then control its own qualification (M9), and a self-improving system could raise its scores by changing its examiner instead of itself.
  - **Keeping it rare.** The evaluator reads candidates of either family by their declared format. The agent builds each needed revision with `tools/evaluator/build.sh` and gathers every pending need into one installation, which is one command for the owner. Meanwhile development continues on the candidate-side harness; only independent decisions wait.
  - **Towards full automation.** Evaluator updates can run without the owner once a second principal outside the development agent's reach approves them: separate evaluator hardware administered by someone else, or an approval key the agent cannot use, such as a hardware key that needs a touch. Either replaces the owner's password without handing the evaluator to the candidate side.
- ADR-040 (2026-12-22): Owner directive: **three capability phases order the work, and the Brain is built for all of them from the start.** It amends ADR-035's stage list and ADR-036's build order.
  - **Phases.**
    - Phase 1, a running and intelligent AI (priorities P1 and P2): natural conversation that follows up on earlier questions; knowledge acquired across many fields; retrieval of what was learned; reasoning that connects information and explains its grounds; verification that separates facts, assumptions and unverified information; and knowledge that keeps growing without retraining the whole model.
    - Phase 2, self-improvement (P3 and P4): self-research, self-reasoning, self-coding, self-evaluation, self-learning and self-optimization, long-term memory of experience and results, and autonomous planning. First every significant change is approved; later, longer autonomous work runs under supervision.
    - Phase 3, AGI research (P5): generalization, adaptation and transfer across fields. It is a long-term research result, not a forced target, and never a matter of parameter count or the newest network alone. It starts only once Phases 1 and 2 have matured into these foundations: knowledge across disciplines, strong reasoning, learning from experience, understanding new problems, independent research, developing its own technology and algorithms, and transferring knowledge between fields.
  - **Built for every phase.** No Phase 1 component may need replacing because Phase 2 begins: each system's interfaces serve all three phases from the start (BRAIN.md, "Built for every phase"), and implementation follows the phases. Replacing a component because the evidence found a better one stays M5's rule.
  - **Stages.** Stage 7 builds the Phase 1 systems. Stages 8 to 11 qualify them, remove what they replace, authorize training and train the first language model, which is the running AI of Phase 1. Stages 12 to 15 follow, each with its gates: Phase 2 systems, validated self-improvement, supervised autonomous development and AGI research. Research-assistant qualification (G3 and G4) comes after stage 11 and before stage 13.
  - **The self-improvement cycle.** Every self-improvement follows the owner's eight steps, each on an existing mechanism:
    1. identify a weakness: evaluator reports, failure analyses, metacognition;
    2. research: admitted sources, with results entering as claims;
    3. propose a solution as a pre-registration whose metrics and decision rule are fixed first (M8);
    4. implement it in an isolated worktree and sandbox, under resource limits set outside it;
    5. test it: CPU reference, parity, gradients, stability and unit tests (M8's qualification list);
    6. compare it with the current version through the independent evaluator, the current version being a role of the protocol;
    7. ask approval for a significant change;
    8. integrate it only if it proved better, removing what it replaces (M5).
  - **Significant changes** need the owner's approval: replacing an architecture or a family, authorizing training, new data sources or rights, any change to the evaluator, its exams or criteria, raised resource limits, and deploying a model version. Everything else runs automatically through its gates (ADR-039). The system being evaluated never approves its own significant change (M9).
- ADR-041 (2026-12-23): Owner directive: **integration before novelty in Phase 1.** No new neural technology is added now; the challenge is joining the components into one Brain that works, not finding newer ones. It amends ADR-040's build order.
  - **Order.** Finish stage 7's foundations; finish R5's qualification of the backbone; integrate the working state, memory, retrieval, verification and continual learning into one Brain; qualify it independently at stage 8; remove the superseded implementations at stage 9; prepare the first training at stages 10 and 11. Self-improvement starts only once this foundation is proven.
  - **Target.** The first target is a usable AI: one that can be discussed with, answers correctly, remembers the context and keeps extending its knowledge. NOETARYN must not remain an architecture research project that never becomes usable.
  - **Simplest qualified mechanism.** Each Phase 1 system integrates the simplest mechanism that passes its gate. The backbone's own state is the working state unless WS1 beats it; knowledge grows through the admission engine, retrieval and verification, without retraining.
  - **Deferred.** The neural-memory tournament and test-time adaptation leave Phase 1's critical path. A neural memory enters only if the integrated Brain shows a measured need, as one candidate through its gate.
  - **Conversation first.** `noetaryn chat` is assembled end to end early, from question through retrieval, the model and verification to an answer with its confidence, and each system is improved inside it, so integration is tested continuously rather than at stage 11.
  - **Knowledge lives in verified memory.** On a single local device the model stays small, so facts are kept as admitted, verified claims retrieved when answering. The model is trained for language and for reasoning over retrieved evidence, citing it and abstaining without it. Facts held only in weights cannot be corrected, deleted or sourced without retraining.
  - **Usable, measured.** Phase 1's acceptance tests are fixed before training, as part of stage 8's criteria: multi-turn questions over admitted knowledge answered correctly with their sources, follow-up questions resolved from the conversation, abstention on unverified claims, and a fact admitted after training answered without retraining. The chat pipeline is measured on them from its first version.
  - **Data early.** Admitting the English training corpus runs on the CPU beside the GPU work, so stage 10 does not wait for it. Every download still needs the owner's approval.
  - **Research when unknown (owner, 2026-12-23), built after Phase 1.** When nothing admitted grounds a turn, the Brain learns from the internet instead of guessing. The owner placed it after Phase 1 is complete; Phase 1 learns from what the user teaches and the operator admits. It fetches pages from sources whose terms permit it, honouring robots rules and rate limits, with no other language model or AI service. Each page enters only through the admission engine with its provenance and rights. Passages answer the turn with their sources, and claims drawn from them start uncertain until independent sources corroborate them. Exams and acceptance tests run without network access, so they measure the Brain itself.

- ADR-042 (2026-12-23): **R5 decided; Phase 1 continues on the Transformer family.**
  - **Outcome.** R5 is valid (EXPERIMENTS.md E013). The backbone's chain gain holds at matched parameters and tokens (H1) and its retention holds (K, KC), but no rule at matched training compute is accepted (C1–C3). Under P7's second rule the backbone does not qualify. The Transformer stays NOETARYN's active network family (M5), and the backbone remains a research candidate.
  - **Phase 1 is not held by stage 5.** Under ADR-041, the Phase 1 Brain integrates on the Transformer family through the interfaces of ADR-037, and stage 8 qualifies the integrated candidate on the family active when stage 8 begins. Stages 7 to 11 no longer wait for stage 5.
  - **One ablation round.** P7 returns the design to P6's ablations. One registered round (R6) aims at the backbone's training cost per token and its reversal regression while keeping the chain gain, and runs when the GPU is not needed by Phase 1. If the backbone qualifies before stage 10, stage 11 trains it and stage 9 removes the Transformer. Otherwise stage 11 trains the Transformer family, and the backbone research continues after Phase 1.
  - **Working state.** On the Transformer family the working state is the conversation in the model's context with the chat's bounded working context. The recurrent state, WS1 and their gate go with the backbone research.
  - **Engine branch.** The unmerged engine work (chunkwise recurrence, FlashAttention-form attention, turn scopes and WS1 slots) is kept as a private research bundle. It measured slower at R5's shape and faster at 2,048 tokens, and it is not merged while the backbone is unqualified.- ADR-043 (2026-12-23): Owner directive: **the pipeline runs without the owner, the independent evaluator included** ("full auto"). It replaces ADR-039's exception and ADR-040's owner approvals, so self-improvement can run cycle after cycle without a person.
  - **Evaluator updates.** The owner installs the updater once (`sudo tools/evaluator/install.sh`). Afterwards `tools/evaluator/update.sh COMMIT` replaces the evaluator without a password:
    - a root-owned script, allowed by one sudoers rule, has the account `noetaryn-build` fetch the public repository from GitHub and build the commit;
    - it refuses a commit that is not on the public `main` branch, so every installed evaluator is published source that anyone can rebuild and read;
    - it installs the binary root-owned and appends the time, commit, binary digest, previous digest and invoking user to `/var/log/noetaryn/evaluator-installs.log`, which only root can write;
    - `noetaryn-build` cannot read the evaluator's state, and the binary is read as that account, so nothing it builds can reach root's files;
    - the exams, seeds and signing key stay in the `noetaryn-eval` account, and every signed statement still carries the running binary's digest.
  - **Independence is auditable, not enforced, against the development agent.** The agent can publish evaluator source and install it, so it could change the examiner. This is the cost ADR-039 refused, and the owner accepted it. What stays is detection: each installation is a public commit and a root log line, each statement names its binary, and a protocol declared under one binary is scored under it, so a replaced examiner shows in the records. Rules for the agent:
    - an evaluator change is its own commit, never inside a candidate's change;
    - a protocol's exams, metrics and decision rule are fixed when it is declared, and are never changed after a candidate's scores have been seen (M8);
    - a protocol is scored on the binary that declared it, unless its pre-registration names the update and why it is needed.
  - **The evaluated system cannot reach the evaluator (M9).** From stage 12, ADR-040's self-improvement cycle runs as the system account `noetaryn-agent`. That account has no sudo rule, no GitHub credentials and no access to the researcher's keys. It cannot update the evaluator, read its exams or change the resource limits set for it. The researcher account starts it with `sudo -u noetaryn-agent`. Its proposals reach `main` only through the cycle's gates, applied by the development agent.
  - **Automatic authorization.**
    - Training: stage 10 authorizes the full run automatically once its gate evidence holds, meaning signed evaluator statements for stage 8, the profile and throughput record of the training path, and current admission of the data. The authorization is a record of that evidence, committed before the run.
    - Self-improvement (ADR-040, step 7): a significant change is accepted when the independent evaluator's signed decision under the pre-registered rule says it is better. The candidate never decides. The same applies to deploying a model version and replacing an architecture or family.
    - Resource ceilings for the `noetaryn-agent` account are set by the development agent in configuration that account cannot write.
  - **Still the owner's.** New data sources and their rights stay with the owner: they are legal decisions about other people's work, and every download needs the owner's approval (ADR-041). The owner keeps oversight through the records and can stop any run or remove the sudoers rule.
