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
