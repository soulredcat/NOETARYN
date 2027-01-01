# Architecture principles

The initial baseline is a reference harness, not the final architecture. Separate research computation, knowledge data, candidate artifacts, evaluation and authorization. Keep the candidate runtime unprivileged and unable to write evaluation or policy data. Use separate identities/storage for evaluator and researcher in real experiments.

| Boundary | Responsibility |
|---|---|
| Data intake | Rights, source metadata, SHA-256, normalization and split lineage |
| Research model | Locally initialized learned tensors, explicit configuration |
| Cognitive research | Testable hypotheses for reasoning, memory, planning, transfer and perception |
| Knowledge interface | Read-only reviewed sources; citations, timestamps, uncertainty |
| Proposal interface | Structured reports for human review, not executable actions |
| Experiment runner | Human-launched jobs, finite resource/time limits, no implicit network |
| Evaluation | Separate trusted process, immutable candidate, hidden tasks, negative controls |
| Artifact registry | Human-controlled immutable checksummed records, no automatic promotion |
| Systems core | Rust storage, catalog and evaluation core; versioned formats and bounded resources. Other components use Python, Rust, Triton or CUDA as validation and measurement justify (ADR-035) |

Do not build every component before experimental justification. Baselines first, then compare alternatives under matched compute. Python reference implementations are intentionally portable. Hardware allocation is owner-approved; measured optimization does not grant resource authority.

## Data path
Approved source -> quarantine -> rights/provenance audit -> deduplication -> immutable split manifest -> versioned training artifacts -> human-launched experiment -> checksummed candidate -> independent evaluator -> review receipt. No reverse write path from candidate to policy, evaluator or approved artifact registry.

## Storage and scaling
Use the permanent contracts in STORAGE.md, HARDWARE.md and LANGUAGES.md from the first durable implementation. PostgreSQL is the metadata authority and immutable CAS files are the large-object authority. Python reference fixtures are not substitutes. Measure before adding unnecessary distributed complexity; preserve stable object identities and migrate incrementally.

## Cognitive interfaces

The first versioned cognitive message and bounded working context are specified in [B2](../phases/B2.md). The existing local language component is the first consumer. Its opt-in conversation record has a streaming, read-only integrity inspector for future approved episodic memory. Cognitive messages and the context grant no execution or publication authority.

Approved episodic records use the separate [B3](../phases/B3.md) catalog admission and expiry interface. Their approval cannot grant training rights, and the candidate cannot publish them. The lexical retrieval receiver exposes an optional logical-byte ceiling, the exact attempted manifest and transcript identities, and scan completion and access metadata for reproducible evaluation. The independent evaluator exercises this read path against the examiner's separate approved catalog and CAS, checks the sealed active set and exact attempted prefix, and signs aggregate ranking measurements. The frozen recall comparison connects ranked, approved transcripts to the bounded role-framed working context and language decoder under explicit replay and generation budgets. The independent persistent retention comparison uses the same path across a sealed earlier catalog and matched neutral/interfering growth snapshots to measure retention, interference, earlier-evidence access and end-to-end costs with frozen weights.

Reviewed semantic statements use the B3 versioned concept representation, immutable source-bound records and append-only catalog reviews. The `semantic-memory` receiver implements bounded adjacency lookup and breadth-first associative traversal along explicit relationships, with exact claim identities on discovery paths and shared depth and scan limits. Digest-ordered inventory pages expose review and access metadata for inactive as well as current claims. Traversal receipts identify every examined claim and its layer, including source-inaccessible attempts. Independent semantic evaluation compares the native scan and paths with a reference over sealed inventory metadata, verifies returned canonical records through CAS and signs aggregate concept and claim retrieval outcomes. Source rights, retention and supersession govern access; facts and unresolved or disputed claims remain distinguishable through the human review status. The independent frozen semantic-context recall comparison also connects these retrieval results to the language working context under declared byte and token budgets. It preserves complete canonical records and their review metadata, uses independently assigned roots, and compares the same frozen decoder with one-hop, multi-hop and question-only prompts. The operator and evaluator paths are validated on generated fixtures; independently registered capability measurements remain pending. Candidate evidence assessment and verification remain separate research mechanisms.

Reviewed procedural records use a separate typed task lookup through `procedural-memory`. Each immutable record preserves the ordered instructions, applicability, expected result, exact sources and scoped revision, with human review and retention controlled by the catalog. Semantic and procedural admission share source validation and CAS verification. The independent frozen transfer protocol audits the real lookup against sealed inventory metadata and uses the same whole-record context assembler as semantic recall. It compares application to newly authored tasks with an independently assigned unrelated procedure control and the question alone, under matched positive prompt positions, procedure/step counts and review-status counts. Actual candidate transfer and learned task selection require independently registered measurements. No instruction record conveys execution or neural update authority.

The local `noetaryn recall` command explicitly routes a question to one approved memory receiver and connects the bounded context to the existing frozen CUDA decoder. The four routes cover episodic lexical history, semantic adjacency, associative traversal and reviewed procedures. It uses the same working-context and reviewed-record builders as the independent evaluator. Operator-controlled read-only catalog access, verified CAS reads and rechecks before and after response generation protect record custody. The versioned local result includes the exact retrieval and included-record identities and prompt/resource accounting. There is no candidate path to the evaluator's private protocol authority or to memory publication and neural updates.

## Evidence-based cognitive architecture (planned B4)

ADR-029 and the [B4 research plan](../phases/B4.md) require evidence handling, verification, contradiction resolution and confidence assessment to participate in the existing cognitive communication architecture of the charter's sections 6–7. The plan extends the following region responsibilities through versioned messages and bounded, task-dependent routing.

| Region | Planned evidence responsibility |
|---|---|
| Scientific intelligence | Associate evidence with claims, distinguish evidence types, assess source reliability and conduct knowledge verification |
| Abstract reasoning cortex | Evaluate formal, mathematical and logical constraints and return checkable verification results |
| Executive cognition | Integrate conflict reports, compare contexts and coordinate evidence-based resolution and revision proposals |
| Predictive and corrective component | Detect discrepancies, check candidate corrections against references and report remaining errors |
| Metacognitive component | Assess confidence across evidence dimensions, report uncertainty, abstain or request evidence |
| Memory system | Retrieve approved evidence through semantic, episodic and associative interfaces; preserve provenance, review status and revision history |
| Thalamic routing | Activate relevant components according to the task and communicate claims, evidence references, verification results and uncertainty under explicit resource bounds |

The existing knowledge interface provides reviewed, read-only information to the candidate. Proposed claims, evidence associations and revisions carry provenance for human-controlled admission and review through the existing catalog and immutable CAS. The candidate can use results within its bounded task context and propose a revision; trusted memory changes and evaluator or release decisions remain under their existing authorities. B2 and B3 define compatible interfaces before B4 adds these mechanisms. The table defines future research responsibilities; their implementation and performance require the experiments in the B4 plan.

### Verification modes and authority (planned B4)

ADR-030 requires one validated implementation of the evidence, verification, contradiction and confidence mechanisms with two operational modes. Internal cognitive verification is invoked through the region interfaces during inference, within the task's context and resource limits. Dataset verification invokes the same versioned core through an isolated admission runner pinned to an independently evaluated, frozen verifier and admission policy. The modes share verification semantics and identities while keeping evidence access, policy, results and write authority scoped to the relevant process.

| Boundary | Planned authority |
|---|---|
| Cognitive verification | Candidate reads reviewed evidence and produces task-local findings and proposals |
| Dataset admission | Authorized operator and pinned verifier apply the versioned policy, publish audited document decisions and approve reproducible artifacts through catalog-controlled procedures |
| Training execution | Human-launched runner verifies and consumes only the approved manifest and pinned training configuration |
| Independent evaluation | Separate evaluator controls held-out material, verifier and candidate assessment, contamination decisions, metrics and signed results |

The candidate being trained cannot write its admission policy, verifier, decisions or evaluation records. Verification outputs and original source documents have distinct CAS identities and immutable relationships; PostgreSQL maintains their review and admission state. See [DATA.md](DATA.md) for the planned corpus lifecycle and B4 for experimental validation. Existing training inputs and experiment identities remain governed by their recorded protocols.

### Adaptive learning and selective cognitive activation (planned B4)

ADR-031 extends the same region responsibilities. Scientific intelligence and the memory system assess novelty, information density and learning gaps through evidence and concept retrieval. Executive cognition coordinates curriculum/selection proposals and the bounded reasoning budget. Metacognition identifies missing information and the need for further bounded work or abstention. Predictive and corrective computation supplies discrepancy and progress observations; thalamic routing activates relevant components and records actual routing and execution cost. Persistent episodic and semantic memory preserve provenance, revisions, retention and consolidation evidence; associative retrieval can provide reviewed knowledge without a weight update. Abstract reasoning and specialized regions are invoked when their functions are relevant to a task.

Use permanent B2 and B3 message and memory interfaces to carry budget requests, uncertainty, activation outcomes and provenance. A request may allocate work only within the externally imposed ceiling. Adaptive learning or curriculum proposals operate on approved artifacts under registered policies, and verified consolidation is subject to memory review. Neural consolidation or other weight changes require separately human-authorized training. Preserve the maximal measured kernels and engine (ADR-026), while researching when computation is necessary. Compare routed and fixed activation/budget controls using actual answer quality, latency, energy and total work, including routing, verification and retrieval overhead. No efficiency or scale claim follows from sparsity or reduced parameter count alone.
