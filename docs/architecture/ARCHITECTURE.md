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
| Systems core | Rust primary systems language; versioned formats and bounded resources |

Do not build every component before experimental justification. Baselines first, then compare alternatives under matched compute. Python reference implementations are intentionally portable. Hardware allocation is owner-approved; measured optimization does not grant resource authority.

## Data path
Approved source -> quarantine -> rights/provenance audit -> deduplication -> immutable split manifest -> versioned training artifacts -> human-launched experiment -> checksummed candidate -> independent evaluator -> review receipt. No reverse write path from candidate to policy, evaluator or approved artifact registry.

## Storage and scaling
Use the permanent contracts in STORAGE.md, HARDWARE.md and LANGUAGES.md from the first durable implementation. PostgreSQL is the metadata authority and immutable CAS files are the large-object authority. Python reference fixtures are not substitutes. Measure before adding unnecessary distributed complexity; preserve stable object identities and migrate incrementally.
