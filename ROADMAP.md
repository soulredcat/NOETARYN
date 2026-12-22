# Research direction

The charter is GOAL.md (ADR-023). The long-term research objective is artificial general intelligence; nothing here is a timeline or a claim that it has been achieved.

## Development stages
Development is a dependency-based stage-gate (ADR-035). AGENTS.md section 0 defines the gates:
- an Entry Gate before a stage starts;
- an Innovation Gate and a Validation Gate for every new or replacement mechanism;
- an Exit Gate, scored by the independent evaluator, before the stages that depend on it start.

A stage advances on evidence, never on the number of modules built, and never automatically through an owner approval boundary.

| Stage | Depends on | Objective | Status (verified) |
|---|---|---|---|
| 1. Architecture and technology audit | — | Every component compared with the frontier references: what is kept, improved or replaced | Done 2026-12-22 ([MODERNIZATION](docs/architecture/MODERNIZATION.md)) |
| 2. Scientific constitution | 1 | The permanent mandate (ADR-033) and the stage-gate engineering policy (ADR-035) | Done 2026-12-22 (AGENTS.md) |
| 3. Complete Brain redesign | 2 | One design for every Brain system, its representation and its communication, covering the targets of stage 1 | Done 2026-12-22 ([BRAIN](docs/architecture/BRAIN.md), ADR-036). The owner waived reading the Regan et al. TMLR paper in full; that check moves to stage 7 |
| 4. Frontier research and innovation | 3 | For each component: publications, limitations, alternatives, original candidates and the Innovation Gate protocol | Backbone design done ([BACKBONE](docs/architecture/BACKBONE.md)); other components not started |
| 5. Neural architecture replacement | 4 | The Default Frontier Reference Architecture prototyped, gated, optimized and qualified against the Transformer, which is then removed | Design recorded (ADR-034); implementation in progress |
| 6. Ultra-strict knowledge admission | 3 | The Unified Knowledge Admission Engine replaces text-quality filtering for every source and for memory admission | Entry Gate recorded and design done 2026-12-22 ([ADMISSION](docs/architecture/ADMISSION.md), ADR-038). The engine passed its Innovation Gate ([A1](docs/experiments/A1.md), EXPERIMENTS.md E012) and its Validation Gate. Corpus ingestion and memory admission run through it, and `en-v1` was removed (2026-12-22). The Exit Gate waits for the independent evaluator's re-run of A1 |
| 7. Complete supporting Brain systems | 3, 4 | Neural memory, continual learning, plasticity, the memory hierarchy, world model, metacognition, verification, test-time adaptation and consolidation, built on the B2 and B3 groundwork | Groundwork in place (below) |
| 8. Independent qualification | 5, 6, 7 | The integrated candidate scored by the independent evaluator on criteria fixed in advance: the G2 evidence of docs/evaluation/GATES.md | Not started |
| 9. Removal of superseded implementations | 8 | Every replaced component deleted, one change per family; records kept outside the active tree | Not started |
| 10. Full training authorization | 9 | Owner authorization for the qualified, profiled and optimized path with admitted data | Not started |
| 11. Initial language training | 10 | The first full language training of the qualified Brain, then `noetaryn chat` on it | Not started |

Research-assistant qualification under independent human review (G3–G4) follows stage 11.

## Work carried into the stages
The phases B0–B7 are retired as a sequence. Their work and functional objectives continue:
- **B0 audit** (2026-12-18, PROGRESS.md) is part of stage 1's evidence.
- **B1 conversational baseline.** The B1 checkpoints are preserved for independent comparison. Frozen, they are the interim research foundation of the supporting Brain systems until stage 11, through interfaces the backbone also provides (ADR-037). Retraining was deferred (ADR-032) and is now stage 11. The general-language retention regression remains open (ISSUES.md).
- **B2 cognitive interfaces** (docs/phases/B2.md) **and B3 memory systems** (docs/phases/B3.md) are the groundwork that stages 3 and 7 improve:
  - versioned messages, bounded working context and explicit routing;
  - approved episodic records with lexical retrieval;
  - reviewed semantic, associative and procedural memory;
  - local frozen inference over reviewed memory.
- **B4 objectives** (ADR-029 to ADR-031, docs/phases/B4.md):
  - evidence-based cognition goes to stages 3 and 7;
  - evidence-based training data admission goes to stage 6, before any training;
  - adaptive learning, curriculum and cognitive efficiency go to stages 4 and 7.

  Each mechanism still needs its own controlled comparison before the combined architecture is evaluated.
- **B5 synthetic reasoning experiments** (G1, G1b, R1–R4, EXPERIMENTS.md) are evidence for stage 4.
- **B6 integrated evaluation** is stage 8. **B7** is the research-assistant qualification after stage 11.

Model size, data mixture and training budget remain evidence-based, without fixed arbitrary final targets. No stage grants training, data acquisition or resource authorization by itself.
