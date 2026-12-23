# Research direction

The charter is GOAL.md (ADR-023). The long-term research objective is artificial general intelligence; nothing here is a timeline or a claim that it has been achieved.

## Capability phases (ADR-040)
The owner's three phases set the order of the work. The Brain is built for all three from the start and implemented phase by phase, so nothing built for Phase 1 is discarded when Phase 2 begins.

| Priority | Target | Focus | Phase | Stages |
|---|---|---|---|---|
| P1 | Running AI | Question answering and broad knowledge | 1 | 5 to 11 |
| P2 | Intelligent AI | Reasoning, memory, learning, verification | 1 | 7 to 11 |
| P3 | Self-improving AI | Research, coding, experimentation, optimization | 2 | 12, 13 |
| P4 | Advanced autonomous AI | Self-development under supervision and validation | 2 | 14 |
| P5 | AGI research | General intelligence | 3 | 15 |

## Development stages
Development is a dependency-based stage-gate (ADR-035). AGENTS.md section 0 defines the gates:
- an Entry Gate before a stage starts;
- an Innovation Gate and a Validation Gate for every new or replacement mechanism;
- an Exit Gate, scored by the independent evaluator, before the stages that depend on it start.

A stage advances on evidence, never on the number of modules built, and never on a decision by the system being evaluated. Approvals are automatic records of gate evidence (ADR-043); new data sources and their rights stay the owner's.

| Stage | Depends on | Objective | Status (verified) |
|---|---|---|---|
| 1. Architecture and technology audit | — | Every component compared with the frontier references: what is kept, improved or replaced | Done 2026-12-22 ([MODERNIZATION](docs/architecture/MODERNIZATION.md)) |
| 2. Scientific constitution | 1 | The permanent mandate (ADR-033) and the stage-gate engineering policy (ADR-035) | Done 2026-12-22 (AGENTS.md) |
| 3. Complete Brain redesign | 2 | One design for every Brain system, its representation and its communication, covering the targets of stage 1 | Done 2026-12-22 ([BRAIN](docs/architecture/BRAIN.md), ADR-036). The owner waived reading the Regan et al. TMLR paper in full; that check moves to stage 7 |
| 4. Frontier research and innovation | 3 | For each component: publications, limitations, alternatives, original candidates and the Innovation Gate protocol | Backbone design done ([BACKBONE](docs/architecture/BACKBONE.md)); neural memory and plasticity done ([NEURAL-MEMORY](docs/research/NEURAL-MEMORY.md), 2026-12-23); knowledge verification and calibrated confidence ([VERIFICATION](docs/research/VERIFICATION.md)), test-time adaptation ([TEST-TIME-ADAPTATION](docs/research/TEST-TIME-ADAPTATION.md)), learned retrieval ([RETRIEVAL](docs/research/RETRIEVAL.md)) continual learning, consolidation and curriculum ([CONTINUAL-LEARNING](docs/research/CONTINUAL-LEARNING.md)), and the working state and envelope ([WORKING-STATE](docs/research/WORKING-STATE.md)) done 2026-12-23: every Phase 1 component is researched, and the stage passed for Phase 1 (BRAIN.md, "Stage 7 Entry Gate"). The Phase 2 components are not started |
| 5. Neural architecture replacement | 4 | The Default Frontier Reference Architecture prototyped, gated, optimized and qualified against the Transformer, which is then removed | R5 decided 2026-12-23 (EXPERIMENTS.md E013): valid; the chain gain held at matched tokens but not at matched training compute. By the owner's directive (ADR-044) the hybrid backbone becomes the only network regardless: it takes over corpus training, dialogue and grounded tuning, the chat and the acceptance probe, and the Transformer family is then deleted. **In progress** |
| 6. Ultra-strict knowledge admission | 3 | The Unified Knowledge Admission Engine replaces text-quality filtering for every source and for memory admission | Entry Gate recorded and design done 2026-12-22 ([ADMISSION](docs/architecture/ADMISSION.md), ADR-038). The engine passed its Innovation Gate ([A1](docs/experiments/A1.md), EXPERIMENTS.md E012) and its Validation Gate. Corpus ingestion and memory admission run through it, and `en-v1` was removed (2026-12-22). The independent evaluator re-ran A1 from its own seed and every criterion passed: the Exit Gate passed 2026-12-22. **Done** |
| 7. Phase 1 Brain systems | 3, 4 | The systems the first running AI needs, each on its modern target (ADR-044; BRAIN.md, "Build order"): the working state, `noetaryn chat` end to end, retrieval over the memory hierarchy, verification with calibrated confidence, continual learning and consolidation, built on the B2 and B3 groundwork | Entry Gate recorded 2026-12-23 (BRAIN.md, "Stage 7 Entry Gate"); Phase 1 integrated first on the Transformer family (ADR-042), which ADR-044 replaces with the backbone; the systems that change the network are built before the release training, the others on the trained model. Built: the exact engines of verification (arithmetic, time, argumentation, propositional logic, rule bases); `noetaryn chat` end to end (BRAIN.md, "Conversation pipeline", steps 1–6): retrieval over admitted statements and approved episodes, framing, the standing of each reply with its sources, and facts taught in conversation through the admission engine; the usability acceptance tests with a candidate-side probe and the evaluator protocol; grounded conversations as training data; grounded tuning of the Transformer B1 (docs/experiments/b1/B1-GROUNDED.md), whose recipe carries over to the backbone. Next: the backbone takes over the B1 pipeline (stage 5) |
| 8. Independent qualification | 6, 7 | The integrated Phase 1 candidate scored by the independent evaluator on criteria fixed in advance: the G2 evidence of docs/evaluation/GATES.md and the usability acceptance tests of ADR-041 (docs/evaluation/ACCEPTANCE.md) | Entry Gate recorded 2026-12-23 ([QUALIFICATION](docs/evaluation/QUALIFICATION.md)) |
| 9. Removal of superseded implementations | 8 | Every replaced component deleted, one change per family; records kept outside the active tree | Not started |
| 10. Full training authorization | 9 | Automatic authorization record (ADR-043): signed stage 8 evidence, the profiled and optimized path, current admission of the data | Not started |
| 11. Initial language training | 10 | The first full language training of the qualified Brain, then `noetaryn chat` on it: the running AI of Phase 1 | Not started |
| 12. Phase 2 Brain systems | 11 | The world model, the full metacognition, adaptive cognitive routing and autonomous planning, on the Phase 1 interfaces | Not started |
| 13. Validated self-improvement | 12 | Self-research, self-reasoning, self-coding, self-evaluation, self-learning and self-optimization through the cycle of ADR-040, every significant change approved | Not started |
| 14. Supervised autonomous development | 13 | Longer autonomous research and development within limits set outside the system | Not started |
| 15. AGI research | 14 | Generalization, adaptation and transfer across fields | Not started |

Research-assistant qualification under independent human review (G3–G4) follows stage 11 and precedes stage 13: a system that researches for itself first qualifies as a research assistant.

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

Model size, data mixture and training budget remain evidence-based, without fixed arbitrary final targets. No stage grants training, data acquisition or resource authorization by itself: training is authorized by stage 10's record of its evidence (ADR-043), and data acquisition stays the owner's.
