# Research direction

The charter is GOAL.md (ADR-023). The long-term research objective is artificial general intelligence; nothing here is a timeline or a claim that it has been achieved.

## Development sequence

| Phase | Objective | Status (verified) |
|---|---|---|
| B0 | Current-state audit: repository, running experiments, model artifacts, evaluator installation, architectural compatibility | Done 2026-12-18 (PROGRESS.md, B0 audit) |
| B1 | Conversational foundation: a genuinely learned English conversational baseline and `noetaryn chat` | In progress: plan in docs/phases/B1.md. The maximal engine is in place (ADR-026: BF16 tensor cores, fused attention, graph-captured steps, GPU evaluation). Built and tested on generated fixtures: the ingestion crate (`noetaryn-data`), tokenizer v2, training on published token shards, assistant-answer dialogue tuning, `noetaryn chat`, and independent conversation evaluation. All four authorized corpus sources and the Wikipedia index have been acquired, verified, staged and approved. Full ingestion and catalog admission succeeded for 6,366,773 retained documents. The signed independent hold-out and training-pool exclusion check passed. Tokenizer fitting and tokenization produced an admitted corpus of 5,599,914,214 tokens. The owner-authorized 29.9M pipeline pilot completed 99,999,744 positions and passed its pipeline criteria (E009); the 125.18M base shape passed engineering validation and the owner authorized the registered 2,503,671,808-position base schedule with a 48-hour local runtime limit (docs/experiments/B1-BASE.md) |
| B2 | Cognitive interface foundation: permanent interfaces for representation, memory, routing and cognitive communication | Not started |
| B3 | Memory research: working, semantic, episodic and associative memory, with retention and retrieval tests | Not started |
| B4 | Cognitive architecture experiments: brain-inspired mechanisms, each against the Transformer baseline | Not started |
| B5 | Scientific knowledge research: mathematics, physics, programming, computer science, scientific reasoning | Synthetic reasoning experiments only (G1, G1b, R1, R2, R3). R4 independently accepted length generalization to 5–6 and 7–8 hops while retaining earlier skills |
| B6 | Integrated evaluation of one candidate across independently authored tasks | Not started |
| B7 | Research-assistant qualification under independent human review | Not started |

Each phase advances on evidence, not on the number of modules built. The evidence gates in docs/evaluation/GATES.md still apply: B1–B5 build toward G2 (integrated cognitive evaluation), B6 is the G2 evaluation itself, and B7 corresponds to G3–G4.
