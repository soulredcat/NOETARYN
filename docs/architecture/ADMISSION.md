# Knowledge admission (stage 6)

This is the design record of ROADMAP.md stage 6: the Unified Knowledge Admission Engine that replaces text-quality filtering for every corpus source and for memory admission (MODERNIZATION.md, "Knowledge admission"). It carries the training-data admission objective of ADR-030 and B4 (docs/phases/B4.md) to the point before any training (ADR-035).

## Entry Gate
Recorded on 2026-12-22, before any part of the engine was built.

### Dependencies
Stage 6 depends only on stage 3, which passed on 2026-12-22 (ROADMAP.md, ADR-036). The Brain design gives the engine two consumers: corpus admission before training, and the admission of memory records into the catalog (BRAIN.md, "Knowledge verification" and "Knowledge consolidation").

### Question
Can one engine admit knowledge better than policy `en-v1` (`crates/noetaryn-data/src/quality.rs`)? It would have to:
- be built only from NOETARYN's own measurements and data, with no other LLM or pretrained third-party model (ADR-027);
- reject defects `en-v1` cannot see without rejecting more of the natural text that `en-v1` admits;
- serve corpus sources and memory admission through one interface;
- leave every decision reproducible from a versioned policy, with its lineage in the catalog.

### Success criteria
- **Innovation Gate (protocol A1, docs/experiments/A1.md).** The admission exam is built from private material already in the object store and never used to fit the engine. It holds:
  - natural documents of the training pool;
  - natural non-English text;
  - six registered classes of defective documents.

  Three arms decide every item: `en-v1`, the strongest alternative weighed, and the engine. The alternative is the Gopher repetition rules with a CCNet perplexity threshold, fitted on the same reference sample. The engine passes when all of these hold:
  - its false rejection rate on natural documents is at most 5%;
  - it detects at least as much as `en-v1` in every defect class, within 2 points;
  - its mean detection over the classes exceeds `en-v1`'s by at least 20 points and the alternative's by at least 5 points, at a false rejection rate no more than 1 point above the alternative's.
- **Validation Gate.** The engine has no gradients and no GPU path, so the parts of M8 that apply are these:
  - the policy's identity is pinned by a golden digest test;
  - the reference model refits byte-identically from the same pool and seed, whatever the thread count;
  - every decision reproduces from its recorded inputs;
  - an interrupted run that restarts gives the same decisions;
  - numerically, every score is finite for every input, empty and adversarial input included;
  - the memory path refuses duplicates and quarantines conflicts in generated tests against a test catalog.
- **Exit Gate.** Stage 6 is done when:
  - both gates have passed;
  - corpus ingestion and memory admission both run through the engine;
  - every pool manifest binds its policy, reference model and decision ledger, and the catalog records that lineage;
  - `en-v1` is removed (M5);
  - the independent evaluator has re-run the admission exam from its own seed and scored it against the criteria above.

  Matched-budget training comparisons of admitted corpora (B4.md, "Training data selection comparisons") need training, so they move to stage 8 (ADR-035).

### Budgets
- Data: only objects already in the private object store and catalog. Nothing is downloaded (an acquisition needs the owner's explicit approval).
- Compute: CPU only. The GPU belongs to the backbone work.
- The A1 exam: 2,000 natural documents, 500 non-English texts, and 500 items in each defect class.
- The reference model fits in at most 64 MiB.
- No new third-party dependency.

### Evaluation and custody
- The candidate-side A1 run is a qualification measurement. Its seed, items and per-item decisions stay private; aggregate rates go to EXPERIMENTS.md.
- The independent evaluator keeps its own hold-out: A1 never reads the documents it held out of B1.
- The Exit Gate's re-run uses a seed only the evaluator holds.
