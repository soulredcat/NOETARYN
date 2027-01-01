# Knowledge admission (stage 6)

This is the design record of stage 6: the Unified Knowledge Admission Engine that replaces text-quality filtering for every corpus source and for memory admission (MODERNIZATION.md, "Knowledge admission"). It carries the training-data admission objective of ADR-030 and B4 (docs/phases/B4.md) to the point before any training (ADR-035).

## Entry Gate
Recorded on 2026-12-22, before any part of the engine was built.

### Dependencies
Stage 6 depends only on stage 3, which passed on 2026-12-22 (ADR-036). The Brain design gives the engine two consumers: corpus admission before training, and the admission of memory records into the catalog (BRAIN.md, "Knowledge verification" and "Knowledge consolidation").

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
- The candidate-side A1 run is a qualification measurement. Its seed, items and per-item decisions stay private; aggregate rates go to the experiment records.
- The independent evaluator keeps its own hold-out: A1 never reads the documents it held out of B1.
- The Exit Gate's re-run uses a seed only the evaluator holds.

### Innovation Gate result
A1 ran on 2026-12-22 (E012), and the engine passed every criterion:
- **False rejection.** 2.0% on natural documents.
- **Macro detection.** 78.8%, against 13.1% for `en-v1` and 67.9% for Gopher with CCNet; the alternative's false rejection rate was 17.5%.
- **Reproducibility.** The run reproduced byte for byte on a different thread count.

Fragment lists (45.2%) and abridged reordering (35.2%) are its weakest classes, and the next policy starts from them.

### Validation Gate result
The Validation Gate passed on 2026-12-22. Every check recorded at entry holds:
- **Policy identity.** It is pinned by a golden digest test.
- **Reference refit.** The reference model refits byte-identically and round-trips through its stored form. Once published, it refits to the same manifest whatever the thread count.
- **Reproducible decisions.** A1's decisions reproduce on any thread count. Ingestion's decisions, ledger included, reproduce in the same pool.
- **Restarts.** Ingestion through the engine is deterministic across restarts and thread counts. On generated fixtures against a native PostgreSQL cluster, a re-run at another thread count, with the original input file gone, republishes nothing and returns the same pool.
- **Numerics.** Every signal is finite on degenerate input.
- **Memory path.** Against native PostgreSQL test catalogs it refuses duplicates and quarantines numeric conflicts, including two conflicting registrations at once. The database enforces both rules.

The independent evaluator re-ran A1 from its own seed on 2026-12-22 (docs/evaluation/EVALUATOR.md, "Admission exam"), and every criterion passed (E012, "Independent re-run"). Stage 6 is done. The live catalog is at schema 7 since 2026-12-22 (ADR-039).

### Replacement in ingestion
The engine replaced `en-v1` in `noetaryn-data` on 2026-12-22, and `en-v1` was removed (M5). The A1 harness compared the two, so it left the active tree with `en-v1`; it is reproduced with the binary built from `d361ffc`.
- **`fit-reference`.** Fits the reference model under policy `uka-2` on a seeded sample of an admitted training pool (`--pool`), or of the reviewed raw sources of a staged plan (`--plan`, the bootstrap below). It publishes a manifest whose parents are that pool or the raw manifests, and whose leaves are the canonical policy and the stored model. Its attribute `sample_source` says which. A reference must calibrate both articles and dialogues.
- **`ingest --reference`.** Loads the engine from an admitted reference manifest. Units are decided in source order:
  - structural refusals of the readers (namespace, redirect, markup, message policy, incomplete dialogue) come first;
  - exact and near duplicates of approved documents are next, and name the document they repeat;
  - the engine decides the rest, and only approved documents are retained and indexed for deduplication.
  - **Parallel analysis.** A decision has two parts. The analysis (rule signals, phrases, claim extraction) depends only on the policy and the reference, so `Engine::analyze` runs over batches of 4,096 units on every CPU thread. The commit (deduplication, claim lookup and admission, unit numbering) runs one unit at a time in source order. The decisions are those of sequential ingestion: re-ingesting the 135,690 units of the dialogue sets and the first grounded source gave the identical pool manifest and audit (2026-12-23). Sequential ingestion of Wikipedia used about one CPU core.
- **Pool lineage.** The pool's parents are its raw manifests and the reference. Its attributes name the policy, the SHA-256 of its canonical form and the reference. A withdrawal anywhere in the reference's lineage stops ingestion, as a withdrawal of a source does.
- **Decision ledger.** Every unit has one ledger row, approved units included. A row holds the verdict, every reason, every signal, the claim report, the first admitted document that carried one of its claims and an approved unit's quality tier, but no text.
- **Bootstrap.** Ingestion needs a reference, and a pool reference needs an admitted pool. The B1 pool that `en-v1` admitted broke that circle once, and it was lost with the private data, so a fresh catalog fits its first reference on raw sources (old-issue-25):
  1. `fit-reference --plan` reads the reviewed raw sources through ingestion's readers, with the same normalization and structural refusals, and samples their units by the seeded draw on `source/key`.
  2. A sampled unit that is an exact or near copy of an earlier sampled unit is left out, so copies weigh neither on the counts nor on the quantiles.
  3. The reference's parents are the raw manifests, so withdrawing any source withdraws the reference and stops its use.
  4. Its thresholds are quantiles of raw text, so the first ingestion removes only the worst tails of the sources.
  5. Once that pool is split, `fit-reference --pool` refits the model on the training pool, where the quantiles are those of admitted text. The sources are ingested again with the refit reference, and the new pool is split with the first pool's hold-out (`split --inherited`).

## Frontier research (M2)
The survey of data selection for language models by Albalak et al. (arXiv:2402.16827) organizes the field. The sources below are the primary publications behind each target of the audit table.

### Quality qualification
- **Heuristic rules.** C4 (Raffel et al., arXiv:1910.10683), Gopher's MassiveText rules (Rae et al., arXiv:2112.11446) and RefinedWeb (Penedo et al., arXiv:2306.01116) remove documents by word counts, symbol ratios, stop words, repeated lines and repeated n-grams. FineWeb (Penedo et al., arXiv:2406.17557) and Dolma (Soldaini et al., arXiv:2402.00159) refine the same family. `en-v1` is a small member of it.
- **Reference-model perplexity.** CCNet (Wenzek et al., arXiv:1911.00359) keeps documents that a language model fitted on Wikipedia finds likely. Perplexity pruning with a small reference model improves training (Marion et al., arXiv:2309.04564; Ankner et al., arXiv:2405.20541).
- **Learned classifiers and annotators.** DCLM (Li et al., arXiv:2406.11794) trains a classifier toward a reference set; FineWeb-Edu, QuRating (Wettig et al., arXiv:2402.09739), Nemotron-CC (Su et al., arXiv:2412.02595) and phi-1 (Gunasekar et al., arXiv:2306.11644) label quality with large language models.
- **Limits.**
  - Annotation by another LLM is excluded by ADR-027, and so is a classifier trained on such labels.
  - Classifier filtering appears to work by removing bad data more than by finding good data (Nait Saada et al., arXiv:2510.00866). It also reverses decisions when a document is only restyled, for example after Wikipedia-style reformatting (arXiv:2605.23721): it measures style, not knowledge.
  - Reducing quality to one composite score discards value along other dimensions (Varshney et al., arXiv:2606.07778).
  - Quality filters remove dialects and minority voices disproportionately (Dodge et al., arXiv:2104.08758; Gururangan et al., arXiv:2201.10474).
  - Absolute perplexity penalizes rare vocabulary. Specialized scientific text therefore looks like noise.

### Language identity and quality
- **Classifiers.** fastText language identification (Joulin et al., arXiv:1607.01759) is the usual choice, but its distributed models are third-party pretrained models. At web scale, language identifiers fail on short, mixed and noisy text (Caswell et al., arXiv:2010.14571).
- **Marker words.** Counting English marker words (`en-v1`) accepts word salad and rejects nothing that keeps English vocabulary.

### Information density
- **Compression.** Language modeling is compression (Delétang et al., arXiv:2309.10668), and compression efficiency tracks capability (Huang et al., arXiv:2404.09937).
- **Selection by compression.** The entropy law (Yin et al., arXiv:2407.06645) selects data with a low compression ratio, that is high information. ZIP-FIT (Obbad et al., arXiv:2410.18194) uses gzip for task alignment. PreSelect (arXiv:2503.00808) scores data by how well it predicts capability.
- **Hashed n-gram features.** DSIR (Xie et al., arXiv:2302.03169) weights data cheaply with hashed n-gram features.
- **Limits.** Compression alone rewards random noise, which does not compress either. Word count is not information.

### Deduplication
- **Lexical.** MinHash (Broder, 1997) and suffix-array deduplication (Lee et al., arXiv:2107.06499) remove exact and near copies. `minhash-v1` in `noetaryn-text` is this family.
- **Semantic.** SemDeDup (Abbas et al., arXiv:2303.09540) and D4 (Tirumala et al., arXiv:2308.12284) remove semantic duplicates by clustering embeddings of a pretrained model. Kazdan et al. (arXiv:2603.06603) show that semantic collisions accelerate with corpus size, so semantic redundancy grows faster than lexical redundancy.
- **Limits.** Embeddings from a third-party model are excluded (ADR-027). NOETARYN's own latent space exists only after the backbone qualifies (stage 5). Lexical methods miss reordered and abridged copies.

### Claim-level verification
- **Atomic facts and claims.** FActScore (Min et al., arXiv:2305.14251) decomposes text into atomic facts and checks each one. FEVER (Thorne et al., arXiv:1803.05355) set the claim-verification task, and LLM-OASIS (arXiv:2411.19655) falsifies claims extracted from Wikipedia to test verifiers.
- **Conflicting sources.** Truth discovery resolves conflicting claims by weighting source reliability and dependence (Li et al., arXiv:1505.02463). Knowledge conflicts within and between sources are surveyed by Xu et al. (arXiv:2403.08319).
- **Limits.** Current claim verifiers decompose and judge with an LLM, and often look up the web for evidence. Truth discovery assumes structured claims.

### Versioned policies and lineage
- **Documentation.** Datasheets (Gebru et al., arXiv:1803.09010), data cards (Pushkarna et al., arXiv:2204.01075) and the Data Provenance Initiative (Longpre et al., arXiv:2310.16787) document datasets after the fact.
- **Limits.** None of them binds each document decision to a pinned policy and reference.

## Design
The engine is the crate `noetaryn-admission`. It decides **units** under a pinned **policy** against a fitted **reference model** and an index of admitted **knowledge**. A unit is a corpus document (an article or a dialogue) or a memory record. Every decision is APPROVED, QUARANTINED or REJECTED (B4.md), with every reason that applies and every measured signal. Decisions are never collapsed into one score: each dimension has its own threshold, in response to arXiv:2606.07778.

### Levels
Qualification works at four levels:
- the **source**: rights and review, which the catalog already enforces;
- the **unit**: integrity, language and density;
- the **claim**: novelty, support and conflict against admitted knowledge;
- the **lineage**: the policy, reference and decision ledger bound into the output.

### The reference model
The engine has its own statistical language model. It is fitted only on a seeded sample of a pool the catalog has already admitted, or, for a catalog's first reference, of reviewed raw sources ("Bootstrap" above), and no other model is involved (ADR-027).
- **Model.** A hashed word unigram and an interpolated bigram with absolute discounting. Its tables have fixed sizes, and its counts are exact integers, so a refit is byte-identical whatever the thread count.
- **Function words.** The model's most frequent words are its function words. They replace the hand-written marker list of `en-v1`.
- **Thresholds.** For every signal the policy names a quantile of the reference sample. The fitted model records the resulting thresholds, so a policy is a rule ("the 1st percentile") and the reference supplies the numbers.
- **Quality tiers.** Tiers are stated the same way. The first tier has no rules and holds every approved unit. Each later tier adds rules, and an approved unit belongs to the last tier whose rules, and those of every tier before it, it passes. The reference calibrates the tiers with the rules, per kind. Policy `uka-2` keeps the admission rules of `uka-1` and adds two tiers. `high` asks for the 10th percentile and `top` for the 25th in coverage, contextual gain, structure and compression, and for at most the 90th and the 75th in repetition. Length sets no tier, so a short document can reach the top. `tokenize` measures every document again under the pool's one reference, and places it in the knowledge tree under its tier (DATA.md, "The knowledge tree"). A tier becomes a default selection of training only after a comparison of tiers at matched budgets (ADR-030, ADR-031).

### Unit signals
| Dimension | Signal | Replaces |
|---|---|---|
| Integrity | Control characters | Same check |
| Language identity | Coverage: the share of words the reference vocabulary knows | Letter and ASCII shares, marker words |
| Language quality | Contextual information gain: per-word entropy under the unigram minus per-word cross-entropy under the bigram, in bits | Marker words |
| Structure | The share of words inside terminated sentences of at least three words | — |
| Redundancy | The compression ratio of the text, and the share of repeated word 4-grams | — |
| Information | The text's total contextual information in bits | Word count |
| Provenance | Phrases that mark machine-generated or boilerplate text, listed in the policy | Hard-coded phrase list |

### Original candidate: contextual information gain
Contextual information gain measures how much the words of a text predict each other: bits per word under the unigram minus bits per word under the bigram.
- **Why it can help.** Absolute perplexity (CCNet) conflates rare vocabulary with bad language, so specialized text looks like noise. A shuffled text keeps its vocabulary and its unigram entropy but loses the gain. A specialized text keeps the gain even when its vocabulary is rare.
- **What would refute it.** A1's D1 detection, together with the false rejection rate on natural documents, tests it against CCNet's absolute threshold, fitted on the same model.

### Original candidate: one claim index for novelty, deduplication and conflict
Claims are sentences of 4–80 words.
- **Canonical forms.** Each claim has two forms, built after its function words are dropped:
  - the bag of its content words, with numbers kept;
  - its content words in order, with every number masked; the numbers are kept as the claim's values.
- **One index.** A single index of admitted claims answers three questions:
  - **Novelty and semantic deduplication.** The share of a unit's claims whose bag is not yet admitted. A unit with too little that is new is rejected as redundant, and its ledger entry names the unit that first carried its claims.
  - **Support.** The number of distinct origins already asserting a claim. Repeats from one origin add nothing, which keeps derivative reports from inflating support (B4.md).
  - **Conflict.** A numeric claim whose masked form is admitted with different values from another unit. A claim is eligible only when at least two of its content words carry high self-information under the reference model, so generic templates ("the population was # at the # census") never conflict.
- **Decision.** A unit with enough conflicting claims is quarantined, never rejected: a dispute is kept and resolved only by evidence (B4.md). The quarantined unit stays out of the training corpus until review.
- **What would refute it.** A1's D5 and D6 detection, and the false rejection rate.
- **Limits.**
  - The forms are lexical: a true paraphrase with other words is not matched. The index's interface takes claim keys, so a learned representation from the qualified backbone can replace them through the same Innovation Gate (stage 7).
  - Conflict detection covers numeric claims only.
  - Sentence splitting is rule-based.

### Policy and lineage
- **Policy.** A canonical JSON document (RFC 8785) whose SHA-256 is its identity. It holds the quantiles, the quality tiers, the claim thresholds, the provenance phrases and the engine version. A new rule is a new policy, and existing decisions are never rewritten.
- **Reference model.** A derived manifest whose parent is the pool it was fitted from.
- **Pool manifest.** An admitted pool names the policy and the reference model. Its leaves include the decision ledger, which records the decision, reasons and signals of every unit (including the ones it approves) but no raw text. The catalog records the lineage from raw sources through policy and reference to the admitted pool, its tokenizer and its tokens.

### Memory admission
A semantic record is a unit with one structured claim. Before registration, the engine checks:
- the record's text, for integrity and language;
- its claim, against the active claims of the same subject, relation and scope.

The outcomes are:
- an active claim with the same object rejects the record as a duplicate;
- an object that differs only in its numbers quarantines the record, and it can be registered only as `disputed`. This is the claim index's numeric conflict applied to the object label: the same masked form with other values;
- any other object is a distinct statement, because a relation can hold several values;
- a supersession is neither a duplicate nor a conflict.

The assessment is stored with the registration.

**Implemented** on 2026-12-22.
- Catalog migration 0007 adds the append-only `semantic_admission` table.
- `register_semantic` locks the claim's scope, so registrations of one scope run one after another and each sees the others. It compares the claim with the active claims of that scope. In the registering transaction it writes the decision, the policy's identity, the conflicting claims and the object's numeric form.
- The database refuses a quarantined claim that is not disputed (SQLSTATE NTA01) and a new claim without a decision (NTA02).
- Claims registered before schema 7 keep their recorded review. They are compared as duplicates only, because their numeric forms were never recorded.
- The record's text is checked for control characters and provenance phrases. A language check needs a reference model calibrated on memory records, which is open.

### Alternatives weighed
- **Learned quality classifiers.** Excluded: their positive sets are labeled by other LLMs, and they measure style (arXiv:2510.00866, arXiv:2605.23721).
- **Embedding-based semantic deduplication.** Excluded until NOETARYN's own latent space qualifies (ADR-027).
- **Gopher rules with CCNet perplexity.** Kept as the strongest admissible alternative: it is the A1 alternative arm.
- **Keeping `en-v1`.** The control arm.
