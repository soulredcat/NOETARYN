# Foundation scorecard

NOE's own training starts only when its foundation is finished and rates at least 7 of 10 against the training stacks of advanced LLMs, in the owner's words "setidaknya rate 7 di bandingkan llm lain yang canggih". This document fixes how that rating is made. The phase gate of the plan (gate-foundation) holds back the training phase until every dimension below scores at least 7 and the owner accepts the scorecard. Qualification runs of the engine, such as parity checks and matched precision runs, are not training of NOE.

## Rules of the rating

- **Scale.** Each dimension scores an integer from 0 to 10. 10 is the published practice of the best documented stacks, listed below; 7, 4 and 0 are fixed anchors between it and nothing.
- **Anchors before scores.** The anchors of this document were committed before NOE was scored on any dimension, so no anchor was written to fit a result.
- **A score.** A dimension scores the highest anchor whose every criterion is met. Between two anchors it scores one more for each third of the upper anchor's criteria that are also met: from 7, 8 with a third and 9 with two thirds of the criteria of 10; from 4, 5 and 6; from 0, 1 to 3.
- **Evidence.** A criterion is met only by recorded evidence: a test, a benchmark, a commit or an evaluator statement. Something designed, pre-registered or running is not yet met where a criterion asks for a measurement.
- **Scale of comparison.** NOE runs on one 8 GiB GPU, in English only, and takes no third-party model as its teacher (ADR-027). The anchors judge method and measured quality at NOE's own scale. Criteria that exist only at cluster scale, such as pipeline parallelism or the handling of node failures, are left out; criteria that the reference stacks meet with outside models, such as LLM-labeled quality classifiers, are judged by their outcome, not by their method.
- **Private numbers.** Measurements that depend on the machine stay in the private workspace; this document gives ratios, such as model FLOPs utilization, and results only (ADR-020).

## Reference stacks

- **Llama 3** (Grattafiori et al., arXiv:2407.21783): URL, global MinHash and line-level deduplication; heuristic and model-based quality filters; a data mix chosen by scaling-law experiments on small models; annealing on high-quality data, also used as a test of new datasets; a 128K tokenizer at 3.94 characters per English token; BF16 training at 38 to 43% model FLOPs utilization; 8-gram contamination analysis and 95% confidence intervals.
- **OLMo 2** (OLMo et al., arXiv:2501.00656) and **Olmo 3** (arXiv:2512.13961): QK-norm, reordered RMSNorm, z-loss, no weight decay on embeddings and removal of repeated n-grams against loss spikes; a two-stage curriculum with mid-training annealed to zero, micro-annealing to judge data sources cheaply, and checkpoint soups; development and held-out benchmarks kept apart in OLMES; Olmo 3 releases its deduplication and decontamination tools with the model.
- **DeepSeek-V3** (arXiv:2412.19437): FP8 products with tile- and block-wise scaling and FP32 promotion, within 0.25% of BF16's loss; multi-token prediction reused for speculative decoding (1.8 times the tokens per second); a long constant learning rate before decay; no irrecoverable loss spike.
- **Qwen3** (arXiv:2505.09388), **Qwen3-Next** and **Nemotron-H** (arXiv:2504.03624): hybrids of linear recurrent mixers with a minority of attention layers: Qwen3-Next with three Gated DeltaNet layers (arXiv:2412.06464) per gated attention layer, Nemotron-H with Mamba-2 layers and 4 attention layers of 52 in its 8B model.
- **Data methods**: FineWeb (arXiv:2406.17557) and DCLM (arXiv:2406.11794), which judge each filtering and deduplication step by training small models at matched compute; the Common Pile (arXiv:2506.05209), licensed per document; substring deduplication (Lee et al., arXiv:2107.06499); mixtures chosen by measurement (DoReMi, RegMix, Aioli) and capped epochs (UniMax).
- **Optimization**: Muon at scale (arXiv:2502.16982) and MuonClip (Kimi K2, arXiv:2507.20534); warmup-stable-decay schedules (MiniCPM, arXiv:2404.06395; Hägele et al., arXiv:2405.18392).
- **Inference**: paged key-value caches and continuous batching (vLLM, arXiv:2309.06180) and speculative decoding (arXiv:2211.17192).
- **Utilization**: model FLOPs utilization as defined for PaLM (arXiv:2204.02311): the model's FLOPs per token times tokens per second, over the device's peak at the precision used.

## Dimensions and anchors

### 1. Data intake and rights

- **10.** Every document carries its provenance (source, identifier, acquisition time, file checksum) and its own license, checked at intake against a reviewed list of licenses that allow training. A dataset in any common form (JSON lines, Parquet, compressed or not, Wikipedia XML, dialogue) enters without code written for it. Removing a document propagates to everything derived from it and to backups.
- **7.** Provenance and checksums for every file; rights reviewed per source and enforced in the pipeline; readers for the forms of every approved source; removal propagates.
- **4.** Sources enter with checksums, but rights are kept outside the pipeline or readers are written per dataset.
- **0.** Data without provenance or rights.

### 2. Quality filter, by outcome

- **10.** The filter's benefit is measured as FineWeb and DCLM measure theirs: small models trained at matched compute on the filtered and the unfiltered pool, compared on held-out evaluations, and the filtered pool wins. Its removal of defects is measured on independently labeled or generated defect classes, with confidence bounds. Quality tiers exist and the top tier's benefit is measured the same way.
- **7.** Defect removal measured on an independent exam with known defect classes, with confidence bounds, against published heuristic baselines (the Gopher and CCNet rules), which it beats; quality tiers; the matched-compute comparison pre-registered.
- **4.** Rules and a reference model exist but are not measured by outcome.
- **0.** No filter.

### 3. Deduplication

- **10.** Exact deduplication of documents and of repeated substrings (suffix arrays), fuzzy deduplication (MinHash with locality-sensitive hashing over word n-grams), global across all sources; line-level removal of repeated boilerplate; recall measured on planted near duplicates.
- **7.** Exact and fuzzy near-duplicate removal across all sources, with recall measured on planted near duplicates.
- **4.** Exact duplicates only.
- **0.** None.

### 4. Organization and mixture

- **10.** Data organized by measured domains (topic and form); the mixture chosen by measurement, by small proxy runs or online signals, and shown to beat the natural and stratified mixtures at matched compute; epoch caps; an exposure ledger; annealing or mid-training data chosen by measured small anneals.
- **7.** Branches with registered mixing rules, per-branch validation, epoch caps and an exposure ledger, tested; the comparison against natural and stratified pre-registered; annealing data selection designed.
- **4.** A fixed mix set by hand.
- **0.** One undifferentiated stream.

### 5. Tokenizer

- **10.** A lossless byte-level BPE fitted on the admitted training pool, deterministic and versioned, with its vocabulary sized to the model by measurement, and compression on held-out English at or above the published figures of leading tokenizers of comparable vocabulary.
- **7.** A lossless, deterministic, versioned BPE fitted on the admitted pool, its compression measured on held-out English and within 10% of a published figure of a leading tokenizer of comparable vocabulary.
- **4.** Bytes only, or a BPE whose compression is unmeasured.
- **0.** None, or lossy.

### 6. Architecture

- **10.** The components of the newest published stacks or beyond them (a hybrid of linear recurrent mixers and gated attention, grouped-query attention, QK-norm, rotary positions, SwiGLU, RMSNorm), qualified against a strong Transformer at matched tokens and compute, with ablations at the target scale.
- **7.** Those components implemented with parity against a reference, and a pre-registered qualification against a Transformer baseline under way.
- **4.** An older Transformer design (learned positions, LayerNorm, no grouped-query attention).
- **0.** None.

### 7. Optimizer and schedule

- **10.** A Muon-class optimizer, or AdamW, with hyperparameters from scaling studies; a schedule that allows continued training (a stable phase with short decays); checkpoint averaging; a batch-size schedule.
- **7.** A Muon/AdamW hybrid with parity against a reference, its learning rate chosen by a pilot; a continuation schedule designed and pre-registered.
- **4.** AdamW with a fixed, untuned cosine schedule.
- **0.** Untuned.

### 8. Numerics and kernels

- **10.** Low-precision training (FP8 with fine-grained scaling, or BF16 throughout) qualified against a higher-precision run at scale; fused kernels of the FlashAttention-3 class for attention, fused row operations, chunkwise kernels for linear recurrent mixers.
- **7.** BF16 tensor-core products qualified by matched runs; tiled attention with online softmax; chunkwise recurrence kernels; fused row kernels; each with parity checks.
- **4.** FP32 throughout, unfused.
- **0.** CPU only.

### 9. Throughput

- **10.** Model FLOPs utilization of a training step at NOE's release shape at least 38%, the low end of Llama 3's published range.
- **7.** At least 27%, seven tenths of 38%.
- **4.** At least 15%.
- **0.** Below 5%.

### 10. Training robustness

- **10.** Bit-exact resumption from checkpoints; deterministic runs; guards that stop on non-finite values and detect loss spikes; the stability measures of the reference stacks (QK-norm, z-loss or an equivalent, no decay on embeddings, gradient clipping); no irrecoverable spike in a long run.
- **7.** Bit-exact resumption, determinism, non-finite guards, QK-norm and gradient clipping, each tested.
- **4.** Checkpoints without exact resumption.
- **0.** None.

### 11. Evaluation and decontamination

- **10.** Held-out evaluations that development never sees, kept apart from development sets; training data decontaminated against every evaluation by n-gram overlap; confidence intervals on every score; decisions by rules registered in advance; a standard suite.
- **7.** An independent held-out, confidence intervals, rules registered in advance, and training pools checked against the held-out sets for exact and near duplicates.
- **4.** Ad hoc benchmarks without intervals.
- **0.** None.

### 12. Inference

- **10.** Incremental decoding with caches, continuous batching, captured kernel graphs, speculative decoding and quantized weights, each with parity checks.
- **7.** Incremental decoding from recurrent state and a key-value cache, batched, with parity checks and a measured speedup over recomputation.
- **4.** Recomputation of the whole window for every token.
- **0.** None.

## Scores of 2027-01-02

NOE was scored after the anchors above were committed (5d57ba0). Seven of twelve dimensions were below 7; deduplication, organization and the schedule have since been scored again, so four are by their anchors, the foundation does not pass and training does not start. The reviewed rates next to the best repositories (below) put deduplication below 7 as well. Every dimension below 7 has a task that raises it; a dimension is scored again when its task reports evidence.

How the rule for scores between anchors was applied: only the criteria of the upper anchor that the lower anchor does not already ask for are counted, which is the stricter of its two readings. For throughput, whose anchors are thresholds, each third of the interval between two thresholds counts as a third of the criteria.

| Dimension | Score | Missing for 7 | Task |
|---|---|---|---|
| 1. Data intake and rights | 6 | Readers for the forms of the approved sources | t-kemaai-readers |
| 2. Quality filter | 7 | — | — |
| 3. Deduplication | 7 | — | — |
| 4. Organization and mixture | 7 | — | — |
| 5. Tokenizer | 5 | Compression measured on held-out English, near a published figure | t-tokenizer |
| 6. Architecture | 7 | — | — |
| 7. Optimizer and schedule | 7 | — | — |
| 8. Numerics and kernels | 6 | BF16 qualified by matched runs | t-bf16 |
| 9. Throughput | 4 | Model FLOPs utilization of at least 27% | t-engine-profile |
| 10. Training robustness | 7 | — | — |
| 11. Evaluation and decontamination | 7 | — | — |
| 12. Inference | 7 | — | — |

### 1. Data intake and rights: 6

- Met: provenance and SHA-256 checksums for every raw file in the object store and its raw manifests, with replaced files and corrupt objects refused (test `refuses_replaced_files_and_corrupt_cas_input`); rights reviewed per source and enforced by ingestion, which refuses a source whose license does not match its kind and requires a current review (`full_pipeline_is_repeatable_and_requires_current_review`); legal erasure that propagates through the object store, catalog tombstones and existing backups.
- Missing: readers for the forms of the approved sources. Ingestion reads Wikipedia XML, OpenAssistant, Dolly and NOE's generated dialogue, while the approved sources are Dolma-form JSON lines with a license per document. 3 of the 4 criteria of 7 are met.

### 2. Quality filter, by outcome: 7

- Met: the A1 exam (E012), pre-registered before the engine existed, measured the admission engine on seven defect classes with Wilson 95% intervals against `en-v1` and the Gopher and CCNet rules. On the independent re-run the engine detected 78.1% of defective items against 67.1% for Gopher and CCNet, at a false rejection rate of 2.0% against 20.0%. Quality tiers are part of every admission policy and a facet of the knowledge tree, and TIERS-1 pre-registers their comparison at matched compute.
- Missing for 10: the matched-compute comparisons of the filtered pool and of the top tier have not been run (MIXTURE-1, TIERS-1).
- Limits: A1 measured policy `uka-1` with a reference model that was lost with the private data, so A1 is run again once the reference is refitted on the approved sources. Its weakest classes are fragment lists (31.2% detected) and abridged reordering (41.2%), the subject of t-admission-policy.

### 3. Deduplication: 7

- Met: exact duplicates by SHA-256 content identity and near duplicates by MinHash (16 bands of 4 rows over 5-word sets) confirmed by an exact Jaccard similarity of at least 80%. On generated groups the index makes the same decisions as an exhaustive search, finding all 30 planted near copies and all 30 exact copies (`lsh_matches_exhaustive_greedy_decisions_on_generated_groups`). At the threshold the bands find a pair with probability 0.9998.
- Met since the first scoring: deduplication across ingestion runs and sources. A run that extends an admitted pool seeds its index with every document of that pool (DATA.md). A later dataset with exact copies of two admitted dialogues and a near copy of an admitted article, each of which the same run alone admits, has all three refused and each named by the document it repeats (`an_extension_admits_no_copy_of_what_was_admitted_before`). All 3 criteria of 7 are met.
- Missing for 10: deduplication of repeated substrings and line-level removal of boilerplate.

### 4. Organization and mixture: 7

- Met: the knowledge tree places every document by form, subject, quality tier and source, with a certified subject placer; registered mixing rules (natural, stratified, learning progress); epoch caps; an exposure ledger with checkpointed state, tested end to end (`a_mixed_run_records_its_branches_and_resumes_bitwise`); per-branch validation and the comparison of the rules pre-registered in MIXTURE-1.
- Met since the first scoring: the selection of decay-phase data by small anneals, designed in SCHEDULE-1 part 2 (docs/experiments/training/SCHEDULE-1.md, 33eeb80). From one stable checkpoint, a control decay on the run's own mixture and one decay per candidate with 30% of every batch from it, three seeds each; a candidate is adopted when it beats the control on the whole hold-out and keeps every branch. All 7 criteria of 7 are met.
- Missing for 10: a mixture shown by measurement to beat the natural and stratified mixtures, and annealing data chosen by anneals that have run.

### 5. Tokenizer: 5

- Met: tokenizer v2 is a lossless, deterministic and versioned byte-level BPE, fitted on a seeded sample of the admitted pool (`training_pool_tokenizer_and_token_shards`).
- Missing: no fitted tokenizer exists since the corpus was lost, and its compression has never been measured on held-out English or compared with a published figure. 1 of the 3 criteria of 7 is met.

### 6. Architecture: 7

- Met: the hybrid Gated DeltaNet-2 backbone with gated grouped-query attention, QK-norm, rotary positions, adaptive SwiGLU and Attention Residuals (ADR-034), each sublayer with its exact adjoint and parity between the CUDA engine and the f64 reference; R5 pre-registers its qualification against the Transformer at matched tokens and compute, and its engine qualification is under way.
- Missing for 10: the qualification itself, and ablations at the target scale.

### 7. Optimizer and schedule: 7

- Met: the Muon/AdamW hybrid, with its device update in parity with the reference; the learning rate chosen by the disclosed three-seed pilot of ADR-028 (its margin was within the spread between seeds, so the rate is the rule's choice, not evidence of a better rate).
- Met since the first scoring: a continuation schedule. Warmup-stable-decay is a configuration of the backbone run, and `backbone-train --branch-from` starts a decay from a checkpoint of the stable phase that is byte-identical to the run planned with that length (`a_decay_branched_from_a_stable_checkpoint_is_the_run_planned_that_long`, 33eeb80). Its comparison with cosine at matched tokens is pre-registered in SCHEDULE-1 part 1. All 3 criteria of 7 are met.
- Missing for 10: hyperparameters from scaling studies, checkpoint averaging and a batch-size schedule.

### 8. Numerics and kernels: 6

- Met: NOE's own tiled causal attention with online softmax on tensor cores, the chunkwise recurrence of Gated DeltaNet-2 and its adjoint, fused row kernels, and parity checks of each against the reference.
- Missing: BF16 tensor-core products pass parity on trained states, but their first confirmatory matched runs failed non-inferiority (upper bound 0.000679 against a margin of 0.000618). A second study registered before its runs decides (dec-bf16-second-study). 4 of the 5 criteria of 7 are met.

### 9. Throughput: 4

- Measured: a full training run at the R5 shape, the only shape trained so far, reached 15.0% model FLOPs utilization against the device's FP32 peak, the precision of its default products. With BF16 products the run takes 19% less time but reaches 9.3% of the BF16 tensor-core peak, since that peak is twice as high. FLOPs are counted by `BackboneLayout::train_flops_per_token` over every application of recursion; the device and its peaks stay private (ADR-020).
- Missing: at least 27%. The R5 shape has 10.8 million parameters, where launches and the recurrence weigh more than at a release shape, so the utilization is measured again at the candidate shapes.

### 10. Training robustness: 7

- Met: bit-exact resumption from checkpoints (`resumed_training_continues_the_same_trajectory`, `dialogue_training_uses_the_base_and_resumes_bitwise`, and R1's two real interruptions); determinism through fixed-order reductions, with identical pools across thread counts; runs that stop on a non-finite loss, gradient norm or validation metric, and checkpoints that refuse non-finite values; QK-norm; global gradient clipping.
- Missing for 10: detection of loss spikes before they become non-finite, a z-loss or equivalent, no weight decay on the token embedding (it decays today), and a long run without an irrecoverable spike.

### 11. Evaluation and decontamination: 7

- Met: a held-out draw kept out of every training pool, with the pool checked for exact and near duplicates of it (`check_finds_held_documents_and_their_duplicates`); exams generated with exposure exclusion; Wilson intervals; decisions by rules registered before the runs. Since the independent evaluator was retired (dec-cfn-gates), the hold-out is kept apart by procedure, as OLMo 2 keeps its held-out benchmarks, and gates run the scoring commands themselves.
- Missing for 10: n-gram decontamination against every evaluation, development sets separate from held-out ones, and a standard suite.

### 12. Inference: 7

- Met: an incremental decoder that holds recurrent states, attention keys and values and convolution inputs, runs several sequences together, skips halted rows, matches the reference inference under both trace rules, and answers chain probes 4.3 times faster than recomputing the window, with identical outputs.
- Missing for 10: continuous batching, captured kernel graphs, speculative decoding and quantized weights.
- Limit: at the R5 shape the batch scorer's parity fails (iss-infer-r5-parity) while the decoder's passes; the fix routes document scoring through the decoder.

## Rates next to the best repositories

Every dimension is also rated with CodingFlowNode's `rate`: each part of the code is compared, criterion by criterion, with the three best open repositories that do its job, at fixed versions, and a rate counts only after another agent answered the same criteria without seeing the answers and the differences were settled (`rate_review`). A rate runs from 1 to 10 for how ready, mature and advanced the part is; a criterion weighs as many as the best repositories that meet it, so 10 means doing everything the best do. Proposal prop-foundation-rates asks the owner to let the foundation's gate count these rates beside the anchor scores.

| Dimension | Rate | Ready | Mature | Advanced | The best three | Commit |
|---|---|---|---|---|---|---|
| 3. Deduplication | 5.7 | 8.7 | 5.1 | 3.3 | DataTrove 9.5, Dolma 8.5, NeMo Curator 8.2 | 7f5ce6d |

- **Deduplication.** Ahead of all three: every candidate is confirmed by exact Jaccard, so no hash collision removes a document. Behind: no published corpus of billions of documents, memory that grows with the corpus, whole documents only (no paragraph or substring deduplication), one decision thread, no GPU, no semantic deduplication, and cross-run deduplication only against a pool of the same policy and reference. The review corrected seven answers, among them NOE's documentation, which stated no parameters; DATA.md states them since. t-dedup-paragraphs and t-dedup-scale close most of the rest.
