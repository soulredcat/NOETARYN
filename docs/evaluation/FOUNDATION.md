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
