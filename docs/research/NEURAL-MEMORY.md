# Neural memory (stage 4: L2 and plasticity)

This is ROADMAP.md stage 4 for the neural memory (L2) of the Brain and for neural plasticity, which BRAIN.md places in the same family. It records the publications, their limitations, the alternatives, original candidates and the Innovation Gate protocol. The design it serves is BRAIN.md, "Neural memory (L2)". Nothing here is implemented or qualified; the original candidates are proposals, not results (M3).

Every identifier below was opened on arxiv.org on 2026-12-22. "Unverified" marks what could not be confirmed. Notation: M is the memory, k, v and q are key, value and query, α is retention, η or θ a step size, and b the chunk length.

## Publications
Each method is stated in the four MIRAS terms (arXiv:2504.13173): memory architecture, attentional-bias objective, retention, learning algorithm.

| Method | Memory / objective / retention / algorithm | Writes disabled in the paper? |
|---|---|---|
| Titans (arXiv:2501.00663) | MLP of 1–4 layers / ℓ2 / ℓ2 decay / GD with momentum ("surprise") | No |
| Moneta, Yaad, Memora (arXiv:2504.13173) | Residual MLP / ℓp, Huber, ℓ2 / ℓq+ℓ2, ℓ2 proximal, KL on the simplex / GD | No |
| Atlas (arXiv:2505.23735) | Deep MLP on a polynomial feature map / gated ℓ2 over a sliding window of tokens / ℓ2 / Muon | No |
| Nested Learning, Hope and the Continuum Memory System (arXiv:2512.24695) | Residual MLP plus MLPs updated at several frequencies / ℓ2 / decay plus delta GD / delta GD with momentum; keys, values and rates produced by memories | No |
| TTT-E2E (arXiv:2512.23675) | The MLPs of the last quarter of the blocks / next-token cross-entropy / none stated / one GD step per 1K tokens, initialization meta-learned | Partly: a context-length control |
| LaCT (arXiv:2505.23884) | SwiGLU fast weights / dot product / weight normalization / Muon, chunks of 2K–4K tokens | No |
| Continuous Memory Machines (arXiv:2610.07907) | Long- and short-term token matrices read by Transformer blocks at every internal tick / learned write / none / none explicit | Long-term memory removed |
| Plastic CTM (TMLR 2026, Regan et al.; unverified, see below) | Hebbian matrix P added to learned weights W / Hebbian / per-synapse decay and a norm cap / one Hebbian step | Yes: plasticity off hurts |
| ParaTTT (arXiv:2610.38255) | 2-layer MLP with decay towards its initialization / ℓ2 / decay / one GD step, parallelized by damped Picard iteration | No |
| In-Place TTT (arXiv:2604.06169) | The down projection of every sixth MLP / convolutional target / reset per document, clipped updates / one GD step per chunk | No |

Gated DeltaNet-2 (arXiv:2605.22791), the backbone's mixer (BACKBONE.md), is itself a matrix memory with an ℓ2 objective, gated decay and one delta-rule step per token. L2 must therefore add what that state lacks: depth, capacity beyond d_k·d_v and retention over longer spans. It is not compared with the Transformer.

Reported results that bear on the design, at the authors' scales (340M to 4B parameters, 15B to 164B tokens):
- At 760M and 1.3B, Titans, MIRAS, Atlas and Hope each report lower perplexity than Gated DeltaNet. On single-needle retrieval at 16K, Titans and Moneta score far above it.
- On recall-heavy tasks the Transformer still wins: Atlas 43.7 against 53.6, and Hope 41.9 against 67.3.
- TTT-E2E follows full attention's loss scaling to 128K but fails needle retrieval at 128K (about 0.06 against 0.99).
- In-Place TTT gains a few RULER points on a 4B model at 64K and 128K.

## Limitations
- **Collapse goes unseen.** Léger et al. (arXiv:2612.29065) show that deep test-time memories diverge once the step scale passes a small threshold, and that bounded writes can still collapse onto one direction. When that happens, fewer stored pairs are recalled after a long stream while the loss barely moves. The participation ratio (Σs²)²/Σs⁴ of the state reveals the collapse; the loss does not.
- **Bounds become empty.** A Frobenius bound on the memory weights holds only while the learned retention stays above a floor. Learned retention falls to almost zero on some tokens, so the bound no longer constrains anything. ParaTTT's contraction conditions are violated by its own trained models.
- **Use of the memory is not shown.** Titans, MIRAS, Atlas, Hope and LaCT never disable writes. The two studies that do find almost no effect. Cutting writes changes enwik8 loss by at most 0.004 nats per character (Léger et al.). Turning fast-weight updates on changes RULER by 0.0 to +0.1 points at 16K–64K and by −0.1 to −2.5 at 128K (arXiv:2612.20740), because outer-loop training learns to shrink the updates.
- **Interference is not budgeted.** In a single write step, the expected cross-talk relative to the signal grows as (N−1)/d (Double-Take, arXiv:2610.13073), and correlated keys break recall at a few items (arXiv:2601.15313). No write rule limits interference per write.
- **Memory is not auditable.** The state depends on the whole path. A read cannot be attributed to the writes that produced it, a write cannot be withdrawn, and chunked prefill differs from token-exact decoding (ParaTTT).
- **Cost.** Deeper memories are slower; throughput falls with memory depth (Titans). Second-order meta-learning costs several times standard training (TTT-E2E). Continuous Memory Machines need nonlinear recurrence and large activation memory, and are evaluated only on algorithmic, maze and few-shot tasks.
- **Unverified.** The TMLR evaluation of plastic recurrent networks sits behind a CAPTCHA; the owner waived its reading at stage 3 (BRAIN.md, "Stage 3 Exit Gate"), so the Plastic CTM rule rests on the authors' project page. Titans does not state its chunk length; TTT-E2E does not state its inner learning rate or optimizer.

## Alternatives weighed
- **Spend the compute on attention.** A longer attention window at the same FLOPs per token is the direct alternative to any L2. It is a baseline arm, not an afterthought.
- **Rely on the delta-rule state alone.** The backbone without L2 is the other baseline.
- **Retrieval only.** Learned episodic retrieval (BRAIN.md, L5) recalls across sessions but does not compress a long context into weights; it complements L2 and is gated separately.
- **Test-time training of the backbone's own weights** (L3). L3 has its own gate after L2, with the same write-disabled control.

## Design decisions for the tournament
- **Chunk-exact writes.** Training and inference both write only at chunk boundaries (b = 64 tokens). Decoding buffers a chunk before writing, so prefill and decoding compute the same state bit for bit. This removes ParaTTT's divergence by construction, at the cost of reads that see writes only up to the last completed chunk; within a chunk the delta-rule state and attention carry the context.
- **Placement.** L2 is a gated branch beside the mixer of selected core layers (Titans' "memory as a gate"), so the write-disabled control is one switch. Other placements are not arms: one placement keeps the arms matched, and the gate compares write rules, not placements.
- **Initial state.** Learned, as in Hope, and reset per context. Durable knowledge never lives in L2 (BRAIN.md, "Durable knowledge has one authority"); consolidation moves only reviewed content into L5.

## Original candidates (proposals)
Each is falsifiable. None has been run.

**N1. Rank-floor whitened bounded write.**
- Keep a decayed key covariance C_t = γ C_{t−1} + Σ_{i in chunk} k_i k_iᵀ per memory layer.
- Precondition the chunk gradient as G̃ = G (C_t + εI)^{−1/2}, which spreads writes over directions rarely used.
- Bound the write as U = θ · ψ_c(‖G̃‖_F) · G̃ / ‖G̃‖_F, with ψ_c(r) = (2/π) arctan(πr / 2c), so ‖U‖_F ≤ θ.
- Fix the forgetting floor in the structure, α = α_min + (1 − α_min) σ(·), with α_min a hyperparameter and not learned. Then ‖W‖_F ≤ max(‖W_0‖_F, θ/α_min) holds for every input.
- A stable-rank sentinel ‖W‖_F² / ‖W‖_2², estimated with two power-iteration products per chunk, lengthens γ's effective window when it falls below a floor.
- **Prediction.** At matched parameters (±2%) and FLOPs, on recall of 64 pairs after a 6,400-token stream and on MQAR with D/d = 1, the participation ratio stays at least 20, and recall is at least 1.5 times that of the unscaled Newton–Schulz write.
- **Refuted if** recall stays below 1.5 times the unscaled write. If the participation ratio rises but recall does not, the hypothesis that rank is capacity is false.

**N2. Counterfactual write credit.**
- Training learns to shrink the writes, so the memory's contribution becomes a training target.
- On probe tokens placed after interference, Δ = L(reads from W_0) − L(reads from W_T).
- The loss becomes L_LM + λ · max(0, m − Δ), back-propagated through the inner loop. Δ is also logged as a "memory used" signal, which metacognition can read.
- **Prediction.** With m = 0.1 nats, the gap in recall after interference between writes on and writes off rises from about zero to at least 20 accuracy points, and language-model loss moves by at most 1%.
- **Refuted if** the gap stays under 20 points, or Δ can be raised only at a larger cost in loss, which would mean the writes compete with the backbone instead of complementing it.

**N3. Factored write log.**
- A chunk's gradient for a linear memory layer, Σ_i δ_i k_iᵀ, has rank at most b.
- Commit each write as a rank-r factorization U_m = A_m B_mᵀ (randomized SVD, r = 4 to 8), and record the dropped residual norm as the write's unstored part.
- The state is W_T = (Π α) W_0 + Σ_m (Π_{j>m} α_j) A_m B_mᵀ, accumulated in a fixed order in FP32. The log of (A_m, B_m, α_m) costs r(d_in + d_out)/b numbers per token and allows:
  - a bitwise rebuild of the state;
  - attribution of a read q to each write, (Π_{j>m} α_j) A_m (B_mᵀ q);
  - retraction of a write by subtracting its term.
- Deeper nonlinear layers replay from the logged factors, not from recomputed gradients.
- **Prediction.** On MQAR with r = 8, accuracy is within 3 points of full-rank writes. The rebuilt state equals the live state bit for bit. Retracting the writes that hold one key set drops recall on those keys to chance, while recall on the other keys falls by less than 5 points.
- **Refuted if** accuracy at r = 8 falls more than 3 points below full-rank writes, or the rebuild is not bit-exact. If only the retraction condition fails, the writes are entangled across keys, and the size of that loss measures the interference.

N3 serves the later phases directly (ADR-040): attribution and retraction make a memory state auditable, which Phase 2's long-term memory of experiments and the tombstones of legal deletion need.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply: matched parameters, training tokens and FLOPs per token, memory bytes reported, three seeds per arm, rules registered before training, and the independent evaluator scoring the exams. The host is the backbone family that qualifies at R5; if R5 retains the Transformer, the tournament waits for a qualified host rather than inserting L2 into a family being removed (M5).

**Two tracks.**
- **Track A: synthetic recall**, trained from scratch per task:
  - MQAR in Zoology's setting (arXiv:2312.04927, appendix E): vocabulary 8,192, sequence lengths 64–512, key-value pairs up to N/4, a power-law query position; its unsaturated regime starts at D/d ≥ 0.5;
  - recall of 64 random pairs after a 6,400-token stream, with uncorrelated and with correlated keys (mean cosine similarity above 0.6);
  - associative capacity in Double-Take's setting (arXiv:2610.13073, appendix C.1): MQAR instances with N ∈ {1, 2, 4, 8, 16, 32, 64} pairs at a memory width of 32. The paper's separate binding task (key and value at different positions, ten candidate outputs) is not specified enough to reproduce and is not used.
- **Track B: language and long context.** The host at R5's shape trains on the admitted English corpus with contexts of several thousand tokens. It measures:
  - held-out bits per byte;
  - needle retrieval inserted into natural text at 4K–16K: UUID needles, multiple keys, multiple queries and multiple values (RULER's S-NIAH-3, MK, MQ and MV variants, arXiv:2404.06654);
  - recall of facts stated early in a document after interfering text.
- **Not used.** Passkey retrieval and MAD's in-context recall are saturated.

**Arms.**
- Round 1, screening: every published rule above that fits a chunked linear-time host — Titans, Yaad, Memora, Atlas, Hope's delta GD, LaCT and the Plastic CTM Hebbian rule — in one seed at a quarter of the budget. Moneta is left out: its paper shows no consistent trend in its ℓp choice. The rule with the best mean of Track A recall and Track B needle retrieval, with writes on, becomes the base. Round 1 is a disclosed pilot (ADR-028) and decides nothing else.
- Round 2, three seeds at the full budget:
  - the host without L2;
  - the host with a longer attention window at matched FLOPs;
  - the base;
  - the base with N1, the base with N2, the base with N3, and the base with all three.

**Controls.** Every arm with L2 also runs with writes disabled at evaluation. The label-shuffled control of R5 is repeated for Track B.

**Diagnostics, always reported.** The participation ratio and stable rank of every memory state over long streams, Δ of N2 for every arm (not only N2's), write norms, and the share of tokens at the retention floor.

**Decision rule.** An arm qualifies only if all of these hold:
1. **Memory used.** Disabling writes lowers its recall after interference (Track A) and its needle retrieval (Track B), with the arm's Wilson lower bound above the writes-off upper bound in at least two of three seeds.
2. **Better than both baselines** on MQAR at D/d = 1, on recall after interference, and on Track B needle retrieval, by the `exceeds` rule of the evaluator (docs/evaluation/EVALUATOR.md), in at least two of three seeds.
3. **No worse at language.** Held-out bits per byte no more than the better baseline plus a margin.

Among qualifying arms, the highest mean recall wins; within 0.01, the lower FLOPs per token and memory bytes. The thresholds and the margin are fixed in the pre-registration after the pilot measures seed noise, before any round-2 run, and never changed afterwards (M8). If no arm qualifies, L2 is not added and the finding is recorded.

**Built (stage 7).** Track A's recall tasks (`corpus::gates::recall` in `noetaryn-learn`), as token ids over a vocabulary of the task's own, keys in the lower half and values in the upper half, with a target only at the positions to score:
- MQAR in Zoology's form: D pairs, each key once, then the keys again at even offsets of the query region with gaps drawn without replacement with probability ∝ (g + 1)^(a − 1), and random tokens elsewhere. A test reads every query's value back from the pairs, and finds most queries in the first quarter of the region, against a quarter for uniform gaps.
- Recall after interference: target pairs of multi-token keys, distractor pairs up to the stream length, then every target key in random order. Correlated keys share a base token at each position with probability ρ; at ρ = 0.85 the keys agree at more than 0.6 of positions (the cosine of their positional one-hot codes), and at ρ = 0 at almost none.

The capacity sweep in Double-Take's setting draws from the MQAR generator with N from 1 to 64. The paper fixes N and the width, but not the vocabulary or the sequence length; the pre-registration fixes those. An earlier version of this document called the sweep "binding"; reading the paper's appendix corrected it.

## Validation Gate (stage 7)
- A float64 CPU reference of every write rule in the tournament, with CPU/GPU parity and gradient checks by finite differences, including through the inner loop and, where meta-learned, second order.
- Stability: writes inside the stable step region of Léger et al.; N1's bound tested on adversarial streams.
- Collapse detection: a stream built to collapse the state must trip the rank monitor.
- Chunk exactness: prefill and token-by-token decoding give the same state bit for bit.
- N3: a bitwise rebuild from the log, and a retraction test.

## Work before the gate
- The engine must run contexts of several thousand tokens at the host shape; the windowed attention keeps the cost linear.
- The evaluator needs exam generators for MQAR, recall after interference and the needle tasks, plus the `exceeds` rule on their rates.
- Round 1 needs the published rules as tournament arms behind one memory interface: write, read, reset and log.
