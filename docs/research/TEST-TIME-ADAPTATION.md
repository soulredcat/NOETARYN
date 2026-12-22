# Test-time adaptation (stage 4: L3)

This is ROADMAP.md stage 4 for test-time adaptation, L3 of the memory hierarchy: weights adapted to one long context and discarded afterwards, never written to L4. The design it serves is BRAIN.md, "Test-time adaptation (L3)". L3's gate follows the neural-memory gate ([NEURAL-MEMORY](NEURAL-MEMORY.md)), which already covers TTT-E2E, In-Place TTT and the study of fast-weight use (arXiv:2612.20740). Nothing here is implemented or qualified; the original candidate is a proposal, not a result (M3).

Every identifier below was opened on arxiv.org on 2026-12-23. Numbers come from the abstracts, the arXiv HTML pages or the papers. Notation: W_0 is the initial or meta-learned weight, s_m a span of the context, η a step size.

## Publications

| Method | Rule | Control with updates off? |
|---|---|---|
| Dynamic evaluation (arXiv:1709.07432, arXiv:1904.08378) | Gradient steps on each segment as it is read, scaled by training-gradient statistics and decayed towards the trained weights | Yes |
| Test-time training for few-shot learning (arXiv:2411.07279) | A low-rank adapter per task, trained on leave-one-out tasks built from the demonstrations with invertible augmentations | Yes |
| qTTT (arXiv:2512.13898) | One prefill, then N steps on random k-token spans that update only W_Q against the frozen key-value cache | Yes: in-context learning at matched FLOPs |
| PERK (arXiv:2507.06415) | Inner loop: adapter trained on the context; outer loop: the answer loss meta-learns the adapter's initialization | No |
| Temp-LoRA (arXiv:2401.11504) | A temporary adapter trained on generated chunks, then discarded | Yes |
| Cartridges (arXiv:2506.06266) | A key-value prefix trained offline by self-study distillation | Against in-context learning |
| Doc-to-LoRA (arXiv:2602.15902); the Override Gap (arXiv:2604.23750) | A hypernetwork emits the adapter in one pass, with no backward pass at test time | Base model against adapter |
| Self-Guided TTT (arXiv:2607.09415) | Next-token loss only on evidence spans the model selects | Random against selected spans |
| VARC (arXiv:2511.14761) | An 18M-parameter vision network trained from scratch, fully adapted per task on augmented views | No |
| TTT on nearest neighbours (arXiv:2305.18466) | One step on each of 20 retrieved neighbours | — |
| Theory (arXiv:2503.11842, arXiv:2509.24510) | Test-time training reduces in-context sample requirements; it lets a capacity-limited model specialize | — |

Results that bear on the design:
- Few-shot test-time training raises an 8B model on ARC from 18.3% to 47.1%, and BBH from 50.5 to 57.8. A shared adapter reaches 24% against 29% for adapters per task at 1B.
- qTTT adds 12.6 points on LongBench-v2 and 14.1 on ZeroScrolls for a 4B model. Its theory bounds the attention mass on a needle by 1/(1 + m·e^{−Δ}) with m distractors, so the logit margin a needle needs grows as Ω(log T) with context length.
- PERK at 0.5B reaches 61.4 and 44.4 on BabiLong at 128K where the baselines score zero. It loses when the evidence sits at the ends of the context.
- A shorter window plus Temp-LoRA, against the full window: 3.8% lower perplexity with about half the memory.
- Cartridges match in-context learning at a fraction of the memory; plain next-token training on the corpus was not competitive.
- Hypernetwork adapters retrieve needles beyond four times the native window. On knowledge conflicts, accuracy falls from 65.3% to 16.3% between the weakest and the strongest prior quartile.
- Training on random spans hurts; training on selected evidence gains up to 15% (Self-Guided TTT).
- At small scale, VARC reaches 54.5% pass@2 on ARC-AGI-1 at 18M parameters (26.4% without offline training). It reports no number with test-time training off.

## When adaptation wins
The evidence points to three regimes:
1. Inducing a rule from a few examples (ARC, BBH).
2. Evidence inside the window but diluted among distractors (qTTT's log T margin).
3. A memory budget that rules out the full key-value cache (Temp-LoRA, Cartridges, Doc-to-LoRA).

Adaptation loses on exact recall of one item at long range (TTT-E2E) and against strong priors (the Override Gap), and training on unselected spans can hurt.

## Limitations
1. **No matched comparison.** No paper compares L3 with a longer window and with an L2 memory in one host at matched FLOPs, with updates off as a control.
2. **No attribution.** An adapter cannot be attributed to the spans that shaped it or retracted span by span.
3. **Order dependence.** Sequential updates depend on the order of spans, so the adapted weights cannot be rebuilt from a set of spans.
4. **Cost.** Meta-learned initializations need gradients of gradients or truncated unrolls; per-task adaptation costs many backward passes.

## Alternatives weighed
- A longer attention window at the same FLOPs.
- The L2 neural memory alone.
- Offline compression of a context (Cartridges) or a hypernetwork (Doc-to-LoRA): both amortize adaptation, but neither can be audited per span.

## Original candidate (proposal)

**TA1. Base-point span ledger.**
- Only W_Q adapts. Each of M sampled spans gets its gradient at the same point, G_m = ∇_{W_Q} L(s_m; W_0, KV), from one batched backward pass, so the result does not depend on span order.
- Each gradient is truncated to rank r ≤ 4, giving A_m B_mᵀ. The adapted weight is W_Q = W_0 − η Σ_m g_m A_m B_mᵀ, with ‖Σ_m Δ_m‖_F ≤ θ. This is ParaTTT's first Picard iterate (arXiv:2610.38255), kept as a ledger.
- Span m shifts the logit of a query x to key k_j by exactly −η g_m (xᵀ B_m A_mᵀ k_j)/√d, so every change of attention is attributable to spans. A span is retracted by subtracting its term and masking its key-value entries.
- **Prediction.** At ±2% parameters and qTTT's FLOPs, against a longer window at the same FLOPs, the L2 winner and sequential qTTT:
  - the gain over updates off grows with log(mT);
  - the ledger keeps at least 80% of sequential qTTT's gain;
  - after a span is retracted, that needle's accuracy is within 2 points of replaying the context without the span, and other needles move by less than 2 points.
- **Refuted if** the gain does not depend on m, the ledger keeps less than half of the gain, or updates off scores as well as updates on.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply. The host is the qualified backbone with the L2 winner, or without L2 if none qualified.

**Benchmarks.**
- Needles at 4K–16K with multiple keys, queries and values, and a controlled number m of near-duplicate distractors, to test the log T dilution.
- BABILong QA1–QA5 at 0–32K tokens (arXiv:2406.10149).
- ARC-AGI-1's 400 evaluation tasks at pass@2, serialized as text, for rule induction. Reference points at small scale: 20% at 76K parameters without pretraining (arXiv:2512.06104), 45% at 7M (arXiv:2510.04871), 54.5% at 18M (VARC). ARC is costly at this scale and its small-model results depend on puzzle-identity tokens (arXiv:2512.11847, [WORKING-STATE](WORKING-STATE.md)), so it runs only if the disclosed pilot shows it fits the budget; Sudoku-Extreme and Maze-Hard are the fallback for rule induction.
- Not used: passkey and single-needle retrieval, which are saturated, and LongBench-v2 and ZeroScrolls, which need an instruction-following model.

**Arms.**
- The host without L3.
- The host with a longer window at matched FLOPs.
- Sequential qTTT.
- A meta-learned adapter initialization (PERK's form).
- TA1.

Every L3 arm also runs with updates off.

**Built (stage 7).** The needles (`corpus::gates::needles` in `noetaryn-learn`), in RULER's multi-key, multi-value and multi-query form, with this generator's own wording and variable tracking's filler. Each queried key has a chosen number of near-duplicate distractors, keys one letter away with codes of their own. The answer lists each queried key's codes in order of appearance. A test reads every needle back from the context alone, recomputes the answer, and counts the near duplicates of each queried key. Distractors that are not near duplicates are caught. BABILong's QA1–QA5 come from the turn tasks of the working-state gate.

**Decision rule.** An arm qualifies only if:
1. updates on beats updates off on the needle and BABILong tasks, with the Wilson lower bound above the other's upper bound in at least two of three seeds;
2. it exceeds both the host and the longer window on those tasks by the evaluator's `exceeds` rule;
3. its held-out bits per byte are no worse than the host's plus a margin.

Latency and training cost are reported privately. The thresholds are fixed in the pre-registration after a disclosed pilot, and never changed afterwards (M8).

## Validation Gate (stage 7)
- A float64 reference of the update with CPU/GPU parity, and gradients checked by finite differences, second order where meta-learned.
- The update bound holds on adversarial contexts.
- For TA1, independence from span order, an exact rebuild from the ledger, and retraction.
- The adaptation is discarded at the end of the context, and nothing reaches L4.
