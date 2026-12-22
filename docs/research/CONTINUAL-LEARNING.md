# Continual learning, consolidation and curriculum (stage 4)

This is ROADMAP.md stage 4 for how the Brain keeps learning after base training without retraining the whole model and without forgetting, and for how it chooses what to learn. It serves BRAIN.md, "Continual learning", "Knowledge consolidation" and "Adaptive curriculum and selective learning", and the Phase 1 capability of knowledge that keeps growing (ADR-040). It does not repeat NEURAL-MEMORY, RETRIEVAL or VERIFICATION. Nothing here is implemented or qualified; the original candidates are proposals, not results (M3).

Every identifier below was opened on 2026-12-23, on arxiv.org or, for the Nature papers, on PubMed Central. † marks a rule given in its standard form that was not re-read line by line. All numbers are the authors' own.

## Publications: continual learning of the weights

| Family | Methods | Rule | Control |
|---|---|---|---|
| Regularization | EWC (arXiv:1612.00796), SI (arXiv:1703.04200), MAS (arXiv:1711.09601) | L = L_new + (λ/2) Σ_i Ω_i (θ_i − θ*_i)², with Ω the diagonal Fisher, the path integral of gradient times update, or the sensitivity of the output norm† | A joint upper bound only in later comparisons |
| Replay | Tiny episodic memories (arXiv:1902.10486), A-GEM (arXiv:1812.00420)†, DER (arXiv:2004.07211)†, continual pretraining (arXiv:2403.08763), TiC-LM (arXiv:2504.02107) | Train on new data plus a stored sample; A-GEM projects g away from a reference gradient when gᵀg_ref < 0; DER also matches stored logits | Union-retrained upper bound (arXiv:2403.08763) |
| Generative replay | arXiv:1705.08690; brain-inspired replay (Nat. Commun. 11:4069, 2020) | Replay samples from a generator | Joint training |
| Parameter isolation | PackNet (arXiv:1711.05769), progressive networks (arXiv:1606.04671)†, Lifelong-MoE (arXiv:2305.12281), low-rank adapters (arXiv:2405.09673) | Masks, columns or experts per task | — |
| Sparse slot updates | Sparse memory fine-tuning (arXiv:2510.15103) | Train only the top-t memory slots by score(i) = [c(i)/Σ_j c(j)] · log[(\|B\|+1)/(Σ_{b∈B} 1[c_b(i) > 0] + 1)], with c the slot's access count and B background batches | Held-out retention at matched acquisition |
| Plasticity | Continual backprop (Nature 632, 2024; arXiv:2306.13812), UPGD (arXiv:2404.00781), L2 Init (arXiv:2308.11958), arXiv:2402.18762, shrink-and-perturb (arXiv:1910.08475)† | Reset the least useful units by utility u ← ηu + (1−η)\|h\| Σ\|w_out\|; utility-gated perturbed gradients; decay towards the initialization; θ ← λθ + ε | Retrained from scratch |
| Merging | Task arithmetic (arXiv:2212.04089), TIES (arXiv:2306.01708) | θ = θ_0 + λ Σ_t τ_t, with τ_t = θ_t − θ_0; trim and sign election | — |
| Knowledge editing | ROME (arXiv:2202.05262)†, MEMIT (arXiv:2210.07229)†, AlphaEdit (arXiv:2410.02355) | Rank-one or least-squares weight edits, AlphaEdit's projected onto the null space of preserved knowledge | — |
| Multi-timescale | Nested Learning, CMS (arXiv:2512.24695) | Block ℓ updates every C^(ℓ) steps from its last C^(ℓ) inputs | No replay arm, no joint bound, no held-out retention |

Results that bear on the design:
- **Regularization fails class-incrementally** (arXiv:1904.07734). On class-incremental MNIST: sequential 19.49%, EWC 20.37%, SI 21.38%, joint 98.02%.
- **Replay works at language-model scale.** A 405M model trained on 300B tokens of one corpus, then 300B of another: with no replay the first corpus's loss rises from 2.17 to 2.44. With 5% replay the average is 2.37, against 2.35 for retraining on the union. English to German with 25% replay equals the union. Re-warming the learning rate raises the loss even on the same data. Fixed-ratio replay matches retraining at about 2.6 times less compute (TiC-LM).
- **Sparse slots forget least.** At equal new-fact learning, NaturalQuestions F1 drops 89% with full fine-tuning, 71% with low-rank adapters and 11% with sparse memory fine-tuning, at 1.3B parameters with a 1M-slot memory. The authors note it is tested on factual QA, at one scale.
- **Plasticity is lost.** On thousands of binary tasks, plain backprop decays until some settings fall below a linear baseline; L2, shrink-and-perturb and continual backprop keep their plasticity. Layer normalization with weight decay helps, and no single intervention suffices (arXiv:2402.18762).
- **The stability gap.** Every family forgets temporarily at each task switch, which end-of-task evaluation hides (arXiv:2205.13452), even in joint incremental training on one distribution (arXiv:2406.05114). Much of the drop is lost task alignment rather than lost knowledge (arXiv:2501.13453).
- **Edits do not propagate.** Edited facts do not update what follows from them; an in-context baseline beats the editors (RippleEdits, arXiv:2307.12976). Edited models fail on multi-hop questions (MQuAKE, arXiv:2305.14795), and sequential editing forgets gradually, then catastrophically (arXiv:2401.07453).
- **Forgetting tracks divergence.** It follows the KL divergence between the tuned and base models on the new task (arXiv:2509.04259).
- **Nested Learning's evidence** comes from pretrained 3B and 8B models, with numbers only in figures; the authors say forgetting is not solved in general.

## Publications: consolidation
- **Theory.** Complementary learning systems (McClelland, McNaughton and O'Reilly, Psychol. Rev. 102(3), 1995; Kumaran, Hassabis and McClelland, TICS 20(7), 2016): a fast episodic store and slow interleaved learning in the cortex.
- **Similarity-weighted interleaving** (Saxena, Shobe and McNaughton, PNAS 119(27), 2022). It replays an old class with probability ∝ 1/(2 − cos) of class-mean similarity, and matches full replay on CIFAR-100 with 1,430 instead of 45,500 items per epoch. It still stores the old data.
- **Sleep-like replay** (Nat. Commun. 13, 2022). On incremental CIFAR-10 it scores 44.55 alone, against 39.39 for the rehearsal baseline, 58.24 for both together and 72.43 for joint training. It freezes the convolutional layers and costs about as much as training one task.
- **Distillation into slow weights.** Progress & Compress (arXiv:1805.06370) and context distillation (arXiv:2209.15189). Self-distillation from an EMA teacher conditioned on a demonstration (arXiv:2601.19897) nearly matches oracle retrieval on new knowledge at 7B (89 against 91 strict) and forgets less than supervised fine-tuning, at 2.5 times its FLOPs; it trails at 3B. EntiGraph (arXiv:2409.07431) turns a small corpus into synthetic text written by a large model; retrieval alone scores 60.35, closed book after consolidation 56.22, both 62.60.
- **Evidence against consolidating facts.** Retrieval beats unsupervised fine-tuning consistently (arXiv:2312.05934). New knowledge is learned slowly by fine-tuning and raises hallucination (arXiv:2405.05904). Forgetting of facts follows a power law in training steps (arXiv:2406.11813).
- **Verdict.** No study shows consolidated facts beating retrieval on recall of those facts. Consolidation and retrieval add up, consolidation saves inference memory, and on-policy distillation forgets less than supervised fine-tuning, all on pretrained models of 7B parameters or more.

## Publications: curriculum and selection
- **RHO-LOSS** (arXiv:2206.07137): s = L(y|x; θ_t) − L(y|x; θ_IL), with θ_IL trained on a holdout. Against a fully decayed learning-rate baseline at fixed compute, its gains and those of selective backprop vanish (arXiv:2307.06440).
- **JEST** (arXiv:2406.17711)†, batch learnability against a curated reference model; **DoReMi** (arXiv:2305.10429)†, domain weights updated by excess loss, which a 280M proxy transfers to an 8B model; **OPUS** (arXiv:2602.05400) and **DAiSy** (arXiv:2611.32294).
- **Active learning and prioritization.** BALD (arXiv:1112.5745), I(y; θ|x) = H[y|x] − E_θ H[y|x, θ]; prioritized replay (arXiv:1511.05952), P(i) ∝ (|δ_i| + ε)^α; PLR (arXiv:2010.03934); No Regrets (arXiv:2408.15099).
- **Curricula.** Teacher–student curricula by the slope of each task's learning curve (arXiv:1707.00183), so forgotten tasks return; bandits rewarded by learning progress (arXiv:1704.03003); self-paced learning (NeurIPS 2010, unverified). Curricula in BabyLM were largely unsuccessful (arXiv:2504.08165).

## Limitations
1. **Removal from consolidated weights is not exact.** Only retraining is exact. Sharded retraining (SISA, arXiv:1912.03817) saves little on large tasks, and certified removal (arXiv:1911.03030) covers linear classifiers only.
2. **Updates are not consistent with their consequences.** Edits do not reach what follows from them, and sequential edits collapse.
3. **Plasticity and forgetting are never measured together** over long language streams.
4. **Selection ignores retention.** No score prices an item's predicted forgetting, and the matched-compute control erases batch-selection gains.
5. **Consolidation needs a strong teacher.** The successful methods use pretrained models of billions of parameters or a large model's synthetic text; nothing is shown from scratch at 10M–100M parameters.

## Alternatives weighed
- **Retraining on the union of old and new data**, the exact but expensive upper bound.
- **Leaving new knowledge in retrieval only** (RETRIEVAL.md): exact and deletable, but it does not teach skills.
- **Regularization towards old weights**, which fails class-incrementally.
- **Parameter isolation per task**, which needs task identity and grows without bound.
- **Knowledge editing**, whose edits do not reach their consequences and collapse in sequence.

## Design decisions
- **Facts stay in L5 unless consolidation proves better.** Retrieval is exact, attributable and deletable (RETRIEVAL.md); consolidated weights are none of these by default. A fact moves into L4 only through a qualified consolidation that keeps deletion exact (CL1, CL3).
- **Skills are the case for weights.** Procedures and reasoning steps that retrieval cannot carry are what consolidation must serve.
- **Replay is the baseline,** with a union-retrained upper bound, because it is the method that works at language-model scale.
- **Every evaluation runs at every step,** not only at task ends, so the stability gap is visible.
- **Selection is compared at matched compute against a tuned, fully decayed schedule,** the control that erased earlier gains.
- **What the system chooses to learn is a Phase 2 capability** (self-learning, ADR-040). CL2 is its first mechanism, and its admission weights are never learned by the system it serves.

## Original candidates (proposals)

**CL1. Shard-isolated slot consolidation.**
- L4 gains a product-key memory; the dense weights θ stay frozen during consolidation.
- The catalog sorts admitted records into G shards. Shard g owns the slots S_g; its reads use top-k within S_g only, and only its values V_{S_g} are trained, by the sparse-memory score restricted to S_g, with a fixed seed and order. So V_{S_g} = F(θ, V⁰, D_g, seed_g), and no other shard enters it.
- A tombstone on a record r in D_g reruns F on D_g ∖ {r}. With deterministic kernels the result equals a model that never saw r, bit for bit, at a cost of |D_g|/|D| of consolidation. The consolidation record stores the shard, the record identifiers, the seed and the digests.
- At inference, top-k runs over all slots, so competition between shards is the only approximation.
- **Prediction.** At 50M parameters with G = 16 on a stream of facts, accuracy on the first block after the tenth stays within 3 points of sparse fine-tuning without isolation, and at least 10 points above full fine-tuning at matched acquisition. After a deletion, the logits equal those of a model that never saw the record.
- **Refuted if** isolation costs more than 5 points.

**CL2. Retention-priced reducible loss.**
- The score of a unit i is s_i = w_i · max(0, ℓ̂_i(t + h) − ℓ_IL(i)).
  - For a new unit, ℓ̂ is its current loss.
  - For an old unit, ℓ̂ = ℓ_i(τ_i) + a_k (t + h − τ_i)^{b_k}, a power law in the time since last exposure, fitted per stratum k on 1% probe tokens.
  - w_i comes from admission and is never learned.
- Units are sampled by Boltzmann sampling over s/T, and every probe and scoring FLOP counts in the compute budget.
- **Prediction.** At matched FLOPs and 25% replay, the area under the retention curve rises by at least 5 points over uniform replay and over RHO-LOSS with uniform replay, against a tuned fully decayed schedule, while new-block accuracy stays within 1 point.
- **Refuted if** the gain is under 2 points, or the fitted curve explains less than R² = 0.5 of held-out probe loss.

**CL3. Closure consolidation.**
- For a verified record r, the catalog computes its closure C(r): inverses, aliases and two-hop compositions, each with provenance to all its premises.
- Closed-book answers are trained on the record's queries and its closure, with gold answers from the graph, plus an anchor λ · KL(p_old ‖ p_θ) on old queries.
- A tombstone on any premise removes everything derived from it, exactly when combined with CL1.
- **Prediction.** At matched consolidation tokens, accuracy on ripple queries (inverses, aliases, two hops) is at least 80% of direct-fact accuracy, against at most 40% when only direct statements are trained. Old-fact retention stays within 2 points, and two-hop accuracy is at least retrieval's (RA1) plus 10 points.
- **Refuted if** the closure adds less than 20 points, or retrieval matches consolidation on two-hop questions; facts then stay in L5, and consolidation is limited to skills.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply.

**Streams.**
1. Synthetic biographies (arXiv:2309.14316) in 10 blocks of 10,000 people with paraphrases, kept below the host's capacity of about 2 bits per parameter (arXiv:2404.05405).
2. Ripple queries (inverses, two hops, aliases) over VERIFICATION's claim world.
3. The R-series reasoning skills learned in sequence.
4. Domains of the admitted corpus in sequence, scored per domain in bits per byte.
5. Plasticity streams in token form: permuted and label-permuted tasks over hundreds of switches.

Not used: task-incremental variants, which are saturated, and CounterFact, RippleEdits and MQuAKE as published, Nested Learning's intent protocol, self-distillation and EntiGraph, which need pretrained models.

**Metrics.** Over the matrix R_{i,j}, task j measured after training on task i:
- ACC, backward transfer mean(R_{T,j} − R_{j,j}) and forward transfer (arXiv:1706.08840)†;
- the worst-case accuracy under evaluation at every step, for the stability gap;
- sample plasticity, dead units, effective rank and weight norm over the stream;
- retention against time since last exposure, with its power-law fit;
- for CL1 and CL3, the deletion check against a model that never saw the record.

**Arms.**
- Sequential fine-tuning (the lower bound) and retraining on the union (the upper bound).
- Uniform replay at 0%, 5% and 25%.
- EWC-type regularization.
- Sparse memory fine-tuning.
- Continual backprop.
- CL1, CL2 and CL3.

**Decision rule.** An arm qualifies only if:
1. its backward transfer and worst-case accuracy are better than uniform replay's at matched compute by the evaluator's `exceeds` rule in at least two of three seeds;
2. its acquisition of new blocks is no worse than replay's plus a margin;
3. sample plasticity at the end of the stream stays within a margin of its start;
4. a candidate that claims exact deletion passes the deletion check bit for bit.

The thresholds are fixed in the pre-registration after a disclosed pilot, and never changed afterwards (M8).

**Built (stage 7).** Stream 1's biographies (`corpus::synth::biography` in `noetaryn-learn`) and stream 2's ripple queries (`world::ripple` in `noetaryn-verify`): direct, inverse, two-hop and alias questions at a year, with answer sets and the facts they rest on, computed from the claim world's true timelines. Stream 5's plasticity streams (`corpus::synth::plasticity`): one seeded base mapping from keys to labels and input- or label-permuted re-mappings of it, each task its own seeded stream, for hundreds of switches.

## Validation Gate (stage 7)
- Consolidation is deterministic: the same records, seed and order give the same weights bit for bit.
- A tombstone triggers re-consolidation of exactly the affected shard, and the result matches a model that never saw the record.
- Closure derivations carry provenance to every premise, and removing a premise removes every derived item.
- The retention fit and the selection scores reproduce from their probes.
