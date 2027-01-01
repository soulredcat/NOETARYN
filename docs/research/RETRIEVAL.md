# Learned retrieval over durable memory (stage 4: L5)

This is stage 4 for learned retrieval over L5, the durable memories of the catalog: episodic records, semantic facts, associations and procedures, each with provenance, rights and tombstones. It serves BRAIN.md, "Episodic memory", "Semantic memory" and "Associative memory", and two Phase 1 capabilities of ADR-040: retrieving what was learned, and knowledge that grows without retraining the whole model. B3's lexical retrieval is the existing control. Nothing here is implemented or qualified; the original candidates are proposals, not results (M3).

Every identifier below was opened on arxiv.org on 2026-12-23 to confirm its title. The scoring rules of ColBERT, SPLADE, REALM, kNN-LM, product-key memory and Memorizing Transformers are given in their standard forms and were not re-read line by line: their details are unverified.

## Publications

| Method | Scoring or update | Control with retrieval off? |
|---|---|---|
| ColBERT (arXiv:2004.12832), ColBERTv2 (arXiv:2112.01488) | Late interaction S = Σ_i max_j E_{q_i} · E_{d_j}, one vector per token | — |
| SPLADE (arXiv:2107.05720) | Sparse term weights w_j = Σ_i log(1 + ReLU(h_iᵀ E_j + b_j)), with a FLOPS regularizer | — |
| REALM (arXiv:2002.08909) | p(y\|x) = Σ_z p(y\|z,x) p(z\|x), with p(z\|x) ∝ exp(Emb(x)ᵀ Emb(z)) and a null document | — |
| RETRO (arXiv:2112.04426) | Neighbours from a frozen encoder, read by chunked cross-attention | Yes: retrieval off ≈ baseline |
| Atlas (arXiv:2208.03299) | Retriever and reader trained jointly | Yes: index swap and closed book |
| kNN-LM (arXiv:1911.00172) | p = λ p_kNN + (1 − λ) p_LM, with p_kNN(y) ∝ Σ_i 1[v_i = y] e^{−d(k_i, f(x))} | λ = 0 |
| Memorizing Transformers (arXiv:2203.08913) | Gated top-k attention over stored key-value pairs | Memory size swept |
| Product-key memory (arXiv:1907.05242), Memory Layers at Scale (arXiv:2412.09764) | Top-k over √N × √N product keys, softmax-weighted values | Dense baseline |
| Sparse memory fine-tuning (arXiv:2510.15103) | Update only the memory slots a new fact activates more than pretraining did | — |
| DSI (arXiv:2202.06991), DSI++ (arXiv:2212.09744), arXiv:2305.11841 | A sequence-to-sequence model from query to document identifier | — |
| LMLM (arXiv:2505.15962) | Lookup tokens; retrieved values masked from the loss | Yes: without its database |
| SILO (arXiv:2308.04430) | A model trained on permissive data, with a datastore used only at inference | Datastore off |
| HippoRAG (arXiv:2405.14831), HippoRAG 2 (arXiv:2502.14802) | Personalized PageRank over an extracted graph | — |
| MemGPT (arXiv:2310.08560), A-MEM (arXiv:2502.12110), Mem0 (arXiv:2504.19413), Zep (arXiv:2501.13956) | Memory tiers, notes or a temporal graph managed by a large model | — |

Results that bear on the design:
- **Knowledge can grow without retraining.** Swapping Atlas's index from 2017 to 2020 without retraining raised its 2020 accuracy from 1.5% to 53.1%; closed book it scores 2.9%. SILO closes 90% of the gap to a model trained on all its data, with sentence-level attribution and opt-out.
- **Retrieval must be used.** RETRO with retrieval off falls back to its baseline. LMLM, trained from scratch at 382M parameters, reaches FactScore 31.9 against 14.0 for its baseline, and 12.8 without its database. Models of 7B parameters or less fail on 85% to 100% of the questions they could not answer alone, even given the correct context (arXiv:2603.11513).
- **Retrieval at small scale.** Trained from scratch at 30M to 3B parameters, 91% of the retrieval gain arrives at one retrieval token per parameter (arXiv:2604.00715). Twelve layers with a product-key memory beat 24 layers without one.
- **Updating and forgetting.** Sparse memory fine-tuning forgets 11% on NQ against 71% for low-rank adapters and 89% for full fine-tuning. Generative retrieval forgets and cannot delete, and its scaling to millions of passages is unsolved.
- **Deletion leaves residue.** Deleted facts are still reconstructed from near neighbours in 0.7% to 13.6% of cases (arXiv:2607.00605). Memory that was edited stays distinguishable from memory that never stored the record (arXiv:2607.27539). Deleting a key forgets exactly only in vision models so far (arXiv:2603.15033).
- **Associative retrieval.** HippoRAG's Personalized PageRank gains up to 20% on multi-hop questions. Its graph is extracted by a large model, but the PageRank step runs natively over NOETARYN's reviewed associative edges.
- The agent-memory systems all need a pretrained large model and are not candidates (ADR-027).

## Limitations
1. **Pretrained encoders.** No learned retriever has been trained from scratch at 10M–100M parameters without a pretrained encoder or annotations from a large model.
2. **Readers ignore evidence.** Small readers fail to use what they retrieve. Exact attribution of an output to a record exists only in mixture readouts such as kNN-LM, at the cost of a search per token.
3. **Deletion is not certified.** No method certifies a deletion across parametric residue, reconstruction from near neighbours and derived indexes.
4. **Stale keys.** Keys computed by one checkpoint go stale when the model changes (kNN-LM, Memorizing Transformers); REALM refreshes its index asynchronously.

## Alternatives weighed
- B3's lexical retrieval (BM25-style), the control.
- Knowledge kept only in the parameters: it cannot be updated, attributed or deleted exactly.
- Generative retrieval: it forgets and cannot delete.
- Retrieval managed by a large model: excluded (ADR-027).

## Design decisions
- **The catalog stays the one authority.** Retrieval reads L5 records and their tombstones; an index is derived data, rebuilt from the catalog, never a second store.
- **Keys from the Brain's own layers.** Record keys come from the backbone's own representations, encoded once per checkpoint and rebuilt with it, so no external encoder is needed.
- **Deletion is a tombstone plus an index delete, then an audit.** Every deletion is checked on three versions: with the record, after the deletion, and a model that never saw the record (FULL, DEL-ON and DEL-OFF in arXiv:2607.00605).
- **Associations by Personalized PageRank** over reviewed edges, without a large model.

## Original candidates (proposals)

**RA1. Responsibility readout with a counterfactual leakage penalty.**
- The readout is a mixture, p(y|x) = π_0 p_θ(y|x) + Σ_{r∈R_k} π_r p_r(y|x, r), with π = softmax(s_0(x), ⟨φ_q(x), φ_k(r)⟩/τ). φ comes from the backbone's own layer ℓ, and record keys are encoded once per checkpoint.
- Attribution is exact: ρ_r = π_r p_r(y)/p(y).
- Training adds L_leak = max(0, log p_θ(v_{r*}|x) − log q_type(v_{r*})), computed with record r* removed from the store, where q_type is the prior over the relation's values. The parameters are trained not to hold what a record holds.
- Inserting a record costs one forward pass; deleting one is a tombstone plus an index delete.
- **Prediction.** On synthetic biographies at 50M parameters, against LMLM-style loss masking and a kNN-LM mixture at matched FLOPs:
  - deleted facts fall to at most 1.5 times the type prior;
  - retained facts move by less than 1 point;
  - bits per byte rise by at most 1%;
  - for 90% of correct fact tokens, ρ on the gold record is at least 0.9.
- **Refuted if** deleted facts stay above twice the prior, or retained facts drop by more than 2 points.

**RA2. Sparse keys from the backbone's own output head.**
- SPLADE's term weights are computed with the tied output embedding, so no external encoder is needed. Training uses query–record pairs generated from the catalog, with the FLOPS regularizer.
- Postings are catalog rows. The score is a sum over terms, so it is attributable term by term, and deleting a record removes exactly its postings.
- **Prediction.** On B3's episodic exams with paraphrased queries, at matched query FLOPs with at most 64 nonzero terms per query, recall@10 is at least the lexical control's plus 10 points and at least a dense retriever's minus 3 points.
- **Refuted if** either bound fails.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply. The host is the active network family (ADR-042); records live in the catalog.

**Benchmarks.**
- Synthetic biographies (arXiv:2309.14316), with more records than the host's parametric capacity of about 2 bits per parameter (arXiv:2404.05405), so the host must use L5.
- Two-hop composition over stored records (arXiv:2405.15071).
- A year-swap set in Atlas's form: the store is replaced by a later version without retraining, which measures knowledge growth directly.
- Retraction in TOFU's form (arXiv:2401.06121): 200 fictitious authors with 20 questions each, and the FULL, DEL-ON and DEL-OFF audit.
- B3's episodic exams with paraphrased queries.
- Not used: NQ and TriviaQA, which sit at the floor at this scale, and LoCoMo and LongMemEval, which need an instruction-following model.

**Arms.**
- The host without retrieval.
- The lexical control.
- A dense retriever on the host's own layer.
- A kNN-LM mixture.
- LMLM-style loss masking.
- RA1, RA2, and both.

Every arm with retrieval also runs with retrieval off and with a shuffled store.

**Decision rule.** An arm qualifies only if:
1. retrieval on beats retrieval off and the shuffled store on the biography and two-hop tasks, with the Wilson lower bound above the other's upper bound in at least two of three seeds;
2. it exceeds the lexical control by the evaluator's `exceeds` rule;
3. after the store is swapped, accuracy on the new facts exceeds closed-book accuracy;
4. deleted facts fall to at most a registered multiple of the type prior, while retained facts stay within a margin;
5. held-out bits per byte are no worse than the host's plus a margin.

The thresholds are fixed in the pre-registration after a disclosed pilot, and never changed afterwards (M8).

**Built (stage 7).** The derived lexical index (`answer::TextIndex` in `noetaryn-cognition`): the postings of the chat's memory, its admitted statements and the exchanges of its approved episodes, built from the catalog when a conversation starts, held in memory and never stored. Its BM25 ranking equals a scan of every entry bit for bit, because each entry adds its words' contributions through the scoring rule of episodic retrieval in one order; the order of insertion leaves no trace; and removing an entry removes every posting it contributed, so the index equals one rebuilt without it. RA2 changes only the term weights over the same postings. An earlier index of whole episodes (`LexicalIndex`, `Catalog::episode_index`) had no use outside its tests and was removed when the chat's index took postings; the bounded episode scan remains the control of the B3 protocols.

The biography generator (`corpus::gates::biography` in `noetaryn-learn`): bioS's six attributes and vocabulary sizes (200 cities, 300 universities, 100 majors, 263 employers, each employer in one city), invented names and places, unique full names across blocks, shuffled order and full-name wordings, and training and held-out templates for biographies and questions.

The two-hop set comes from the same generator: a biography without the employer's city (`biography_of`) and a record of each employer's city (`employer_record`), so a question of the work city is answered only by composing the person's record with the employer's.

The retraction set (`corpus::gates::retraction`) uses TOFU's protocol on biography people, for the FULL, DEL-ON and DEL-OFF audit:
- 200 people with one stored record each, and a seeded forget order whose first 1%, 5% and 10% form the forget splits, each containing the smaller, as TOFU's do;
- 24 questions per person instead of TOFU's 20 written ones: each of the six attributes in two training wordings and the two held-out ones;
- the type prior of each attribute, computed exactly from the generator: the probability of its most likely value, which bounds an answer that ignores the person. It is 1/200 for the birth city and about 1/67,000 for the birth date; for the work city it is the share of the busiest city's employers.

The year-swap set (`Timelines::swap` in `world::ripple` of `noetaryn-verify`) uses the claim world's true timelines. The store of the facts valid in one year is replaced by the store of a later year. Every slot of the later store is asked once, without a year, so the store in use decides the answer, and each question says whether its slot kept its value, changed it, or first held one in between. Decision rule 3 reads the changed and added slots.

## Validation Gate (stage 7)
- Indexes rebuild from the catalog bit for bit, and a tombstoned record disappears from every index.
- Attribution reproduces: ρ recomputed from stored keys equals the logged value.
- The retrieval scores have CPU/GPU parity, and the gradients through the readout are checked by finite differences.
