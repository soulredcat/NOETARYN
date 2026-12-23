# Working state and cognitive representation (stage 4: L1 and the envelope)

This is ROADMAP.md stage 4 for the Brain's working state, L1 of the memory hierarchy: the adaptive recurrent state that persists across reasoning steps and turns. It also covers the cognitive representation, the envelope through which the Brain's systems exchange content. It serves BRAIN.md, "Cognitive representation", "Adaptive cognitive routing" and "Adaptive neural working state", and the first step of the Phase 1 build order. The envelope is the interface ADR-040 requires to serve all three phases: a module replaced later must not force the others to be retrained. Nothing here is implemented or qualified; the original candidates are proposals, not results (M3).

Every identifier below was opened on arxiv.org on 2026-12-23, in full text wherever results are quoted. "Unverified" marks what was not confirmed.

## Publications: working state

| Method | State update | Control that removes or resets the state? |
|---|---|---|
| Recurrent Memory Transformer (arXiv:2207.06881), its scaling (arXiv:2304.11062), ARMT (arXiv:2407.04841) | [·, H_τ, m_{τ+1}] = Tf([m_τ; X_τ; m_τ]): memory tokens read at the start of a segment and written at its end, trained through time across segments | Models without memory at short contexts; no reset ablation |
| Block-Recurrent Transformer (arXiv:2203.07852) | 512 state vectors per block, cross-attending to tokens, with a fixed gate c_{t+1} = c_t ⊙ σ(b_g) + z_t ⊙ (1 − σ(b_g)) or LSTM gates | A sliding window at matched cost |
| AutoCompressors (arXiv:2305.14788), gist tokens (arXiv:2304.08467), Compressive Transformer (arXiv:1911.05507) | Summary tokens per segment; a mask that forces a prompt through k gist tokens; a second compressed memory for evicted states | Gist tokens: re-reading the prompt and no prompt |
| Mamba-2 (arXiv:2405.21060), xLSTM (arXiv:2405.04517, equations unverified), RWKV-7 (arXiv:2503.14456) | h_t = a_t h_{t−1} + B_t x_tᵀ; matrix memories with exponential gates; S_t = S_{t−1}(diag(w_t) − κ̂_tᵀ(a_t ⊙ κ̂_t)) + v_tᵀ k̃_t | None at evaluation |
| Coconut (arXiv:2412.06769) | The last hidden state becomes the next input embedding between thought markers | "Pause as thought" |
| Recurrent depth (arXiv:2502.05171) | s_i = R(e, s_{i−1}) from a random s_0, depth sampled per step, backpropagation through the last 8 iterations | r = 1 against r = 32 |
| HRM (arXiv:2506.21734), TRM (arXiv:2510.04871) | Low- and high-level latents updated at two rates; TRM: z ← f(x, y, z) n times, then y ← f(y, z), with deep supervision | Direct prediction |
| Slot Attention (arXiv:2006.15055), RIMs (arXiv:1909.10893), shared global workspace (arXiv:2103.01197) | Slots compete for inputs; the top k of k_T cells update; specialists write to a workspace by attention and receive its broadcast | Workspace off and slot counts swept |

Results that bear on the design:
- **Carried state reaches far.** Memory tokens held retrieval to about 2M tokens at a small fraction of full attention's FLOPs, after a curriculum; direct four-segment training failed. ARMT answers single-fact questions at 79.9% at 50M tokens on BABILong.
- **When re-reading fits the budget, it wins.** AutoCompressors at 6,144 context tokens: 5.07 perplexity against 4.76 with full attention. Gist tokens: ROUGE-L 23.9 against 27.0 when the prompt is re-read (14.4 without it). Reading the context twice lifts 16 recurrent models by 11.0 ± 1.3 points (arXiv:2407.05483).
- **Carried state wins when re-reading is cut at equal cost**: 3.53 against 3.58 bits per token on PG19 for the block-recurrent state against a sliding window of the same cost. The authors note the model can learn to ignore the state.
- **States drift beyond their training length.** Mamba-2 trained at 8K fails passkey retrieval beyond 16K, its state statistics explode, and the length needed to learn forgetting grows with state size (arXiv:2410.07145). Diagonal state spaces cannot compose permutations (arXiv:2404.08819).
- **Latent reasoning and compute are confounded.** Coconut's continuous thoughts add nothing over pause tokens on ProntoQA and ProsQA (100.0 and 96.6 against 99.8 and 97.0). Recurrent depth moves a 3.5B model from 34.89 to 69.91 on ARC-E between 1 and 32 iterations. TRM reaches 87.4% on Sudoku-Extreme at 5M parameters against 55.0% for HRM and 0.0% for direct prediction. Most of TRM's ARC accuracy arrives at the first recursion, and it falls to 0% without the puzzle-identity token (arXiv:2512.11847). The ARC Prize analysis of HRM (seen only in excerpts, partly unverified) finds a same-size Transformer within about 5 points.
- **A capacity optimum.** In the shared global workspace, bouncing-ball ARI rises from 0.276 without a workspace to 0.915 at 5 slots and falls to 0.351 at 10. This is the only measured capacity optimum found.
- All the latent-reasoning models reset their latents per example or per token.

## Publications: communication between modules
- **A global workspace with frozen specialists** (arXiv:2306.15711): each specialist has its own encoder and decoder to the workspace, trained by translation and cycle consistency. Replacing a module retrains only its own encoder and decoder.
- **Relative representations** (arXiv:2209.15430): r(x) = [cos(e_x, e_{a_i})] over fixed anchors, invariant to isometries and rescaling, which allows zero-shot stitching between latent spaces.
- **Cache-to-cache communication** (arXiv:2510.03215): a gated projector fuses one model's key-value cache into another's, 3.1–5.4% above text messages, with one projector per pair.
- **Routing stability.** The router z-loss L_z = (1/B) Σ_i (log Σ_j e^{x_ij})² (ST-MoE, arXiv:2202.08906), and load balancing by a per-expert bias used only for selection (arXiv:2408.15664).
- **Provenance through inference.** Scallop (arXiv:2304.04812): differentiable Datalog over provenance semirings, so each derived fact carries its proofs.

## Limitations
1. **Carried state against re-reading is untested across turns.** No study compares state carried across conversation turns with re-reading at the same FLOPs, with a reset arm.
2. **No carried state stays stationary** beyond its training length.
3. **No working state is attributable.** No state traces to the turns that wrote it, and no write can be withdrawn.
4. **No latent interface survives replacement.** A replaced module needs a retrained adapter per pair; BRAIN.md's envelope today refuses unknown checkpoints.
5. **Latent reasoning is not separated from compute.**

## Alternatives weighed
- **Re-reading the context** at the FLOPs a carried state would spend.
- **The backbone's own recurrent state alone** (L1 without slots).
- **Soft compression into summary tokens**, which loses verbatim detail.
- **Text messages between modules**, which survive a module's replacement but carry less than a latent payload.
- **Adapters trained per module pair**, which must be retrained whenever either side changes.

## Design decisions
- **Re-reading is a baseline arm,** at the FLOPs the carried state spends, since it wins whenever it fits.
- **The state is bounded in rank and norm,** not only in size, because the size bound alone does not stop drift.
- **Every write to the working state is logged** with its turn, span and slot, so the state is as auditable as L2's write log ([NEURAL-MEMORY](NEURAL-MEMORY.md), N3).
- **The envelope carries a certified frame,** so that replacing a module in Phase 2 checks compatibility instead of retraining every reader.

## Original candidates (proposals)

**WS1. Ledgered competitive slots.**
- The state is S ∈ R^{K×d} with K ∈ {4, 8, 16}. Each slot has a fixed type (goal, intermediate result, retrieved content), a birth turn and a source envelope.
- Candidates c_j = RMSNorm(W_c h_j) come from sentence ends and from envelopes. With a null slot 0, A_jk = softmax over k ∈ {0..K} of ⟨W_q s_k, W_k c_j⟩/√d.
- s_k ← RMSNorm((1 − β_k) s_k + β_k u_k), with u_k = Σ_j A_jk W_v c_j / Σ_j A_jk and β_k = β_max σ(g_k) min(1, Σ_j A_jk), β_max < 1. The norm is fixed, and the state holds K·d numbers.
- Every write logs (turn, span, slot, β_k, A_jk). Intermediate slots reset at the end of a task, and all slots at the end of an episode. The backbone cross-attends to S at O(Kd) per token. An auxiliary head reconstructs each slot's source span, so its content is readable.
- **Prediction.** On BABILong qa1–qa3 split into turns, with the fact outside the window, at matched parameters (±2%) and FLOPs per turn:
  - WS1 with L1 beats L1 alone by at least 10 points;
  - it beats a re-reading arm that spends WS1's FLOPs on a longer window by at least 5;
  - within the window all arms agree within 2;
  - zeroing the slots the ledger names drops those queries to the level without slots, while zeroing another slot costs less than 3.
- **Refuted if** slots reset every turn match carried slots, ablating by the ledger is not selective, or accuracy keeps rising up to K = 64.

**WS2. Anchor-certified envelope.**
- A versioned probe set Π of M = 512 inputs, stored in the content-addressed store, fixes a reference frame. Each module version publishes A_v = enc_v(Π) ∈ R^{M×d}.
- A payload is p = R_v h, with R_v = UVᵀ from the SVD of A_vᵀ A_ref (orthogonal Procrustes). The envelope carries the frame, a hash of R_v and ε_v = ‖A_v R_v − A_ref‖_F / ‖A_ref‖_F.
- Receivers accept a payload only if ε_v ≤ ε_max, registered in advance. Training adds λ‖A_v R_v − A_ref‖_F². The cost is one d×d SVD per release and O(d²) per message.
- **Prediction.** Retrain the memory module with a new seed, then with a width-matched different architecture, while the verifier and the reasoner stay frozen. Against joint retraining:
  - accuracy falls by at most 2 points with WS2 and by at least 20 with raw latents;
  - a text payload of the same bytes scores at least 3 points below WS2;
  - ε_v ranks the drops (Spearman ≥ 0.7).
- **Refuted if** WS2 loses more than 5 points in two of three seeds, ε_v does not predict the drop, or text matches WS2.

**WS3. Projection of L1 at turn boundaries.**
- At the end of each turn, each Gated DeltaNet-2 head state becomes S⁺ = U_r min(Σ_r, c/√r) V_rᵀ, its top-r singular directions with a Frobenius cap c. Rank and norm stay bounded at any number of turns.
- Each kept direction is attributed to the earlier tokens whose keys project most onto it.
- Training randomizes the number of turns from 1 to T_max. The cost is one d_k × d_v SVD per head per turn.
- **Prediction.** At 4·T_max turns, accuracy stays within 3 points of its level in distribution, while carrying the state unprojected loses at least 15. In distribution, r = 8 costs at most 3 points.
- **Refuted if** the unprojected state does not degrade, r ≥ 8 costs more than 3 points, or WS3 loses to resetting and re-reading at matched FLOPs.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply. The host is the active network family (ADR-042); WS1's recurrent variant needs the backbone.

**Benchmarks.**
- BABILong qa1–qa5 (arXiv:2406.10149) in a turn variant: facts spread over 4 to 16 turns, the query in the last, a window of one turn. BABILong's small published baselines are pretrained, so from-scratch results are compared only among the arms here.
- Variable tracking in RULER's form (arXiv:2404.06654) with 2–4 chains and 8 hops at 2K–16K tokens, 500 items per length.
- S5 state tracking (arXiv:2404.08819) beyond the training length.
- Sudoku-Extreme (1K training puzzles, 423K test) and Maze-Hard (30 × 30, paths longer than 110), as in TRM; both unsaturated.
- Goal-oriented dialogue trained from scratch (arXiv:1605.07683).
- Not used: passkey, ProntoQA and ProsQA, which are saturated; GSM8K and MT-Bench, which need pretrained models; ARC-AGI, which is costly at this scale and confounded by puzzle-identity tokens.

**Arms.**
- The host with L1 alone.
- Reset every turn, plus re-reading at matched FLOPs.
- WS1, WS3, and both.
- For WS2: joint retraining, raw latents and a text payload of the same bytes.

**Decision rule.** A state arm qualifies only if:
1. it beats both the reset-and-re-read arm and L1 alone on the turn tasks with the fact outside the window, by the evaluator's `exceeds` rule in at least two of three seeds;
2. it stays within a margin of its in-distribution accuracy at 4·T_max turns;
3. ablating by its ledger is selective.

The envelope qualifies only if a module replaced with the others frozen stays within a margin of joint retraining, and its certificate predicts the loss. The thresholds are fixed in the pre-registration after a disclosed pilot, and never changed afterwards (M8).

**Built (stage 7).** The turn tasks (`corpus::gates::turns` in `noetaryn-learn`): bAbI's first five task forms (one, two and three supporting facts, relations of two and three arguments) over a simulated world with this generator's own people, rooms and objects. Facts fall in story turns and the question is a turn of its own, or story and question share one turn inside the window. Every item records the turns of its supporting facts, for the ledger's ablation. Directions are drawn so that no room has two rooms in one direction, counting inverses, so every question has one answer. Events and questions have two training and two held-out wordings. A test re-simulates every story from its sentences alone, by keywords and apart from the generator's state, and finds the recorded answer and no other. A single supporting fact answers its question on its own. Generator mutants are caught: a dropped inverse, a wrong support set, a wrong answer.

**Built (stage 7), variable and state tracking.**
- `corpus::gates::tracking`: RULER-form variable tracking. Chains of assignments keep their order, interleave uniformly at random and sit at random points of this generator's own filler, up to a given context length in bytes. The answer lists the queried chain's variables in assignment order. A test reads every assignment back from the context alone, resolves each variable's value, and finds exactly the recorded answer. A chain written out of order is caught.
- `corpus::gates::groups`: state tracking over S5, A5 and A4 × Z5, built as the closure of their generating permutations, with the prefix product as the target at every position. A test checks each group's order and derived series: S5 and A5 do not reach the trivial group, while A4 × Z5 does. It also recomputes every target by composing the permutations directly. A wrong A5 generator is caught.
- `corpus::gates::puzzles`: this generator's own Maze-Hard and Sudoku-Extreme, since the published sets would have to be downloaded.
  - Mazes are perfect mazes carved by a randomized depth-first search, with walls opened at random for loops. Start and goal are drawn until the shortest path is at least the bound (110 moves at 30 × 30) and the only one of its length, and the answer marks it.
  - Sudoku puzzles have clues removed while the solution stays unique, and are kept only if a complete search with naked and hidden singles needs a given number of guesses.
  - Tests walk the marked path and count shortest paths exactly by their own breadth-first search. They validate each solution, count its uniqueness by plain backtracking, and show that singles alone do not finish the puzzle. A maze without the uniqueness condition and a Sudoku without the uniqueness check are caught.
- `corpus::gates::turns::dialogue`: goal-oriented dialogue in the form of the bAbI dialog tasks, with this generator's own domain words and wording.
  - The five tasks are: asking for missing slots then calling the API, updating slots then calling again, offering the returned restaurants from the highest rating until one is accepted, answering for the booked restaurant's phone or address, and all of these in one dialogue.
  - A test replays every dialogue through a policy that reads only the dialogue so far and reproduces every system response. Training and held-out user wordings are disjoint.
  - Offers in the wrong order and ignored held-out wordings are caught.

**Built (stage 7), training data.** `noetaryn-learn gate-data` writes the gate's training directory from private seeds, in the layout backbone training reads (`corpus::gate_data`).
- Documents: every turn ends with ASCII's record separator, which English text never holds. A question and its answer share the last turn, and each dialogue exchange is one turn ending with the system's response. A backbone with turns attends only within the current turn, so the earlier turns reach an answer through the state alone.
- The mixture draws the five turn tasks, with one to `max_turns` story turns, a share of items whose story and question share one turn, and a share of dialogues, all in the training wordings.
- The control permutes the answers among the items of each task and keeps every context.

**Built (stage 7), exam.** The evaluator's protocols may include a `working_state` section (docs/evaluation/EVALUATOR.md): turn tasks under declared conditions of story turns, in one turn or across turns, and dialogues, all in the held-out wordings and drawn from the exam's private seed. A greedy continuation counts only if it gives the answer and closes the turn. Tests check the conditions' prompts, the metric names and the scoring of continuations that close or run past the turn. The installed evaluator carries this section from its next installation.

## Validation Gate (stage 7)
- The state update has a float64 reference, CPU/GPU parity, and gradients checked by finite differences through the turns.
- The rank and norm bounds hold on adversarial turn sequences.
- The ledger replays: the state rebuilt from logged writes equals the live state.
- An envelope with a stale or missing certificate is refused.
