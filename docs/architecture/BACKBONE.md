# Neural backbone replacement (ADR-034)

The owner directed that the conventional Transformer components be replaced. This document is the design that the implementation follows. It covers each replacement, the research it rests on, the alternatives that were weighed, and the qualification that decides it. AGENTS.md M2, M5 and M8 and the charter's sections 4 and 8 apply.

## Directive

| Component | Current baseline | Replacement |
|---|---|---|
| Neural backbone | Transformer | Hybrid Gated DeltaNet-2 |
| Position encoding | Learned positional embedding | Hybrid RoPE/NoPE |
| Normalization | LayerNorm | RMSNorm + QK-Norm (DyT evaluated) |
| Attention | Multi-head attention | Gated grouped-query attention (MLA evaluated) |
| Feed-forward | GELU MLP | Adaptive SwiGLU |
| Residual | Standard residual | Attention Residuals (mHC evaluated) |
| Network depth | Fixed depth | Adaptive latent recurrence |
| Internal state | Transformer activations | Adaptive recurrent neural state |
| Reasoning | Autoregressive token generation | Hierarchical recursive reasoning |
| Computation allocation | Fixed computation | Learned adaptive halting |
| Optimizer | AdamW | Muon/AdamW hybrid |
| Training objective | Next-token prediction | Multi-objective developmental learning |
| Implementation | Native Rust/CUDA | Technology chosen per component by measurement |

## Sequence and the no-legacy rule
1. Build the backbone as one architecture through the cycle of ADR-035: a CPU reference with a hand-derived backward pass first, validated at small scale through the Innovation and Validation Gates; then the validated design is profiled, and the parts that dominate are optimized on the GPU in parity with the reference, with inference and evaluator scoring.
   - The backbone has no compatibility layer and no execution mode for older checkpoints.
   - Its checkpoints declare their architecture family.
2. Qualify it in a registered experiment against the conventional Transformer (the charter's sections 4 and 8, M8).
   - Model, data and compute budgets are matched.
   - Three seeds are trained.
   - The independent evaluator scores both families in the same protocol and on the same exam.
3. Remove the superseded family completely, in one change (M5): its code, kernels, checkpoint loader, CLI paths and tests.
   - Its checkpoints, recorded results and source revision are preserved outside the active tree: private storage, the evaluator log and git history.

Until step 3, the Transformer exists only as the qualification baseline and, through the frozen B1 checkpoints, as the interim research foundation of ADR-037. If the backbone fails qualification, the parts that failed are redesigned. They are not shipped beside the baseline.

## Layer structure
A model is an RMS-normalized embedding lookup, a prelude, a recurrent core, a coda and the tied output head. Prelude, core and coda are sequences of blocks. A block is a token mixer followed by a feed-forward network, and each of the two is a sublayer with a pre-RMSNorm.

- **Token mixers.** A per-model layer pattern assigns each block a mixer:
  - `G`: a Gated DeltaNet-2 recurrent mixer;
  - `A`: a gated grouped-query attention mixer.
  - The default cell is `GGGA`. Three recurrent mixers carry order, local structure and compressed long-range memory in constant state. One attention mixer retrieves exact earlier tokens. The pattern is a hyperparameter of the architecture and the subject of an ablation, not a compatibility switch.
- **Depth.** The prelude and the coda run once. The core runs a variable number of times (adaptive latent recurrence, below). Parameters stay fixed while depth varies.

### Gated DeltaNet-2 mixer
Gated DeltaNet-2 (Hatamizadeh et al., arXiv 2605.22791, 2026) generalizes Gated DeltaNet (arXiv 2412.06464) and Kimi Delta Attention. Its reported ablation finds that the channel-wise erase gate contributes most of the gain.

For each head, with state S_t ∈ R^{d_k × d_v}:
- q_t and k_t are L2-normalized after a short causal convolution and SiLU;
- v_t goes through a short causal convolution and SiLU;
- e_t = b_t ⊙ k_t, the erase direction, with the erase gate b_t = σ(W_b x_t) ∈ [0,1]^{d_k};
- z_t = w_t ⊙ v_t, the written value, with the write gate w_t = σ(W_w x_t) ∈ [0,1]^{d_v};
- α_t = exp(g_t), with g_t = −exp(a) ⊙ softplus(W_f x_t + δ) ∈ (−∞, 0]^{d_k}, computed in fp32;
- S_t = (I − k_t e_tᵀ) Diag(α_t) S_{t−1} + k_t z_tᵀ;
- o_t = S_tᵀ q_t, followed by a per-head RMSNorm, a SiLU output gate σ-weighted from x_t, and the output projection.

Training uses the chunkwise form with a cumulative log decay G_r = Σ_{i≤r} g_i and γ_r = exp(G_r):
- T = tril(Ē K̄ᵀ, −1), where K̄ = γ^{−1} ⊙ K and Ē = γ ⊙ (B ⊙ K);
- A = (I + T)^{−1}, by forward substitution;
- Y = A Ē and U = A Z;
- the chunk state is S_C = Diag(γ_C) S_0 + K_tailᵀ (U − Y S_0);
- the chunk output is O = Q_γ S_0 + A_qk (U − Y S_0).
- The state and the accumulators are fp32. Within a chunk, decay ratios are formed as exp(G_r − G_s) and never as a product of γ_r^{−1} with γ_s. The reference computes the same quantities without the inverse, so precision limits do not move into the CUDA kernel.
- The CPU reference uses the sequential recurrence and its exact reverse-time adjoint. The chunkwise kernel must match it.

Alternatives weighed:
- Gated DeltaNet and Kimi Delta Attention are special cases. The general form costs two small projections.
- Mamba-2 and Mamba-3 have no delta-rule correction of stored associations.
- Plain linear attention has no erase at all.

### Gated grouped-query attention
- **Groups.** Query heads share n_kv key/value heads.
- **QK-Norm.** q and k are RMS-normalized per head with learned gains before scoring. This bounds logit growth.
- **Output gate.** After the scaled dot-product attention output, a query-dependent sigmoid gate is applied, one value per head element: Y' = Y ⊙ σ(x W_gate) (Qiu et al., arXiv 2505.06708). The authors report that it removes attention sinks and massive activations and improves stability.
- **Isolated trace steps** (R4, `Steps`) keep their attention holes.
- **MLA** (latent key/value compression) was weighed and not adopted. Its benefit is KV-cache size at long context, but with one attention mixer per four blocks the cache is already a quarter of a Transformer's. It is reconsidered when the deployed context exceeds 32K tokens.

### Hybrid RoPE/NoPE positions
- **Recurrent mixers** have no positional encoding. The recurrence and the causal convolution are order-aware.
- **Attention mixers** alternate between two kinds, through the model:
  - RoPE with a sliding window, which gives local positional precision;
  - NoPE over the full causal context, which retrieves content at any distance.
  - With one attention mixer, it is NoPE and global, because local positional structure already comes from the recurrent mixers.
  - This follows the RoPE/NoPE hybrid results (Yang et al., arXiv 2501.18795; SWAN-GPT, arXiv 2504.08719).
- The learned position table is removed. Context length then no longer fixes a parameter shape.
- **Isolated trace steps on the backbone:**
  - The recurrent state of every G mixer is snapshotted when a trace opens. Each step restarts from that snapshot.
  - RoPE positions restart at the first step's positions.
  - Every step is therefore the same function of the prompt and its own tokens, as in R4. The bitwise invariance test carries over.

### Normalization
- **Placement.** RMSNorm is applied before every sublayer and before the head, with QK-Norm in attention.
- **Gated DeltaNet-2** uses L2 normalization of q and k and a gated RMSNorm on its output.
- **DyT** (Dynamic Tanh, Zhu et al., 2025) removes the reduction. It was weighed and not adopted:
  - at the planned widths, RMSNorm is a small share of step time, and that share is measured on the engine;
  - DyT's language-model evidence depends on width-dependent initialization of its scale.
  - It is revisited if measured norm time becomes material.

### Adaptive SwiGLU
FFN(x) = (Swish_β(x W_g) ⊙ x W_u) W_d, where Swish_β(u) = u · σ(β ⊙ u).
- β is a learned vector, one value per hidden channel, initialized to 1. It lets each channel move between a near-linear gate and a sharp one.
- The hidden width is chosen so that the three matrices hold the parameters of the GELU MLP they replace.
- Input-adaptive activation mixtures were weighed and not adopted: PolyGLU (arXiv 2603.13347), Mixture of Activations (arXiv 2605.26647) and κ-SwiGLU (arXiv 2606.00761, for mixtures of experts). They cost several activation evaluations per channel.
- The value of a learned β over a fixed β = 1 is a registered ablation.

### Attention Residuals
The input to sublayer l is no longer the unit-weighted sum of all earlier outputs. Each sublayer receives a learned softmax mixture over depth (Kimi Team, arXiv 2603.15031):

h_l = Σ_{i<l} softmax_i(w_l · RMSNorm(v_i)) v_i

- v_0 is the block input and v_i are the outputs of the earlier sublayers.
- w_l is a learned pseudo-query, initialized to zero, so training starts from a uniform mixture.
- Depth stays below 64 sublayers per pass, so the full form is used and not the block form.
- In the recurrent core, the depth mixture restarts at every iteration from that iteration's injected state. Memory stays bounded by the core's depth and not by the number of iterations.
- mHC (manifold-constrained hyper-connections, arXiv 2512.24880) was weighed and not adopted. It widens the residual into several streams projected onto doubly stochastic matrices, which multiplies residual activations by the stream count. The AttnRes paper reports gains over standard residuals at matched cost.

### Initialization
Attention Residuals average their sources instead of summing them, and their keys are RMS-normalized. A source of small magnitude would amplify its key gradients by its inverse RMS, so every source starts at unit scale and no projection is scaled down:
- weight matrices N(0, 1/fan_in); convolution taps N(0, 1/taps);
- the tied embedding N(0, 1/d). Its lookup is RMS-normalized, so the first source has unit scale and the initial logits unit variance;
- norm gains and β 1; pseudo-queries, gate biases and the halting gate 0;
- per head, a = ln(1 + 15h/(H−1)), and δ the inverse softplus of a step drawn log-uniformly from [10⁻³, 10⁻¹].

The reference measured why. With N(0, 0.02) matrices and output projections scaled by 1/sqrt(2·blocks), central differences near initialization did not converge at any usable step. With unit-scale sources they converge at initialization and under perturbation.

The per-head output RMSNorm of a G mixer still amplifies the gradient of a token whose readout is small, such as the first token, whose state is rank one. That behavior belongs to the design. Training handles it with gradient clipping and the normalized updates of the Muon/AdamW hybrid.

### Adaptive latent recurrence and recurrent state
- The prelude maps tokens to an embedding state e.
- The core is applied repeatedly, with input injection at every application (core input s + e), so the latent state cannot drift away from its input.
- The internal state of the model is the per-token latent state together with the recurrent states of the G mixers at each application. Inference carries these states forward.

### Hierarchical recursive reasoning
Each token holds two latents, both updated by the same core, as in HRM (arXiv 2506.21734) and TRM (arXiv 2510.04871):
- y: a slow answer latent;
- z: a fast reasoning latent.

One outer step:
1. applies the core n times to z, with injection z + y + e;
2. then applies it once to y, with injection y + z.

After outer step j, the coda reads y_j and the tied head predicts the next token. Up to T outer steps run, for T · (n + 1) core applications.

### Learned adaptive halting
- An exit gate after each outer step: λ_j = σ(w_h · RMSNorm(y_j) + b_h), per token.
- Exit probabilities: p_j = λ_j Π_{i<j}(1 − λ_i), and the final step takes the remainder.
- **Training** weights the next-token loss of every outer step by p_j and adds an entropy bonus toward a uniform exit prior, as in Ouro (arXiv 2510.25741). This prevents both collapse to the shallowest exit and permanent use of the deepest.
- **Inference** stops a token at the first outer step whose cumulative exit probability reaches τ. Later tokens read the halted token's final latent and recurrent states.
- Halting saves computation only if inference actually skips the remaining steps. The engine measures this. Published analyses found implementations that ran every step and only selected a readout (arXiv 2611.02333, 2610.32246).

### Muon/AdamW hybrid optimizer
**Muon** (Jordan et al., 2024; Kimi Team, arXiv 2502.16982) updates every two-dimensional matrix inside the blocks.
- Nesterov momentum 0.95.
- Five Newton–Schulz iterations with coefficients (3.4445, −4.7750, 2.0315) orthogonalize the momentum, on the orientation whose Gram matrix is smaller. The prototype runs them as FP32 products. BF16 tensor cores come with the profiled optimization (ADR-035).
- The update is scaled by 0.2 · sqrt(max(m, n)) so that its RMS matches AdamW's. One learning-rate schedule and one decoupled weight decay then serve both optimizers.

**AdamW** updates everything else: the tied embedding and head, norm gains, β, pseudo-queries, gate biases, the decay parameters a and δ, the convolution kernels and the halting gate.

Both share global-norm clipping, the learning rate and the decoupled weight decay. The decay applies to the projection matrices and the tied embedding. `backbone::update` is the CPU reference. `compute/cuda/muon` is the device update, and `noetaryn-learn backbone-check --device N` checks that it agrees with the reference.

### Multi-objective developmental learning
The objective has three terms:
- the exit-weighted next-token loss;
- the exit-entropy term;
- a deep-supervision term that keeps every outer step a usable predictor.

A developmental schedule then grows the problem with training:
- the maximum number of outer steps rises from 1 to T;
- the sequence length rises to the full context.

The schedule carries hooks for the adaptive curriculum and selective learning of ADR-031. Every term's weight and the schedule are fixed in each experiment's pre-registration. The first of these is the branch mixture (DATA.md, "The branch mixture of training"). A run's configuration may mix the branches of its knowledge tree by a registered rule, with per-branch validation, an exposure ledger and checkpointed state.

## Implementation technology
The technology of each component is chosen by measurement: Rust, CUDA, Triton and Python are all admissible.
- **Default.** Native Rust with CUDA kernels compiled by NVRTC (M6). The engine exists and is validated, needs no new dependency, and keeps one process for training, inference and the evaluator.
- **Triton or Python.** A kernel may move to Triton or Python only when a measurement on the target GPU shows it faster at the same numerics. Its dependencies then go through docs/operations/DEPENDENCIES.md and the license check.
- **References.** External implementations may be studied as numerical references. They are not copied, and they do not replace the native backend (MEKO directive).

## Engineering phases
Each phase lands with its tests, and every commit leaves the workspace passing.

| Phase | Content | Status |
|---|---|---|
| P1 | CPU reference of the complete backbone: forward, hand-derived backward, finite-difference gradient checks per component and end to end, sequential Gated DeltaNet-2 recurrence with its adjoint, step invariance | Done: `crates/noetaryn-learn/src/backbone/`; `noetaryn-learn backbone-check` qualifies a declared shape |
| P2 | CUDA training engine: BF16 tensor-core matrix products, fused RMSNorm, SwiGLU and AttnRes kernels, gated grouped-query flash attention with QK-Norm, RoPE and windows, chunkwise Gated DeltaNet-2 forward and backward (fp32 state), recurrence under CUDA graphs; parity with P1 | P2a done: the FP32 prototype `compute/cuda/backbone`, checked by `backbone-check --device`. P2b in progress, by profile: `backbone-profile`, the recurrence as a scan over column blocks, then replaced by its chunkwise-parallel form (P2c, below), and the tiled attention core (below) |
| P3 | Muon/AdamW hybrid on the GPU; parity with a CPU reference update | Done as the FP32 prototype: `backbone::update` and `compute/cuda/muon`, checked by `backbone-check --device` |
| P4 | Inference: recurrent-state decoding, KV cache only for attention mixers, halting that skips work, evaluator scoring | Prototype done: the exit rule on the reference (`backbone::infer`) and the device (`compute/cuda/backbone/infer`), parity in `backbone-check --device`, scorers for the evaluator. Incremental decoding and skipping halted rows follow profiling |
| P5 | Checkpoint format with an architecture family, CLI (`train`, `evaluate`, `probe-chains`, `chat`), evaluator support, measured throughput and memory (kept private) | Training and evaluator scoring done: `training/backbone` (loop, validation, checkpoints), `noetaryn-learn backbone-train`, `noetaryn-evaluator score`, and the candidate-side `evaluate` and `probe-chains`, which read either family through one candidate reader (`evaluation/candidate.rs`) and score a backbone under its exit rule with the evaluator's fixed batch. Chat open |
| P6 | Registered qualification against the Transformer: matched budgets, three seeds, independent evaluation, component ablations by architecture hyperparameters (layer pattern, recurrence on or off, learned or fixed β, AttnRes or plain sum, halting or fixed depth) | R5 decided 2026-12-23 (E013): the chain gain held at matched tokens and not at matched training FLOPs. One registered ablation round (R6) follows, aimed at the cost per token and the reversal regression (ADR-042) |
| P7 | Decision and removal of the superseded family (M5) | R5: the backbone does not qualify; the Transformer stays active (ADR-042) |

## Reference qualification (P1)
`noetaryn-learn backbone-check --config SHAPE.json` qualifies the CPU reference on a declared shape:
- **Gradient.** Every tensor's hand-derived derivative is compared with central finite differences in f64, on every CPU core. Richardson extrapolation over steps h and h/2 cancels the h² term. A probe passes when |a − n| ≤ 10⁻⁴·(|a| + |n|) plus its roundoff floor, which is 64 ulps of the loss over the step. The report also lists the plain relative error, without the floor.
- **Step invariance.** With isolated trace steps and byte tokens, the last step of `?b=c,7` and of `?b=c,a,7` must give bitwise identical logits.
- **Defaults.** The check perturbs the initialization by noise 0.1, so every path carries gradient, and uses relative step 10⁻⁶. At larger noise the recursion becomes sharp enough that a smaller step is needed.

## Engine qualification (P2a)
The prototype engine (`crates/noetaryn-learn/src/compute/cuda/backbone`) runs a batch of windows through the whole backbone in FP32.
- **Kernels.** Products go through cuBLASLt; every other step is a plain NVRTC kernel. The Gated DeltaNet-2 recurrence runs in its chunkwise-parallel form (P2c, below). Reductions have a fixed order and use no atomics. A parameter gradient that a row kernel produces per row is summed over rows by a product with a vector of ones.
- **Alignment.** Tensor offsets in the layout are multiples of 8 elements, so every tensor is a valid cuBLASLt operand in FP32 and BF16. The padding stays zero and is not a parameter.
- **Parity.** `backbone-check --device N` compares the engine's objective and full gradient of a batch of random windows with the f64 reference. With isolated steps each window holds a planted trace, so the isolation paths run.
- **Conditioning.** At the check's states, an initialization with noise on random windows, the backbone's gradient is ill-conditioned (the conditioning study, below). The reference's own gradient moves by up to about 10⁻² of a tensor's scale when the parameters move by the FP32 unit roundoff. No fixed tolerance can then separate an exact FP32 engine from a wrong one. The check therefore bounds each error by the reference's measured sensitivity: the largest change over four seeded perturbations of the parameters by the FP32 roundoff, times 10 for FP32 accumulation, with floors of 10⁻⁴ for gradients and 10⁻⁶ for the objective.
- **Four perturbations, not two.** The check first used two. During P2b an equivalent scan, which differed from the committed one only in FP32 rounding, failed the scan test at 1.16 on `prelude.0.delta.w_q`, where another variant gave 0.55. Over 16 seeded cases of that test, every other ratio stayed below 0.66. With four perturbations, that tensor's measured sensitivity rose above its error, so two perturbations had underestimated it by a factor of three or more, because both happened to move its gradient little. The margin and the bound are unchanged; only the sensitivity estimate uses four samples. Mutants still fail by orders of magnitude: summing the adjoint over the first column block only gives 840, and dropping the stored branch state gives 101.
- **Qualified range.** Checked by `backbone-check` at noise 0, 0.02 and 0.1, with shared and isolated steps and two seeds each, at windows of 24 and 40 tokens (two and three chunks of the recurrence), and by the recurrence tests (P2c, below), the engine's errors stay within their bounds. The largest ratio is 0.51, at isolated steps, windows of 24 tokens, noise 0.02 and seed 2; with the earlier scan it was 0.83. The inference and optimizer checks pass in every case.
- **Inference decisions.** The inference check judges every discrete decision by the same measured sensitivity: an exit whose margin, or an arg max whose gap to the runner-up, is within 10 times its largest change over the perturbed references (at least 10⁻⁴) is not compared. A fixed 10⁻⁴ on the logit gap had failed one row of the R5 qualification at shared steps and noise 0.1, whose NLL agreed within its bound; under the scaled bound that row is a tie, and no decisive row differs. At noise 0 the halting head sits exactly at the threshold, as initialized, so no exit is decisive; `backbone-check` requires compared rows at every noise above zero.
- **Conditioning study (old-issue-17).** `noetaryn-learn backbone-conditioning` measures the reference's conditioning on a declared shape, on every CPU core. It reports how far the objective and each tensor's gradient, summed over windows, move when the parameters of all tensors or of one group are scaled by 1 + roundoff times a standard normal, the largest over four seeded draws relative to the tensor's largest entry. It reports the same measure between the windows and as many other windows, the sampling noise of a minibatch of that size, and the count of Gated DeltaNet-2 readouts whose mean square lies below the output normalization's ε = 10⁻⁶. The parameters are an initialization with noise on random windows, or a checkpoint on windows of its training data. At R5's shape (10,780,319 parameters, one outer step):
  - **The check's states.** At noise 0.02 the gradient amplifies FP32 roundoff 1.1·10⁵ times, at noise 0.1 4.7·10⁴ times, and at BF16's unit roundoff (2⁻⁸) it moves by more than its own scale, beyond the linear regime. At noise 0.02 the source is the output normalization of small readouts: 8 of 24,576 readouts lie below ε, and raising that normalization's ε to 10⁻⁴ cuts the amplification to 2.7·10³, to 1 to 2·10². At noise 0.1 the noise is twice the initialization's scale at d = 384, and a network of attention mixers alone, without any readout, amplifies 2.2·10⁴ times: the regime of large random weights itself.
  - **Trained states.** A run at R5's shape, learning rate and batch of 128 sequences on R4-form generated data trained 1,500 steps to 0.7616 bits per byte on validation. At its checkpoints of steps 250, 500, 1,000 and 1,500 the gradient amplifies roundoff 31 to 77 times, the same at FP32's roundoff as at BF16's, and no readout lies below ε; the smallest readout rms is 0.0012. The ill-conditioning belongs to the check's synthetic states, not to training.
  - **Against the sampling noise.** The gradient's move under BF16's roundoff, over the sampling noise of the run's batch (the measure over n windows scaled by √(n/128)), has a median over tensors of 0.08 to 0.38 at the four checkpoints with 4 windows, and 0.13 to 0.15 at steps 1,000 and 1,500 with 8 windows and two other seeds. The worst tensor reaches 0.41 to 1.48 with 4 windows, and at step 1,000 with 8 windows 1.04 and 1.21, always a Gated DeltaNet-2 gain, convolution or decay input, or a SwiGLU weight. By group at step 1,000, the most sensitive state, with 8 windows: the attention weights move their worst tensor by 0.08 of its noise, the embedding by 0.20, the SwiGLU weights by 0.26, the Gated DeltaNet-2 projections by 0.36, the 5,440 normalization gains by 0.44 and the 23,040 convolution taps by 0.45.
- **Consequence (decided, old-issue-17).** BF16 products are qualified on trained checkpoints of a run at the release shape, the most sensitive of several, and not on the check's synthetic states, where the reference's own gradient leaves the linear regime before BF16's roundoff and no bound can judge an engine. A reduced-precision engine passes when, on each such checkpoint, every tensor's gradient error is within 10 times the reference's sensitivity at the format's unit roundoff (the FP32 rule with the format's roundoff) and below its sampling noise at the run's batch size, and when a run matched to an FP32 run (same data, seed and steps) ends within the spread of FP32 seeds in validation bits per byte. The first BF16 engine rounds the operands of the cuBLASLt products to BF16, with FP32 accumulation and FP32 master weights: the attention, SwiGLU and Gated DeltaNet-2 projections and the tied head, each group of which moves the gradient by at most 0.36 of its noise. The recurrence, the convolutions, the normalizations, the gates and the decay stay in FP32, whose parameters are the most sensitive per parameter. The output normalization stays as it is: at trained states it amplifies nothing, so a larger ε, an architectural change that a validation gate would have to accept, has no measured reason. The check's synthetic states keep qualifying the FP32 engine, whose bound is measured on them.

## Engine profile and optimization (P2b)
ADR-035 orders optimization after validation and lets a profile choose what to optimize.
- **Profile.** `noetaryn-learn backbone-profile --config <run.json> --cuda-device N --out <file>` runs training steps of a run configuration on random windows. It reports the throughput of whole steps, the time of the Muon/AdamW update alone, and the GPU time of each kernel and product shape in one further step, from events recorded around each launch. It also reports each kernel's registers and local memory per thread, and the engine's GPU time against the step's, which tells a GPU-bound step from a host-bound one. The report holds hardware measurements and stays private (ADR-020). The first version synchronized around every launch and timed it on the host, which inflated short kernels by the synchronization latency; event times replaced it.
- **First profile, at the pilot's shape (d = 384, `G | GGGA | G`, two outer steps).** The sequential recurrence took more than half of a training step, and its per-token states (rows × heads × K × V per application) bounded the micro-batch. The products, the normalizations and the column sums of parameter gradients followed.
- **The recurrence as a scan.** Each thread keeps 8 key channels of one value column of the state in registers, so the sums over key channels are warp shuffles. The first token of a later isolated trace step continues from the latest branch token, whose state the thread also keeps; the engine checks when it loads a batch that every such jump continues from the latest branch token. Only the state and the branch state at the end of every segment of 16 tokens are stored. The adjoint recomputes one segment at a time from them into scratch memory, each thread its own entries, and runs it in reverse. The update and its input are rounded explicitly, the same way in the scan and the recomputation, so the recomputed states equal the scan's bit for bit. A test over several segments, with traces crossing them, padding lanes and two column blocks, fails when the stored branch state is withheld or when a column block's sums are dropped. The recurrence fell from more than half of the step to under a third, its memory by the segment length, and twice the micro-batch fits. The chunkwise recurrence (P2c) replaced the scan.
- **Column blocks.** Every value column of a head's state is a recurrence of its own; only the gradients of the shared inputs (q, k, the erase gate and α) sum over columns. A head therefore spreads over blocks of at most 128 threads, a few columns each. The forward scan needs no sums across blocks. The adjoint adds its sums over a block's columns through shared memory and writes them per column block, and a separate kernel adds them up over column blocks in a fixed order. This lifted the occupancy that one block per head of 512 threads had limited, and made the adjoint faster.
- **Measured and rejected.** Three further variants of the adjoint were built and timed against the column blocks, alternately and on the best of three runs, because another process shared the GPU:
  - staging each segment's inputs in shared memory gained nothing, since they were already cached;
  - keeping the recomputed states in registers instead of scratch memory raised register use until fewer blocks fit, and ran about 45% slower;
  - adding up the block's sums over four tokens at a time instead of every token gained nothing.

  An ablation that removed the per-token sums had appeared to save most of the adjoint's time, but the compiler had then deleted the arithmetic that fed them; ablations are read only together with a variant that keeps every result.
- **Why a scan and not the chunkwise form.** The chunkwise form of the delta rule (Yang et al., NeurIPS 2024; Gated DeltaNet, ICLR 2025) turns a chunk into tensor-core products, but with a decay per key channel it divides by cumulative decay products that underflow within a chunk, and the isolated steps make each window's chains a tree. At 128 tokens the scan's sequential depth is short. The chunkwise form is reconsidered when a profile at longer contexts shows that depth dominating. It was: at 1024 tokens the scan took about 1.6 times its time at 128 for the same number of tokens, and the chunk trees of P2c removed both obstacles.
- **Row kernels.** The normalizations and the forward depth mixture of Attention Residuals ran one block of 256 threads per row, whose rows hold a few hundred values, so most of each block waited on its tree sum. They now run one warp per row, eight rows per block, with the row's sums as warp shuffles in the same fixed order on every run. Measured alternately against the previous kernels, they took less than half the time. The depth mixture's adjoint, which reads and writes every source's gradients, was slower with one warp per row, also when each lane loaded several elements at once, so it keeps one block per row.
- **Convolution adjoint.** It ran one thread per sequence and channel over the whole sequence, too few threads to fill the GPU. It now runs as two kernels: the input gradient with one thread per token and channel, which sums over the token's successors along the chains (the rows whose τ-th predecessor it is, listed when a batch is loaded, so the trees of isolated steps need no per-token search), and the tap gradients with one thread per sequence, tap and channel. Both keep the old kernel's order of summation. The tap gradients were later split into parts (below).
- **Next by the profile.** At the pilot's shape the FP32 products took about a third of the step, already near the FP32 rate without tensor cores, and the recurrence's adjoint about a quarter. Tensor-core products need the conditioning examined first (Engine qualification, "Consequence"), and at d = 384 each operand would also need a BF16 copy whose conversion costs about what the faster product saves. At R5's shape (one outer step, profiled before R5 started), the recurrence's adjoint is the largest kernel at about a quarter and the products of width 384 next. Micro-batches of 32 sequences fill the device better than 16 and still fit, so R5 uses them; they change no sum but the order of FP32 accumulation. Carrying the previous state in registers in the adjoint, which halves its reads of the scratch, measured no gain and was dropped: the adjoint is bound by the latency of its per-token chain, not by memory.
- **The chunkwise-parallel recurrence (P2c).** The next engine step replaces the token-serial scan and adjoint by the chunkwise form of the delta rule: within a chunk the WY representation (Yang et al., NeurIPS 2024; Gated DeltaNet, ICLR 2025) turns the recurrence into products, and only chunk states pass from chunk to chunk; decays per key channel need the secondary chunking of GLA (Yang et al., ICML 2024), which computes the cumulative decays within small subchunks so that their ratios stay in FP32 range, as Kimi Linear's delta attention does. It computes the same function up to rounding, so it needs the engine qualification again but invalidates no trained run; it matters most at long contexts, where the serial chain grows with the context. Steps 1 and 2, the derivation and its adjoint, are checked (`backbone/sublayer/chunked.rs`). Chunks are fixed runs of rows, and within a chunk the rows of isolated trace steps form a tree: each chain enters the chunk from no state, from the state of the row before the chunk or from the branch state, and ℓ, the log-decay summed along the chain, makes every decay ratio e^{ℓ_t − ℓ_i} a product of decays along a chain, at most 1. The WY form restricted to chains then gives the chunk's innovations from one triangular solve and its outputs and states from products, so chunks need not be cut at branches and the device needs neither GLA's secondary chunking nor buffers that grow with the number of trace steps. The adjoint runs the chunks in reverse with two state gradients (of the row before the chunk and of the branch state), solves the transposed triangle and takes every coefficient's gradient from outer products. On chains with two trace regions, a new chain within a sequence and chunks across sequence boundaries, it equals the sequential recurrence to 1e-12 and the sequential adjoint to 1e-11 for every input, for chunks of 1 to 64 rows; a mutant that drops the branch state fails both. Step 3, the kernels (`compute/cuda/backbone/recur.rs` and `kernels/chunk*`), with chunks of 16 rows. `chunk_prepare` builds each chunk's tree and computes ℓ, the triangular solve and the coefficients of the innovations, outputs and end states, one block per chunk and head, for every chunk at once. `chunk_states` passes the state and the branch state from chunk to chunk, one block per head and 8 value columns, and stores the two states that enter each chunk; `chunk_outputs` takes the outputs from them. The adjoint reruns `chunk_prepare` instead of storing its coefficients, so the tape holds only the entering states and the innovations, about the memory of the scan's stored segments. `chunk_adjoint_states` runs the chunks in reverse with the two state gradients, and `chunk_adjoint` takes every input's gradient per chunk, one thread per key channel. Sums keep a fixed order without atomics, so training still resumes bit for bit. Key widths up to 128 per head fit shared memory, and a test checks the widest.
- **Recurrence tests (P2c step 4).** The device recurrence and its adjoint are compared with the sequential f64 ones on chains that cross chunks through three branch rows replacing each other (one of them a chunk's last row), through a chunk without a branch row and across restarts within a sequence, with a partial last chunk and a partial column block. Outputs agree within 10⁻⁵ and every gradient within 10⁻⁴, relative. Eight mutants fail it and the engine test over three chunks: passing no branch-state gradient through a chunk without a branch row, never replacing the branch state, dropping a pair term of the key gradient, dropping earlier innovations from the outputs, dropping the end states' decay term, flipping the sign of the triangular solve, not gathering α's gradient down the tree, and not storing the branch-state gradient. The smallest failure is 0.0099, about a hundred times the bound.
- **Profile against the scan (P2c step 5).** At R5's shape with 4096 tokens per micro-batch, run alternately with the scan and taken as the best of three runs each, because another process shared the GPU: the recurrence's GPU time fell by a factor of 1.35 at 128 tokens, 1.40 at 512 and 2.07 at 1024, and the engine's time per step by 1.11, 1.09 and 1.20. The chunkwise recurrence's time no longer grows with the context, so the scan was removed. At 1024 tokens the attention core's softmax and its adjoint were then the largest kernels, and at 2048 the core's T × T probabilities exhausted the device's memory.
- **Tiled attention core.** The core (`kernels/attend.cu`) computes exact attention tile by tile with an online softmax in FP32, as FlashAttention-2 does (Dao, ICLR 2024). It keeps each query's log-sum-exp instead of its probabilities, and the adjoint rebuilds them from it: one kernel takes the query gradients, another the key and value gradients, summed over a key/value head's query heads in a fixed order. A block owns 32 rows and stages tiles of 32 rows of the other side in shared memory, rows padded to an odd stride so that no two threads of a warp read one bank. Each thread computes a 4 × 2 block of a score tile and a 4 × 4 block of an output, and a block skips a tile that none of its rows sees: outside the causal context, the window or the holes. Head dimensions up to 64 fit. A first version held each row in four threads with its elements in registers; it used up to 241 registers per thread and ran no faster than the stored probabilities. The register blocks use 80 to 106.
- **Attention tests.** The engine parity runs over 100 positions (four tiles, the last partial), with RoPE windows of 40 across tiles, NoPE layers, three query heads per key/value head and head dimensions of 6, 40 and 64. A direct test compares the core and its adjoint with an f64 reference on slots where later rows of a query tile see a key tile that its first rows do not: a new trace step whose positions restart. Eleven mutants fail one of them or both: dropping the online rescaling, letting the first rows alone decide a tile's skip, dropping delta from the query gradient, summing the key and value gradients over one query head, ignoring holes in the key gradients, ignoring the window, dropping a stage of a row's sum, skipping the diagonal tile in the key gradients, storing the maximum as the log-sum-exp, dropping a tile's last row from the products, and dropping an output's last column group. The engine qualification passes with a largest ratio of 0.49.
- **Attention profile.** At R5's shape with 2048 tokens per micro-batch, run alternately with the stored-probability core and taken as the best of three runs each: the attention's GPU time fell by a factor of 3.49 at 512 tokens, 4.74 at 1024 and 5.29 at 2048, and the engine's time per step by 1.02, 1.26 and 1.40. The engine's memory no longer grows with the context; at 4096 tokens the earlier core ran out of memory in every run, while the tiled core ran. At 2048 tokens the attention takes about 8% of a step, and the largest kernels are the tap gradients of the Gated DeltaNet-2 convolution and the recurrence's sequential kernels.
- **Convolution tap gradients in parts.** With the attention tiled, the tap gradients were the largest kernel at 2048 tokens: each of their threads summed a whole sequence, one after another, and a batch held too few threads to fill the GPU. A sequence's rows are now split into parts of 32; one thread per part, tap and channel sums its part's rows in order, walking each row's chain of predecessors, and the column sum over the parts follows in a fixed order, so the gradients stay deterministic. Six mutants fail the engine tests: dropping a part's last row, following row order instead of the chains, letting parts overwrite each other, not clamping a part's end to its sequence, summing over the sequences only, and walking one step for later taps. The engine qualification passes with a largest ratio of 0.49. At R5's shape with 2048 tokens per micro-batch, best of runs alternating with the earlier kernel: the tap gradients' GPU time fell by a factor of 8.9 at 512 tokens, 11.8 at 1024 and 27 at 2048, and the engine's time per step by 1.16, 1.17 and 1.25; memory is unchanged. The recurrence's sequential kernels are now the largest at 2048 tokens.

## Training (P5, training part)
`noetaryn-learn backbone-train --config <run.json> (--data <dir> | --tokens <manifest> --cas <dir>) --out <dir>` trains the backbone on the prototype engine.
- **Configuration.** One JSON file declares the backbone, the Muon/AdamW hyperparameters, the objective weights, the seed and the schedule. The data arguments pin the tokenizer and the token manifest in the run's configuration, so a resumed run cannot change its data.
- **Schedules.** Without a `schedule`, warmup and then a cosine to `min_lr`, as in base training; its rates depend on the planned length. `{"kind": "wsd", "decay_steps": D, "cooldown": "one_minus_sqrt"}` (or `"linear"`) is warmup-stable-decay: the peak rate is held after warmup and only the last D steps cool down to `min_lr`, so a stable step's rate does not depend on the run's length. `--branch-from <checkpoint> --decay-steps D` trains a decay of D steps from a stable checkpoint of such a run into a new directory; it writes the same checkpoint as the run planned with that length, on the CPU reference and on the device. SCHEDULE-1 (docs/experiments/training) decides by matched runs whether it becomes the default.
- **Batches.** Windows of `ctx + 1` tokens are drawn from the token stream by the seeded sampler exactly as in base training, so both families see the same data order for the same seed. A batch is a whole number of micro-batches; their gradients add in a fixed order before one update.
- **Validation.** Bits per byte of the exit-weighted next-token loss, the quantity the objective trains, over the half-context windows every scorer of the project uses. It monitors training. Capability is measured by the evaluator under the inference exit rule (P4).
- **Checkpoints.** Safetensors with each tensor's parameters and moments (Muon tensors keep no second moment), the step, the sampler state and the configuration. A resumed run writes the same checkpoint as the uninterrupted run, byte for byte, on the CPU reference and on the device.
- **Agreement.** From the same state, each device update matches the reference update: losses to about 5e-7, gradient norms to about 3e-4. Trajectories still drift apart over steps, because Muon's orthogonalization lifts FP32 differences in weak singular directions to full-size updates. Runs are therefore reproducible on one backend, not across backends.

## Inference (P4 prototype)
- **Exit rule.** A token exits at the first outer step whose cumulative exit probability reaches τ (`halt_threshold`); the last step is the latest exit, and τ = 1 is full depth. From then on, in every later outer step, each sublayer of every application (z_0..z_{n−1}, y, coda) takes as its normalized input the token's input to that sublayer in its exit step, and the outputs at its position are discarded. Later tokens therefore read its final keys, values and recurrent contributions, and the result is causal: a prefix scores as it does inside a longer window.
- **Readout.** The exit step's logits. The exit margin of a token is the distance of its cumulative exit probability from τ over the steps it decided before the last.
- **Training stays full depth.** The objective weights every outer step by its exit probability; the exit rule applies only to inference.
- **Prototype.** The device engine applies the rule with two kernels: one freezes the inputs of halted rows, and one decides exits after each outer step. It still computes every row at every step, so it reports the mean exit depth as the work that skipping would save. Skipping halted rows (compaction) and incremental decoding with recurrent states and an attention KV cache are optimizations; profiling decides them (ADR-035).
- **Parity.** `backbone-check --device` runs device inference against the reference on random windows. Exits are discrete, so a row whose reference decision lies within 1e-4 of τ, and every later row of its window, is counted and not compared. On the other rows the exits and the arg max (where the top two logits differ by more than 1e-4) must match, and each NLL must agree within ten times the reference's own sensitivity to FP32 roundoff of the parameters. The device scorer and the reference scorer agree on document bits and greedy continuations.
- **Evaluator.** `noetaryn-evaluator score` reads a candidate by the format its checkpoint declares and scores a backbone on the CPU reference or on the device (a fixed batch of 8 sequences, so a score does not depend on the device's memory). Training-time validation stays the exit-weighted loss; the evaluator's score under the exit rule is the capability measurement comparable with the Transformer's.

## Small-scale gates and qualification
The Innovation and Validation Gates of ADR-035 run at the smallest scale that answers the question: the setting of R4 (docs/experiments/R4.md), whose open problem is the length generalization of chain reasoning.
- **Substrate.** R4's training data, token budget and exam. The training budget is 8,000 steps of 128 sequences of 128 tokens. The exam is held by the independent evaluator. Training on R4's own data makes the comparison data-matched with the frozen R4 seeds.
- **Candidates.**
  - The backbone at R4's parameter count (10.8M), with isolated trace steps, three initialization seeds.
  - A label-shuffled control.
  - References: the frozen R4 seeds (the Transformer with the same steps and data), and R2 and G1b.
- **Compute.** Recursion reuses parameters, so the backbone at matched parameters spends more training FLOPs per token. Both its FLOPs and its measured average depth are reported. A second arm matches the Transformer's training compute by lowering the number of outer steps.
- **Component ablations.** Each changes one architecture hyperparameter at the same budgets and seeds:
  - layer pattern `GGGA` against attention only;
  - recursion against one pass with the same parameters;
  - learned halting against full depth;
  - Attention Residuals against the plain residual sum;
  - learned β against β = 1;
  - the Muon/AdamW hybrid against AdamW alone.

  A component that does not beat its ablation is redesigned or removed (M5). An ablation's second code path exists only inside this qualification.
- **Order.**
  1. GPU engine parity with the reference (P2a), and the optimizer's parity with its CPU reference.
  2. A disclosed three-seed pilot that chooses the learning rate and the recursion depth on the candidate-side harness (ADR-028).
  3. The pre-registration, written before the candidates train, which fixes the decision rules.
  4. Training.
  5. Scoring by the independent evaluator, which must score both families on the same exam (P4, P5).
- **Pilot (disclosed, ADR-028).** `tools/experiments/backbone/pilot.sh` fixes its rules before any run. It trains on fresh private data from R4's generator configuration and scores on an exam generated from the pilot's own seeds, candidate-side; the experiment's exam stays with the evaluator. Every run trains 2,000 steps of 128 sequences, a quarter of the budget, at R4's parameter count (d_ff 608: 10,780,319 parameters against 10,795,392), with isolated trace steps. Micro-batches hold 16 sequences up to two outer steps and 8 beyond: the first three-step run did not fit the device at 16. The batch and its gradient are the same; only the order of the FP32 sums changes. The pilot binary is built from an export of its recorded revision, 92cc7ca, so a resumed pilot cannot mix binaries.
  1. Learning rate: 6e-4 (R2's), 1.2e-3 and 2.4e-3 at two outer steps, seed 1. The lowest final validation bits per byte wins.
  2. Recursion depth: one, two and three outer steps at that rate, seed 1. The highest mean reasoning accuracy over the pilot exam's in- and out-of-distribution families wins; within 0.01 of it, the fewest outer steps.
  3. Seeds 2 and 3 at the chosen rate and depth. The pre-registration reports all three seeds and every run of the pilot.
- **Pilot result (2026-12-23).** The rules chose 2.4e-3 and one outer step.
  - Learning rate: final validation bits per byte 0.7635, 0.7639 and 0.7634 at 6e-4, 1.2e-3 and 2.4e-3. The margin is below the spread between seeds at the chosen setting (0.7626 to 0.7636), so the choice is the rule's, not evidence of a better rate.
  - Depth: mean reasoning accuracy 0.680, 0.518 and 0.685 at one, two and three outer steps; three is within 0.01 of the best, so the rule takes one. The means are dominated by whether a run learned in-distribution addition within 2,000 steps (1.0, against about 0.1 at two outer steps), which depends on the seed: at the chosen setting seeds 1 and 2 learned it and seed 3 did not (0.013).
  - No run generalizes addition beyond its training lengths (0.0 in every run), and reversal reaches at most 0.11; chains reach 0.97 to 1.0 and agreement 1.0 in every run. The three-step run trained at micro-batches of 8.
- **Criteria the pre-registration makes binding** (R5, docs/experiments/backbone/R5.md):
  - **Capability.** Chain, reversal and addition length generalization on R4's exam, against the Transformer at matched parameters and data.
  - **Retention and efficiency.** Retention of R4's accepted capabilities (in-distribution reasoning, agreement, language bits per byte). Capability per parameter through matched parameters, and per training FLOP through a role trained for the Transformer's FLOPs (`BackboneLayout::train_flops_per_token`). The mean exit step under halting is reported.
  - **Engine qualification.** Gradient checks, CPU/CUDA parity and numerical stability at the training revision, run before the experiment.
