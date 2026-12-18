# GPU training backend

Owner directive: maximize the hardware for speed and capability, never ship temporary code, and delete a slower path once a faster one is validated (ADR-016, ADR-019, ADR-022). `noetaryn-learn` trains on the GPU only. The CPU training backend was removed after the GPU backend passed validation and measured about 25 times faster. Machine specifications stay private (ADR-020).

## Design (`crates/noetaryn-learn/src/compute/cuda/`)
- **Same model and optimizer.** Embedding, pre-LayerNorm attention and MLP blocks, tied output head, cross-entropy and AdamW with global-norm clipping, all computed for the whole batch on the device. Parameters, gradients, AdamW moments and every saved activation stay resident on the GPU. The host transfers only the token windows in and the per-token losses and gradient-norm partials out. It reads parameters back only for validation scoring and checkpoints.
- **Mature components.** `cudarc` 0.19 provides the CUDA driver, NVRTC and cuBLAS bindings. The libraries are loaded at run time. Dense products, including the batched per-head attention products, are cuBLAS strided-batched SGEMM in the default math mode: FP32 without TF32 conversion. The 18 remaining kernels (LayerNorm, softmax, GELU, head split and merge, cross-entropy, embedding gradients, AdamW) are CUDA C compiled for the device's compute capability at start-up.
- **Deterministic.** One stream, no floating-point atomics, and every reduction in a fixed order:
  - power-of-two block trees inside rows;
  - ordered partial sums across row chunks;
  - a host-built, position-ordered token index for the embedding gradient (O(N·d), independent of vocabulary size);
  - f64 partials for the gradient norm.

  Two runs on the same device, driver and library versions are bitwise identical, including across checkpoint resume. Each run records `backend` and `cublas_version`.
- **Verified against an oracle.** `src/compute/cpu/reference.rs` holds the sequential CPU implementation of the gradient (the hand-derived backward pass, itself checked against finite differences) and of AdamW. It is used only by the tests and by `noetaryn-learn gpu-check`.

## Validation and measurements (`gpu-check`, registered G1 model, 842,624 parameters)

**Correctness and determinism**

| Check | Result |
|---|---|
| Batch-gradient relative L2 error vs oracle (batch 32) | 1.5e-6 (worst tensor 1.8e-6) |
| Batch NLL relative difference | 4.4e-9 |
| Parameters after 20 AdamW steps, relative L2 difference | 7.3e-7 |
| Repeated gradient on identical input | bitwise identical |
| Resume from checkpoint vs uninterrupted run (unit test) | bitwise identical |

**Throughput and memory** (cuBLAS 13.2.1)

| Batch (sequences of 128) | Training tokens/s | Step time | Engine device memory |
|---|---|---|---|
| 32 | 584,000 | 7.0 ms | 0.24 GB |
| 64 | 644,000 | 12.7 ms | 0.47 GB |
| 128 | 662,000 | 24.8 ms | 0.92 GB |
| 256 | 681,000 | 48.1 ms | 1.82 GB |
| 512 | 592,000 | 110.7 ms | 3.62 GB |

- With cuBLAS 12.8.4, used before the system package was installed and for G1, the same sweep measured 546,000–636,000 tokens/s and the validation agreed to the same tolerances.
- The removed CPU trainer reached 22,900 tokens/s on the same comparison (all CPU threads, generic build) and 30,500 tokens/s in the native build used for the first G1 runs.
- Batch 1,024 did not fit in the device memory that was free at the time.
- Throughput is flat from batch 32 to 512. At this model size the step is bound by memory traffic: the materialized T×T attention matrices and separate elementwise kernels dominate. Raw GEMM throughput is not the limit.

## Requirements to run
- CUDA driver, NVRTC 13.1 and cuBLAS 13 (package `libcublas-13-1`, cuBLAS 13.2.1), all registered with the system loader. No environment variables are needed.
- G1 (EXPERIMENTS.md E002) ran before the system cuBLAS was installed, with NVIDIA's cuBLAS 12.8.4 release found through `LD_LIBRARY_PATH`. The code is the same for both versions, and every run records `cublas_version`.
- Without the libraries, training stops at start-up with a message naming the missing library.

## Maximal engine (ADR-026)
No experiment runs until this engine is built, validated against the oracle and measured (AGENTS.md section 0). It trains the same model as the FP32 engine above, which stays only to reproduce G1, G1b and R1. Measurements stay private (ADR-020).

1. **Tensor-core products with fused epilogues: built** (`compute/cuda/blas/`).
   - Every dense product runs through cuBLASLt with BF16 operands and FP32 accumulation, with explicit leading dimensions, an optional separate summand, and operands aligned to 16 bytes.
   - Bias, GELU with its stored pre-activation, the GELU derivative, residual accumulation into FP32 and the FP32 bias gradient of weight products are fused into the product's epilogue.
   - Each distinct product is planned once.
   - **Measured algorithms.** cuBLASLt's heuristic often ranks a slower algorithm first.
     - The training engine times every candidate algorithm of a product on its first use and keeps the fastest. An accumulating result is kept and restored around the measurement.
     - The choice goes into an algorithm table per device and library version, a local file that every later process reads. Runs therefore stay bitwise reproducible, and resume bitwise, across processes. Processes that measure at once agree through a file lock: the first recorded choice wins.
     - Evaluation keeps the heuristic's first choice, which depends only on the device and the library version.
     - Measured privately: the training step is about a sixth shorter on both the R1 and B1 models.
   - Tests compare every epilogue with FP64 host products and check bitwise repeatability.
2. **Attention: built** (`compute/cuda/attention/`). NOETARYN's own kernels, compiled with NVRTC for the model's head dimension (a multiple of 16 up to 128).
   - Exact causal attention computed tile by tile in shared memory and registers, with an online softmax on BF16 tensor cores. The T×T score matrix is never stored.
   - The forward pass keeps each query's base-2 log-sum-exp, from which the backward pass rebuilds the probabilities.
   - The backward pass reduces key and value gradients in one kernel per key tile and query gradients in one kernel per query tile. It recomputes scores instead of using atomics, so gradients are bitwise reproducible.
   - Tests compare outputs and gradients with FP64 attention of the same BF16 inputs for head dimensions 16 to 128, partial tiles, sharp softmaxes and a single position: errors stay within BF16 rounding.
3. **Mixed-precision training step: built** (`compute/cuda/mixed/`).
   - FP32 master weights and AdamW moments. The fused AdamW kernel also writes a BF16 copy of the weights, which every product reads; the copy pads the token embedding to a multiple of 64 rows.
   - FP32 residual stream. The residual additions, biases, GELU and its derivative, and bias gradients run in product epilogues.
   - LayerNorm forward and backward run one warp per row. The backward also writes the BF16 copy of its gradient.
   - Logits are computed a chunk of rows at a time, with cross-entropy fused into the chunk, so their memory stays bounded for any vocabulary.
   - The gradient norm, the clipping factor and the step's learning rate and bias corrections all live in device memory.
   - **Micro-batches.** A batch that does not fit is split into the largest micro-batches the memory plan holds, and their gradients accumulate in a fixed order. The plan uses a fixed share of the device's total memory, never the memory that happens to be free, so a run and its resumption split alike. The run records the micro-batch in its backend string.
   - **Validation against the oracle:**
     - gradients agree within BF16 rounding, with a relative L2 error of 3e-3 overall and at most 6e-3 per tensor;
     - micro-batched gradients agree with whole-batch gradients;
     - a 40-step training run follows the oracle's loss trajectory within 4e-4;
     - runs and checkpoint resumes are bitwise identical.
   - **Measured privately:**
     - about three times the FP32 engine's throughput on the R1 model;
     - the planned B1 model now trains on the development GPU, where the FP32 engine runs out of memory.
4. **Whole step as one CUDA Graph: built** (`MixedStepper`).
   - A stepper runs its first step directly, which also prepares every product plan and loads every kernel. It then records the step, without running it, as one graph, and every later step replays that graph with a single launch.
   - The graph holds everything a step does: it copies the batch in, runs the micro-batches and the update, and copies the losses and gradient norm out.
   - The host writes each batch, the learning rate and the bias corrections into page-locked memory at fixed addresses, which the graph's copies read.
   - A replayed step equals a direct step bitwise: a resumed run, whose first step runs directly, ends bitwise identical to an uninterrupted run that replayed the same step.
   - **Measured privately:** host launch work leaves the step entirely. The GPU-bound sizes measured gain little, so the graph mainly frees the host while the GPU works.
5. **GPU evaluation: built** (`compute/cuda/infer/`).
   - Scorers take whole batches of documents and prompts. The CPU scorer and the GPU engine share one sliding-window plan, so both score exactly the same tokens with the same history.
   - Evaluation computes in FP32 whatever precision training used, so what a candidate scores does not depend on the device that scored it:
     - products are FP32 cuBLASLt products (never TF32) with the bias and GELU fused;
     - attention is exact, with an online softmax over a key-value cache in device memory;
     - likelihoods sum in FP64 with the CPU scorer's probability floor;
     - greedy decoding takes the first largest logit, as the CPU scorer does.
   - **Batching.** Sequences run together, longest first, and each keeps its own positions and cache slot. Greedy decoding reads every prompt in one pass, then generates one token per pass for the sequences still running, each extending its own cache.
   - **Agreement with the CPU scorer:**
     - per-document bits agree to about 1e-7 relative;
     - greedy outputs are identical, at the edges of the context and when batches split.
   - **Training validation** runs on the device from the master weights in place, in a fixed share of device memory.
   - **The independent evaluator.** A protocol may declare `scoring: cuda`. Protocols declared before this, such as R1, score on the CPU as registered.
   - **Measured privately:** on the R1 model, scoring is about 50 times faster and greedy decoding several hundred times faster than the CPU scorer.
6. **Measure, then replace.** Throughput against the device's peak, recorded privately. The first measurement found the products' algorithms ranked poorly, which led to the measured algorithms of step 1. The FP32 engine is then deleted, and registered experiments are reproduced with the binaries of their recorded revisions.

Multiple GPUs come after this: data-parallel and then tensor-parallel training with a deterministic collective order, when more than one device is available.
