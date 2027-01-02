# GPU backend

Owner directive: maximize the hardware for speed and capability, never ship temporary code, and delete a slower path once a faster one is validated (ADR-016, ADR-019, ADR-022, ADR-026). `noetaryn-learn` trains and evaluates on the GPU. Each replaced path was deleted once its replacement passed validation and measured faster:
- the CPU trainer, about 25 times slower than the first GPU engine;
- the FP32 GPU engine, which trained G1, G1b and R1 (below).

Machine specifications and measurements stay private (ADR-020).

## Design (`crates/noetaryn-learn/src/compute/cuda/`)
- **Same model and optimizer.** Embedding, pre-LayerNorm attention and MLP blocks, tied output head, cross-entropy and AdamW with global-norm clipping, all computed for the whole batch on the device. Parameters, gradients, AdamW moments and saved activations stay resident on the GPU.
- **Mixed precision.** Training multiplies BF16 operands on the tensor cores with FP32 accumulation, and keeps FP32 master weights, moments and residual stream. Evaluation computes in FP32. The maximal engine below describes each part.
- **Mature components.** `cudarc` 0.19 provides the CUDA driver, NVRTC and cuBLASLt bindings, loaded at run time.
  - Products run through cuBLASLt with fused epilogues.
  - Attention runs on NOETARYN's own kernels.
  - The remaining kernels are CUDA C compiled for the device's compute capability at start-up.
- **Deterministic.** Each engine issues its work on one stream, uses no floating-point atomics and reduces in a fixed order, and the algorithm table fixes each product's algorithm per device. Two runs on the same device, driver and library versions are bitwise identical, including across checkpoint resume and across processes. Each run records `backend` (with the micro-batch) and `cublaslt_version`.
- **Verified against an oracle.** `src/compute/cpu/reference.rs` holds the sequential CPU implementation of the gradient (the hand-derived backward pass, itself checked against finite differences) and of AdamW. It is used only by the tests and by `noetaryn-learn gpu-check`.

## `gpu-check`
`noetaryn-learn gpu-check` checks the engine on the registered G1 model shape (842,624 parameters) and writes a report (format 4). Its reports stay private. `--masked-targets` checks and measures generated assistant-target masks (report format 5), with a varying number of supervised positions across CUDA graph replays. It checks:
- the batch gradient against the oracle (BF16 rounding gives a relative L2 error of about 5e-3), and a repeat of it, which must be bitwise identical;
- a 20-step trajectory against the oracle;
- GPU evaluation of the trained weights against the CPU scorer: per-document bits and greedy outputs;
- training throughput, memory and model FLOP rate over batches of 32 to 1,024 sequences.

## The FP32 engine (G1, G1b, R1)
- The first GPU engine computed every product with cuBLAS FP32 SGEMM, without TF32. It also stored the T×T attention matrices and ran 18 separate kernels.
- It trained G1, G1b and R1. Its `gpu-check` (format 3) agreed with the oracle to a 1.5e-6 relative L2 gradient error, and to 7.3e-7 in the parameters after 20 AdamW steps, and its runs were bitwise repeatable.
- It was deleted when the maximal engine replaced it (step 6). Its last revision is `aadaa54`. Registered experiments are reproduced with the binaries of their recorded revisions.
- G1 ran with NVIDIA's cuBLAS 12.8.4 release, found through `LD_LIBRARY_PATH` before the system package was installed. Later runs used cuBLAS 13.2.1. Every run of that engine records `cublas_version`.

The frozen checkpoint loader used for GPU scoring and chat validates the same complete checkpoint as training resume, including finite optimizer tensors, while retaining only the parameters. Dialogue initialization uses the frozen base parameters and creates its new optimizer. The full checkpoint restoration path preserves the optimizer and sampler for bitwise-identical resume.

## Requirements to run
- The CUDA driver, NVRTC 13.1 and cuBLASLt 13 (package `libcublas-13-1`, which holds cuBLASLt 13.2.1), registered with the system loader. No environment variables are needed.
- **The algorithm table** is kept in `$XDG_CACHE_HOME/noetaryn`, or `~/.cache/noetaryn` when that is unset.
  - It is local to the machine and never committed.
  - Deleting it makes the next run measure again, which may choose other algorithms. A run resumed after that is not bitwise identical to its uninterrupted continuation.
- Without the libraries, training stops at start-up with a message naming the missing library.

## Maximal engine (ADR-026)
No experiment runs until this engine is built, validated against the oracle and measured (AGENTS.md section 0). It is now the only engine. Measurements stay private (ADR-020).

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
   - **FP32 operands on BF16 tensor cores.** An operand type for FP32 data that cuBLASLt rounds to BF16, to nearest even, as it loads it (`CUBLAS_COMPUTE_32F_FAST_16BF`), so an engine that keeps its activations in FP32 multiplies on BF16 tensor cores without copies or conversion kernels.
     - That compute type only permits BF16: cuBLASLt also offers full-FP32 (FMA) and TF32 algorithms under it, and at small shapes its heuristic ranks an FP32 one first, so a product's precision would follow its shape and the measured choice.
     - The plan therefore keeps only algorithms whose numerical implementation flags are BF16 tensor cores with an FP32 accumulator (`0x20202`): in the heuristic's preference mask, among its candidates, and for a choice read from the algorithm table.
     - A test compares the products with the FP64 products of the rounded operands (within FP32 accumulation) and of the unrounded ones (BF16's roundoff apart), at a shape where the heuristic would otherwise have chosen FP32.
2. **Attention: built** (`compute/cuda/attention/`). NOETARYN's own kernels, compiled with NVRTC for the model's head dimension (a multiple of 16 up to 128).
   - Exact causal attention computed tile by tile in shared memory and registers, with an online softmax on BF16 tensor cores. The T×T score matrix is never stored.
   - The forward pass keeps each query's base-2 log-sum-exp, from which the backward pass rebuilds the probabilities.
   - The backward pass reduces key and value gradients in one kernel per key tile and query gradients in one kernel per query tile. It recomputes scores instead of using atomics, so gradients are bitwise reproducible.
   - Tests compare outputs and gradients with FP64 attention of the same BF16 inputs for head dimensions 16 to 128, partial tiles, sharp softmaxes and a single position: errors stay within BF16 rounding.
   - Isolated trace steps (`model/steps.rs`) compile the kernels a second way, with `-DHOLES=1`. Each query then also skips one run of keys, its hole, read per row. The baseline build contains no hole test, so it runs at the same speed and gives bitwise the same results. Holes are tested against FP64 attention with random holes per query.
   - Every engine adds the embedding of an explicit position per row, so a trace step can sit at the positions of the trace's first step. The position gradient reuses the token gradient's index of rows grouped by key, summed in row order: bitwise the same as summing over sequences.
3. **Mixed-precision training step: built** (`compute/cuda/mixed/`).
   - FP32 master weights and AdamW moments. The fused AdamW kernel also writes a BF16 copy of the weights, which every product reads; the copy pads the token embedding to a multiple of 64 rows.
   - FP32 residual stream. The residual additions, biases, GELU and its derivative, and bias gradients run in product epilogues.
   - LayerNorm forward and backward run one warp per row. The backward also writes the BF16 copy of its gradient.
   - Logits are computed a chunk of rows at a time, with cross-entropy fused into the chunk, so their memory stays bounded for any vocabulary.
   - The gradient norm, the clipping factor and the step's learning rate and bias corrections all live in device memory.
   - **Micro-batches.** A batch that does not fit is split into the largest micro-batches the memory plan holds, and their gradients accumulate in a fixed order. The plan uses a fixed share of the device's total memory, never the memory that happens to be free, so a run and its resumption split alike. A run can instead pin its micro-batch (`train --micro-batch`), which its training configuration records, for a device whose other users leave less memory than the plan assumes; `gpu-check` reports the largest micro-batch the free memory holds. The run records the micro-batch in its backend string.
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
   - The host writes each batch, the learning rate, the bias corrections and the loss normalization factor into page-locked memory at fixed addresses, which the graph's copies read. For dialogue tuning, the normalization depends on the number of supervised positions across the whole batch. Ignored targets write zero loss and zero output-head gradient; their input representations remain available to later positions.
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
   - **Training validation** runs on the device from the master weights in place, in a fixed share of device memory or a pinned number of simultaneous validation sequences. The workspace is reserved before training.
   - **Packed dialogue rows.** A registered packed sampler can combine independent assistant-target windows in one physical sequence, resetting relative positions and masking every preceding segment. No seam or padding contributes a target. The mixed engine stages these explicit slots and uses the existing attention-hole kernels, including support for an entirely masked prefix tile. CPU equivalence, GPU oracle and resume tests passed. A full 125,184,000-parameter shape `gpu-check --packed-targets --validation-sequences 1` on the source in `2f5a374` measured gradient relative L2 error 0.007666 (worst tensor 0.009277), relative NLL difference 6.02e-7, repeated gradients bitwise identical and all nine greedy comparisons identical. All five joint configurations produced finite validation scores after graph execution.

     | Physical batch | Pinned micro-batch | Physical positions/s | Supervised positions/s |
     |---:|---:|---:|---:|
     | 1 | 1 | 25,132 | 12,517 |
     | 2 | 2 | 22,418 | 11,165 |
     | 4 | 2 | 33,578 | 16,724 |
     | 8 | 2 | 30,807 | 15,343 |
     | 16 | 2 | 30,570 | 15,225 |

     These are generated-target engineering measurements with three warm-up and ten timed graph updates per configuration, a pinned one-sequence validation workspace and joint validation after the updates. Corpus accounting shows a 67.18% reduction in physical positions for one complete coverage of the dialogue window set. Real throughput, training and independent capability remain to be measured in a separately authorized dialogue experiment.

   - **Recorded algorithm compatibility.** The later fixed-table dialogue preflight found distinct opaque cuBLASLt descriptors for the same fused QKV bias product across handles. Comparing their complete bytes only with the current heuristic shortlist caused unnecessary remeasurement and refused the frozen table. A recorded descriptor absent from that shortlist is now checked with [`cublasLtMatmulAlgoCheck`](https://docs.nvidia.com/cuda/archive/13.2.1/cublas/index.html#cublasltmatmulalgocheck), the available workspace and the documented A/B/C/D alignment requirements. The engine reuses a supported measured descriptor and reports the product identity if a new measurement would require modifying a read-only table. A native QKV product regression test reopens three independent read-only copies of a measured table, verifies bitwise-identical outputs and unchanged table bytes. Existing registered experiment binaries remain preserved.
   - **The independent evaluator.** A protocol may declare `scoring: cuda`. Protocols declared before this, such as R1, score on the CPU as registered.
   - **Measured privately:** on the R1 model, scoring is about 50 times faster and greedy decoding several hundred times faster than the CPU scorer.
6. **Measure, then replace: done.**
   - Throughput was measured against the device's peak and recorded privately. The first measurement found that the products' algorithms were ranked poorly, which led to the measured algorithms of step 1.
   - `train` and `gpu-check` (format 4) run the maximal engine, and the FP32 engine was deleted (above).
   - **Measured privately:** on the G1 model shape, training throughput is about four times the FP32 engine's, and batches of 1,024 sequences fit where the FP32 engine ran out of memory.

Multiple GPUs come after this: data-parallel and then tensor-parallel training with a deterministic collective order, when more than one device is available.
