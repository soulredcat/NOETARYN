# GPU training backend

Owner directive: maximize the hardware for speed and capability, never ship temporary code, and delete a slower path once a faster one is validated (ADR-016, ADR-019, ADR-022). `noetaryn-learn` trains on the GPU only. The CPU training backend was removed after the GPU backend passed validation and measured about 25 times faster. Machine specifications stay private (ADR-020).

## Design (`crates/noetaryn-learn/src/gpu.rs`)
- **Same model and optimizer.** Embedding, pre-LayerNorm attention and MLP blocks, tied output head, cross-entropy and AdamW with global-norm clipping, all computed for the whole batch on the device. Parameters, gradients, AdamW moments and every saved activation stay resident on the GPU. The host transfers only the token windows in and the per-token losses and gradient-norm partials out. It reads parameters back only for validation scoring and checkpoints.
- **Mature components.** `cudarc` 0.19 provides the CUDA driver, NVRTC and cuBLAS bindings. The libraries are loaded at run time. Dense products, including the batched per-head attention products, are cuBLAS strided-batched SGEMM in the default math mode: FP32 without TF32 conversion. The 18 remaining kernels (LayerNorm, softmax, GELU, head split and merge, cross-entropy, embedding gradients, AdamW) are CUDA C compiled for the device's compute capability at start-up.
- **Deterministic.** One stream, no floating-point atomics, and every reduction in a fixed order:
  - power-of-two block trees inside rows;
  - ordered partial sums across row chunks;
  - a host-built, position-ordered token index for the embedding gradient (O(N·d), independent of vocabulary size);
  - f64 partials for the gradient norm.

  Two runs on the same device, driver and library versions are bitwise identical, including across checkpoint resume. Each run records `backend` and `cublas_version`.
- **Verified against an oracle.** `src/reference.rs` holds the sequential CPU implementation of the gradient (the hand-derived backward pass, itself checked against finite differences) and of AdamW. It is used only by the tests and by `noetaryn-learn gpu-check`.

## Validation and measurements (`gpu-check`, registered G1 model, 842,624 parameters)

**Correctness and determinism**

| Check | Result |
|---|---|
| Batch-gradient relative L2 error vs oracle (batch 32) | 1.5e-6 (worst tensor 1.9e-6) |
| Batch NLL relative difference | 4.1e-9 |
| Parameters after 20 AdamW steps, relative L2 difference | 6.7e-7 |
| Repeated gradient on identical input | bitwise identical |
| Resume from checkpoint vs uninterrupted run (unit test) | bitwise identical |

**Throughput and memory** (cuBLAS 12.8.4)

| Batch (sequences of 128) | Training tokens/s | Step time | Engine device memory |
|---|---|---|---|
| 32 | 582,000 | 7.0 ms | 0.24 GB |
| 64 | 636,000 | 12.9 ms | 0.47 GB |
| 128 | 546,000 | 30.0 ms | 0.92 GB |
| 256 | 582,000 | 56.3 ms | 1.82 GB |
| 512 | 575,000 | 113.9 ms | 3.62 GB |

- The removed CPU trainer reached 22,900 tokens/s on the same comparison (all CPU threads, generic build) and 30,500 tokens/s in the native build used for the first G1 runs.
- Batch 1,024 did not fit in the device memory that was free at the time.
- Throughput is flat from batch 32 to 512. At this model size the step is bound by memory traffic: the materialized T×T attention matrices and separate elementwise kernels dominate. Raw GEMM throughput is not the limit.

## Requirements to run
- CUDA driver, NVRTC and cuBLAS, with their directories on `LD_LIBRARY_PATH`.
- NVRTC 13.1 is installed in the CUDA 13.1 toolkit directory.
- The system-wide cuBLAS package `libcublas-13-1` is installed by the owner (`sudo apt install libcublas-13-1`, which needs the owner's password).
- Until that package is installed, the validation above and G1 ran with NVIDIA's cuBLAS 12.8.4 release already present on the machine. The code is the same for both versions; only the library search path differs.
- Without the libraries, training stops at start-up with a message naming the missing library.

## Next steps
The aim of each step is more throughput or capability. Each is validated against the oracle and measured before it replaces the path it supersedes.
1. **Fused attention.** A flash-style kernel that keeps scores in on-chip memory, never materializing the T×T matrices. Removes the dominant memory traffic and lets context length grow.
2. **Epilogue fusion.** Bias, GELU and residual additions are applied in the GEMM epilogue (cuBLASLt), and LayerNorm is fused with the residual. This cuts kernel count and memory passes.
3. **Tensor-core precision.** BF16 operands with FP32 accumulation and FP32 master weights. Adopted after its effect on the G1 metrics is measured against the FP32 path.
4. **GPU evaluation.** A batched forward-only and greedy-decoding scorer on the device, replacing the CPU scorer used for validation and exams once it agrees with it.
5. **Multiple GPUs.** Data-parallel and then tensor-parallel training with deterministic collective order (NCCL), when more than one device is available.
