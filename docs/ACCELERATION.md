# Accelerator backend plan

Owner directive: use the available hardware to the maximum (ADR-016, ADR-019). G1 runs on the CPU reference backend (all cores, deterministic, about 30,000 training tokens per second for the 0.84M-parameter model). The development machine also has a GPU that is mostly idle. Larger models need it, so the next engineering step is an accelerator backend for the same model and trainer. Machine specifications stay private (ADR-020).

## Requirements
1. **Same model, same results contract.** The GPU backend implements the existing `noetaryn-learn` model (embedding, pre-LayerNorm attention and MLP blocks, tied output head) and the AdamW step. It passes the same finite-difference gradient check. On identical inputs its loss and gradients agree with the CPU reference within a documented tolerance (relative error ≤ 1e-4 in f32). A run records which backend produced it.
2. **Deterministic.** No floating-point atomics in reductions: every reduction has a fixed order, so a seed, configuration and build reproduce bit-identical parameters, the same property the CPU trainer has.
3. **Mature components.** The `cudarc` crate (already in the local cargo cache) provides safe Rust bindings to the CUDA driver, NVRTC runtime compilation and cuBLAS. Dense matrix products go through cuBLAS GEMM, with a deterministic algorithm and no tensor-core reduced precision until its accuracy is measured. Elementwise, softmax, LayerNorm, attention and optimizer kernels are small CUDA C kernels compiled at start-up with NVRTC.
4. **Shares the GPU politely.** Other programs use the same GPU. The backend reserves a configured memory budget, fails cleanly on out-of-memory instead of degrading other workloads, and reports allocated and peak device memory.
5. **Measured, not assumed.** Report tokens/s, step-time p50/p95, host-to-device transfer time, device memory and CPU utilization against the CPU backend on the same configuration. Keep the faster backend as the default only when it wins on these measurements.

## Prerequisite
The CUDA runtime compiler (NVRTC) is installed. The cuBLAS library is not installed system-wide. The owner installs the distribution package `libcublas-13-1` (`sudo apt install libcublas-13-1`, which needs the owner's password). The backend loads it dynamically and refuses to start without it, with a clear message.

## Order of work
1. Device buffers, NVRTC kernel compilation and a cuBLAS handle; forward pass only, compared with the CPU reference.
2. Backward pass and AdamW on device; gradient check; bitwise determinism test across two runs.
3. Throughput and memory measurement against the CPU backend; adopt the winner per configuration.
4. Mixed precision (bf16 storage with f32 accumulation) only after measuring its effect on G1 metrics.
5. Multi-GPU data parallelism only when more than one device is allocated and measured scaling justifies it (docs/HARDWARE.md).
