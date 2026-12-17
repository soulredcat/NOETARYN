# Hardware utilization policy

Maximize useful throughput on available, explicitly allocated hardware. Inventory is observation, not permission. Human operator approves job CPU set, RAM, accelerator IDs, VRAM, wall time, disk quota, energy and concurrent jobs. Scheduler enforces those limits independently of model output. Existing jobs and other projects must not be interrupted. No root, overclocking, firmware/driver changes, remote discovery or resource acquisition by the model.

## Inventory and benchmark
Run `python3 tools/hardware_inventory.py --out artifacts/hardware.json` on the intended host. It reports CPU affinity, host RAM, cgroup v2 limits if exposed, local filesystem capacity and optional nvidia-smi GPU details. It does not measure sustained compute, interconnect, NUMA topology or power. Validate GPU visibility and scheduler allocations separately. Record CPU ISA, NUMA placement, RAM bandwidth, GPU topology/driver/runtime versions, storage sequential/random throughput on an approved scratch path, and network bandwidth only between approved nodes. Never infer cluster topology from GPU count. Inventory output is private.

## Optimization design
| Resource | Engineering approach |
|---|---|
| CPU | Rust release builds; bounded worker pool matched to CPU affinity; parallel parsing/hashing and SIMD after profiling; NUMA-aware placement if beneficial |
| RAM | bounded queues, reusable buffers, streaming, mmap and cache budgets; reserve OS and other workload headroom |
| GPU | native optimized kernels, measured precision support, pinned staging and overlap where beneficial; tune batch, sequence length and accumulation to avoid OOM |
| Multi-GPU | benchmark interconnect; human-managed DDP/FSDP or other sharding only when justified by measured scaling; topology-aware rank placement |
| Storage | avoid unnecessary copies, batch sequential writes, prefetch token shards, async checkpoint I/O with durability barriers |
| Network | use approved topology and benchmark collectives; no unapproved remote nodes |
| Power/thermal | observe temperature, throttling and energy; follow vendor/owner limits; avoid maximizing utilization at the cost of reliability |

Optimize tokens/s, samples/s, bytes/s and completed validated work per allocated GPU-hour, not raw utilization alone. Report p50/p95 step time, data wait, CPU usage, RSS, GPU allocated/reserved memory, disk latency, checkpoint time and recovery. Compare compute-matched alternatives with correctness gates. Saturate the approved allocation only if throughput improves without OOM, throttling, starvation or degradation. Record metrics, not guessed throughput. No autonomous scaling or scheduler submission by the candidate. Raspberry Pi and Jetson are optional experiments, not capability limits.

## Progress gates
CPU-only correctness and deterministic tests first; approved local CPU/storage benchmarks next; approved GPU benchmark next; only then approved multi-GPU benchmarks. Missing hardware, drivers or authorization are blockers, not permission to substitute fake results. Use resource envelopes from OWNER_INPUTS; null never means unlimited.
