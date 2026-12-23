# B1 base model — pre-registration

Registered 2026-12-19 UTC after E009 and the base-shape engineering checks, before any training on the base experiment. The owner authorized one local 125,184,000-parameter base with context 1,024, about 2.504 billion training positions and a maximum of 48 hours of GPU runtime. The private plan SHA-256 is `7c889cbae35cc6c836d466a0eba910585e9932430e9e54e7c6e7fd519b50a1fd`. It binds the private initialization seed, corpus and tokenizer manifests, independent exclusion receipts, exact training binary from `51493ed`, cuBLASLt algorithm table, supervisor sources, measurements and limits.

## Hypothesis and decision

Training from random initialization at the registered scale should lower bits per byte on the fixed internal validation set, relative to both the first scheduled validation measurement and the E009 pilot's final 1.4588756865316643 bits per byte. The comparisons share a tokenizer, document split and corpus. This is a single-seed baseline measurement under ADR-028. Report the complete learning curve, training loss, position throughput, elapsed time, resource measurements and any interruptions. The pipeline completion criterion is the exact registered schedule with finite metrics and a fully verified final checkpoint within budget; report the learning hypothesis separately, including a negative result.

B1's actual conversation evaluation is reserved for the independent evaluator. The held-out documents, exam questions, seeds and scoring remain under its separate custody. Neither internal validation nor training completion establishes conversational qualification or generalization on the independent exam.

## Fixed inputs

The admitted token manifest has 5,599,914,214 tokens in 2,862 shards and a vocabulary of 32,768, fitted on the screened pool. The installed evaluator signed clean exact and near-duplicate exclusion of 6,336 articles and 2,103 dialogues from the 6,358,334 training-pool documents. Before training, the supervisor verifies the signed log, live catalog admission and the token corpus and tokenizer manifests' lineage to that screened pool. A full catalog integrity scan before registration checked 9,341 objects and 94,429,028,442 logical bytes with zero missing, corrupt or size-mismatched objects.

The internal validation set uses the same fixed SHA-256 document split at 1,000 per million as E009, independent of the initialization seed. Training reads verified token-shard mappings and samples windows using the saved sampler state. The model uses NOETARYN's established shared-step Transformer, random initialization, BF16 tensor-core training with FP32 accumulation and master weights, fused causal attention, graph-captured steps and FP32 GPU validation.

## Schedule

| Setting | Value |
|---|---:|
| Vocabulary | 32,768 |
| Context | 1,024 |
| Width | 768 |
| Layers | 14 |
| Attention heads | 12 |
| Feed-forward width | 3,072 |
| Parameters | 125,184,000 |
| Batch sequences | 16 |
| Pinned micro-batch | 1 sequence |
| Pinned simultaneous validation sequences | 1 |
| Steps | 152,812 |
| Positions per step | 16,384 |
| Training positions | 2,503,671,808 |
| Peak learning rate | 0.0003 |
| Final learning rate | 0.00003 |
| Warm-up steps | 3,000 |
| AdamW beta1 / beta2 | 0.9 / 0.95 |
| AdamW epsilon | 1e-8 |
| Weight decay | 0.1 |
| Gradient clip | 1.0 |
| Step log interval | 250 |
| Validation interval | 10,000 |
| Checkpoint interval | 2,500 |

The existing linear warm-up and cosine schedule spans every registered step. Validation and checkpointing occur at the final step as well. The number of positions is the largest whole batch count at or below twenty times the parameter count. Batch gradients accumulate in the fixed micro-batch order; the optimizer updates once per batch.

## Engine measurements and resource plan

The exact shape passed the unmasked and assistant-target numerical checks against the CPU oracle from `ce6755d`: gradient relative L2 errors of 0.007393 and 0.007441, respectively, repeated gradients bitwise identical, and all nine greedy comparisons identical in each check. The training-only micro-batch-two sweep reached 28,550 positions/s at batch sixteen. Subsequent joint pre-flight checks found that this workspace and simultaneous validation exceed the available memory on the shared device. A smaller pinned validation workspace and micro-batch one succeeded on the full shape with generated inputs, including graph capture, thirteen training updates and GPU document scoring. Under the private pinned algorithm table, the ten timed updates measured 22,379 positions/s, and repeating the joint diagnostic with the same generated input produced the same finite validation value. All raw measurements, failed allocations and comparison against the device's dense GEMM peak remain private. The simultaneous configuration fixes the fastest measured feasible training micro-batch for the available memory; it reserves validation before training and keeps the algorithm table read-only. The measured training time for the planned positions is about 31 hours before validation, checkpointing and setup.

The 48-hour deadline covers the wall time from supervisor start, including setup, capacity waits, checkpoints, validation, interruptions and recovery. The supervisor waits for the registered device-memory margin, permits at most four attempts (one initial attempt plus three recoveries), and restores the same model, optimizer, sampler, schedule and inputs from the last verified atomic checkpoint. An interruption before the first checkpoint may replay from the registered seed. All completed log records are preserved. A checkpoint replaced before its receipt was logged must pass native tensor and configuration verification before recovery. A failed allocation before the run record may be retried only with the unchanged plan; a training-time failure, invalid metric, integrity failure or exhausted deadline is recorded as a terminal stop. The supervisor checks GPU recovery and hardware thermal/power-brake flags and the hardware's reported operating temperature limit, reserves host memory and disk space, and records process VRAM, RAM, temperature, power, utilization, CPU time and free resources every ten seconds. Hardware-specific limits and raw telemetry are private. A finite local user service runs the job with automatic recovery and a hard runtime limit. It does not authorize any further training or resource changes.

Final weights, optimizer state, token data, raw logs, private plan, trained checkpoint and lineage are retained locally. Public results report measured outcomes, deviations and limitations under the repository's publication policy.
