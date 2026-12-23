# B1 packed dialogue tuning — pre-registration

Registered 2026-12-21 UTC after E010 and the full-shape packed engine checks, before any actual dialogue weight update. The owner authorized one local dialogue-tuning run from the completed 125,184,000-parameter B1 base, context 1,024, 15,447 steps, about 63.27 million physical training positions, and at most 7,200 seconds of GPU runtime. The private plan SHA-256 is `bf3fb8a2d4ae44ca80d0e286db0be46fb3b8ee23f25b2ae9de25a709b300b672`. It binds the exact parent checkpoint and catalog manifest, private sampler seed, corpus, binary from `630f5b7`, immutable algorithm table, source and validation receipts, bounded supervisor and decision rules.

## Hypotheses and pipeline criteria

The tuned checkpoint should lower assistant-answer bits per byte relative to the frozen base on the fixed internal dialogue validation split. The base's read-only FP32 CUDA score is 1.0307365229205654 bits per assistant byte over 34 documents and 42,662 assistant text bytes. The split is small, so it is a learning diagnostic. Also score the frozen tuned checkpoint on the full, original internal general validation split of 6,418 documents and 23,279,167 text bytes, relative to the base's 0.9703196667929854 bits per byte. Report any regression and the complete metrics; neither split determines independent qualification.

Pipeline completion requires the exact registered schedule, finite training and validation metrics, complete supervision counts, unchanged frozen parent, a fully verified final checkpoint and the resource budget. Report failures or deviations even if no final checkpoint is possible. One seed measures this specific baseline and tuning configuration; seed generalization and attribution to packing are outside the single comparison.

The later independent conversation protocol is named `b1`, with one frozen E010 base role at 152,812 steps and one dialogue role at 15,447 steps that binds the scored base. Both have the registered model shape and screened corpus. The examiner independently authors 20 factual, 20 format and 20 abstention questions, with at most 128 generated answer tokens. The evaluator seals the question identity and independently scores the previously held-out articles and dialogues and the three task families. The rules are fixed before training, with the owner's exam digest bound before any scoring.

| Rule | Independent criterion |
|---|---|
| H1 | Dialogue checkpoint assistant bits per byte improves by at least 0.01 relative to the base (`not_worse`, margin −0.01) |
| H2 | Dialogue factual accuracy Wilson 95% lower bound exceeds the base upper bound |
| H3 | Dialogue format accuracy Wilson 95% lower bound exceeds the base upper bound |
| H4 | Dialogue abstention accuracy Wilson 95% lower bound exceeds the base upper bound |
| K1 | Held-out article bits per byte is at most the base value plus 0.05 (validity gate) |

The independent evaluator decides these hypotheses; report all five measured outcomes even when H1–H4 are rejected or the validity gate fails. The fixed small task sets have limited statistical power and establish a baseline for future research, with no promotion or broad conversational qualification.

## Fixed inputs and training schedule

Use the completed E010 base weights unchanged as the initialization. Reset the AdamW moments and sampler for the new job. The base and dialogue checkpoints bind the same tokenizer v2 and corpus token manifest, originally admitted after the installed evaluator signed clean exact and near-duplicate exclusion of the blind hold-out. The owner's subsequent schema-3 catalog migration preserved all 99 prior manifests and publications and 9,360 objects; a schema-2 metadata snapshot was restored independently before migration and the post-migration integrity scan verified 95,937,057,703 logical bytes without error. The independent hold-out remains under its separate custody.

Train only on the dialogue shards of the pinned token manifest. Use assistant-answer and end-of-turn targets, with the original validation split of 1,000 per million, the independent relative positions and attention of `best_fit_v1` packed rows and a correctly masked seam and padding. The admitted training subset contains 39,428 conversations, 62,750 logical windows and 10,793,051 supervised positions in one coverage of the window set. Its 20,597 physical packed rows cost 21,091,328 positions. Sample packed rows uniformly with replacement from the registered seeded order. The schedule draws 61,788 rows, about three coverage equivalents; realized supervision is logged per step and counted once for each checkpointed update, including after recovery. The expected count is approximately 32.38 million targets.

| Setting | Value |
|---|---:|
| Parameters | 125,184,000 |
| Vocabulary | 32,768 |
| Context | 1,024 |
| Width / layers / heads / feed-forward width | 768 / 14 / 12 / 3,072 |
| Batch / micro-batch / validation sequences | 4 / 2 / 1 |
| Steps | 15,447 |
| Physical positions per step | 4,096 |
| Physical training positions | 63,270,912 |
| Peak learning rate | 0.00003 |
| Final learning rate | 0.000003 |
| Warm-up steps | 500 |
| AdamW beta1 / beta2 | 0.9 / 0.95 |
| AdamW epsilon | 1e-8 |
| Weight decay | 0.1 |
| Gradient clip | 1.0 |
| Step log interval | 1 |
| Validation / checkpoint interval | 1,000 / 1,000 |

The peak tuning learning rate equals the terminal base learning rate. Linear warm-up and cosine decay use the fixed full schedule. Validation and checkpointing also run at the final step. No further weight updates are authorized by this registration.

## Engine, limits and recovery

The maximal BF16/CUDA Graph engine and packed attention were validated against the CPU oracle and measured on the 125,184,000-parameter shape in `2f5a374`. Batch four, micro-batch two and one simultaneous validation sequence were the fastest measured joint configuration in that sweep. Two subsequent read-only-table preflight checks on the dialogue job's private cache refused a stored opaque cuBLASLt descriptor before any actual corpus training. The writable generated-input check succeeded, and revision `630f5b7` validated a stored descriptor through cuBLASLt's supported-operation, workspace and alignment checks. Native tests and the full workspace passed. The exact newly pinned binary, cache and joint configuration then completed the full-shape generated check with gradient relative L2 error 0.007666, repeated gradients bitwise identical, nine of nine greedy comparisons identical, and 26,589 physical and 13,243 supervised positions/s over ten timed graph updates after warm-up. The generated validation score is finite and equal to the warm-check value. This gives about 39.7 minutes of training computation before checkpoints and validation, inside the owner-approved two-hour wall-time bound. The engineering refusals and raw measurements remain private; they preceded registration and any actual dialogue training.

The supervisor rechecks the registered binary, algorithm table, checkpoint parent, catalog admission and signed exclusion receipts before each attempt. It permits one initial attempt and at most three recoveries using the same checkpointed optimizer, sampler, shape, tokenizer, corpus and schedule. It verifies every observed atomic checkpoint receipt and uses the native loader to check an unlogged replacement before recovery. It monitors resource limits and hardware stability every ten seconds, with a fixed absolute deadline. Thermal or power-brake flags, GPU recovery actions, integrity violations, nonfinite metrics and exhausted resource or time limits trigger a recorded safe stop. Startup capacity refusals and external interruptions may be recovered within the same bounds. A finite local user service enforces the runtime limit and prevents further attempts after a terminal result.

Preserve final weights, optimizer state, data, checkpoint identities, raw validation, telemetry and seeds privately. Report aggregate results, the complete internal validation curve, general retention, actual target count, throughput, peak VRAM and RAM, resource measurements, interruptions, limitations and independent verdict when available. Publish the private experiment under the admitted token manifest and frozen base checkpoint manifest, with its child checkpoint and internal evaluation lineage. Public source and reports follow the repository publication policy.
