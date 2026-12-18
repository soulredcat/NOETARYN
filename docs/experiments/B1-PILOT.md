# B1 pipeline pilot — pre-registration

Registered 2026-12-18 UTC, after corpus admission, independent hold-out, tokenizer fitting and tokenization, and before pilot training. The owner explicitly authorized a local pilot of at most 100 million training positions and two hours of GPU runtime. The private plan's SHA-256 is `bf56dace873d1fc7787cb07138a8cc4f15b4220747977a7056e8b853dbcf5ddc`. It fixes the corpus, tokenizer, token manifest, signed pool-check log, initialization seed, training binary and engine-check identities.

## Purpose and decision

The single-seed pilot exercises the complete B1 training pipeline and checkpoint format on natural-language tokens. ADR-028 permits one seed for this engineering purpose. A later capability or architectural research experiment requires its own pre-registration and independent evaluation.

The pipeline passes if the run finishes all registered steps within the approved budget, logged losses and validation metrics are finite, the final version-3 checkpoint binds exactly the registered token manifest and tokenizer, and the frozen checkpoint loads through `noetaryn chat`. Training loss and validation bits per byte at each recorded point are reported. The first scheduled validation and final validation are compared as an exploratory learning diagnostic. The independent hold-out remains reserved under the evaluator's custody.

## Immutable inputs

- The admitted B1 unsplit pool contains 6,366,773 documents. The evaluator drew 6,336 articles and 2,103 dialogues in its separate account, then signed clean exclusion for the remaining 6,358,334 documents. The two receipts verify against the published evaluator key.
- The tokenizer has 32,768 entries and was fitted on a private seeded 1% sample of the screened training pool (63,632 documents, 221,713,190 bytes). The admitted token manifest contains 5,599,914,214 tokens, including document and role markers, in 2,862 shards.
- Internal validation uses the existing SHA-256 document split at 1,000 per million; it is fixed by the token manifest and independent of the initialization seed. The private plan records the exact immutable identities.
- The pilot starts with NOETARYN's random initialization and the established Transformer, including shared trace step positions. The model and training binary are from the project's own code.

## Shape and training schedule

| Parameter | Value |
|---|---:|
| Vocabulary | 32,768 |
| Context | 1,024 |
| Width | 512 |
| Layers | 4 |
| Attention heads | 8 |
| Feed-forward width | 2,048 |
| Parameters | 29,912,064 |
| Batch and pinned micro-batch | 4 sequences |
| Registered steps | 24,414 |
| Positions per step | 4,096 |
| Maximum training positions | 99,999,744 |
| Initial/peak learning rate | 0.0003 |
| Final learning rate | 0.00003 |
| Warm-up steps | 1,000 |
| AdamW beta1 / beta2 | 0.9 / 0.95 |
| AdamW epsilon | 1e-8 |
| Weight decay | 0.1 |
| Gradient clip | 1.0 |
| Step log interval | 250 |
| Validation interval | 5,000 |
| Checkpoint interval | 2,500 |

The schedule uses the existing linear warm-up and cosine decay, with a conservative learning rate for this larger corpus run. The step count is the largest whole number of batches below the approved position budget. The pilot uses one fixed private initialization seed. Validation and checkpointing also occur at the final step.

## Engine and budget

The clean build from `ce6755d` is pinned privately. Before registration, `gpu-check` on the exact model shape tested the unmasked and assistant-target paths against the CPU oracle, with one trajectory step each. Unmasked and masked gradient relative L2 errors were 0.00656 and 0.00645; relative NLL differences were 2.53e-6 and 1.72e-5. Repeat gradients were bitwise identical and all nine greedy comparisons agreed in both checks. The maximum relative difference in GPU/CPU document scoring was 2.02e-7. In a sweep of batch sizes, batch four achieved 128,698 unmasked positions/s and 132,133 masked positions/s. A measured dense BF16 cuBLASLt GEMM reference on the same device and the full ratio measurements stay private. Batch four is the fastest measured unmasked configuration and has ample memory margin for the pilot.

The runner fixes a two-hour wall-time deadline starting immediately before training, including run setup, checkpoints and validation. An interruption may resume from the last atomic checkpoint only within the same deadline and configuration. The final checkpoint, summary, logs, source revision and exact plan are retained in the private CAS/catalog lineage. An exhausted deadline or failed criterion is recorded as such.
