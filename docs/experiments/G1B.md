# G1b pre-registration: g1b-prereg-1 (scaled model, least-significant-digit-first addition)

Registered 2026-12-17 after G1 (EXPERIMENTS.md E002) and before any G1b data was generated, any G1b model was trained or any G1b exam item was scored. Amendments are logged at the end with their reason.

## Why
G1 accepted H1 (language) and H2 (agreement) and rejected H3 (reasoning) on one family: multi-digit addition stayed at the majority baseline (0.1–0.4% exact match). In G1 the answer is written most-significant digit first, so the model must emit the leading digit before any carry is computed. The registered G1 model also used only 0.24 GB of GPU memory. G1b changes three things together and tests whether the H3 failure disappears:
1. Addition answers are written least-significant digit first (`add:73+63=` → `631`), so each output digit depends only on digits already produced and on the operands.
2. The model is scaled to the GPU memory free for training: 10.8M parameters (12.8× G1), batch 128 sequences of 128 tokens, the largest batch that fits next to the GPU's other users.
3. The data grows: 60 MB of English (10×) and 200,000 training examples per reasoning family (6.7×), with fresh private seeds.

The three changes are made together. G1b can show whether the combination learns addition; it cannot attribute an effect to one change. Attribution needs a later ablation.

## Data (`noetaryn-learn generate`, generator noetaryn-synth/1)
- `english_train_bytes` 60,000,000; `english_valid_documents` 300; `english_test_documents` 1,000.
- `reasoning_train_per_family` 200,000; `reasoning_test_per_family` 1,000; `reasoning_ood_per_family` 500.
- `agreement_pairs_per_condition` 1,000; `add_answer_lsd_first` true.
- New random 63-bit seeds for train, valid, test and control, kept in the private workspace (`restricted/g1b/seeds.json`). The split audit must report zero collisions.

## Model and training (`tools/experiments/g1b/protocol.sh`)
- Decoder-only transformer: context 128, width 384, 6 layers, 6 heads, MLP 1,536, byte tokenizer, tied embeddings (10.8M parameters).
- AdamW: β (0.9, 0.95), weight decay 0.1 on matrices and embeddings, gradient clipping 1.0, peak learning rate 6e-4, 500 warmup steps, cosine decay to 6e-5.
- 8,000 steps of 128 sequences: 131M tokens per run.
- Seeds 1, 2 and 3, plus the label-shuffled control (seed 1).
- CUDA backend (docs/architecture/ACCELERATION.md). Validation every 1,000 steps; checkpoints every 1,000 steps.

## Hypotheses and decision rules
These are the G1 rules (docs/experiments/G1.md), applied mechanically by `noetaryn-learn verdict` to the G1b runs and baselines:
- **H1**: every seed has lower English test bits per byte than the better n-gram baseline (orders 3 and 6).
- **H2**: on each attractor condition, at least 2 of 3 seeds have a Wilson 95% lower bound above the order-6 n-gram's upper bound.
- **H3**: on each reasoning family (reverse, add, chain), at least 2 of 3 seeds have an IID Wilson 95% lower bound above the upper bounds of both the majority baseline and the shuffled control. The `add` family is the question G1b exists to answer.
- **Control validity**: the shuffled control exceeds the majority baseline by at most 5 percentage points on every family; otherwise no hypothesis is accepted.
- **Exploratory**: OOD reasoning (4-digit addition, 4-hop chains, longer reversals). Results are compared with G1 descriptively only, because the test sets differ.

## Resources
- At most 6 hours of wall time for the whole protocol; peak host RSS at most 8 GiB per process.
- GPU memory is limited to what is free next to the GPU's other users.
- Reported per run: wall time, tokens/s, GPU engine memory, peak RSS, approximate training FLOPs, backend and cuBLAS version.

## Reporting
As G1: private raw reports, data and checkpoints (ADR-017); public protocol, code, aggregated metrics with intervals, resource use, failures and limitations; lineage in the catalog (`tools/experiments/g1/publish.sh PRIVATE_ROOT g1b g1b-prereg-1`). The evaluation is candidate-side.

## Amendments
1. 2026-12-17, before any exam scoring. The first execution started with NVIDIA's cuBLAS 12.8.4 release found through `LD_LIBRARY_PATH`. At step 1,200 of seed 1 the owner installed the system cuBLAS 13.2.1 package. The run was stopped and kept privately as aborted, `gpu-check` passed on cuBLAS 13.2.1 (docs/architecture/ACCELERATION.md), and the protocol restarted from step 0 on cuBLAS 13.2.1. No hypothesis, model, data or decision rule changed.
