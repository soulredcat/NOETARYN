# SCHEDULE-1 pre-registration: warmup-stable-decay against cosine, and decay-phase data by small anneals

Written 2027-01-02, before any run of either part. Its commit is the registration: the arms, seeds, budgets, margins and decision rules below cannot change after any of its runs has started. A change before then is a new commit of this document, and its history shows it.

## Why

Backbone training decays its learning rate by a cosine whose length is fixed in advance, so every step's rate depends on the planned total. The staged rounds the owner asked for (t-staged-rounds) continue training from the last stable checkpoint and evaluate each round after a short decay. That needs a schedule whose stable steps do not depend on the total: warmup-stable-decay (WSD) holds the peak rate after warmup and spends only its last steps in a cooldown (MiniCPM, arXiv:2404.06395). A decay branched from a stable checkpoint is then exactly the run planned with the branch's length; the tests of `backbone-train --branch-from` check this byte for byte.

What the literature found, and what this comparison takes from it:
- **Cooldown shape.** Hägele et al. (arXiv:2405.18392) found `1 - sqrt` better than a linear cooldown, with benefits that plateau at a cooldown of about 20% of training, where WSD matches cosine.
- **Decay to zero.** Bergsma et al. (arXiv:2502.15938) found a linear decay to zero better than a cosine to 10% of the peak, the more so the more tokens per parameter. Both arms here therefore decay to zero, so the comparison is of shape alone.
- **Decay-phase data.** Llama 3 (arXiv:2407.21783, section 3.1.3) judges a dataset by annealing a half-trained model on a mix of 30% new data and 70% of the default mix, and OLMo 2 (arXiv:2501.00656) chooses its mid-training mix by such micro-anneals. MiniCPM mixes high-quality data into its decay. Part 2 registers NOE's version of this.

## Part 1: the schedule

### Question
At matched tokens and compute, is a run under WSD with a `1 - sqrt` cooldown over its last 20% of steps no worse than the same run under a cosine to zero?

### Arms
| Arm | Schedule |
|---|---|
| `cosine` | warmup over 94 steps, then a cosine to zero at step 1,500 |
| `wsd` | warmup over 94 steps, the peak rate held to step 1,200, then `1 - sqrt` to zero over 300 steps |

Everything else is shared and pairs the runs by seed: the same seed gives the same initialization and data order in both arms, so the only difference between the two runs of a seed is the rate after step 94.

### Model, data and training
- **Shape.** R5's backbone, the shape of the conditioning study and the BF16 studies: tokenizer v1 bytes (vocabulary 257), context 128, d = 384, stacks `G | GGGA | G`, Gated DeltaNet-2 with 6 heads of 64 × 64 state and 4 convolution taps, gated grouped-query attention with 6 query and 2 key/value heads of 64, adaptive SwiGLU of width 608, one outer step, halting at 0.5, isolated trace steps.
- **Data.** The conditioning study's dataset, generated from R4's configuration with private seeds; its validation split is the same for every run.
- **Training.** 1,500 steps of 128 sequences in micro-batches of 32, peak rate 2.4e-3 (the pilot's, ADR-028), `min_lr` 0, the R5 optimizer and objective, FP32 products, evaluation every 500 steps.
- **Seeds.** 17 to 26, ten seeds not used by any earlier run of this shape.

### Metric and decision rules
- **Metric.** Final validation bits per byte at step 1,500. For each seed s, d_s = `wsd` minus `cosine`; positive means WSD is worse.
- **Margin.** 0.000618 bits per byte, one seed-to-seed standard deviation of the final validation bits per byte of FP32 runs at this shape (the BF16 pilot's FP32 seeds 1 to 3), the margin the second BF16 study registered too.
- **W1 (non-inferiority, primary).** The one-sided 99% upper bound of the mean of d, mean + 2.821 × sd / √10, is below the margin.
- **W2 (superiority, tested only when W1 holds).** The same bound is below zero. Testing W2 only after W1 keeps the chance of a false finding at 0.01 for both.
- **Validity.** If either fails, no rule is accepted.
  - **V1.** Every run finishes 1,500 steps with the same token count.
  - **V2.** The two runs of a seed log the same training loss at steps 0 and 50, inside the shared warmup.

### Outcome
- **If the comparison is valid and W1 holds,** WSD with a `1 - sqrt` cooldown over 20% of steps becomes the default schedule of backbone training, recorded as a decision with this comparison as its evidence, and staged rounds branch their decays from stable checkpoints.
- **Otherwise the cosine stays the default,** and the rounds of t-staged-rounds need a new design, registered before their runs.

**Power.** At the standard deviation of the paired differences seen in the BF16 studies (0.00023), a true difference of zero passes W1 with a chance near 1, and still above 0.9 at one and a half times that deviation. Schedules may differ more between seeds than precisions do; a failure of W1 then says that ten seeds could not show WSD to be within the margin, not that it is worse.

**Exploratory, reported without decision:** every run's validation curve, the loss drop during the cooldown, and time and memory of the job.

## Part 2: decay-phase data

### Question
Which branches of the knowledge tree improve the model when they are weighted up during the decay?

### Procedure
Part 2 runs on the rebuilt corpus, after Part 1 has made WSD the default and after a base or pilot run has a stable checkpoint under it.
1. **Stable checkpoint.** A checkpoint of that run in its stable phase, at least half-way through its planned stable steps, as Llama 3 anneals a half-trained model.
2. **Control anneal.** A decay of D steps branched from it on the run's own mixture, D = 10% of the steps already trained, rounded down to a whole evaluation interval.
3. **Candidate anneals.** For each candidate branch c, the same decay from the same checkpoint with 30% of every batch's windows from c and 70% from the run's own mixture.
4. **Seeds.** Three decay seeds, 1 to 3, for the control and for each candidate. The seed sets the window draws of the decay; the checkpoint is shared.
5. **Scoring.** `validate-corpus` scores every final checkpoint on the hold-out manifest that `noetaryn-eval holdout` drew before the training pool was built, whole and per branch.

### Decision rules
- **"Beats."** As MIXTURE-1: A beats B when the worst of A's three seeds is better than the best of B's three seeds, a chance of 1/20 = 0.05 if they do not differ.
- **A1.** The candidate anneal beats the control anneal on the whole hold-out.
- **K (retention).** For every branch with at least 200 hold-out documents, the candidate's mean over seeds is at most the control's mean plus the range of the control's seeds on that branch.
- **Validity.** Every anneal finishes its D steps with the same token count, and the control's whole hold-out bits per byte is below the stable checkpoint's.

### Outcome
- **The decay-phase mix** of the next training stage weights up, at 30% in total shared equally, the candidates for which A1 and K hold. Without any, the decay keeps the run's own mixture.
- **The mix binds** the admission policy, the tree and the checkpoint it was measured on; a new corpus or policy needs new anneals.
- **The expected false adoptions** are 5% of the candidates tried, and every candidate tried is reported.

### How its anneals are configured
Every anneal is `--branch-from` the stable checkpoint with `--decay-steps D` and a `--mixture` file under the `weighted` rule (docs/architecture/DATA.md, "The branch mixture of training"), with the cut of the stable run. Let w be the stable run's shares at the checkpoint: the next shares of its last `mixture` event, or token shares if it sampled one stream.
- **The control anneal** gives every branch its share w.
- **The candidate anneal of c** gives c the share 0.3 + 0.7·w_c and every other branch 0.7 times its share in w. When w is the token shares, the one share of c is enough, because the weighted rule spreads the rest by tokens.
- **The shares stay fixed** in the control as in the candidates, even when the stable run adapts its shares, so a candidate differs from the control only by c's 30%.
- **Each anneal carries the stable run's exposure ledger**, so the epoch caps count the passes already made. An anneal whose `mixture` events show c below its share was capped, and it fails the validity rule.

## Resources
- **Part 1.** Twenty runs of 24.6 million tokens. A run at this shape took about 14 minutes in the BF16 studies, so about five hours of one GPU. They start after the second BF16 study has freed the GPU and the owner's GPU time is given.
- **Part 2.** One control and one anneal per candidate, three seeds each, of 10% of the stable run's steps. Its GPU time is given with the stable run's.

## Reporting
- **Public:** this document, the configurations, every run's final metrics and the verdicts, failures and limitations.
- **Private:** data, checkpoints and the hardware measurements (rule-no-private, rule-no-hardware).

## Procedure
1. Part 1's twenty runs train from configurations that differ only in `schedule`.
2. A CodingFlowNode gate applies Part 1's rules with `python3 -I tools/experiments/training/schedule.py part1 SCORES.json`, so only its run counts (dec-cfn-gates).
3. Part 2 runs when its conditions hold, and the same gate applies its rules with `schedule.py part2 SCORES.json`. The script holds both parts' rules in code, fixed with this registration and tested on generated scores (tests/test_training_verdict.py).

## Limitations
- **One small scale and synthetic data for Part 1.** The schedule is compared at R5's shape on R4's generated text. The base pilot (t-pilot) repeats the comparison as an arm on the rebuilt corpus before base training relies on it.
- **A fixed cooldown fraction.** 20% is the literature's plateau, not a value measured here. Shorter decays for evaluation inside rounds are a question of their own.
- **Bits per byte is not usefulness.** The chat's acceptance (t-acceptance) judges that later.
