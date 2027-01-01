# TIERS-1 pre-registration: training on the top quality tiers only

Written 2027-01-02, before the rebuilt corpus exists and before any run of this comparison. Its commit is the registration: the arms, budgets, held-out set and decision rules below cannot change after any of its runs has started. A change before then is a new commit of this document, and its history shows it.

## Question
The admission engine gives every admitted unit a quality tier, `standard`, `high` or `top`, and ingestion places it as the `tier` facet of the knowledge tree. So a run can train on the best material only (`--select tier=top`). The owner asked that only very high-quality material go into training, but filtering also removes data. Does a model trained on the upper tiers predict general held-out English better than one trained on all admitted data, at the same tokens and compute? ADR-030 and ADR-031 make a tier a default selection only by such a comparison, registered before the runs.

## Arms
| Arm | Selection | Seeds |
|---|---|---|
| `all` | `form=article` | 1, 2, 3 |
| `high` | `form=article`, `tier=high,top` | 1, 2, 3 |
| `top` | `form=article`, `tier=top` | 1, 2, 3 |

- **No mixture.** Every arm samples one stream of its selected documents.
- **The only difference is the selection.** Shape, optimizer, schedule, steps and batch are shared, so every arm trains the same tokens at the same training FLOPs.

## Data
- **Corpus.** The token manifest of the rebuilt English corpus in tokenizer v2 (t-sources, t-catalog), with its tiers from the admission policy in force.
- **Training and validation split.** `valid_per_million` 1,000. The split depends only on each document's identity (`held_out`), so a document held out of `all` is held out of `high` and `top` too. No arm trains on another arm's validation documents.
- **Decision set.** The hold-out that `noetaryn-eval holdout` draws from the unsplit pool before the training pool is built (DATA.md). It is tokenized with the same tokenizer and admitted by the same policy, and every arm is scored on all of it, whatever its tier. What counts is general English, not the arm's own tier.
- **Repetition.** The budget is the same for every arm, so a smaller selection is repeated more. Each arm trains at most four epochs of its selection (Muennighoff et al. 2023 found up to four epochs close to fresh data). So the budget B is the smaller of 131,072,000 tokens and four times the training tokens of `top`. It is computed from the manifest before any run, and recorded with the runs.

## Model and training
As MIXTURE-1, "Model and training":
- the same shape, optimizer, objective and schedule: warmup over 500 steps, then cosine decay to zero;
- evaluation every 500 steps;
- steps = B / (32 × 512), rounded down;
- the learning rate and depth that MIXTURE-1's pilot chose. If that pilot has not run, the same pilot runs on the `all` arm.

## Metrics
- **Primary:** bits per byte of the whole decision set, per run.
- **Per tier:** bits per byte of the decision set's `standard`, `high` and `top` documents, per run.

## Decision rules
- **"Beats."** As MIXTURE-1: A beats B when the worst of A's three seeds is better than the best of B's three seeds. If the arms do not differ, this has a chance of 1/20 = 0.05 (the exact one-sided permutation test).
- **T1.** `top` beats `all` on the whole decision set.
- **T2.** `high` beats `all` on the whole decision set.
- **T3.** `top` beats `high` on the whole decision set.
- **K (retention).** The arm's mean over seeds on the decision set's `standard` documents is at most the mean of `all` plus the range of `all`'s seeds on them. A filter may not win on clean text by losing ordinary text.

**Validity.** If either fails, no rule is accepted:
- **V1.** Every run finishes its steps with the same token count.
- **V2.** No arm exceeds four epochs of its selection.

## Outcome
- **`tier=top` becomes the default selection of training** if the comparison is valid and T1, T3 and K hold for `top`.
- **Otherwise, `tier=high,top` becomes the default** if T2 and K hold for `high`.
- **Otherwise, the whole tree stays the default.** Tiers remain selectable for a run that names them.
- **The default is recorded** as a decision with this comparison as its evidence. It binds the admission policy version it was measured under, so a new policy needs a new comparison.

**Exploratory, reported without decision:**
- per-tier values with their ranges;
- the epochs each arm repeated;
- the tokens per tier in the corpus;
- training and evaluation time and memory of the job.

## Resources
Nine runs of at most 131 million tokens on one GPU. They start only after the owner authorizes this GPU time and the corpus exists.

## Reporting
- **Public:** this document, the configurations, aggregate and per-tier results, failures and limitations.
- **Private:** data, checkpoints and the hardware measurements (rule-no-private, rule-no-hardware).

## Procedure
1. The corpus and the hold-out exist, and the tiers' token counts give B.
2. The nine runs train.
3. `validate-corpus` scores every final checkpoint on the hold-out manifest, whole and per tier.
4. A CodingFlowNode gate applies the rules above to the scores with `python3 -I tools/experiments/training/verdict.py tiers-1 SCORES.json`, so only its run counts (dec-cfn-gates). The script holds these rules in code, fixed with this registration and tested on generated scores (tests/test_training_verdict.py), and the result is reported on t-tier-comparison.

## Limitations
- **One small scale.** The default selection is re-checked as an arm of the base pilot (t-pilot) before the base training relies on it.
- **Bits per byte is not usefulness.** It measures prediction of held-out text, not the usefulness of answers. The chat's own acceptance (t-acceptance) judges that later.
