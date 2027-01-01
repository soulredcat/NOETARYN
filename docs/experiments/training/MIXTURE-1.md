# MIXTURE-1 pre-registration: mixing the fields of the knowledge tree

Written 2027-01-02, before the rebuilt corpus exists and before any run of this comparison. Its commit is the registration: the arms, budgets, held-out set and decision rules below cannot change after any of its runs has started. A change before then is a new commit of this document, and its history shows it.

## Question
Backbone training can mix the branches of the knowledge tree under three registered rules (docs/research/DATA-MIXTURE.md, "The method chosen"): `natural` (shares by training tokens), `stratified` (equal shares) and `progress` (shares moved towards the branches whose validation loss changes fastest). Aioli (ICLR 2025) found that most published mixing methods do not reliably beat `stratified`. Does `progress` lower the loss over the fields of NOE's corpus without making any field worse, at matched tokens, model and compute?

## Arms
| Arm | Mixture | Seeds |
|---|---|---|
| `natural` | `{"by": ["subject"], "rule": {"kind": "natural"}, "max_epochs": 4}` | 1, 2, 3 |
| `stratified` | `{"by": ["subject"], "rule": {"kind": "stratified"}, "max_epochs": 4}` | 1, 2, 3 |
| `progress` | `{"by": ["subject"], "rule": {"kind": "progress", "rate": 1.0, "smoothing": 0.5, "floor": 0.1}, "max_epochs": 4}` | 1, 2, 3 |

- **Branches.** `by: ["subject"]` cuts the tree at its first subject level, so each field of subject tree 1 is one branch, and `subject=unplaced` is one more.
- **Matched tokens, model and compute.** The arms differ only in their mixture. They share one configuration: the same shape, optimizer, schedule, number of steps and batch. A mixture changes which windows are trained, not their number or cost, so every arm trains the same tokens at the same training FLOPs.
- **The seed** sets the initialization, the order of documents within each branch and the draws of window starts. Each seed is used once per arm.

## Data
- **Corpus.** The token manifest of the rebuilt English corpus (t-sources, t-catalog), in tokenizer v2, placed by a subject placement policy that passed gate-placement. Every arm selects `form=article`.
- **Training and validation split.** `valid_per_million` 1,000, the default. The split depends only on each document's identity (`held_out`), so every arm trains on the same documents and validates on the same ones. `progress` reads this validation split to adapt its shares.
- **Decision set.** The decision is made on documents that no arm trains on and that no arm's rule reads. This is the hold-out that `noetaryn-eval holdout` draws from the unsplit pool before the training pool is built (DATA.md). It is tokenized with the same tokenizer and placed by the same policy into its own token manifest, and scored per branch with every document held out (`validate-corpus --tokens HOLDOUT --valid-per-million 1000000 --select subject=FIELD`).
- **Refusals.** A branch whose decision set has fewer than 200 documents is left out of every rule and reported. A run that cannot fill its windows within four epochs of each branch is refused at its start, by the training itself.

## Model and training
- **Shape.** The backbone pilot's shape (BACKBONE.md, "Pilot") with tokenizer v2's vocabulary and longer windows:
  - vocabulary 32,768, context 512 tokens, d = 384;
  - stacks `G | GGGA | G`;
  - Gated DeltaNet-2 with 6 heads of 64 × 64 state and 4 convolution taps;
  - gated grouped-query attention with 6 query and 2 key/value heads of 64;
  - adaptive SwiGLU of width 608, one inner step, halting at cumulative exit probability 0.5.
- **Optimizer and objective.** As R5: Muon on matrices (momentum 0.95, five Newton–Schulz steps) and AdamW elsewhere (β 0.9 and 0.95), weight decay 0.1, global-norm clipping at 1.0; exit-entropy weight 0.01 and deep supervision 0.3.
- **Budget.** 8,000 steps of 32 sequences of 512 tokens, 131,072,000 tokens per run.
- **Schedule.** Warmup over 500 steps, then cosine decay to zero (`min_lr` 0), so every arm ends fully decayed: a comparison of models in mid-schedule would favor whichever data lowered the loss earlier.
- **Evaluation.** Every 500 steps, so `progress` updates its shares 16 times.
- **Learning rate and depth.** They are chosen once, before the arms, by a short pilot of the `natural` arm with seed 0:
  - learning rates 1e-3, 2e-3 and 4e-3, at one and two outer steps;
  - 800 steps each, under the same schedule shape;
  - the lowest validation bits per byte at the end wins, and a tie keeps the smaller rate, then the fewer steps.

  Tuning on `natural` can only favor `natural`, so a win by `progress` does not come from its settings.

## Metrics
- **Per branch and run:** bits per byte of the branch's decision set, scored on the GPU under the exit rule.
- **Per run:** the mean of those values over the branches, each branch counting once. This gives a small field the same weight as a large one, which is what mixing is for.

## Decision rules
- **"Beats."** Arm A beats arm B on a metric when the worst of A's three seeds is better than the best of B's three seeds. If the arms do not differ, each of the 20 ways to split six runs into two groups of three is equally likely, so this complete separation has a chance of 1/20 = 0.05 (the exact one-sided permutation test).
- **P1.** `progress` beats `stratified` on the mean over branches.
- **P2.** `progress` beats `natural` on the mean over branches.
- **R (retention).** For every branch, the mean of `progress`'s three seeds is at most the mean of `stratified`'s three seeds plus the range of `stratified`'s seeds on that branch. So no field gets worse beyond the seeds' own spread.
- **S1.** `stratified` beats `natural` on the mean over branches.

**Validity.** If any of these fails, no rule is accepted:
- **V1.** Every run finishes its 8,000 steps, and its exposure ledger counts exactly 8,000 × 32 windows.
- **V2.** Every arm's runs trained the same token count.
- **V3.** The mean over branches of every `natural` run is below the mean of the untrained model with the same seed.

## Outcome
- **`progress` becomes the default mixture** of backbone training over the tree if the comparison is valid and P1, P2 and R hold. The default is recorded as a decision with this comparison as its evidence.
- **Otherwise, if S1 holds,** `stratified` becomes the default, and Aioli's online fit of the mixing law is the next candidate against it.
- **Otherwise,** no mixture becomes a default: runs keep sampling one stream unless they name a mixture.

**Exploratory, reported without decision:**
- per-branch values with their ranges;
- the final shares and the exposure ledger of every run;
- validation on the training split, beside the decision set;
- training and evaluation time and memory of the job.

## Resources
Nine runs of 131 million tokens and six pilot runs of 13 million, on one GPU. They start only after the owner authorizes this GPU time and the corpus exists.

## Reporting
- **Public:** this document, the configurations, per-branch and aggregate results, exposure ledgers, failures and limitations.
- **Private:** data, checkpoints and the hardware measurements (rule-no-private, rule-no-hardware).

## Procedure
1. The corpus, its placement and the hold-out exist, and gate-placement has passed.
2. The pilot of the learning rate and depth runs and writes its choice.
3. The nine runs train.
4. `validate-corpus` scores every final checkpoint on every branch of the hold-out manifest.
5. A CodingFlowNode gate applies the rules above to the scores with `python3 -I tools/experiments/training/verdict.py mixture-1 SCORES.json`, so only its run counts (dec-cfn-gates). The script holds these rules in code, fixed with this registration and tested on generated scores (tests/test_training_verdict.py), and the result is reported on t-adaptive-mixture.

## Limitations
- The comparison runs at one small scale. A winner is re-checked as an arm of the base pilot (t-pilot) before the base training relies on it.
- Three seeds can only show large effects. A smaller real gain will read as no decision, which keeps the current behavior.
