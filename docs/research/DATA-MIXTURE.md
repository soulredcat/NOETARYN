# Mixing the branches of the knowledge tree in training

This is the research behind the branch mixture of backbone training (task `t-adaptive-mixture`, ADR-031, request `req-smart-train`). The knowledge tree (DATA.md) places every admitted document by form, subject, quality tier and source. This document decides how a run draws its windows from those branches, and how that choice earns a place as a default.

Every source below was looked up on 2027-01-02 through its abstract, its publisher's record or a paper that cites it. † marks a source given in its standard description that was not re-read. All numbers are the authors' own.

## Publications
- **Stratified sampling is the baseline to beat.** Aioli (Chen, Hu et al., ICLR 2025, arXiv:2411.05735) writes DoReMi, DoGE, Skill-It and other methods as one optimization under a linear mixing law (LMO). None of them consistently beat stratified sampling, which mixes the groups equally. On at least one dataset they did worse by up to 6.9 perplexity points, despite their extra training runs. The authors trace this to mixing-law parameters that the methods set inaccurately. Aioli fits those parameters online, from the run's own history of losses and mixtures. It beat stratified sampling on all 6 SlimPajama group sets with 160M models, by 0.27 perplexity points on average.
- **Online, without a proxy model.** ADO (Jiang et al., ICLR 2025, arXiv:2410.11820) fits a scaling law to each domain during training. It weights domains by their estimated learning potential, with no proxy model, no external knowledge and no change to the update. For 1.3B models it reports less than 0.4% extra wall-clock time.
- **Bandits and control.** Online Data Mixing (Albalak et al., arXiv:2312.02406†) treats each domain's loss as the reward of an EXP3 bandit. AC-ODM (arXiv:2505.23878) learns the weights with an actor–critic over per-domain losses and their changes. Its ablation loses accuracy without the per-domain loss input.
- **Proxy-model mixtures.** DoReMi (arXiv:2305.10429†) sets domain weights from the excess loss over a reference model and transfers them from a 280M proxy to 8B. RegMix, MixMin and others fit mixtures from small runs (survey arXiv:2604.16380, 2026). That survey finds no standard way to evaluate mixing methods. It also finds the proxies' compute hard to justify against training the main model longer.
- **Gradient conflict is rare in pretraining.** PiKE (NeurIPS 2025, arXiv:2502.06244) finds little or no gradient conflict between domains in large-scale pretraining, and adapts its weights from that observation.
- **Repetition caps.** UniMax (Chung et al., ICLR 2023, arXiv:2304.09151†) gives every language an equal share of the budget, capped at a fixed number of epochs over its data, and hands the excess to the larger languages. It beat temperature sampling, and the cap stopped small languages from overfitting.
- **Learning progress and forgetting.** Teacher–student curricula (Matiisen et al., arXiv:1707.00183) sample tasks by the absolute slope of their learning curves. A forgotten task returns because its loss rises. Bandits rewarded by learning progress (arXiv:1704.03003) do the same with a reward.
- **Curricula in small language models.** In BabyLM, curricula were largely unsuccessful (arXiv:2504.08165). A curriculum has to be compared at matched compute with a fully decayed schedule, the control that erased earlier selection gains (arXiv:2307.06440).

## Limitations
1. Most mixing methods do not beat stratified sampling reliably, so a method is not better because it is adaptive.
2. Proxy-model methods cost extra runs that the comparison often leaves out.
3. Gains are measured as average perplexity. Retention of small branches is seldom measured, and mixing can starve them.
4. The published groups are a handful of coarse sources. A tree cut at any depth has many more branches, some very small.

## Alternatives weighed
- **Natural proportions:** one stream of every selected document. It is the current default, and large branches crowd out small ones.
- **Temperature sampling:** a fixed exponent between natural and equal. UniMax beats it.
- **Proxy-model mixtures (DoReMi, RegMix):** they need extra runs, and the survey calls their cost unsettled.
- **Aioli's online fit of the mixing law:** the strongest published evidence. It needs probe rounds whose mixtures are perturbed, and an interaction matrix with one row per pair of branches, which grows with the square of the branches.
- **An actor–critic (AC-ODM):** it needs a learned controller, and its decisions would be harder to replay and to audit.

## The method chosen
A run names the facets that cut its tree into branches, such as `["subject"]` for fields, `["subject", "subject"]` for subfields or `["tier", "subject"]`. It also names a registered rule with its parameters, in its configuration, and the pre-registration fixes both.
- **`natural`** gives shares in proportion to each branch's training tokens.
- **`stratified`** gives equal shares (Aioli's baseline).
- **`progress`** starts from equal shares. At every evaluation it multiplies each share by `exp(rate · p / max p)`. Here p is the branch's learning progress: the absolute change of its validation bits per byte over the round, divided by the share of the round's windows it had, and smoothed over rounds. Dividing by the share credits a change to the windows that caused it, as ADO does, so a branch does not win only because it was sampled more. The absolute value brings back a branch whose loss rises, as the teacher–student curricula do. A share `floor` stays spread equally, so no branch is starved.
- **`weighted`** gives fixed shares at any node of the cut tree, such as 30% for `subject=science` and half of science for `subject=science,subject=physics`. What a node's given children leave goes to its other children by their tokens, as under `natural`, so a share names only what it changes. It is the fixed mix of a decay phase (Llama 3's and OLMo 2's anneals) and of the candidate anneals of SCHEDULE-1.
- **Under every rule, a branch is trained at most `max_epochs` times over its tokens (UniMax).** Its share is capped from its remaining budget, and the excess goes to the others. Under `weighted` the caps work node by node: a capped node's excess goes to its siblings first and leaves its parent only when they are capped too, so a share given to a field stays in that field. A run that cannot fill its windows within the cap is refused at the start.
- **Windows are allotted by deficit round-robin**, so after any number of windows each branch has had its share to within one window. Within a branch, the start of a window is drawn uniformly over its stream, which is read as a cycle.
- **Each evaluation scores every branch's validation documents once.** The sum is the run's validation metric, at no extra cost.
- **The mixture's state is kept in checkpoints**, with its floats stored as bits. It holds the shares, deficits, progress, the last and the lowest validation loss of each branch, and the exposure ledger of windows and tokens per branch. A resumed run makes the same decisions.

Aioli's online fit of the mixing law is the next candidate if `progress` does not beat `stratified`. Its probe rounds can reuse the same ledger and per-branch validation.

## The gate
A rule becomes a default only by a pre-registered comparison. It runs at matched tokens, model and compute against `natural` and `stratified`, with three seeds and a fully decayed schedule. The independent evaluator scores held-out documents of every branch. The rule must lower the mean bits per byte over the branches. No branch may get worse than under `stratified` beyond the seeds' spread, and this is the retention check. The record lists every branch's exposure from the ledger. Until that comparison passes, every mixture is opt-in, and a run without one samples one stream as before. The comparison is pre-registered as docs/experiments/training/MIXTURE-1.md, and the quality tiers' comparison as docs/experiments/training/TIERS-1.md.
