# Organization of knowledge and automatic placement in the knowledge tree

This is the research that the owner required before documents are placed by subject (request `req-filter-research`, task `t-topic-research`). It serves the knowledge tree of DATA.md ("The knowledge tree") and the tasks that build on it: subject levels in the tree (`t-topic-tree`), quality tiers (`t-quality-tiers`) and the adaptive mixture over branches (`t-adaptive-mixture`). It asks two questions: how people store and divide what they learn into fields such as physics, mathematics and chemistry, and how close an automatic placement can come to always being right.

Every source below was looked up on 2027-01-02 through its abstract, its publisher's record or a paper that cites it. † marks a source given in its standard description that was not re-read. All numbers are the authors' own.

## Publications: how people store and divide knowledge

| Finding | Source | What it means for the tree |
|---|---|---|
| Concepts form a hierarchy with IS-A links, and a property is stored once at the most general concept it holds for. Verifying a fact takes longer the more levels it crosses ("a canary can breathe" needs canary, bird, animal). | Collins and Quillian, J. Verbal Learn. Verbal Behav. 8(2), 1969 | A node holds what all its descendants share, and counts are kept per subtree. |
| The strict hierarchy fails on typicality effects; concepts of any level link to any other, and activation spreads along the links. | Collins and Loftus, Psychol. Rev. 82(6), 1975† | Storage can be a tree, but related branches need links besides it: a document keeps one primary path, and further facets link it elsewhere. |
| In every taxonomy one level carries the most information per cue: the basic level ("chair", not "furniture" or "kitchen chair"). People name and sort fastest there. | Rosch et al., Cogn. Psychol. 8(3), 1976 | Selection and mixture weights are most useful at a middle level (a field such as organic chemistry), not at "science" or at a single reaction. |
| Children and networks learn broad distinctions first and finer ones later, each at a time set by the strength of that distinction in the input (progressive differentiation). | Rogers and McClelland, Semantic Cognition, 2004†; Saxe, McClelland and Ganguli, PNAS 116(23), 2019 | The levels of the tree are the natural order of a curriculum: coarse to fine. |
| A new association that fits an existing schema is consolidated in one trial and becomes independent of the hippocampus within 48 hours. | Tse et al., Science 316(5821), 2007; Bartlett, Remembering, 1932† | A crawled document that fits an existing branch is cheap to integrate. One that fits nowhere is held apart and never forced into a branch. |
| A fast hippocampal store and a slow neocortex that learns by interleaving; learning one category at a time overwrites the others. | McClelland, McNaughton and O'Reilly, Psychol. Rev. 102(3), 1995; Kumaran, Hassabis and McClelland, TICS 20(7), 2016 | Training interleaves branches in every batch; it never reads the tree one branch after another. |
| An amodal hub in the anterior temporal lobes binds modality-specific spokes into one concept. | Patterson, Nestor and Rogers, Nat. Rev. Neurosci. 8(12), 2007 | Subject and form are separate axes: the same subject appears as an article or as a dialogue. |
| Semantic categories tile the cortex as continuous maps that both hemispheres share. | Huth et al., Nature 532, 2016† | Subjects are regions of a continuous space with fuzzy borders, so every placement carries a confidence. |
| Experts sort physics problems by the principle that solves them (conservation of energy, Newton's second law); novices sort by surface objects (inclined planes, springs). | Chi, Feltovich and Glaser, Cogn. Sci. 5(2), 1981 | Matching surface words is a novice's placement. The gate must contain documents whose surface words point to the wrong field. |

The classifications that experts maintain show the same structure:
- **Mathematics.** MSC2020 has 63 two-digit disciplines, 529 three-digit classes and 6,006 five-digit classes (EMS Newsletter 115, 2020). It is a tree of three levels that grows every ten years.
- **Physics.** The American Physical Society replaced PACS, whose development ended in 2010, with PhySH, whose disciplines are crossed with facets (APS, "About PhySH"; Smith, Nat. Rev. Phys. 1, 2019†). A pure tree did not serve physics.
- **Wikipedia.** Its category system is a graph: a category may have several parents, and paths to the root may contain cycles. Taxonomies are derived from it by heuristics for the IS-A relation (Ponzetto and Strube, AAAI 2007).

In summary, people keep one general-to-specific hierarchy for storage and retrieval. It is most useful at its middle level, and it is learned coarse to fine by interleaving. Links across branches complete it, and experts classify by deep principles rather than surface words. Expert classifications are trees at the top and faceted graphs below, and they are revised over time.

## Publications: automatic hierarchical placement and its measured accuracy

**Supervised hierarchical text classification.** Classifiers are flat, local to each node or parent, or global (Silla and Freitas, DMKD 22, 2011†). The strongest full-depth results on the usual benchmarks, as Micro-F1/Macro-F1:

| Method | WOS (7 fields, 134 areas) | RCV1-V2 | NYT |
|---|---|---|---|
| HGCLR (arXiv:2203.03825) | 87.11 / 81.20 | 86.49 / 68.31 | 78.86 / 67.96 |
| HPT (arXiv:2204.13413), best of five runs | 87.16 / 81.93 | 87.26 / 69.53 | 80.42 / 70.42 |

A reproduction with its own inference and metrics (arXiv:2410.01305) reports HiTIN on RCV1 at 85.72 ± 0.60 Micro-F1 and 60.00 ± 5.15 Macro-F1. HDLTex, a local classifier per parent, reports 76.58% accuracy on WOS-46985 (Kowsari et al., ICMLA 2017†).

Newer work:
- **HYDRA** (EMNLP 2025, aclanthology 2025.emnlp-main.472) is an encoder with one classification head per level, which treats each level as its own task. It matches or exceeds the more complex methods on NYT, RCV1-V2, BGC and WOS, and trails the best on WOS by 0.75 Micro-F1 and 1.28 Macro-F1.
- **A reasoning language model** reaches 87.13 Micro-F1 and 83.82 Macro-F1 on WOS (arXiv:2510.07167). It reasons with an external large model.
- **ModernBERT** (arXiv:2412.13663, ACL 2025) is the current design of classification encoders. It has a native context of 8,192 tokens, alternates global attention with 128-token sliding-window layers, skips padding, and is about twice as fast as earlier encoders on long inputs.

So the best classifiers that must always name a leaf get 13 to 20% of labels wrong, and about 30% on rare branches. Newer work raises these scores by a point or two, not by an order of magnitude.

**Unsupervised trees.** Hierarchical topic models (hLDA with the nested Chinese restaurant process, Blei, Griffiths and Jordan, J. ACM 57(2), 2010†) and clustering of document vectors (BERTopic, arXiv:2203.05794†) find structure without labels. They are judged by topic coherence, not by agreement with a human tree, and their branches change with the seed and the data. So a branch found this way has no identity across crawls.

**Domains for data curation.** WebOrganizer (Wettig et al., arXiv:2502.10341, ICML 2025) sorts web pages on two axes of 24 classes each, topic and format. A large language model labels the pages, and small classifiers learn its labels. Mixing the domains keeps up to 84% of the gains of quality filtering and adds to them. Up-sampling Science and Technology favours MMLU, and the Tutorial format favours HellaSwag. The authors name hierarchical taxonomies, such as the sciences below Science and Technology, as future work.

**Trading specificity for accuracy.** These methods make an arbitrarily small error rate possible:
- **DARTS** (Deng, Krause, Berg and Fei-Fei, CVPR 2012) returns the most specific node of the hierarchy for which a fixed, arbitrarily small error rate holds. It backs off to an ancestor when it is unsure, and it is optimal under mild conditions.
- **Selection with guaranteed risk** (Geifman and El-Yaniv, arXiv:1705.08500) takes a target risk r* and a confidence level, and calibrates a rejection threshold so that the test error stays at or below r* with probability 1 − δ. For example, it guarantees 2% top-5 error on ImageNet with probability 99.9% at almost 60% coverage.
- **Hierarchical conformal prediction** returns internal nodes, or sets of nodes at mixed levels, as prediction sets with a guarantee of marginal coverage (Mortier et al., arXiv:2501.19038; den Hengst et al., arXiv:2508.13288; Angelopoulos and Bates, arXiv:2107.07511†).
- **Risk control with a hierarchical loss.** Risk-controlling prediction sets (Bates et al., arXiv:2101.02703) bound a risk with high probability: the risk stays at or below α with probability 1 − δ. One such loss is zero when the true label lies under the predicted node. Conformal risk control (Angelopoulos et al., arXiv:2208.02814) bounds the expected loss. On ImageNet it calibrates the graph distance from the chosen node to the closest ancestor of the true class, and meets its target risk of 0.05 closely. Envelope conformal risk control (arXiv:2610.35821, 2026) is less conservative and still keeps the risk under its target.
- **Group-conditional risk control** (arXiv:2607.24562, 2026) certifies the nodes on a sample's path leaf first, for each group of a hierarchy, and abstains when none is certified. It is the closest to a guarantee per branch.

**Measuring placements in a hierarchy.** Hierarchical precision and recall count the ancestors of the predicted and the true classes (Kiritchenko et al., 2006†). Kosmopoulos et al. (DMKD 29(3), 2015; arXiv:1306.6802) show that this over-penalizes deep nodes, and measure up to the lowest common ancestor instead.

## Limitations

- **No method guarantees 100%.** A guarantee bounds the error at a confidence level, and only for data exchangeable with the calibration data. A crawl changes its distribution, so the bound holds per calibrated source kind and is measured again whenever new kinds arrive.
- **Experts disagree, and their trees change.** PACS gave way to PhySH, and MSC is revised every ten years. A document of physical chemistry or mathematical physics has two correct paths. The gold labels have their own errors, so a measured error includes some label error.
- **Wikipedia's categories are a graph with cycles.** Turning it into a tree needs a fixed, deterministic rule, and the rule is part of the placement's version.
- **Accuracy costs specificity.** At a low error bound, documents the placer is unsure of stop at a general node. How many reach the basic level is measured, never assumed.

## Alternatives weighed

- **Keyword rules.** Transparent, but they place by surface words, as the novices of Chi et al. do, and break on every new wording. Rejected.
- **Unsupervised topic models and clustering.** No agreement with a human tree, and no stable branch identity across crawls. Kept only to propose candidate new branches for review.
- **An external model's labels or reasoning** (WebOrganizer; the reasoning classifier of arXiv:2510.07167). An external model's output would become NOETARYN's teacher, which DATA.md excludes, and it costs a call of a large model per crawled page. Rejected.
- **An external pretrained encoder** (ModernBERT's weights). Its design is adopted, but its weights are not: they carry another corpus that NOETARYN's admission never saw.
- **A linear classifier over hashed n-grams**, in the family of the admission engine's reference model. It is deterministic and fast, but it misses what depends on word order and long context. It is kept as the baseline arm of the gate.
- **Chosen:** NOETARYN's own hierarchical encoder with one head per level, under certified risk control that backs off to ancestors. It is described below.

## The method chosen for `t-topic-tree`

1. **Axes.** Form stays its own facet, and subject levels are added as facets below it. The format has no limit on depth or breadth, so a level is added without a new format. One primary path holds each document's shards. A second subject is recorded as a further facet, and never as a second copy of the document.
2. **Labels from people only.** The training and calibration labels are human-assigned classifications in authorized sources. The first is the category links of the Wikipedia pages already acquired: they are in the raw dump that the normalized text leaves out. A fixed, versioned rule maps them onto a reviewed subject tree: a category takes the subject whose root reaches it in the fewest subcategory steps, a tie between branches leaves it unassigned instead of deciding by name, and a page takes the deepest subject whose branch holds two thirds of its categories (DATA.md, "Subject labels"). Further expert schemes, such as MSC2020 for mathematics and PhySH for physics, are added only with the owner's authorization of their sources.
3. **The encoder.** The placer reads NOETARYN's own backbone, pretrained on NOETARYN's own admitted token manifests. ADR-044 makes the backbone NOETARYN's only network, so the encoder is the backbone itself, not a second model. A document's features are the mean, over its tokens, of the final representation that the backbone's tied head reads at each token's exit step. A document longer than the context is read in consecutive windows, and nothing is computed for padding. The backbone meets ModernBERT's design goals for classification encoders in its own way: it mixes locally through sliding-window attention with rotary positions and globally through Gated DeltaNet's recurrence. Unlike ModernBERT, it is causal; the mean over every token lets the later tokens carry what the earlier ones read. Whether a bidirectional pass adds accuracy is a question for the gate, at matched compute. The CPU reference gives the features as the oracle, and the CUDA engine gives them for crawls once the backbone qualifies.
4. **The heads.** One head per subject with children, as in HYDRA's one head per level, so that the output is always a valid path: the best child is chosen within the chosen parent. The same heads read either the encoder's features or the hashed words of the baseline arm. While the encoder stays frozen, the heads are linear. When it is tuned on the labels, a contrastive term pulls a document towards its own path in the label tree, as in HGCLR.
5. **The decision.** The placer descends from the root while the calibrated score of the best child stays at or above that level's threshold. The thresholds come from risk-controlling prediction sets with the hierarchical loss "the placed node is not an ancestor of the truth, or the truth itself". They are fitted on a calibration split that the placer never trains on, so that the error stays at or below α with probability 1 − δ. Group-conditional control repeats the certificate for every large branch and every source kind, so a weak branch cannot hide behind a strong one. Where no child is certified, the document stays at its current node. A document that even the first level cannot place goes to `subject=unplaced`, which is kept, counted and reviewed, never forced.
6. **Scale.** A crawl is placed in batches on the GPU with the same deterministic kernels as training. The result of each document is bound to the placement policy, so a document is placed once per policy, never again.
7. **Versioning.** The subject tree, the encoder and head digests, the calibration and the thresholds form one versioned placement policy. It is bound as lineage of the token manifest, so the same pool and policy always give the same tree, and a new policy builds a new tree instead of editing the old one.
8. **Quality stays apart.** Placement decides where an admitted document goes, never whether it enters. Admission stays with the knowledge admission engine (ADMISSION.md) and its tiers (`t-quality-tiers`).

An illustration: a document on the aldol reaction reaches `subject=science` at 0.999 and `chemistry` at 0.996. If `organic_chemistry` reaches only 0.93 while that level's threshold is 0.97, the document stays at chemistry. This is a correct but less specific placement, and it is counted as such.

## The placement gate

Each measurement is on labeled documents whose trees are known, disjoint from the placer's training and calibration data and free of near duplicates of them. It takes in held-out Wikipedia pages with their categories withheld, a set of documents whose surface words point to the wrong field, in the manner of Chi et al., and, once the owner authorizes one, a corpus with an independent expert tree.

- **Placement error.** A placed document is wrong when its node is neither its gold node nor an ancestor of it. The gate reports the one-sided 95% Clopper–Pearson upper bound of this error, overall and for every branch with at least 1,000 gold documents.
- **Specificity.** The gate reports the share of documents placed at each depth and at the basic level, and the share left at `unplaced`.
- **Comparison with the literature.** The gate reports LCA-based hierarchical F1, micro and macro, with full-depth placement forced.
- **Baseline arm.** The linear classifier over hashed n-grams is calibrated to the same certified error. The encoder must place more documents below the root than it does, or the simpler placer is used.
- **Determinism.** The same inputs give the same placements at every thread count.

Thresholds, fixed before the first run:
- The upper bound of the placement error is at most 1% overall, and at most 2% for every branch with at least 1,000 gold documents.
- At least 80% of the held-out Wikipedia documents are placed below the root.

Placements must be identical across runs. Error is never traded for coverage. If the coverage bar is missed, the placer improves until both bars hold.
