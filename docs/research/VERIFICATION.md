# Knowledge verification and calibrated confidence (stage 4)

This is stage 4 for knowledge verification and for the calibrated confidence of metacognition. Together they let the Brain separate facts, assumptions and unverified information, and abstain when it does not know: Phase 1 capabilities (ADR-040). The designs they serve are BRAIN.md, "Knowledge verification" and "Metacognition", and the claim index of ADMISSION.md. Nothing here is implemented or qualified; the original candidates are proposals, not results (M3).

Every arXiv identifier below was opened on 2026-12-23. Three sources are not on arXiv: Dong et al. (2009) and Farquhar et al. (2024) were read in full, and CoFact (ICLR 2026) on its anthology page; its arXiv identifier is unverified. For Dung (1995) and Gneiting and Raftery (2007) only the bibliographic record was confirmed.

The rule of BRAIN.md stands throughout: neural predictions and agreement between models never establish a fact, and every verdict carries its evidence and reproduces from it.

## Publications: verification

| Method | Rule | Adversarial, paraphrased or out-of-distribution tests? |
|---|---|---|
| Logic-LM (arXiv:2305.12295) | A model translates the problem into a solver program φ; the answer is Solver(φ); solver errors trigger up to R revisions of φ, then a fallback to chain-of-thought | No |
| SatLM (arXiv:2305.09656) | A declarative specification solved by an automated solver | No |
| LINC (arXiv:2310.15164) | K = 10 sampled first-order translations sent to Prover9; the most common non-error output wins | No |
| Logic-of-Thought (arXiv:2409.17539) | Propositions expanded by logical laws and returned to the prompt as text | No |
| PAL (arXiv:2211.10435), PoT (arXiv:2211.12588) | The model writes a program; an interpreter computes the answer | No |
| ProofWriter (arXiv:2012.13048); Zhang et al. (arXiv:2205.11502); DeepProbLog (arXiv:1805.10872) | Neural reasoners trained on generated logic; neural predicates inside a logic program, trained end to end | Zhang et al.: another distribution over the same problems |
| FEVER (arXiv:1803.05355); Schuster et al. (arXiv:1908.05267); VitaminC (arXiv:2103.08541) | Retrieval, sentence selection and a three-way label; claim-only and symmetric controls; contrastive claim–evidence pairs | Schuster et al. and VitaminC: yes |
| FActScore (arXiv:2305.14251), SAFE (arXiv:2403.18802), VeriScore (arXiv:2406.19276), Core (arXiv:2407.03572) | Decompose a text into claims and judge each with a large model; Core filters trivial and repeated sub-claims | Core: score inflation |
| TimeQA (arXiv:2108.06314), Test of Time (arXiv:2406.09170), TempLAMA (arXiv:2106.15110), Lacroix et al. (arXiv:2004.04926) | Temporal question answering and time-aware fact models | No |
| Dong, Berti-Équille and Srivastava (PVLDB 2(1), 2009) | Bayesian copy detection between sources; ACCU weights votes by source accuracy and discounts dependent sources | Yes: copying falsifiers |
| Dung (Artificial Intelligence 77(2), 1995); ArgLLMs (arXiv:2405.02079) | The grounded extension, the least fixed point of F(S) = {a : every attacker of a is attacked by S}; quantitative bipolar argumentation with strengths from a large model | No |

Results that bear on the design:
- **Translation decides.** Logic-LM's refinement raised FOLIO's executable rate from 79.9% to 85.8%, while accuracy on executed programs fell from 80.4% to 79.9%: refinement repairs syntax, not meaning. A wrong translation that runs gives a confident wrong answer. LINC's errors are dropped implicit information and predicates that lose what the text stated.
- **Shortcuts.** Classifiers that see only the claim rival those that see the evidence (Schuster et al.); models trained on MNLI follow lexical-overlap heuristics (HANS, arXiv:1902.01007); BERT is near-perfect on generated logic in its training distribution and fails on another distribution over the same problems (Zhang et al.).
- **Dependence.** On 877 bookstores, precision rises from 0.71 with naive voting to 0.83 when dependence is modeled and 0.87 with ACCU (Dong et al.). Four sophisticated copiers flip one value, while flipping five needs more than 700.
- **Time.** The temporal methods score plausibility. None separates supersession or a different context from a contradiction using evidence.

## Publications: calibration and abstention

| Method | Rule | Out of distribution? |
|---|---|---|
| Temperature scaling (arXiv:1706.04599) | p = softmax(z/T), T fitted on validation log loss | Falls short under shift (Ovadia et al., arXiv:1906.02530) |
| Calibration measurement (arXiv:1904.01685, arXiv:1909.10155; Gneiting and Raftery 2007) | ECE rankings change with binning; adaptive, class-wise bins; proper scores (Brier, log) decide and ECE only diagnoses | — |
| Deep ensembles (arXiv:1612.01474), SNGP (arXiv:2006.10108) | M networks; spectral normalization with a Gaussian-process output | Yes; best under shift, ensembles at M times the cost |
| Selective prediction (arXiv:1705.08500), SelectiveNet (arXiv:1901.09192) | Thresholds from a binomial-tail bound on selective risk; a selection head trained with a coverage constraint | No |
| Conformal prediction (arXiv:2107.07511), conformal risk control (arXiv:2208.02814) | Coverage ≥ 1 − α under exchangeability; any monotone expected loss bounded | Only under exchangeability |
| Conformal factuality (arXiv:2402.10978), conditional variants (arXiv:2406.09714), CoFact (ICLR 2026) | Claims filtered by a calibrated score threshold; topic-conditional validity; reweighting by density ratios under covariate shift | CoFact: covariate shift |
| Chen et al. (arXiv:2603.16817) | An analysis of conformal factuality | Yes: not robust to shift or distractors |
| Semantic entropy (arXiv:2302.09664; Nature 630, 2024), its probes (arXiv:2406.15927) | Sample answers, group them by two-way entailment, take the entropy over the groups | Probes generalize better than accuracy probes |
| Self-knowledge and truth probes (arXiv:2207.05221, arXiv:2310.06824, arXiv:2307.00175, arXiv:2410.02707, arXiv:2509.19372, arXiv:2611.39659, arXiv:2606.27679) | Self-evaluated correctness; linear truth directions in hidden states | Mostly fails across datasets; near random out of distribution in arXiv:2509.19372 |
| Kalai et al. (arXiv:2509.04664); AbstentionBench (arXiv:2506.09038) | Error lower bounds from facts seen once in training; scoring +1 correct, 0 abstain, −t/(1−t) wrong | — |

Results that bear on the design:
- Semantic entropy reaches a mean AUROC of 0.790 over 30 task–model pairs, against 0.698 for self-evaluated truth. It measures self-consistency only and misses systematic errors.
- Conformal factuality raises GPT-4's factuality on FActScore from 30% to 80% while keeping about half the claims, from 50 annotated inputs per dataset. Its guarantee is marginal and breaks under shift and distractors. Lightweight entailment verifiers match large-model scorers at more than 100 times fewer FLOPs (arXiv:2603.16817).
- Self-evaluated knowledge is shown only for large pretrained models, and its calibration fails on new tasks.

## Limitations
1. **Faithful translation is unchecked.** No method verifies that a parse keeps the claim's meaning.
2. **No neural signal stays calibrated out of distribution.** Probes fall to near chance; conformal guarantees break under shift and distractors. Only covariate shift has a guarantee, through weighted conformal methods, and nothing covers concept shift or adversarial claims.
3. **Dependence between sources of text claims.** Copy detection needs structured values, a few sophisticated falsifiers defeat it, and nothing links it to text claims with their lineage.
4. **Scope and time.** Verification labels carry no time. Supersession and a different context are not separated from contradiction with evidence.
5. **The combined verdict is uncalibrated.** No method gives a guarantee per status for a neuro-symbolic verdict whose uncertainty lies in parsing and retrieval.
6. **Large models assumed.** The factuality scorers, Logic-LM, LINC, SatLM and ArgLLMs as published, and semantic entropy with an entailment judge all need a pretrained large model or web search, which ADR-027 excludes. So do TruthfulQA, HaluEval, RAGTruth, AbstentionBench, closed-book TriviaQA and NQ, FOLIO, AR-LSAT and TimeQA. FEVER is usable only after an owner-approved download, with NOETARYN's own retrieval.

## Alternatives weighed
- **A learned verifier alone**, which cannot be trusted to check itself and learns dataset shortcuts. It is the baseline arm.
- **Agreement between samples or models** (LINC's vote, ensembles, semantic entropy). It can drive abstention, never a verdict.
- **Exact matching against sources**, which fails on paraphrase.
- **Post-hoc calibration of token probabilities**, the baseline of the confidence track.

## Design decisions
- **Truth comes from exact checks and evidence; uncertainty moves into parsing and retrieval.** A solver's or interpreter's result does not depend on the data distribution, so the confidence that metacognition reports is the probability that the parse and the retrieved evidence are right. It is calibrated on its own event and domain (BRAIN.md, "Metacognition").
- **Formally checkable claims are free labels.** Arithmetic and logic claims can be generated in any quantity with known truth, so the parse error rate can be calibrated without human labels.
- **Self-consistency is an abstention signal.** Semantic entropy, computed with a symbolic paraphrase canonicalizer in place of an entailment model, may lower confidence; it never raises a status.
- **The system's own outputs are one source.** In Phase 2 its research findings enter as claims (ADR-040). They share one origin, so they cannot corroborate one another (V2 below).

## Original candidates (proposals)

**V1. Equivariant parse certificate.**
- Let π be the parser, ⟦·⟧ the solver, and T a set of grammar transformations τ whose effect g_τ on meaning is known: identity for a paraphrase, negation for a negation, a swap for contraposition.
- A parse is accepted only if ⟦π(τ(x))⟧ = g_τ(⟦π(x)⟧) holds for k sampled transformations; otherwise the status is unknown.
- Parses, transformations and solver traces are stored and replay exactly. The certificate only gates abstention; truth still comes from the solver.
- **Prediction.** On held-out templates with adversarial negation and k = 4, the error of certified verdicts is at most a third of single-parse verdicts' error, at no less than 80% of their coverage.
- **Refuted if** certified verdicts are no more accurate, which would show that parse errors are consistent across transformations.

**V2. Support discounted for dependence, decided by grounded semantics.**
- The support of claim a is N_eff(a) = Σ_{s∈S(a)} Π_{s'∈Pre(s)} (1 − c · P(s ~ s')). P(s ~ s') is Dong et al.'s copy probability computed over the catalog: claims two sources share that are verified count as shared true values, shared claims that were refuted or superseded as shared false values, and conflicting claims as different values. P = 1 on recorded provenance edges, so derivations from one origin, including the system's own, count once.
- Two claims conflict if they give one relation of one subject different values at a common time in the same scope. A claim attacks a conflicting claim of no greater strength (preference-based argumentation, Amgoud and Cayrol 2002): strength 3 for direct evidence or an exact check, 2 for N_eff ≥ τ, 1 otherwise, and 0 for a query no source asserted. The stronger side of a conflict wins and equals stay undecided. Supersession is not an attack.
- The statuses:
  - verified: an exact check or direct evidence, and accepted in the grounded extension;
  - supported: N_eff ≥ τ, and accepted;
  - unverified: accepted on less support;
  - disputed: undecided in the grounded extension;
  - superseded: a later valid claim with direct evidence;
  - refuted: rejected in the grounded extension, so a stronger claim contradicts it;
  - unknown: no record and no conflicting claim.
- Refuted is separate from unverified because the two call for opposite answers: a claim with too little support may be true, while a refuted one is contradicted by better evidence.
- **Prediction.** With 0% to 80% copiers and provenance stripped, the number of copiers needed to promote a false claim to supported grows at least fivefold over the admission engine's distinct-origin count (ADMISSION.md, "Support"). Recall of supported claims in worlds of independent sources falls by at most 2 points.
- **Refuted if** there is no gain once provenance is stripped. Falsifiers with an error rate near zero are expected to defeat both rules; they are reported, not excluded.

**V3. Risk control per status, anchored on exact checks.**
- A score s = 1 − p̂(verdict correct | features), from V1's pass fraction, N_eff, the retrieval margin, the temporal distance and the proof depth.
- For each group g = (status, domain): λ̂_g = sup{λ : (n_g · R̂_g(λ) + 1)/(n_g + 1) ≤ α}, with R̂_g the empirical rate of wrong verdicts emitted at s ≤ λ. A verdict is emitted if s ≤ λ̂_g; otherwise the status is unknown.
- Density-ratio weights handle covariate shift. Formally checkable claims supply exact labels for the parse error without limit.
- **Prediction.** The realized rate of wrong emitted verdicts stays at most α + 0.01 in every group, in distribution and under template shift, with coverage of at least 70% at α = 0.05.
- **Refuted if** the rate is exceeded under template shift, which would mean the features miss the shift. A break under relation shift (concept shift) is expected; it is recorded as limitation 2, not tuned away.

## Innovation Gate protocol
The gate conventions of BRAIN.md apply. Every item is generated from seeds with its truth known by construction; three seeds; the splits are registered before training; the independent evaluator holds the exam seeds and scores.

**The claim world.**
- 10,000 entities and 50 relations with validity intervals; 20% of facts appear exactly once (the condition of Kalai et al.).
- Sources with error rates 0.05, 0.2 and 0.4; copiers with copy probability 0.5 and 0.8; falsifiers as in Dong et al.
- Every claim carries a gold label among the seven statuses.
- **Arithmetic:** claims a op b = c and chains of 2 to 5 steps, with false values off by one, with swapped digits or with changed units.
- **Logic:** rule bases in the style of ProofWriter, under closed and open worlds, trained at depth up to 3 and tested at depth 5, with two sampling distributions over the same problems to expose shortcuts.
- **Time:** generated successions, contradictions and different contexts that the system must tell apart.
- **Paraphrase and adversaries:** held-out templates; negation, antonyms, quantifiers, swapped entities, shifted numbers and dates; contrastive evidence pairs.

**Arms.**
- Verdict track, at matched parameters for every learned part:
  - a learned-only verifier from claim and evidence to status;
  - a claim-only control, which tests the exam itself: on the symmetric split it must stay near chance;
  - the neuro-symbolic verifier with a single parse;
  - with V1, with V2, and with both.
- Confidence track:
  - raw token probabilities (BRAIN.md's baseline);
  - temperature scaling;
  - SNGP;
  - V3.

**Metrics.**
- Accuracy and macro-F1 over the seven statuses, and the confusion between contradiction and scope.
- Support inflation, and the falsification cost: the copiers needed to promote a false claim.
- Brier score, log score, adaptive class-wise ECE, and the area under the risk–coverage curve.
- Realized against target error per group.
- The Kalai score at t = 0.5, 0.75 and 0.9.
- The share of verdicts that reproduce from stored evidence.

**Decision rule.** An arm qualifies only if all of these hold:
1. **Reproducible.** Every verdict reproduces from its stored evidence.
2. **Verification.** Macro-F1 over the seven statuses on the adversarial and held-out-template splits exceeds the learned-only verifier's by the evaluator's `exceeds` rule in at least two of three seeds, and is not worse in distribution.
3. **Confidence.** Brier and log scores on the held-out-template split are better than raw probabilities' and temperature scaling's. The realized error per group stays within α plus the registered margin.

The thresholds and margins are fixed in the pre-registration after a disclosed pilot measures seed noise (ADR-028), and never changed afterwards (M8). An arm that fails is recorded, and the stage-6 claim index keeps its distinct-origin support until a successor qualifies.

## Validation Gate (stage 7)
- The symbolic engines are tested exhaustively on their domains.
- Every verdict reproduces from its stored parse, transformations, evidence and solver trace.
- The grounded extension is checked against a brute-force reference on small graphs.
- The calibration maps are versioned, and the independent evaluator measures them on its own exams.

## Work before the gate
- A generator of the claim world, with the evaluator holding its exam seeds. Built so far (`crates/noetaryn-verify/src/world`): arithmetic claims and chains of one to five operations, plain or with units, false by one, by swapped digits or by an unconverted unit; rule bases in the style of ProofWriter with a planted chain of the requested depth among distractors, under both worlds and both samplings; temporal pairs drawn uniformly over contradiction, succession, different context and agreement. Each kind has two training and two held-out wordings, and every label comes from the exact engines. The catalog (`world::catalog`) holds entities whose functional relations change over time, independent sources at the gate's error rates, primary records, copiers and falsifiers that jointly promote one false value per target segment, with a fifth of the segments asserted exactly once; its gold statuses (`world::status`) apply the definitions of V2 with the true origins, which the verifier must infer. Adversaries and contrastive pairs come from one draw stated two ways: arithmetic claims and rule-base statements with and without negation, a rule of the planted chain restated with an existential quantifier (no rule, so the engine decides without it), temporal pairs that one edit moves to another standing, and status claims with swapped entities or dates shifted by one to five years, each labelled anew by the engines. Antonyms are built as the rule-base variant `Antonym` under the open world. Each of the eight attributes has an antonym of its own (big and small, cold and hot, among others). Both items of a pair declare the asked attribute and one more disjoint from their antonyms, one rule each way, since the engine has no contraposition. So the antonym is refuted exactly when the statement is proved, and unknown otherwise.
- V2 (`crates/noetaryn-verify/src/support.rs`): Dong et al.'s copy probability between sources from their shared true, shared false and different values, N_eff over the sources of each claim in source order, strengths 3, 2 and 1, and the statuses decided by the same preference-based grounded labelling as the gold, the two recomputed from each other until the statuses repeat. On a generated world of 2,000 entities with provenance stripped, copier–parent pairs came out dependent (mean P = 1.000) and independent pairs not (0.015), and V2's statuses matched the gold on 97.5% of the claims against 65.1% for counting distinct sources. The gate measures it against the learned-only verifier on the evaluator's exams.
- A parser trained from scratch from claims to solver programs, and the solvers: arithmetic, propositional and first-order logic, and interval reasoning for time.
- Catalog support for attacks, validity intervals and copy probabilities beside the claim index, built once V2 passes its Innovation Gate (ADR-035: validate before integrating). Three design questions come first: a catalog claim's slot (its scope identity hashes the validity interval, and its context has no column of its own, so a slot of subject, relation and context needs its own identity), which relations are single-valued, and how a source's standing as a primary record is reviewed and stored. The live catalog's next schema version also needs the evaluator reinstalled, since the evaluator opens only the schema it was built for.
