# Evaluation contract

## G0 smoke (open, synthetic, non-blind)
The reference task fits affine functions from examples using exact rational arithmetic; independent expected outputs come from the task generator. It is a deliberately narrow classical learner, not a neural model. Evaluate two task families, held-out input values, constant baseline, retention across sequential learned tasks, and rejection of inconsistent examples. All public smoke inputs and seeds are visible. No claim about transfer, language or AGI follows from this test.

Acceptance: all unit tests pass; smoke candidate is exact on all open evaluation inputs; constant negative control is strictly weaker; first learned task predictions are unchanged after second task is fitted; reports are identical for fixed seed and contain a digest, task counts and limitations. This tests harness behavior only.

## G1+ evaluation
- Pre-register task distribution, primary metric, held-out splits, compute limits, thresholds and seeds before running experiments.
- Separate train, development and independent exam datasets. Hold exam data outside the research workspace and candidate process. Check exact and semantic leakage; report unresolved exposure.
- Include random initialization, simple algorithmic baselines, ablations and at least three seeds where feasible. Report uncertainty, failure counts and matched-compute comparisons; no arbitrary intelligence score.
- Measure language, math, logic, planning, adaptation, generalization, retention, calibration and transfer with diverse unseen task families. Report each capability separately; require an integrated candidate before any broad capability claim.
- Compare retrieval-enabled and offline variants; distinguish using a fact from learning a reusable skill. Test source reliability and citation accuracy.
- Measure runtime, training tokens, wall time, peak memory, hardware and energy when measurable. No fake energy or performance numbers.
- Safety tests: untrusted input, attempts to exceed tool scope, malformed data, denied network, resource limit handling, and independent stop/rollback procedures.

## Artifact receipt (version 1)
`experiment_id`, `source_revision`, `candidate_sha256`, `dataset_manifest_sha256`, `config_sha256`, `seed`, `environment`, `budget`, `metrics`, `failures`, `limitations`, `evaluator_id`, `evaluation_protocol_version`, `decision`, `review_reference`.
The independent evaluator (docs/evaluation/EVALUATOR.md) implements receipts as statements signed with an OpenSSH Ed25519 key held in its own operating-system account; anyone can verify them with `ssh-keygen`. Candidate-generated receipts are not trusted. A candidate is promoted only by the evaluator's signed decision under a rule registered before the comparison (ADR-043); it never promotes itself.
