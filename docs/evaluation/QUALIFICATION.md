# Stage 8: independent qualification of the Phase 1 Brain

Stage 8 scores the integrated Phase 1 candidate with the independent evaluator on criteria fixed before any candidate is scored (ROADMAP.md, ADR-041). This document is its Entry Gate. It was recorded before the evaluator scored any acceptance protocol.

## Entry Gate (2026-12-23)
- **Dependencies.** Stage 6 passed on 2026-12-22 (EXPERIMENTS.md E012). Stage 7 must pass its Exit Gate (BRAIN.md) before the first score.
- **Question.** Is the integrated Brain usable as ACCEPTANCE.md defines it, when an examiner the candidate cannot reach draws the exam and judges it?
- **Candidate.** The integrated Brain is the conversation pipeline of BRAIN.md, steps 1 to 6, as the installed evaluator links it. Its network is the interim B1 checkpoint tuned on grounded conversations (docs/experiments/b1/), from the first round of tuning that passes the candidate-side probe. On the Transformer family, the working state is the conversation in the model's context (ADR-042).
- **Protocol.** One usability acceptance protocol per candidate, named `stage8-<round>`. It is declared with `noetaryn acceptance-binding` and scored once, on CUDA. Its size matches the candidate-side probe: 3,000 sessions of 3 questions with 4 known and 4 absent people, answers of at most 48 tokens, within the context of 1,024 tokens. The criteria are the evaluator's constants (ACCEPTANCE.md, "Decision").
- **Decision.** Stage 8 passes when the evaluator signs `accepted: true` for a candidate. A failed candidate is recorded as it is. A new candidate needs a new round of tuning, registered with its change before its data is generated. A candidate is never scored again under another seed.
- **G2 evidence, reported beside the decision.** It describes the interim network that stage 11 replaces, so only the decision above gates stage 8:
  - *Diverse tasks and held-out families:* the four classes of the acceptance exam, on held-out names and wordings, in the signed statement.
  - *Calibration:* correct abstention and false claims on abstention turns, in the signed statement.
  - *Retention against the prior baseline:* general-language bits per byte on the validation split of the training pool's token manifest, for the candidate, the dialogue checkpoint (E011) and the base (E010). These are measured on the candidate side, with `noetaryn-learn validate-corpus`.
  - *Matched-budget comparisons:* the signed decisions of A1 (E012) and R5 (E013), which decided the admission engine and the network family the candidate uses.
- **Limitation.** The evaluator's held-out language score belongs to the B1 conversation protocol, which needs questions written by a human examiner. Under ADR-043 no examiner writes them. An evaluator protocol that scores held-out language without examiner questions is added before stage 11's exit, and stage 11's model is held to it.
- **Exit Gate.** The signed acceptance decision, its receipt in EXPERIMENTS.md, and ROADMAP.md updated.
