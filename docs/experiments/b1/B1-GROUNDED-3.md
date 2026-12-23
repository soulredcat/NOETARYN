# B1 grounded conversation tuning, round 3 — pre-registration

Written 2026-12-23, after round 2 (EXPERIMENTS.md E015) and before any weight update of this round. It follows docs/experiments/b1/B1-GROUNDED-2.md in everything not stated here.

## Question

Round 2 answered nine of the twelve held-out wordings right in 74.8–100% of grounded turns and three of them in at most 5.3%. Each of the three turns on a word that no training question holds: "birthplace", "specialization", "hold a position". A model can answer them only from what pretraining taught it about those words. Each tuning round has moved general language further from the base: on E010's general split, 0.9703 bits per byte for E010, 1.4590 after E011 and 1.5885 after round 2. Does replaying general language during tuning keep the base's general language, and with it the meaning of words that the tuning questions never use?

Replay of earlier data is the standard remedy for forgetting in continued training. Ibrahim et al. (arXiv:2403.08763) replay 5% of the earlier data for a weak shift and 25% for a strong one. InstructGPT (Ouyang et al., arXiv:2203.02155) mixes pretraining gradients into its tuning for the same reason. Assistant-only tuning on framed turns is a strong shift.

## The one change

- **Replay** (`train --replay-per-million 85000`, checkpoint format 5). Each physical row of a batch is, with probability 0.085 from the run's seeded sampler, a 1,025-token window of the token manifest's whole training stream with every next token a target; the other rows are dialogue packs as in round 2. A pack holds 284.9 supervised targets on average (10,283,658 over 36,097 packs) and a replay row 1,024, so replay supplies about 25% of the supervised targets, the strong-shift rate above.
- **Steps.** 9,863, so that the expected number of packs drawn, 9,863 × 4 × 0.915, is one coverage of the 36,097 packs as in round 2.
- **Validation** every 3,300 steps and at the last step. It scores the assistant split, as before, and every document of the manifest's validation split (`general_valid`).

Everything else is round 2's: the token manifest `2da9cc07…` and its admission, the tuning seed, initialization from the E011 checkpoint (`c297fdfb…`), the shape, optimizer and schedule. Binaries are built at revision `d6bb6c1`, which adds replay; a run without `--replay-per-million` samples as round 2 did.

## Measurement

`noetaryn acceptance-probe` on the final checkpoint with round 2's specification. The primary seed is 9003, a draw not used before: round 2's replies on seed 9002 were inspected. Seed 9002 is reported beside it for comparison with round 2.

- **A1–A5** as in round 2 on seed 9003: Wilson lower bounds of grounded, follow-up, taught and abstention accuracy at least 0.70; Wilson upper bound of false claims at most 0.15.
- **R1.** Final assistant validation bits per byte, beside E011's 0.6966 and round 2's 0.7331 on this split.
- **R2.** General bits per byte of the final checkpoint on E010's internal general split (6,418 documents, `validate-corpus` in FP32), beside E010's 0.9703, E011's 1.4590 and round 2's 1.5885.

A candidate that meets A1–A5 is the stage 8 candidate. Replay enters stage 11's tuning recipe if R2 is below round 2's 1.5885 and no class rate on seed 9003 falls below round 2's Wilson lower bound on seed 9002 (grounded 68.5%, follow-up 67.1%, taught 66.2%, abstention 96.4%) or false claims rise above its upper bound (0.50%). Otherwise the outcome is reported with the class rates, the wording breakdown and R2, and the next step is decided from them.

## Outcome (2026-12-23)

Recorded as EXPERIMENTS.md E016. On seed 9003: grounded 71.1%, follow-up 75.4%, taught 71.0%, abstention 97.1%, false claims 0.44%. Follow-up (A2), abstention (A4) and false claims (A5) passed; grounded (A1, lower bound 69.79%) and taught (A3, 67.95%) failed. R1: 0.7123. R2: 1.3871, below round 2's 1.5885. Replay entered stage 11's tuning recipe by the rule above. Round 4 is registered in B1-GROUNDED-4.md.
