# B1 grounded conversation tuning, round 4 — pre-registration

Written 2026-12-23, after round 3 (EXPERIMENTS.md E016) and before any data or weight update of this round. It follows docs/experiments/b1/B1-GROUNDED-3.md in everything not stated here. Round 3's replay entered the tuning recipe by that registration's rule.

## Question

Round 3 passed follow-up, abstention and false claims and failed grounded (Wilson lower bound 69.79%) and taught (67.95%). Replay raised the held-out wordings that turn on a word's meaning: "specialization" from 5.3% to 27.0% of grounded turns. Two failures remain. "Where did NAME hold a position?" (1.4%) is answered with the work city, and "What is the birthplace of NAME?" (9.4%) with the birth date: the replies give the attribute of the hand-written training wording that looks most like the question. Two changes are tested, each against round 3 alone.

- **Arm B: more replay.** Does replay of half the supervised targets keep more of the base's language than a quarter does, and with it the meaning of the held-out words?
- **Arm A: composed wordings.** In the hand-written family every wording belongs to one attribute, so a question's frame can tell the model which statement is asked. Composed wordings put every frame with every attribute's nouns. Does a model that cannot rely on the frame read the noun instead?

## Arm B

- `--replay-per-million 217700`: replay supplies half the supervised targets, 0.2177 × 1,024 against 0.7823 × 284.9 per row. Ibrahim et al. (arXiv:2403.08763, Table 2) tested 50% replay for both of their shifts.
- 11,536 steps, one expected coverage of the 36,097 packs; validation at step 5,800 and at the last step.
- Round 3's data, seed, initialization, shape, optimizer and binaries (revision `d6bb6c1`).
- Primary probe seed 9005, a draw not used before; seed 9003 reported for comparison with round 3.

## Arm A

- **Generator `noetaryn-grounded-3`** (`corpus::gates::wordings`). A training question is a hand-written wording of round 2's family or a composed one with equal probability. A composed question is one of eight frames ("What is the {x} of NAME?", "Do you know the {x} of NAME?", …) with one of the attribute's nouns ("birth city", "hometown", "field of study", "company", …), each drawn uniformly; follow-ups likewise from four frames ("And what is their {x}?", …). Every frame occurs with every attribute.
- **No new words.** Every word of a composed wording occurs in a hand-written wording of round 2's family, so the held-out words and their inflections stay unseen, and no training wording has the same words as a held-out wording. Both are tests (`training_wordings_never_use_the_held_out_words`). The held-out family and its random draws are unchanged; the pinned digest of 200 held-out sessions still holds.
- **Data.** 40,000 sessions with a new private seed, admitted with the B1 sources under `uka-1`, the `b1` hold-out inherited, copies of `b1` documents removed and the evaluator's check against `b1` run before training, as in round 2.
- **Run.** Round 3's recipe: initialization from E011, round 2's tuning seed, `--replay-per-million 85000`, one expected coverage of the new tuning set's packs, validation at about a third, two thirds and the last step.
- Primary probe seed 9004, a draw not used before; seed 9003 reported for comparison with round 3.

## Measurement and decision

Each arm: A1–A5 on its primary seed as in round 2, R1 on its own assistant split, and R2, general bits per byte on E010's split, beside E010's 0.9703 and round 3's.

Arm B finishes first. If it meets A1–A5, it is the stage 8 candidate. Arm A runs in either case and is reported; it becomes the candidate only if arm B fails and arm A meets A1–A5. A change that meets A1–A5, or that lowers R2 with no class rate below round 3's Wilson lower bound on seed 9003, enters stage 11's tuning recipe. If neither arm meets A1–A5, the outcomes are reported with the class rates, the wording breakdown and R2, and the next step is decided from them.
