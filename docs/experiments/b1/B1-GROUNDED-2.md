# B1 grounded conversation tuning, round 2 — pre-registration

Written 2026-12-23, after round 1 (EXPERIMENTS.md E014) and before any data of this round is generated. It follows docs/experiments/b1/B1-GROUNDED.md in everything not stated here.

## Question

Round 1 passed abstention and false claims but answered only half of the grounded, follow-up and taught questions. Its failure analysis (E014) found that retrieval framed the asked statement in all but 4 of 6,690 turns, and that the model named the right person with the wrong attribute. Accuracy split by held-out wording: from 75% to 100% where the wording shared its words with a training wording, and from 0.8% to 5% where it did not ("graduate from", "hold a position", "workplace", "specialization"). The training family had two wordings per attribute. Does a training family of many paraphrases, which still never uses the held-out wordings' own words, let the model choose the statement a question asks for (Allen-Zhu and Li, arXiv:2309.14316)?

## The one change

- **Training wordings.** Generator `noetaryn-grounded-2` (`corpus::gates::wordings`): twelve question wordings and six follow-up wordings per attribute in the training family, in place of two each. Replies, names, sessions and the decline wordings are as in round 1.
- **Held-out family unchanged.** The held-out questions and follow-ups are the same two wordings per attribute, drawn by the same random calls. A test pins the digest of 200 held-out sessions to its value before the change.
- **No held-out words.** No training wording contains a word of the held-out wordings that the original training family never used, nor its inflections: day, birthday, birthplace, grow, graduate, attend, specialization, employer, hold, position, workplace, go. No training wording has the same words as a held-out wording. Both rules are tests (`training_wordings_never_use_the_held_out_words`). A held-out question whose words all occur in training, such as "On what date was NAME born?", was already so in round 1.

## Data and schedule

- 40,000 sessions with a new private seed, admitted with the B1 sources under `uka-1` as in round 1, the `b1` hold-out inherited, copies of `b1` documents removed and the evaluator's check against `b1` run before training. Admitted session counts are reported.
- Initialization from the E011 dialogue checkpoint (`c297fdfb…`), so that the wordings are the only change from round 1; the shape, optimizer and schedule of round 1, with one coverage of the new tuning set's packed windows as the step count.

## Measurement

`noetaryn acceptance-probe` on the final checkpoint with round 1's specification (3,000 sessions, three questions, four known and four absent people, 48 answer tokens, the six abstention expressions). The primary seed is 9002, a draw not used before: round 1's replies on seed 9001 were inspected. Seed 9001 is reported beside it for comparison with round 1.

- **A1–A5** as in round 1 on seed 9002: Wilson lower bounds of grounded, follow-up, taught and abstention accuracy at least 0.70; Wilson upper bound of false claims at most 0.15.
- **R1.** Final assistant validation bits per byte reported beside E011's 0.7093 and round 1's 0.6989.

A candidate that meets A1–A5 is the stage 8 candidate. Otherwise the outcome is reported with the class rates and the wording breakdown, and the next step is decided from them.

## Outcome (2026-12-23)

Recorded as EXPERIMENTS.md E015. Abstention and false claims passed (A4, A5). Grounded, follow-up and taught accuracy rose from about 50% to 69.8%, 70.4% and 69.4% on seed 9002 and failed A1–A3, the Wilson lower bounds being 68.5%, 67.1% and 66.2%. R1: 0.7331 against E011's 0.6966 on this round's split. Three held-out wordings, those whose key word no training question holds, failed in nearly every turn. General language on E010's split reached 1.5885 bits per byte. Round 3 (B1-GROUNDED-3.md) adds replay of general language.
