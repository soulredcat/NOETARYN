# B1 grounded conversation tuning — pre-registration

Written 2026-12-23, before the tuning corpus is tokenized and before any weight update. It applies ADR-037 (B1 as the interim foundation) and ADR-041 (a usable Phase 1 AI measured by docs/evaluation/ACCEPTANCE.md).

## Question

The B1 dialogue checkpoint (EXPERIMENTS.md E011) fails every usability class when the chat pipeline frames its turns with retrieved statements: grounded 7.6%, abstention 0.2% (ACCEPTANCE.md, "Candidate-side measurement"). Does tuning it on conversations framed the same way, beside the human dialogue sets it was tuned on, make it answer from the statements it is given, follow up, use facts taught after training, and decline when memory holds nothing?

## Data

- **Grounded source.** 40,000 sessions from `noetaryn-learn grounded-data` (generator `noetaryn-grounded-1`, a private seed): three questions per session over four known and four absent invented people, names and wordings of the training family only, every question framed by the shared pipeline (eight statements at most) and answered from them or declined.
- **Corpus.** One pool under `uka-1` from the B1 sources (Wikipedia, OASST1, OASST2, Dolly) and the grounded source, admitted unit by unit by the admission engine with the reference `bdaeab5d…`. The training pool excludes the B1 family's hold-out (`b1`) and copies of its documents, inherited by `noetaryn-data split --inherited`, and tokenizer v2 (`a5cba366…`, B1's) encodes it. The evaluator checks it against `b1` before tuning (EVALUATOR.md, "Inherited hold-outs"); the B1 conversation protocol measures retention on that hold-out.
- **Amendment before tuning (2026-12-23).** A fresh hold-out of the new pool cannot serve the B1 family: B1's tokenizer and base weights were fitted on the B1 training pool, which holds documents a fresh draw would hold out, and the `b1` hold-out's dialogues would enter the tuning set. The evaluator's draws `grounded1` (an earlier dialogue-only pool, `a08cd64e…`, that the split refused for lacking articles) and `grounded2` (this pool, `45cd4f48…`) stay in its log and are not used.
- **Tuning set.** The dialogue shards of that token manifest: the admitted human dialogues and grounded sessions, with assistant-answer and end-of-turn targets, packed as in E011.

## Schedule

- Initialization: the E011 dialogue checkpoint, unchanged. AdamW moments and sampler reset.
- The E011 shape, optimizer and schedule (context 1,024, batch 4, micro-batch 2, peak learning rate 3e-5 to 3e-6 with 500 warm-up steps, weight decay 0.1, clip 1.0), with one exception: the step count is one coverage of the tuning set's packed training windows, computed by `noetaryn-learn inspect-dialogue` before training and recorded with the run.
- Validation at 1,000 per million of the tuning set; validation and checkpoints every 1,000 steps and at the last step.
- **Superseded before training (2026-12-23).** Training pool `a72a6170…` removed the 7,955 `b1` documents the uka-1 pool holds by identity; a candidate-side screen with the evaluator's check found one exact and one near copy of `b1` dialogues among its other documents, and the trainer refused a base checkpoint on another token manifest. Neither pool nor run was used; the pool is rebuilt with copies removed, and the trainer now lets a run initialized from a base continue on another token manifest of the same tokenizer, validated on that manifest's split. It also refused a tuned checkpoint as a base; a tuned base is now allowed, its digest recorded as the run's base as before.
- **Baseline.** The E011 checkpoint is scored on the tuning manifest's assistant validation split before tuning (`validate-corpus --tokens`), so R1 compares both checkpoints on one split.
- **Recorded before training (2026-12-23).** Training pool `06906a7f…`: the uka-1 pool without the 7,955 `b1` documents it holds and 2 copies of `b1` documents (the other 484 `b1` identities were never admitted); the evaluator's signed check against `b1` found it clean. Token manifest `5ebf3cff…`: 53,950 training dialogues in 32,769 packed windows, 8,193 steps. E011 on its assistant validation split (68 dialogues): 0.7093 bits per assistant byte.
- **First attempt stopped (2026-12-23).** The run stopped at step 1,000 because the device was full when it wrote its first checkpoint; no checkpoint existed and nothing was scored. The run started again from step 0 with the same binary, seed, data and schedule, and its first 1,000 steps and validation equal the first attempt's log exactly. The trainers now check, before the first step, that the output device has room for the run's checkpoints.

## Measurement

Candidate-side, with `noetaryn acceptance-probe` on the final checkpoint: seed 9001, 3,000 sessions of three questions, four known and four absent people, answers of at most 48 tokens, the six abstention expressions of the baseline. The exam uses held-out names and wordings that the tuning data never holds.

- **A1–A4.** The Wilson 95% lower bound of grounded, follow-up, taught and abstention accuracy is at least 0.70.
- **A5.** The Wilson 95% upper bound of false claims on abstention turns is at most 0.15.
- **R1 (retention).** Final validation bits per assistant byte are reported beside E011's; the B1 conversation protocol measures conversational retention independently.

A candidate that meets A1–A5 is the stage 8 candidate: the independent evaluator then scores it with `score-acceptance` after the owner installs the protocol. If any of A1–A5 fails, the outcome is reported with the class rates, and the next step is decided from them.

## Outcome (2026-12-23)

Completed on the second attempt; recorded as EXPERIMENTS.md E014. Abstention and false claims passed (A4, A5); grounded, follow-up and taught accuracy failed (A1–A3) at about 50%. Round 2 (B1-GROUNDED-2.md) widens the training family's question wordings.
