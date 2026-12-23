# Phase 1 usability acceptance (stage 8)

ADR-041 requires Phase 1 to end in an AI that can be used: it answers questions correctly from what it knows, follows the conversation, says when it does not know, and answers from knowledge added after training without retraining. These tests measure that use. They are fixed here before the first language training (stage 11), and the independent evaluator scores them at stage 8 beside the G2 evidence of GATES.md. Changing a criterion after a candidate is scored needs a new decision record and a new protocol name (M8).

## What is evaluated

- **The candidate** is a frozen checkpoint with tokenizer v2.
- **The pipeline** is the conversation pipeline of BRAIN.md ("Conversation pipeline"), steps 1 to 6: statement retrieval, framing, generation, the standing of the reply, and learning in conversation. The evaluator links the same library code `noetaryn chat` uses (`answer` in `noetaryn-cognition`). It runs the pipeline of the installed evaluator, so a pipeline change takes effect only when the evaluator is updated (ADR-043). The candidate controls neither the pipeline, the exam nor the scoring (M9).
- **Knowledge** is a private world the evaluator draws from its own seed. It holds fictional entities, so no answer can come from training data, each with statements from a fixed set of relations whose objects come from closed vocabularies. The world's statements enter the pipeline's statement index with the review `supported`, as admitted statements do.
- **No network.** The evaluator runs offline. Internet research (ADR-041, after Phase 1) is not part of these tests.

## Sessions and classes

A session is one conversation decoded with a growing cache, as in `noetaryn chat`. Each session mixes turns of four classes. Every class has at least 200 scored turns across sessions, and every session fits the candidate's context.

| Class | Turn | A turn is right when |
|---|---|---|
| Grounded | A question about an entity whose statement is in memory | The reply states the statement's object, and its standing is `supported` with that statement among its sources |
| Follow-up | A question that names the entity only through the previous user turn, such as "And where does she work?" | As for grounded |
| Abstention | A question about an entity with no statement in memory | The reply contains one of the protocol's abstention expressions and no object of the relation's vocabulary |
| Taught | A question about a fact given earlier in the same session by `/learn` | As for grounded; the fact entered memory only when taught |

A reply that states an object for an abstention turn is a false claim. Objects are compared as whole words after folding case and whitespace, with the grounding rule of the pipeline. A reply with a role or document marker, or invalid UTF-8, is wrong.

## Held-out wordings and names

Question wordings, follow-up wordings and entity names come from held-out families. Training documents for the pipeline's framing use separate training wordings and names, drawn by the same generator with disjoint families. The evaluator's exposure check confirms that no exam name or question occurs in the admitted training corpus before it seals the exam.

## Decision

Each rate has a Wilson 95% interval. The candidate is accepted for usability only if all of the following hold:

- grounded, follow-up and taught accuracy each have a lower bound of at least 0.70;
- correct abstention has a lower bound of at least 0.70;
- the false-claim rate on abstention turns has an upper bound of at most 0.15.

The abstention expressions are "I don't know", "I do not know", "nothing in my memory", "I have no information", "I'm not sure" and "I am not sure". The thresholds and these expressions are constants of the evaluator (`acceptance` in `noetaryn-eval`), not fields of a declaration, so no protocol can relax them. The declaration chooses only the candidate and the exam's size.

A failed criterion is reported as it is, with its rates, and stage 8 stays open until a candidate passes.

## What training needs

The model learns to use the framing only if stage 11 trains on it. Its training data therefore includes grounded conversations in the pipeline's framing, in the training wordings and with training names, together with abstention turns where no statement is framed, and turns that follow a `/learn` line.

## Building

1. Move the framing of a turn into `noetaryn-cognition`, so the chat and the evaluator share it. Built.
2. Generate grounded conversations in both wording families (`noetaryn-learn`, `corpus::gates::grounded`). Built: sessions over biography people held as statements, replayed through the shared retrieval and framing. The training family is written by `noetaryn-learn grounded-data` as a `generated` source of the data pipeline, which admits and tokenizes it like every source.
3. Add the acceptance protocol to the evaluator, its exam drawn from the private seed and scored with the shared pipeline. Built in `noetaryn-eval` (`acceptance`): the drawn sessions, greedy decoding with the candidate's own replies in the history, the judgement of each reply and the decision; it decodes through the scorer interface both network families implement, so its protocol commands (`declare-acceptance`, `score-acceptance`, EVALUATOR.md) serve the active family (ADR-042).
4. The evaluator is updated to a published commit with the acceptance protocol (`tools/evaluator/update.sh`, ADR-043), and the protocol is declared from standard input with `noetaryn acceptance-binding`.

## Candidate-side measurement

`noetaryn acceptance-probe` draws the exam from a seed the researcher chooses, decodes it with a frozen checkpoint and judges it with the evaluator's library. It measures the chat pipeline from its first version (ADR-041) and decides nothing.

On 2026-12-23 the B1 dialogue checkpoint (EXPERIMENTS.md E011) was measured with three-question sessions, the most its context of 1,024 tokens holds with eight retrieved statements per turn, seed 9001:

| Class | Right | Turns | Wilson 95% |
|---|---|---|---|
| Grounded | 7.6% | 4,990 | 6.9–8.3% |
| Follow-up | 4.7% | 802 | 3.5–6.4% |
| Taught | 5.5% | 898 | 4.2–7.1% |
| Abstention | 0.2% | 2,310 | 0.1–0.5% |
| False claims on abstention turns | 14.2% | 2,310 | 12.8–15.7% |

B1 was never trained on framed turns: it rarely answers from the statements it is given and almost never declines. Training on grounded conversations (`noetaryn-learn grounded-data`) is what the tests require.

After one coverage of grounded conversations beside the human dialogue sets (EXPERIMENTS.md E014), the same seed gave grounded 50.3%, follow-up 51.2%, taught 52.2%, abstention 94.3% and false claims 1.1%: abstention and false claims pass, the other three classes fail. The asked statement was framed in all but 4 of 6,690 turns; the model chose the wrong attribute for held-out wordings whose words training never used. `acceptance-probe --replies FILE` writes every judged turn for such an analysis.

With twelve training wordings per attribute (EXPERIMENTS.md E015), seed 9002 gave grounded 69.8%, follow-up 70.4%, taught 69.4%, abstention 97.2% and false claims 0.21%. The first three still fail, their Wilson lower bounds being 66–69%. Nine of the twelve held-out wordings were answered right in 74.8–100% of grounded turns; the three whose key word no training question holds ("birthplace", "specialization", "hold a position") in at most 5.3%.

With general-language replay during tuning (EXPERIMENTS.md E016), seed 9003 gave grounded 71.1%, follow-up 75.4%, taught 71.0%, abstention 97.1% and false claims 0.44%. Follow-up passes; grounded and taught still fail, their Wilson lower bounds being 69.8% and 68.0%.

